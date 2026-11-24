"""Run TotalSegmentator heartchambers_highres on each NIfTI, extract LA mask.
CPU only (GTX 1060 crashes silently for this task). Requires academic license (already set).

Each case is segmented in its OWN subprocess with a time limit (CASE_TIMEOUT_MIN):
  - a hung case (the 2026-11-22 weekend: torch/OpenBLAS could not allocate memory, the run sat
    idle ~36 h until the nightly backstop) is killed with its whole process tree and logged
    as a failure instead of blocking everything behind it
  - every case starts from a fresh process, so no memory creeps up across hundreds of cases
The parent process never imports torch/totalsegmentator (only the child does).
"""
import os
os.environ["nnUNet_n_proc_DA"] = "0"             # disable nnUNet dataloader workers
os.environ["nnUNet_def_n_proc"] = "1"            # 1 process for inference
os.environ["TORCH_COMPILE_DISABLE"] = "1"        # no torch.compile (Windows-broken)
os.environ["nnUNet_compile"] = "f"

import gc
import subprocess
import sys
import time
from pathlib import Path
import SimpleITK as sitk
import numpy as np
from _deadline import time_up

NIFTI_DIR = Path("derivatives/nifti")
SEG_DIR   = Path("derivatives/seg_full")
LA_DIR    = Path("derivatives/seg_la")

# heartchambers_highres label order: 1=myocardium, 2=atrium_left, 3=ventricle_left,
# 4=atrium_right, 5=ventricle_right, 6=aorta, 7=pulmonary_artery
LA_LABEL  = 2
GLOB      = "*.nii.gz"   # change to "*.nii.gz" for all cases later

# A failing case (e.g. MemoryError on the 16 GB work PC) must not kill the whole night:
# it is logged, its partial output removed, and the loop moves on. After MAX_FAILS logged
# failures a case is skipped until its row is removed from FAIL_LOG.
FAIL_LOG  = Path("derivatives/logs/seg_failures.csv")
MAX_FAILS = 3
# Soft RAM guard only: this PC idles at ~3 GB "available" (Chrome/Citrix open) and still
# segments fine via the 26 GB pagefile. A hard 6 GB gate skipped EVERY case on 11-04/05 and
# cost two nights, so after a short wait the case is attempted anyway (try/except below
# catches a real MemoryError).
MIN_FREE_GB = 2.0
RAM_WAIT_S  = 120

# Per-case time limit. A normal case takes ~6.5 min at below-normal priority; 45 min is far
# beyond that, so only a hung case hits it. Env LA_CASE_TIMEOUT_MIN overrides (tests).
CASE_TIMEOUT_S = int(float(os.environ.get("LA_CASE_TIMEOUT_MIN", "45")) * 60)
# Failure storm guard: after STORM_N failures in a row (system out of memory, nothing works)
# pause STORM_SLEEP_S before the next case, so one bad hour does not burn every remaining
# case's MAX_FAILS budget. Reset by the first success.
STORM_N       = 3
STORM_SLEEP_S = 600


class SubprocessFailed(Exception):
    """The segmentation child exited non-zero (message = the child's own exception text)."""


def fail_counts():
    if not FAIL_LOG.exists():
        return {}
    counts = {}
    for line in FAIL_LOG.read_text(encoding="utf-8-sig").splitlines()[1:]:
        c = line.split(";")[1] if ";" in line else ""
        counts[c] = counts.get(c, 0) + 1
    return counts

def log_fail(case, err):
    FAIL_LOG.parent.mkdir(parents=True, exist_ok=True)
    new = not FAIL_LOG.exists()
    with open(FAIL_LOG, "a", encoding="utf-8-sig" if new else "utf-8") as f:
        if new:
            f.write("time;case;error\n")
        msg = " ".join(str(err).replace(";", ",").split())[:150]
        f.write(f"{time.strftime('%Y-%m-%d %H:%M')};{case};{msg}\n")

def wait_for_ram():
    """True once enough RAM is free (polls up to RAM_WAIT_S); True if psutil is missing."""
    try:
        import psutil
    except ImportError:
        return True
    waited = 0
    while psutil.virtual_memory().available / 1e9 < MIN_FREE_GB:
        if waited >= RAM_WAIT_S or time_up():
            return False
        time.sleep(30)
        waited += 30
    return True

def nap(seconds):
    """Sleep in 30 s steps, returning early once the nightly window is over."""
    end = time.time() + seconds
    while time.time() < end and not time_up():
        time.sleep(min(30, max(0.0, end - time.time())))

def safe_unlink(p):
    """unlink that survives a file still locked by a just-killed process."""
    for _ in range(3):
        try:
            Path(p).unlink(missing_ok=True)
            return
        except OSError:
            time.sleep(2)

# ---- child side: the only place that imports torch / totalsegmentator -----------------

def segment_one(nii, seg_out):
    from totalsegmentator.python_api import totalsegmentator
    totalsegmentator(
        input=str(nii), output=str(seg_out),
        task="heartchambers_highres", ml=True,
        device="cpu",
    )

def child_main(nii, seg_out):
    try:
        segment_one(nii, seg_out)
    except BaseException as e:             # incl. SystemExit: totalsegmentator calls sys.exit()
        # hand the real error text to the parent (stderr traceback goes to the night log)
        Path(str(seg_out) + ".err").write_text(f"{type(e).__name__}: {e}", encoding="utf-8")
        raise

# ---- parent side ------------------------------------------------------------------------

def segment_in_subprocess(nii, seg_out):
    """Segment one case in a child process; kill its whole tree after CASE_TIMEOUT_S."""
    err_file = Path(str(seg_out) + ".err")
    safe_unlink(err_file)
    proc = subprocess.Popen([sys.executable, "-u", str(Path(__file__).resolve()),
                             "--one", str(nii), str(seg_out)])   # inherits stdout, priority
    try:
        rc = proc.wait(timeout=CASE_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        # /T = whole tree (nnU-Net spawns its own workers), /F = no questions asked
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True)
        try:
            proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            pass
        raise TimeoutError(f"killed after {CASE_TIMEOUT_S / 60:g} min time limit (hung?)")
    if rc != 0:
        msg = err_file.read_text(encoding="utf-8") if err_file.exists() else ""
        safe_unlink(err_file)
        raise SubprocessFailed(msg or f"segmentation subprocess exit code {rc}")

def run():
    LA_DIR.mkdir(parents=True, exist_ok=True)
    SEG_DIR.mkdir(parents=True, exist_ok=True)
    fails = fail_counts()
    streak = 0                             # consecutive failures, see STORM_N
    for nii in sorted(NIFTI_DIR.glob(GLOB)):
        if time_up():                      # nightly window over: stop between cases
            print("[stop] time window over")
            break
        case = nii.name.replace(".nii.gz", "")
        seg_out = SEG_DIR / f"{case}_chambers.nii.gz"
        seed_out = LA_DIR / f"{case}_LA_seed.nii.gz"
        if seg_out.exists() and seed_out.exists():
            continue                       # done (re-extracting ~700 seeds cost ~5 min a night)
        if fails.get(case, 0) >= MAX_FAILS:
            print(f"[{case}] skipped, failed {fails[case]}x (see {FAIL_LOG})")
            continue
        try:
            if not seg_out.exists():
                if not wait_for_ram():
                    print(f"[{case}] low free RAM after {RAM_WAIT_S}s wait, trying anyway")
                print(f"[{case}] segmenting (heartchambers_highres, own process, "
                      f"limit {CASE_TIMEOUT_S / 60:.0f} min)...")
                segment_in_subprocess(nii, seg_out)
            # Extract LA
            seg = sitk.ReadImage(str(seg_out))
            arr = sitk.GetArrayFromImage(seg)
            la  = (arr == LA_LABEL).astype(np.uint8)
            if la.sum() == 0:
                print(f"[{case}] WARNING: no voxels for LA label {LA_LABEL}")
            la_img = sitk.GetImageFromArray(la)
            la_img.CopyInformation(seg)
            sitk.WriteImage(la_img, str(seed_out))
            print(f"[{case}] LA mask written ({la.sum()} voxels)")
            streak = 0
        except Exception as e:             # timeout, worker death, MemoryError, bad file ...
            print(f"[{case}] FAILED: {type(e).__name__}: {e}")
            log_fail(case, f"{type(e).__name__}: {e}")
            safe_unlink(seg_out)           # never leave a half-written segmentation
            safe_unlink(seed_out)
            safe_unlink(str(seg_out) + ".err")
            gc.collect()
            streak += 1
            pause = STORM_SLEEP_S if streak >= STORM_N else 30
            if pause > 30:
                print(f"[storm] {streak} failures in a row, pausing {pause // 60} min")
            nap(pause)                     # let the OS reclaim memory before the next case

if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--one":
        child_main(sys.argv[2], sys.argv[3])   # child: segment exactly one case
    else:
        run()
