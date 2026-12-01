"""DICOM -> NIfTI with smart series selection (Siemens cardiac CT).

Two scanner profiles, tried in order:
  pcct   : photon-counting. Bv40f, 0.4mm, FOV<250, AcqNum 501 (arterial diastolic).
  legacy : older dual-source (SOMATOM). I30f, 0.75mm, FOV<250, ORIGINAL, no 4D gate.
           Arterial LA phase = lowest AcquisitionNumber; if a phase sweep shares
           that acq, take highest TP%R-R (empirically the largest/cleanest LA).

Accepts unzipped case folders (data/<case>/) and per-case zips (data/<case>.zip).
Output NIfTI is suffixed with the profile that matched: <case>__pcct.nii.gz or
<case>__legacy.nii.gz, so the cohort is visible downstream. A selection_log.csv
(UTF-8 BOM) records what was chosen per case.

No-match cache: zips without any matching series are remembered in
derivatives/logs/no_match_cache.csv and not re-extracted on later runs. A changed
zip (size / mtime) or a changed selection rule is retried automatically; delete
the file to retry everything.

Per-patient dedup: some patients ship two studies (two zips, different do-numbers)
-- a high-res 0.4mm pcct recon AND a low-res 0.75mm legacy recon of the same CT.
We want ONE series per patient, so when both exist we keep the pcct (high-res) and
drop the legacy. Patient ID = the token before the first '_0___' study separator.
Dedup happens at the NIfTI stage (here), so 02/02b/03 -- which iterate over whatever
NIfTI exists -- naturally see one-per-patient with no per-stage dedup needed.
"""
import os
import re
import csv
import hashlib
import inspect
import zipfile
import tempfile
import shutil
from contextlib import contextmanager
from pathlib import Path
from collections import defaultdict

import SimpleITK as sitk
import pydicom

from _deadline import time_up

# Raw CT locations, searched in order. DATA_ROOT is the primary (new drops land
# here); the second root is the overflow drive that 01d_move_raw_ct.py moves already
# converted studies to. Override the whole list with env LA_CT_ROOTS (os.pathsep
# separated) if the drive letter changes. A root that does not exist (drive not
# connected) is skipped with a warning.
DATA_ROOTS = ([Path(p) for p in os.environ["LA_CT_ROOTS"].split(os.pathsep) if p]
              if os.environ.get("LA_CT_ROOTS")
              else [Path("data/ct"), Path("D:/la-ct-raw")])
DATA_ROOT = DATA_ROOTS[0]
OUT_ROOT  = Path("derivatives/nifti")
LOG_PATH  = Path("derivatives/selection_log.csv")
NOMATCH_PATH = Path("derivatives/logs/no_match_cache.csv")

FOV_MAX = 250    # mm; cardiac recons are well under, thorax ~330-386

# === Tag helpers (robust to MultiValue / anonymization quirks) ===
def kernel_str(ds):
    """ConvolutionKernel: single ('Bv40f') or multi (['Bv40f','3']) -> first elem."""
    k = getattr(ds, "ConvolutionKernel", "")
    if not isinstance(k, str):
        try: k = k[0]
        except Exception: k = ""
    return str(k)

def scan_opts_str(ds):
    """ScanOptions: str or MultiValue -> one searchable string."""
    so = getattr(ds, "ScanOptions", "")
    if isinstance(so, str):
        return so
    try:
        return " ".join(str(x) for x in so)
    except Exception:
        return str(so)

def parse_tp(scanopts):
    """Cardiac phase as %R-R from the TPxxPC token, or None.
    Proven via GATE_nn_OF_21 (gate 15/21 -> TP70)."""
    m = re.search(r"TP(\d+)PC", scanopts)
    return int(m.group(1)) if m else None

def has_gate(scanopts):
    """True if this is a 4D multiphase gate recon (exclude)."""
    return "GATE_" in scanopts

def image_type_str(ds):
    try:
        return "/".join(getattr(ds, "ImageType", []))
    except Exception:
        return ""

def fnum(x):
    """float() that tolerates None / junk by returning None."""
    try: return float(x)
    except Exception: return None

# === Zip / folder source ===
@contextmanager
def case_source(entry: Path):
    """Yield a scannable dir for a data/ entry (folder or .zip). Zips extract to
    a temp dir removed on exit, so peak disk stays ~one study."""
    if entry.is_dir():
        yield entry
        return
    tmp = tempfile.mkdtemp(prefix=f"{entry.stem}_")
    try:
        with zipfile.ZipFile(entry) as zf:
            zf.extractall(tmp)
        yield Path(tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

def group_series(case_dir: Path, read_errors=None):
    """Group all files under case_dir by SeriesInstanceUID. Unreadable files are
    skipped; their errors are appended to read_errors if a list is passed."""
    series = defaultdict(list)
    for f in case_dir.rglob("*"):
        if not f.is_file(): continue
        try:
            ds = pydicom.dcmread(str(f), stop_before_pixels=True, force=True)
        except Exception as e:
            if read_errors is not None: read_errors.append(type(e).__name__)
            continue
        uid = getattr(ds, "SeriesInstanceUID", None)
        if uid: series[uid].append((f, ds))
    return series

# === Selection profiles ===
def pick_pcct(series):
    """Photon-counting: Bv40f, 0.4mm, FOV<250, AcqNum 501. Lowest SeriesNumber
    among matches. Returns dict or None."""
    cands = []
    for uid, items in series.items():
        ds = items[0][1]
        if kernel_str(ds) != "Bv40f": continue
        thk = fnum(getattr(ds, "SliceThickness", None))
        fov = fnum(getattr(ds, "ReconstructionDiameter", None))
        acq = getattr(ds, "AcquisitionNumber", None)
        if thk is None or abs(thk - 0.4) > 0.05: continue
        if fov is None or fov > FOV_MAX: continue
        try:
            if int(acq) != 501: continue
        except Exception:
            continue
        ser = getattr(ds, "SeriesNumber", None)
        try: ser_i = int(ser)
        except Exception: ser_i = 1_000_000
        cands.append({"uid": uid, "items": items, "ser": ser, "ser_i": ser_i,
                      "acq": acq, "tp": parse_tp(scan_opts_str(ds)), "fov": fov})
    if not cands:
        return None
    cands.sort(key=lambda c: c["ser_i"])
    return cands[0]

def pick_legacy(series):
    """Older dual-source: I30f, 0.75mm, FOV<250, ORIGINAL, n>=100, no 4D gate.
    Arterial LA phase = lowest AcquisitionNumber; tie-break highest TP%R-R.
    Returns dict or None."""
    cands = []
    for uid, items in series.items():
        ds = items[0][1]
        if not kernel_str(ds).startswith("I30f"): continue
        thk = fnum(getattr(ds, "SliceThickness", None))
        fov = fnum(getattr(ds, "ReconstructionDiameter", None))
        if thk is None or abs(thk - 0.75) > 0.05: continue
        if fov is None or fov > FOV_MAX: continue
        if len(items) < 100: continue
        if "ORIGINAL" not in image_type_str(ds): continue   # drop DERIVED/MPR
        so = scan_opts_str(ds)
        if has_gate(so): continue                            # drop 4D stack
        acq = getattr(ds, "AcquisitionNumber", None)
        try: acq_i = int(acq)
        except Exception: acq_i = 1_000_000
        tp = parse_tp(so)
        cands.append({"uid": uid, "items": items,
                      "ser": getattr(ds, "SeriesNumber", None),
                      "acq": acq, "acq_i": acq_i,
                      "tp": tp, "tp_sort": tp if tp is not None else -1,
                      "fov": fov})
    if not cands:
        return None
    # lowest acq first, then highest TP within that acq
    cands.sort(key=lambda c: (c["acq_i"], -c["tp_sort"]))
    return cands[0]

PROFILES = [("pcct", pick_pcct), ("legacy", pick_legacy)]

# Profile preference for per-patient dedup: keep the lowest-priority number.
# pcct (0.4mm) beats legacy (0.75mm) when one patient has both.
PROFILE_PRIORITY = {"pcct": 0, "legacy": 1}

def patient_id(case_name: str) -> str:
    """Patient ID = token before the first '_0___' study separator. Falls back to
    the whole name (e.g. the un-suffixed sample cases 4733-4738)."""
    return case_name.split("_0___")[0]

# === No-match cache ===
# A zip without a matching series never gets a NIfTI, so each run extracted it again
# (2026-12: 132 zips / 186 GB every night). A broken cache only costs time: none of
# these functions may stop the run.
def rules_key():
    """Hash of the code that decides a match: editing it invalidates the cache."""
    try:
        src = "".join(inspect.getsource(f) for f in
                      (kernel_str, scan_opts_str, parse_tp, has_gate, image_type_str,
                       fnum, group_series, pick_pcct, pick_legacy))
        src += f"{FOV_MAX} {[name for name, _ in PROFILES]}"
        return hashlib.md5(src.encode("utf-8")).hexdigest()[:10]
    except Exception as e:
        print(f"[warn] no-match cache disabled: {e}")
        return None

def zip_key(entry: Path, rules):
    """Cache key of a zip: name (not path, 01d moves zips) + size + mtime + rules.
    None (= never cached) for case folders or if the file cannot be stat'ed."""
    try:
        if not rules or entry.suffix.lower() != ".zip":
            return None
        st = entry.stat()
        return (entry.name, str(st.st_size), str(int(st.st_mtime)), rules)
    except OSError:
        return None

def load_nomatch():
    try:
        with open(NOMATCH_PATH, newline="", encoding="utf-8-sig") as f:
            return {(r["file"], r["size"], r["mtime"], r["rules"])
                    for r in csv.DictReader(f, delimiter=";")}
    except FileNotFoundError:
        return set()
    except Exception as e:
        print(f"[warn] no-match cache unreadable, ignored: {e}")
        return set()

def add_nomatch(key):
    try:
        NOMATCH_PATH.parent.mkdir(parents=True, exist_ok=True)
        new = not NOMATCH_PATH.exists() or NOMATCH_PATH.stat().st_size == 0
        with open(NOMATCH_PATH, "a", newline="",
                  encoding="utf-8-sig" if new else "utf-8") as f:
            w = csv.writer(f, delimiter=";")
            if new:
                w.writerow(["file", "size", "mtime", "rules"])
            w.writerow(key)
    except Exception as e:
        print(f"[warn] could not write no-match cache: {e}")

# === Conversion ===
def convert(items, out_path: Path):
    """Convert a list of (path, ds) DICOM files into a NIfTI volume."""
    reader = sitk.ImageSeriesReader()
    folder = str(items[0][0].parent)
    series_id = items[0][1].SeriesInstanceUID
    ordered = reader.GetGDCMSeriesFileNames(folder, series_id)
    if not ordered:                       # fallback: trust given order
        ordered = [str(p) for p, _ in items]
    reader.SetFileNames(ordered)
    img = reader.Execute()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(img, str(out_path))
    print(f"  wrote {out_path.name}  shape={img.GetSize()}  spacing={img.GetSpacing()}")

def collect_entries(root: Path):
    """(case_name, path) for unzipped case folders + per-case zips directly under
    root. A directory that itself contains zip files (e.g. a batch drop folder like
    "1000 to 1498") is not a case -- descend one level into it."""
    entries = []
    for p in sorted(root.iterdir()):
        if p.is_dir():
            batch_zips = sorted(c for c in p.iterdir() if c.suffix.lower() == ".zip")
            if batch_zips:
                entries.extend((c.stem, c) for c in batch_zips)
            else:
                entries.append((p.name, p))
        elif p.suffix.lower() == ".zip":
            entries.append((p.stem, p))
    return entries

def collect_all_entries(roots=None):
    """collect_entries over every raw root (primary first). A case name found in
    more than one root is listed once (first root wins): a leftover duplicate can
    only come from an interrupted move, and both copies are then complete."""
    roots = DATA_ROOTS if roots is None else roots
    seen, entries = set(), []
    for i, root in enumerate(roots):
        if not root.exists():
            print(f"[warn] raw CT root not found: {root}"
                  + ("" if i == 0 else "  (drive not connected? cases stored there are skipped)"))
            continue
        for name, path in collect_entries(root):
            if name not in seen:
                seen.add(name)
                entries.append((name, path))
    return entries

def nifti_paths(case_name: str):
    """Existing NIfTI files for this case (either profile, or the old un-suffixed
    name used by the 4733-4738 samples)."""
    paths = list(OUT_ROOT.glob(f"{case_name}__*.nii.gz"))
    old = OUT_ROOT / f"{case_name}.nii.gz"
    if old.exists():
        paths.append(old)
    return paths

def nifti_exists(case_name: str) -> bool:
    """True if a NIfTI for this case is already there (either profile, or the old
    un-suffixed name used by the 4733-4738 samples)."""
    return (any(OUT_ROOT.glob(f"{case_name}__*.nii.gz"))
            or (OUT_ROOT / f"{case_name}.nii.gz").exists())

# === Entry point ===
if __name__ == "__main__":
    entries = collect_all_entries()

    # Selection log is cumulative (append): the source zips may later be slimmed or
    # removed (01c_slim_ct.py), so this is the lasting record of what was chosen.
    # UTF-8 BOM so Excel on a German locale reads umlauts. Only actionable rows are
    # logged (ok / no_match / error / removed_dup); idempotent skips are not.
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    new_log = not LOG_PATH.exists() or LOG_PATH.stat().st_size == 0
    log_f = open(LOG_PATH, "a", newline="", encoding="utf-8-sig" if new_log else "utf-8")
    log = csv.writer(log_f, delimiter=";")     # ; plays nicer with German Excel
    if new_log:
        log.writerow(["case", "profile", "series", "acq", "tp_pct", "fov_mm",
                      "n_files", "status", "out_file"])

    rules = rules_key()
    no_match = load_nomatch()
    n_cached = 0

    for case_name, entry in entries:
        if time_up():                      # nightly window over: stop between cases
            print("[stop] time window over, stopping before", case_name)
            break
        # Idempotent: skip if either profile's output already exists. Check before
        # extraction so reruns cost no IO (and work the same once the source zip was
        # slimmed or deleted: a missing zip is simply not an entry).
        if nifti_exists(case_name):
            continue
        key = zip_key(entry, rules)        # taken before reading the zip
        if key in no_match:
            n_cached += 1
            continue
        print(f"\n[{case_name}]")

        # Dedup skip: if a pcct survivor already exists for this patient from a
        # DIFFERENT study, this entry is a superseded duplicate -- skip without
        # extracting. (On a fresh run the loser may still be produced transiently
        # and removed by the post-loop dedup; this just avoids redundant work on
        # reruns.)
        pid = patient_id(case_name)
        pcct_sib = [p for p in OUT_ROOT.glob(f"{pid}_*__pcct.nii.gz")
                    if not p.name.startswith(f"{case_name}__")]
        if pcct_sib:
            print(f"  [skip] superseded by pcct sibling: {pcct_sib[0].name}")
            continue

        # Per-case errors (corrupt zip, unreadable DICOM, etc.) are logged and
        # skipped rather than killing a multi-hour batch run.
        try:
            with case_source(entry) as case_dir:
                read_errors = []
                series = group_series(case_dir, read_errors)

                chosen = None
                prof_name = None
                for name, fn in PROFILES:
                    chosen = fn(series)
                    if chosen is not None:
                        prof_name = name
                        break

                if chosen is None:
                    print(f"  [skip] no matching series (any profile)")
                    log.writerow([case_name, "", "", "", "", "", "",
                                  "no_match", ""])
                    # remember only a clean verdict; a flaky read must be retried
                    if key and series and not read_errors:
                        add_nomatch(key)
                    continue

                n = len(chosen["items"])
                tp = chosen["tp"] if chosen["tp"] is not None else ""
                print(f"  profile={prof_name}  series {chosen['ser']}  "
                      f"acq={chosen['acq']}  TP={tp}  FOV={chosen['fov']:.0f}  n={n}")

                out_path = OUT_ROOT / f"{case_name}__{prof_name}.nii.gz"
                convert(chosen["items"], out_path)
                log.writerow([case_name, prof_name, chosen["ser"], chosen["acq"],
                              tp, f"{chosen['fov']:.1f}", n, "ok", out_path.name])
        except Exception as e:
            print(f"  [error] {type(e).__name__}: {e}")
            log.writerow([case_name, "", "", "", "", "", "", "error",
                          f"{type(e).__name__}: {e}"])
        finally:
            log_f.flush()

    print(f"\n[cache] skipped {n_cached} known no-match zips")

    # === Per-patient dedup: keep one series per patient (prefer pcct over legacy).
    # Self-healing and idempotent -- scans whatever NIfTI exists, groups by patient,
    # and removes the lower-priority recon(s) when a higher-priority one is present.
    # Only the cheap NIfTI is deleted here; the source zip stays in data/ so the
    # decision is reversible by re-running. Downstream stages then never see it.
    by_patient = defaultdict(list)
    for p in OUT_ROOT.glob("*__*.nii.gz"):
        base = p.name[:-len(".nii.gz")]
        stem, _, prof = base.rpartition("__")
        by_patient[patient_id(stem)].append((prof, p))
    for pid, lst in by_patient.items():
        if len(lst) < 2:
            continue
        known = [prof for prof, _ in lst if prof in PROFILE_PRIORITY]
        if not known:
            continue
        best = min(known, key=lambda pr: PROFILE_PRIORITY[pr])
        keep_prio = PROFILE_PRIORITY[best]
        for prof, p in lst:
            if PROFILE_PRIORITY.get(prof, 99) > keep_prio:
                print(f"  [dedup] patient {pid}: removing {p.name} "
                      f"(superseded by '{best}')")
                log.writerow([p.name[:-len('.nii.gz')], prof, "", "", "", "", "",
                              "removed_dup", f"kept_{best}"])
                p.unlink()

    log_f.close()
    print(f"\n[log] wrote {LOG_PATH}")