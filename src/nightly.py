"""Nightly window runner: runs run_all.py 19:00-07:00 on Tue-Fri and non-stop from Fri 19:00
to Tue 07:00 (weekend + Monday, the PC is free then); see stop_time().

Started by Windows Task Scheduler at 19:00 (task "LA-CT nightly"). Sets LA_STOP_AT so the
steps stop cleanly BETWEEN cases at the stop hour (the last case may overrun by a few
minutes). If the pipeline is still alive GRACE_MIN after that, it is killed as a backstop.
Does nothing when started outside the window (e.g. a late catch-up after boot at noon).
All steps are idempotent, so each night simply continues where the last one stopped.

STALL WATCHDOG (added 2026-11-24): if no pipeline output file (nifti, seg_full, seg_la,
meshes, selection log) appears or changes for STALL_MIN minutes, run_all is killed with its
whole process tree and restarted (up to MAX_RESTARTS times per night; every step is
idempotent). Why: over the 2026-11-20..24 weekend a leaking Logitech agent starved the PC of
virtual memory, torch could not even import, and the run idled ~36 h until the backstop.
02 has its own per-case time limit; this is the second net for anything else that hangs.
"""
import os
import subprocess
import sys
import time
import datetime as dt
from pathlib import Path

START_H, STOP_H = 19, 7
GRACE_MIN = 30
BELOW_NORMAL = 0x00004000          # child processes inherit this priority class
NO_WINDOW = 0x08000000             # hidden console for run_all + its steps
# This script itself runs under pythonw.exe (Task Scheduler, no window), but pythonw
# children lose stdout/stderr (the 2026-10-27 night log was empty and 02 died without a
# traceback). run_all and the steps therefore run under python.exe with a hidden console.
PYTHON = Path(sys.executable).with_name("python.exe")

ROOT = Path(__file__).resolve().parent.parent
LOG_DIR = ROOT / "derivatives" / "logs"

STALL_MIN = 120                    # no new/changed output for this long = stalled
MAX_RESTARTS = 3                   # per night
POLL_S = 60
# "progress" = any file written in these places (a normal case writes one every 2-10 min)
WATCH_DIRS = [ROOT / "derivatives" / d for d in ("nifti", "seg_full", "seg_la", "meshes")]
WATCH_FILES = [ROOT / "derivatives" / "selection_log.csv"]


BUSY_DAYS = {1, 2, 3, 4}           # Tue-Fri: the PC is in use 07:00-19:00. Sat/Sun/Mon: free.


def stop_time(now: dt.datetime):
    """When to stop if running is allowed at 'now', else None.

    Not allowed: Tue-Fri 07:00-19:00. Otherwise run until the next 07:00 that starts a
    busy day, i.e. nightly on weekdays and straight through Fri 19:00 -> Tue 07:00."""
    if now.weekday() in BUSY_DAYS and STOP_H <= now.hour < START_H:
        return None
    for add in range(8):
        cand = dt.datetime.combine(now.date() + dt.timedelta(days=add), dt.time(STOP_H))
        if cand > now and cand.weekday() in BUSY_DAYS:
            return cand


def newest_mtime(watch_dirs, watch_files):
    """Newest modification time (epoch) of any file in watch_dirs / watch_files; 0 if none."""
    best = 0.0
    for d in watch_dirs:
        try:
            with os.scandir(d) as it:
                for e in it:
                    try:
                        best = max(best, e.stat().st_mtime)
                    except OSError:
                        pass
        except OSError:
            pass
    for f in watch_files:
        try:
            best = max(best, Path(f).stat().st_mtime)
        except OSError:
            pass
    return best


def kill_tree(proc):
    subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True)
    try:
        proc.wait(timeout=60)
    except subprocess.TimeoutExpired:
        pass


def supervise(cmd, env, lf, stop_ts, cwd=ROOT, stall_min=STALL_MIN,
              max_restarts=MAX_RESTARTS, poll_s=POLL_S,
              watch_dirs=WATCH_DIRS, watch_files=WATCH_FILES):
    """Run cmd until it exits. Kill + restart it on a stall, hard-kill GRACE_MIN after the
    stop time. Returns the final return code (non-zero if it had to be killed)."""
    def start():
        return subprocess.Popen(cmd, cwd=cwd, env=env, stdout=lf, stderr=subprocess.STDOUT,
                                creationflags=BELOW_NORMAL | NO_WINDOW), time.time()

    proc, t0 = start()
    restarts = 0
    hard = stop_ts + GRACE_MIN * 60
    while proc.poll() is None:
        now = time.time()
        if now > hard:
            kill_tree(proc)
            lf.write(f"\n##### backstop kill at {dt.datetime.now():%H:%M}\n")
            lf.flush()
            break
        idle_min = (now - max(t0, newest_mtime(watch_dirs, watch_files))) / 60
        if idle_min > stall_min and now < stop_ts:
            kill_tree(proc)
            lf.write(f"\n##### STALL: no new output for {idle_min:.0f} min, killed at "
                     f"{dt.datetime.now():%H:%M}\n")
            if restarts >= max_restarts:
                lf.write(f"##### giving up after {max_restarts} restarts\n")
                lf.flush()
                break
            restarts += 1
            lf.write(f"##### restarting run_all ({restarts}/{max_restarts})\n")
            lf.flush()
            proc, t0 = start()
            continue
        time.sleep(poll_s)
    return proc.poll()


def main():
    now = dt.datetime.now()
    stop = stop_time(now)
    if stop is None:
        print(f"{now:%a %H:%M} is a busy-hours slot (Tue-Fri {STOP_H}:00-{START_H}:00), not starting")
        return
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOG_DIR / f"nightly_{now:%Y%m%d}.log"
    env = dict(os.environ, LA_STOP_AT=str(stop.timestamp()),
               PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
    with open(log_path, "a", encoding="utf-8") as lf:
        lf.write(f"\n##### nightly start {now:%Y-%m-%d %H:%M}, stop at {stop:%Y-%m-%d %H:%M}\n")
        lf.flush()
        rc = supervise([str(PYTHON), "-u", str(ROOT / "src" / "run_all.py")],
                       env, lf, stop.timestamp())
        lf.write(f"\n##### nightly end {dt.datetime.now():%H:%M}, rc={rc}\n")


if __name__ == "__main__":
    main()
