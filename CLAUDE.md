# LA-CT Pipeline — Project History & Handoff

Condensed record of the Claude chats for this project, for Claude Code to use as
context. Covers what the pipeline does, the current code state, and the decision
log (what was tried, what was rejected, and why). Drop this in the repo root;
Claude Code auto-loads `CLAUDE.md` from there. Rename if you prefer.

---

## Who / collaboration

- Thomas Kuffer, biomedical engineer, Inselspital Bern. Collab with an Oxford
  cardiac imaging lab. Bern produces clean LA geometry from CT; Oxford does the
  deep learning on the geometry.
- Cohort: AF ablation patients. EAM points + post-ablation outcomes exist for
  some special cohorts (to be mapped into the LA frame later).
- End goal: robust, reproducible pipeline producing LA surface meshes
  (LA body + LAA + PV cuffs as a single structure) for DL training, scaling to
  ~2000 cases. Also EAM/outcome data mapped into a canonical frame.
- Comms: terse, commented code, full files for big changes / line edits for
  small ones, no em dashes. Windows + German locale. CSVs always UTF-8 with BOM.
- Strong clinical/imaging knowledge; newer to Python ecosystem, GitHub, conda.

## Hardware / environment

- Work desktop: Win 10, 16 GB RAM, GTX 1060 6 GB. GPU is BROKEN specifically for
  TotalSegmentator `heartchambers_highres` (silent CUDA crash, fully debugged ->
  CPU only). Other models run on GPU fine.
- Home: RTX 5060 Ti 16 GB (sufficient for inference). Office laptop (no GPU) backup.
- Target purchase identified: mobile workstation (RTX 4080/4090 mobile, 64 GB RAM,
  2 TB NVMe, Windows) for portability + Oxford visits.
- Python 3.11, Miniconda env `la`. VS Code, Git for Windows, cmd.exe with
  `conda init cmd.exe`. 3D Slicer / ParaView for QC.
- Repo: github.com/kuefferth/la-ct-pipeline (private). Now lives on a new
  BitLocker-encrypted HD at `F:\oxford\la-ct-pipeline` (was `D:\la-ct-pipeline`,
  before that `C:\Users\cit\Documents\...`). This move did NOT throw "dubious
  ownership" (unlike the D: move), so no new `safe.directory` entry was needed;
  the stale `D:/la-ct-pipeline` entry in `C:\Users\cit\.gitconfig` is harmless
  and was left in place.
- `data/` and `derivatives/` are gitignored. Patient CT must never hit GitHub.
- Stack: totalsegmentator, SimpleITK, pydicom, nibabel, numpy, scipy, vtk,
  pyvista, tqdm. `torch==2.5.1+cu121` + `torchvision==0.20.1+cu121` (matched pair,
  install together). torchvision DLL warning is benign.

## Data

- Siemens dual-source cardiac CT, ~30 series/study, anonymized
  (SeriesDescription empty).
- Initial 5 sample cases: 4733, 4734, 4735, 4736, 4738.
- Production anonymization chain validated on case 1111 (see kernel fix below).
- Two cardiac acquisitions per case: AcqNum 501 (arterial, CHOSEN) and AcqNum 601 (venous
  twin ~10-30s later). The "501 = diastolic 70%+ RR, 601 = systolic" shorthand is NOT
  reliable: the RR phase is whatever the scanner triggered (see CARDIAC PHASE below).
  Some studies number the acquisitions 601/701/801/901 instead (extra scan first).

---

## Current pipeline

```
data/ct/<case>.zip                            DICOMs (gitignored; also accepts one
data/ct/<batch dir>/<case>.zip                 level of batch subfolders, e.g. "1000 to 1498")
D:/la-ct-raw/<batch dir>/<case>.zip           overflow raw CT (D: = Samsung T9), filled by
                                               01d_move_raw_ct.py; 01 searches both roots
  -> 01_dicom_to_nifti.py                      series selection + per-patient dedup
derivatives/nifti/<case>__{pcct,legacy}.nii.gz  one per patient (pcct preferred)
  -> 02_segment.py                             TotalSeg heartchambers_highres (CPU)
derivatives/seg_full/<case>_chambers.nii.gz    multi-label (myo,LA,LV,RA,RV,aorta,PA)
derivatives/seg_la/<case>_LA_seed.nii.gz       TotalSeg LA only (seed reference)
  -> 02b_regiongrow.py                         refinement (see below)
derivatives/seg_la/<case>_LA.nii.gz            binary LA+PV-cuffs (final)
  -> 03_mesh.py                                mask -> marching cubes -> Taubin -> decimate
derivatives/meshes/<case>_LA.{vtk,stl}         decimated mesh (30% tris; ONLY output)
  -> 03b_canonicalize.py  (optional, not in run_all)  translation recenter + 4x4 sidecar
derivatives/canonical/<case>_LA_T.npy          4x4 world->canonical
derivatives/canonical/<case>_LA_canonical.stl
```

Orchestrator: `run_all.py` (runs 01,02,02b,03 in order; idempotent; skips existing
outputs). Diagnostics 00*: `00_inspect_series`, `00b_inspect_bv40`, `00c_inspect_fov`,
plus probes `00d_why_skipped`, `00e_oldscanner_probe`, `00f_phase_probe`,
`00g_phase_nifti_qc`, `00h_best_series_probe`.

### Series selection (01) — current rules

- ConvolutionKernel == "Bv40f" (vascular soft kernel)
- SliceThickness == 0.4 mm
- ReconstructionDiameter < 250 mm (cardiac FOV; thorax recons ~368)
- AcquisitionNumber == 501 (arterial). pcct FALLBACKS (added 2026-12-09, only when the
  stage before found nothing, so earlier picks are unchanged): 501 at FOV <= 280
  (`FOV_MAX_FALLBACK`), then lowest AcqNum >= 501 at FOV <= 250, then <= 280. AcqNum < 501
  is never taken (301 = native). Same-acquisition ties: drop partial recons (< 60% of the
  largest file count; 1726 had a 127-slice one), then lowest SeriesNumber + warn.
  Legacy rule unchanged (I30f, 0.75 mm, FOV <= 250, lowest AcqNum, tie highest TP%RR);
  NOT yet extended to I26f / 0.6 mm / Philips (see NO-MATCH CACHE).
- PER-PATIENT DEDUP IS OFF (2026-12-09, `DEDUP_DELETE = False`). Earlier rule: ONE
  series/patient, prefer pcct, delete the legacy NIfTI. But pcct (NAEOTOM Alpha) and legacy
  (SOMATOM Definition Flash) are different scanners, so a pcct + legacy pair of one patient
  is two exams, probably index procedure (legacy) and redo (pcct), not two recons of one
  CT. Now only logged (`dup_kept`). DECIDED 2026-12-09 (user): convert the legacy zips of
  patients that have a pcct too (`SKIP_IF_PCCT_SIBLING = False`; 287 zips / 209 patients that
  were skipped as "superseded by pcct sibling"). Dry run that day: 420 zips / 631 GB for
  01 (287 legacy + 132 retried no-match + 1726), then ~380 more cases through 02/02b/03
  (~41 h of segmentation, i.e. about 2 nights + a weekend).
  NOTE: patient-ID logic does NOT catch cross-ID DATA duplicates (same scan under two IDs, e.g.
  114==1111, 1348==4736 were byte-identical) -- only content-hashing finds those.
- CARDIAC PHASE (RR %): 01 parses `TPxxPC####` from ScanOptions (`parse_tp`: xx = phase in
  %R-R, proven via GATE_15_OF_21 -> TP70; #### = mean RR interval in ms, matches
  60000/OSCRATEAVG bpm in 4 headers checked). It is NOT a selection criterion except the
  legacy tie-break, and it is only LOGGED (`tp_pct` in derivatives/selection_log.csv, rows
  since the log became append-only: 2068 of 2748 NIfTIs; the first 680 cases have no row).
  It does not reach any downstream table or mesh. Logged picks: pcct median 75% RR (29%
  below 60%, 5th percentile 9%), legacy median 30% RR (71% below 60%): so the training
  meshes mix systolic and diastolic LAs; LA volume varies with phase.
- IMPORTANT kernel fix (from case 1111 / production anonymization): the
  anonymizer exports ConvolutionKernel as a MULTI-VALUED element
  (`['Bv40f','3']`), not a plain string. `str(...)` of that never equals
  "Bv40f", so naive matching silently skips every series. `01` now has a
  `kernel_str()` helper that returns the first element in both cases. All ~3k
  production cases will have the multi-valued form, so this fix is load-bearing.
- NO-MATCH CACHE (2026-12-01): zips without a matching series get no NIfTI, so 01
  re-extracted them every night (132 zips / 186 GB, hours). They are now listed in
  `derivatives/logs/no_match_cache.csv`, keyed on zip name + size + mtime + a hash of the
  selection code (pickers, tag helpers, `group_series`, FOV_MAX): a re-exported zip or any
  rule change is retried automatically; delete the file to retry all. Errors, zips with
  unreadable files or no series, and case folders are never cached. Seeded 12-01 from the
  11-30 night log; a manual 01 run then took 13 s with nothing to extract. ALL 112
  patients that have a zip but no NIfTI are in this list. PROBED 2026-12-08 (series headers
  + one mid slice per series, read straight from the zip; script in the session scratchpad):
  80 have a pcct Bv40f 0.4 mm cardiac series with contrast but AcqNum 601/701/801/901
  instead of 501 (numbering shifted; phase varies, some systolic); 6 have the 501 series at
  FOV 250-277 (> FOV_MAX); 5 are legacy Flash with kernel I26f (or I30f 0.6 mm); 8 are
  Philips Spectral CT 7500 ("IMR1,Cardiac Routine", 0.67 mm, no profile for this vendor);
  1 pcct with only Bv72u 0.2 mm (988); 12 have nothing usable (native only, or only 3 mm /
  other scanners: Biograph PET-CT, Philips Incisive). 2026-12-09: the two pcct fallback
  rules (86 patients) are in 01; the cache is invalidated by the rule change, so the next
  01 run retries all 132 zips. Legacy I26f / 0.6 mm (5), Philips (8) and 988 are NOT
  covered yet. 1659 (legacy picked a native series, a 0.6 mm contrast one exists) is not
  fixed either (would change the primary legacy rule).

### CT disk relief (2026-10): overflow drive for raw CT (01d), optional 4D prune (01c)

PRIMARY approach = move raw zips, delete nothing. 01 now searches several raw roots
(`DATA_ROOTS` in 01: `data/ct`, then `D:/la-ct-raw` on the T9 drive; override
with env `LA_CT_ROOTS`, os.pathsep separated; a missing root only warns). A case name in
two roots is listed once (primary wins). `src/01d_move_raw_ct.py` moves zips of cases that
already have a NIfTI to the overflow root: copy to .part, size + full zip CRC check, atomic
rename, then delete the source; resumable, keeps batch subfolders, logs to
`data/logs/ct_move_log.csv`. Dry-run by default (`--apply`, `--max-gb`, `--fast`,
`--include-unconverted`). First dry-run: 652 converted zips = 749 GB movable, 1746 still
unconverted. Steps 02/02b/03 read only the NIfTI, so the zips are needed only to re-run 01.
D: must be encrypted like F: (BitLocker); its status could not be checked from the tool
(user confirmed D: is encrypted, 2026-10).

WINDOWS "SAME DISK IDENTIFIERS" WARNING (System event disk/158, checked 2026-12-01): the
USB SSDs (T7 Shield = F:, T9 = D:, and a Crucial X9 Pro attached at the 11-25 boot) all
report the same hardware StorageId 5000000000000001 (drive/bridge firmware). Serials,
DiskIds and partition-table IDs differ; the warning was logged at the 11-10 and 11-25
boots. Nothing to fix on the drives: `diskpart uniqueid disk` changes the partition-table
ID, which is not what collides, so do NOT run it. Practical rule: never pick a disk by
UniqueId; check serial number / drive letter before any disk operation.

ROUTINE (manual, not part of run_all): new CT drops go into `data/ct/<batch>/` on F: as
before. After 01 has converted them, run
`python src/01d_move_raw_ct.py` (dry-run, shows GB) then `... --apply` to move the
converted zips to `D:/la-ct-raw/` (same batch subfolders). Nothing else changes: 01 keeps
skipping cases that have a NIfTI, and still finds a zip on D: if a case must be re-run.
D: unplugged -> 01 warns "raw CT root not found" and skips cases stored there.
Done so far (log: data/logs/ct_move_log.csv): 2026-10-20, 652 zips / 749 GB; 2026-11-10,
776 zips / 900 GB (`--max-gb 900`, 2.3 h, 0 failures) -> D: 221 GB free, F: 1084 GB free.
D: is now nearly full: ~1.5 TB of converted zips remain on F: with no room on D:; next
overflow needs another drive (or cold storage).

Optional second lever, NOT applied (user preferred keeping all data):

`src/01c_prune_4d.py` removes ONLY the multiphase 4D gate stacks from the study zips
(legacy scanner: one series with all phases, `GATE_nn_OF_21`, 1.5-1.7 GB of a ~1.8 GB
zip). Everything else is kept as is (cardiac + thorax FOV, 3 mm, VNC/iodine maps, venous
601, extra acquisitions 701+). Decision: keep all other CT, we may need the iodine maps /
thorax FOV / late-iodine scans later. Cases that had a 4D stack are listed in
`data/logs/ct_4d_cases.csv` (case, profile, n_phases, files, MB) so they can be
re-exported if the phases are ever needed.
- Rewrites each zip IN PLACE (same path/name), lossless DICOM. Dry-run by default;
  `--apply` to write; `--archive-dir D:/ct_full` copies the original first.
- Only touches cases whose NIfTI exists (>10 min old). Verifies CRC, per-series file
  counts and that 01's picker selects the same series before an atomic os.replace.
  Pruned zips carry zip comment "LA-CT-PRUNE4D v1"; zips without 4D are recorded in
  `data/logs/ct_prune_log.csv`. Both are skipped on rerun.
- 01 stays incremental: it skips any case with a NIfTI before opening the zip, and a
  deleted zip is simply not an entry. 01's selection_log.csv is now APPEND-only (it
  used to be rewritten each run) and logs only ok/no_match/error/removed_dup rows.
- GOTCHA: pcct recons carry `GATE_01_OF_01` (single phase), so 01's `has_gate()`
  ("GATE_" substring) is only valid for the legacy picker. 01c uses `GATE_nn_OF_mm`
  with mm>1 for 4D stacks. Single-phase legacy recons (TP10/20/30, ~70-80 MB) are kept.
- If space is still short later: raw zips are only needed to RE-run 01 (the later
  steps read NIfTI), so they can be moved to cold storage once 01 is done.

### Nightly window (2026-10): run_all only 19:00-07:00 via Task Scheduler

The work PC lagged during the ~6-7 day CPU segmentation, so the pipeline now runs only at
night. Windows Task Scheduler task `LA-CT nightly` (daily 19:00, interactive logon of the
user so it needs a logged-in session, locked screen is fine; WakeToRun, StartWhenAvailable,
runs on battery, MultipleInstances=IgnoreNew, 13 h limit) starts `src/nightly.py` via the
`la` env's `pythonw.exe` (no console window). Env python: `C:\Users\cit\.conda\envs\la`
(the PATH `python` is a different install without totalsegmentator).
GOTCHA (first night, 2026-10-27): programs started FROM a pythonw process lose stdout/stderr
(night log had only run_all's own headers, and 02 died after 4.5 min with rc=1 and no
traceback; 01 had run fine for 7.6 h and converted ~280 cases). nightly.py is the only
pythonw part now; it starts run_all with `python.exe` + CREATE_NO_WINDOW (hidden console)
+ BELOW_NORMAL. Verified afterwards: 02 under python.exe segments a case (~6.5 min at
below-normal) and stops cleanly on LA_STOP_AT. 02 also skips cases that already have both
seg_full and LA_seed (it used to re-extract ~700 seeds every night, ~5 min).
- WEEKEND MODE (2026-11-03): the PC is free Sat/Sun/Mon, so `stop_time()` only blocks
  Tue-Fri 07:00-19:00 (BUSY_DAYS). The Fri 19:00 start runs non-stop until Tue 07:00 (84 h);
  the daily 19:00 trigger on Sat/Sun/Mon is ignored while it runs (IgnoreNew). Task time
  limit raised 13 h -> 96 h (P4D) for that. Change BUSY_DAYS in nightly.py to adjust.
- 02 IS NOW FAILURE-TOLERANT: nights 10-31..11-02 were lost because one case raised
  `ArrayMemoryError: Unable to allocate 1.05 GiB` (16 GB PC, only ~2 GB free when idle with
  Chrome/Citrix open) inside nnU-Net preprocessing; the exception killed 02, run_all exited
  rc=1, and the next night hit it again. 02 now try/excepts per case (removes the partial
  seg_full/seed file, logs `derivatives/logs/seg_failures.csv`, sleeps 30 s, continues),
  skips a case after MAX_FAILS=3 logged failures (delete its rows to retry), and waits up to
  2 min for >= 2 GB free RAM (psutil), then tries anyway. Check seg_failures.csv after a
  night. LESSON (11-04/05): the first version required 6 GB free and skipped EVERY case
  (this PC idles at ~3 GB available but segments fine via the 26 GB pagefile), burning two
  nights with 0 segmentations: never hard-gate on free RAM here; let try/except handle it.
  Always check the night log for "segmenting (" / "LA mask written" counts, not just rc=0.
- HANG PROTECTION (2026-11-24). Weekend 11-20..24 lost ~36 h: from Sat 09:00 cases failed with
  "Background workers died" (109 failures), and after Sun 19:45 nothing finished until the
  nightly backstop killed the run Tue 07:30 (log tail = torch shm.dll / OpenBLAS "bad
  allocation"). Windows "low virtual memory" events (2004) named `logioptionsplus_agent.exe`
  (Logitech Options+) at 8 -> 14 GB virtual, alive since the 11-10 boot; most likely root
  cause (not proven). A fresh agent started 11-24 08:05 at 0.5 GB; it will leak again over
  days (restart it, or uninstall Options+). Two nets now:
  (1) 02 runs EACH CASE IN ITS OWN SUBPROCESS (`02_segment.py --one <nii> <out>`) with a
  45 min limit (`CASE_TIMEOUT_MIN`, env `LA_CASE_TIMEOUT_MIN`; normal case ~6.5 min); on
  timeout the whole process tree is `taskkill /F /T`-ed and the case is logged in
  seg_failures.csv ("killed after 45 min"). Fresh process per case = no memory creep; the
  parent never imports torch. The child writes its exception text to `<seg_out>.err` for
  the parent. After 3 failures IN A ROW 02 pauses 10 min (STORM_N / STORM_SLEEP_S) so a bad
  hour does not burn every case's MAX_FAILS budget.
  (2) `nightly.py` `supervise()`: if no file in nifti/seg_full/seg_la/meshes or
  selection_log.csv changes for 120 min (STALL_MIN), run_all is killed (tree) and restarted,
  max 3 times a night (MAX_RESTARTS); night log shows "##### STALL" / "restarting run_all".
  No restart after the stop time (the +30 min backstop still applies).
  After a weekend check the night log for those markers and seg_failures.csv.
- `nightly.py`: only starts when stop_time() allows it (a start in Tue-Fri daytime does
  nothing), sets env `LA_STOP_AT` (epoch of the next busy-day 07:00), runs `run_all.py` at
  BELOW_NORMAL priority (children inherit), logs to `derivatives/logs/nightly_<date>.log`,
  hard-kills the tree 30 min after the stop time as a backstop only.
- COOPERATIVE STOP: `src/_deadline.py` `time_up()` reads `LA_STOP_AT`; 01/02/02b/03 check it
  at the top of their per-case loop and `break`; `run_all.py` exits after the step in which
  time ran out. The last case may overrun a few minutes. Manual runs (no env var) never
  stop. WHY: none of 01/02/02b/03 write atomically, a hard kill truncates the file being
  written (seen: a truncated `976_...pcct.nii.gz`, gzip "unexpected end of file"; 02's
  `if not seg_out.exists()` would then trust a half-written segmentation). If a backstop
  kill ever fires, `gzip -t` the newest files in nifti/ and seg_full/ and delete bad ones.
- Idempotent, so each night continues where the last stopped. Pause: disable the task in
  Task Scheduler. Manual run: `python src/run_all.py` with the `la` env, any time.
- Python background tasks started from a Claude session die when the session ends; the
  scheduled task does not.
- Priority "Idle" on a manual run did NOT stop the lag (01 is disk-IO heavy: zip extract
  + DICOM read), which is why it moved to a nightly window rather than lower priority.

### Region-grow refinement (02b) — current = v8

1. Seed = TotalSeg LA (label 2) eroded by 5 mm.
2. Adaptive HU threshold = [p2-130, p98+150] of intensities inside eroded seed
   (floor 120 HU). Lower margin widened in steps 50 -> 100 -> 130 to reach dim blood
   in distal PV segments (PVs came up short at -50 and -100). v6 forbidden blockers
   keep the wider window from spilling. NEXT lever if still short: lower the 120 floor
   (legacy cases clamp there), not the margin.
3. SimpleITK ConnectedThreshold from ~1000 sub-sampled seed voxels.
4. Forbidden zone subtracted (seals region-grow leaks across thin shared walls):
   - LV (label 3) raw, RA (label 4) raw  -- dilation would cut the mitral plane /
     eat the interatrial septum.
   - aorta (6), RV (5), PA (7) each +1.5 mm  -- padded to seal the wall the grow
     jumps. RV + PA were ADDED IN v6 to stop PA/RV leaks (the big bug from the
     ~40-case batch: leaks into PA/RV in many cases).
5. Connected component with the most TotalSeg-LA voxels (`la_component`; also used after
   the opening). Was "largest CC" until 2026-12-08: in 843 and imagecas_621 the forbidden
   cut split the grow into an LA piece and a BIGGER non-LA piece (spine/bone, 0 LA voxels),
   largest-CC kept the wrong one and step 6 emptied the mask. Identical result whenever
   the LA piece is the biggest (3 normal cases re-run: 0 voxels differ).
6. GEODESIC distance cap: drop voxels beyond a cap on IN-MASK path distance from the LA
   seed centroid (FastMarching, speed=1 in mask / 0 outside; centroid snapped to
   nearest seed voxel). The cap is NOT fixed: it is SCALED to atrium size
   (ADAPTIVE_CAP=True since 2026-06-10, intended, confirmed by the user 2026-12-01):
   cap = body P90 geodesic extent + PV collar (18 mm at a 32 mm body, +0.5 mm per mm
   beyond), clamped to [26, 70] mm. MAX_GEODESIC_MM=55 is only the fallback /
   ADAPTIVE_CAP=False value. Cases whose grown mask reaches <5% of the TotalSeg LA body
   are rejected (empty mask). Follows the PV tubes instead of slicing a sphere, and
   drops components not connected to the seed. (v5/v6 used Euclidean distance.)
   THIS STEP DOES THE BODY/PV SHAPING -- confirmed in tuning, morphology barely
   moves the result (<2% volume across all opening/closing settings).
7. Thin-branch removal: opening dispatched on OPEN_MODE (see file). Validated mode
   = "recon_limited": open to a core at OPEN_RADIUS_MM, then flood the core back
   toward the mask boundary only up to RECON_MM (geodesic conditional dilation).
   Matched OPEN_RADIUS_MM=RECON_MM=2.0 -> strips small free-standing artifacts
   while the body floods back (net removal saturates; raising r self-limits). Then
   largest CC.
8. Closing DISABLED (CLOSE_MM=0). The closing dilate was BRIDGING the LSPV/LAA
   carina and the LPV/LA ridge (the fusion seen on the batch); skipping it fixes
   that. Save.

Tunables at top of file: ERODE_MM=5, ADAPTIVE_CAP=True (PV_KEEP_MM=18, PV_KEEP_SLOPE=0.5,
BODY_REF_MM=32, CAP_MIN/MAX 26/70), OPEN_MODE="recon_limited",
OPEN_RADIUS_MM=2.0, RECON_MM=2.0, CLOSE_MM=0. New OPEN_MODE options: "plain",
"recon_full", "recon_limited", "none".

RERUN BEHAVIOUR (fixed 2026-12-01): 02b SKIPS cases that already have `<case>_LA.nii.gz`
(before, it silently redid every case each run, so weeknights never reached the end and
03 never started). Passing case names forces a redo. After a tuning change move/delete the
old masks AND meshes (neither step notices that parameters changed). 02b and 03 write via
`*.part.*` + atomic rename, and catch per-case errors (`_faillog.py` ->
`derivatives/logs/rg_failures.csv` / `mesh_failures.csv`; failed cases retry next run).
Cause of the fix: one ArrayMemoryError (Chrome holding 14.9 GB, 11-29 22:13) killed 02b
and the rest of that weekend run.

### Meshing (03)

- Pad mask with a 4-voxel background border before contouring (ConstantPad,
  updates origin). This closes caps where the mask touches the CT FOV edge, so
  border-touching masks become watertight instead of open. ADDED to fix open
  meshes seen on PA-leak cases and on PVs running vertically to the scan border.
- Gaussian pre-smooth (GAUSS_VAR variance mm^2) for sub-voxel marching-cubes detail.
  Set to 0.7 post-sweep (g1.0 was over-smoothed vs the crisp masks). WARNING: GAUSS_VAR
  is the fusion-risky knob + the detail-eater -- too high re-closes the carina the
  CLOSE_MM=0 mask kept open. Drop toward 0.5 if any tight carina fuses.
- Marching cubes iso=0.5 (point_data, dims = arr.shape).
- Largest CC, Taubin smoothing (TAUBIN_ITER=60, pass_band 0.05, volume-preserving),
  consistent outward normals. Taubin is the SAFE smoothness lever (cannot re-fuse).
- Decimate (30% tris) and save as the SINGLE output `<case>_LA.{vtk,stl}`. Full-res
  is no longer written (large, no visible quality gain). SKIP_EXISTING skips cases
  whose VTK+STL already exist (set False / pass case args to force a re-mesh).
- Smoothing was tuned via `src/_smooth_sweep.py` (renders a g/t ladder to
  `_scrap/smooth_test/` for visual QC). Validated = g0.7/t60.

### Canonicalization (03b)

- Translation-ONLY recenter (centroid -> origin). Scale intentionally NOT
  normalized (LA size is a clinically meaningful predictor).
- Saves 4x4 transform as `.npy` sidecar so EAM/ablation points in patient space
  can be inverse-mapped via `np.linalg.inv(T)`. Originals untouched.
- Output coords: patient/world, LPS convention (SimpleITK + PyVista).

### 3D-EAM integration (04c + 05) -- NEW, in progress

Goal: map CARTO3 voltage onto the CT LA mesh, color by the standard scale, per-region
stats (later via DIVAID), then predict voltage/scar from CT and link to outcomes
(loop-recorder recurrence, ~400 pts).

CARTO3 EXPORT FORMAT (validated on PiPAF8 sample, SW 8.1.1.944 / project 8.1.0.325):
- The "single zip" (Export_*.zip) is a 7z archive mislabeled .zip. py7zr opens it
  directly -- NO password, NOT encrypted. (The S###### folder with Study.zip.0NN +
  StudyEncMetadata.xml is the OTHER, split/encrypted format; we do NOT use it. Both
  start with the 7z magic 37 7A BC AF 27 1C.)
- Contents: one .mesh + one _car.txt + thousands of per-point/ECG/MCC files per map.
  Two maps here: 1-Map (6350 pts) and 1-1-ReMap (6059 pts, post-ablation; default).
- _car.txt (VERSION_6_0): col4-6 = XYZ (mm, CARTO EM frame), col10 = Unipolar mV,
  col11 = Bipolar mV, col12 = LAT ms (-10000 invalid), col17 = Category ('A'=accepted).
  Confirmed against per-point XMLs (<Voltages Unipolar=.. Bipolar=..>).
- .mesh = Biosense TriangulatedMeshVersion2.0: [VerticesSection]/[TrianglesSection]/
  [VerticesColorsSection] (per-vertex Unipolar/Bipolar/LAT/Impedance/Force/... already
  interpolated by CARTO; 10000 = invalid sentinel) + [VerticesAttributesSection].
- TPI / contact NOT usable in this cohort: no force catheter -> Impedance=10000 on all
  vertices, zero impedance samples in per-point XMLs, Force column empty. Quality filter
  falls back to CARTO's 'A' acceptance flag only. If a force catheter is used later, the
  .mesh Force column + VisiTagExport/ContactForceData.txt carry it.

05_eam.py: extract car.txt+mesh (one 7z pass) -> parse points -> ICP-register CARTO mesh
to CT mesh (centroid-align + vtkIterativeClosestPointTransform, rigid) -> apply T to EAM
points -> IDW interpolate (k=10, r=10mm) bipolar/unipolar/LAT + binary scar to CT vertices
-> also transfer CARTO's own mesh scalars as carto_* reference -> write
derivatives/eam/<case>_LA_eam.vtk + _eam_points.csv + _eam_stats.csv (scar %, area, voltage
percentiles). Bipolar scale: <0.5 mV scar, 0.5-1.5 border, >1.5 healthy. NOTE: ICP rotation
relies on PV/LAA asymmetry; if a case's transform has large off-diagonals, add PCA init.

PATIENT MATCHING (04c_eam_match.py): the CARTO export carries ONLY a procedure date
(+ time, + lab study label like "PiPAF8") -- no PID/name/DOB. Chain: procedure date ->
patients_merged.csv (prc_date1..5 -> PID, name, DOB) -> DCM-Test-Mapping.xlsx (PID<->
Study-ID) -> derivatives/meshes/<StudyID>_0___do..._LA.vtk. Study label is NOT a reliable
key (cross-center/lab duplicate labels possible). Date alone is specific (~3/5031) but
cannot resolve same-day collisions (CSV has no time-of-day, export has no DOB) -> those
are flagged `ambiguous` for manual review. Status per export: unique / ambiguous / no_ct /
no_match. DE-ID: PHI crosswalk written to data/logs/eam_crosswalk.csv (gitignored);
ALL derivatives stay keyed by Study-ID only (no date/PID/name in any derivatives/ name).
Mapping files live in data/logs/ (patients_merged.csv, DCM-Test-Mapping.xlsx).

OPEN: the PiPAF8 sample's 3 date-candidates are NOT in the 37-row DCM mapping (no_ct) --
likely a demo export or its CT not yet added/mapped. Infra built + validated; needs a
real EAM/CT pair to run end-to-end. Long-term: per-region stats via DIVAID; CT->scar
prediction (anterior/posterior scar y/n); EAM<->outcome (Cox on recurrence).

---

## Decision log / key learnings (what was tried and rejected, and why)

- TotalSeg default `total` task v2 does NOT separate chambers (single `heart`
  blob, label 51). `heartchambers_highres` is REQUIRED. Academic license set via
  `totalseg_set_license`. `heartchambers_highres` does not support `--fast`.
- GPU inference on GTX 1060 6 GB silently crashes for this task (nvidia-smi shows
  0% util). Fix: `device="cpu"`, `if __name__ == "__main__":` guard, and env vars
  BEFORE imports: `nnUNet_n_proc_DA=0`, `nnUNet_def_n_proc=1`,
  `TORCH_COMPILE_DISABLE=1`, `nnUNet_compile=f` (Windows multiprocessing safety).
- DICOM SliceThickness != z-spacing. True z-spacing from ImagePositionPatient
  deltas (these recons: 0.4 mm thick, 0.3 mm interval).
- Series identity relies on ConvolutionKernel/SliceThickness/ReconstructionDiameter/
  AcquisitionNumber (SeriesDescription is empty). Phase also decodable from Siemens
  ScanOptions (PULSTART_P####PC).
- PV PRUNING: pure radius pruning fails (LA body max radius ~9 mm, comparable to
  PV trunks). Euclidean centroid cap at 60 mm worked as a first pass; now replaced
  by geodesic cap (better: measures distance along the tube, drops stray CCs).
- THIN-VESSEL REMOVAL: opening + geodesic reconstruction was a NEAR NO-OP -
  reconstruction floods every thin tube back from the LA body, so connected PVs
  regrew. Replaced with PLAIN opening (no reconstruction), which actually deletes
  connected thin tubes. KEY LESSON: a single opening's radius sets BOTH the
  diameter cutoff (2r) AND the body-rounding (r); they cannot be tuned apart.
  radius=4 mm (8 mm cutoff) DESTROYED the LA (ate LAA + PV ostia + surface detail).
  radius=2 mm (4 mm cutoff) removes the 2-3 mm speckle while keeping the body.
- Opening and closing are DUALS, not inverses. Matching closing radius to opening
  does NOT regrow what opening removed (opening removes convex protrusions, closing
  fills concave dents). A large closing can BRIDGE adjacent PV stumps or fuse the
  wall across thin gaps - keep it small.
- LAA: not preserved by the opening step, and that is fine per scope.
  Contrast-filled LAAs are trunk-sized and survive anyway; unfilled LAAs are not
  in the segmentation at all.
- PCA canonicalization ABANDONED: LA is not elongated enough, eigenvalues too
  similar -> random axis swaps / sign flips. Scanner (LPS) frame is already well
  aligned due to consistent patient positioning. Translation-only is the right
  pragmatic choice.
- LAA VENOUS-PHASE FUSION fully implemented then fully REVERTED (uncommitted):
  AcqNum 601 venous twin exists for all cases but lacks sufficient contrast for
  adaptive HU thresholding - region-grow ran away to a ~60 mm sphere with no real
  boundary. No true late-enhancement cardiac-res scan exists in this dataset.
- DIVAID and AugmentA operate on already-segmented MESHES, not voxels. The real
  bottleneck is CT-voxels -> closed LA surface, which is what this pipeline solves.
  UPDATE (2026-06): DIVAID is open-source (gitlab.kit.edu/kit/ibt-public/divaid,
  Python; Loewe/KIT-IBT) and does MORE than parcellation -- it auto-CLIPS PVs (81%
  correct) + annotates orifices (100%) and divides the LA into the EHRA/EACVI
  15-segment model (Dice 0.98 vs experts, validated on 140 geometries incl EAM). So
  it is a strong candidate to (a) replace the planned vmtk PV centerline cuts and
  (b) give the canonical regional frame for EAM/outcome mapping. Consumes the surface
  mesh this pipeline produces. EVALUATE NEXT (next major step). Confirm its input
  needs (mesh format, single-LA vs bi-atrial, watertight/orientation) from the repo.
- Pipeline reverts cleanly; commit working state after every meaningful change;
  verify git state before destructive actions.
- POST-TUNING (2 legacy + 2 pcct scrap set, derivatives/_scrap, gitignored):
  - The GEODESIC CAP does the body/PV shaping. Morphology (opening/closing at any
    tested radius) moves volume <2%. The "potato" was never the opening.
  - The CLOSING was the LSPV/LAA + LPV/LA RIDGE FUSION. Disabling it (CLOSE_MM=0)
    fixes the fusion. The old recon2 fusion was closing, NOT the r=2.0 opening:
    r=2.0 with CLOSE=0 keeps the carina separated.
  - recon_limited opening with RECON_MM matched to OPEN_RADIUS_MM makes net removal
    SATURATE (erode r, flood back r). To remove MORE, decouple: low RECON, high r.
  - Smoothness: Taubin iters = safe (volume-preserving, cannot change topology /
    re-fuse). Gaussian mask blur = risky (re-closes carina). Add smoothness via
    Taubin first.
- SMOOTHING SWEEP (src/_smooth_sweep.py, 854/540/2643 across a g/t ladder): g1.0/t100
  was over-smoothed vs the crisp masks. Mechanism confirmed: Gaussian blur MOVES the
  iso-surface (vertex count drops, real detail lost) while Taubin only relaxes vertex
  positions (count preserved). Picked g0.7/t60 (crisp but not staircased).
- DECIMATED-ONLY OUTPUT: decimated (30% tris) is visually indistinguishable from
  full-res here, and full-res files were large -> 03 now writes ONLY the decimated
  mesh as `<case>_LA.{vtk,stl}`; 03b reads it directly.
- DATA-DUP CHECK: content-hash the nifti when curating a cohort. Patient-ID dedup
  (01) misses same-scan-under-two-IDs duplicates (114==1111, 1348==4736 were found
  byte-identical; 1111 + the 47xx samples are being removed by the user).
- SCALE-UP DATA LAYOUT CHANGE (2026-07): the bulk drop for the ~750-case scale-up
  reorganized `data/` into `data/{ct,eam,logs}` subfolders, with CT zips further
  split into batch subfolders (`data/ct/1000 to 1498/`, `.../1500 to 2000/`). 01's
  `DATA_ROOT` still pointed at bare `data/`, so it silently treated `data/ct` itself
  as a single "case" and rglob+dcmread'd every file under it (all ~750 zips) --
  looked like a hang, not a crash (CPU/RAM churning on garbage DICOM parses of zip
  bytes). Fixed: `DATA_ROOT = data/ct`; entry collection now descends one level
  into any subfolder that directly contains zips (a "batch dir") instead of
  treating it as one case. Verified no dup case IDs are silently dropped (9 cases
  exist as both a loose top-level zip AND inside a batch dir -- same file,
  idempotent skip handles it fine).
- BATCH RUN NOW CATCHES PER-CASE ERRORS: 01 previously let any exception (e.g. a
  corrupt zip) crash the whole run -- lost a 12h batch on file #600-ish when
  `1653_0___do92390238.zip` (truncated 447 bytes short of the 4 GiB boundary,
  likely a FAT32/export truncation) raised `BadZipFile`. 01 now wraps the per-case
  body in try/except, logs `status=error` + exception text to selection_log.csv,
  flushes the log after every case, and continues. Scanned all 765 zips for other
  near-4GiB files: only that one is suspiciously short of the boundary (two others
  are legitimately >4GiB and already converted fine) -- looks like an isolated
  export truncation, not a systemic issue. That case still needs a re-export if
  the CT is wanted.

## Status & open issues / roadmap

- TUNING DONE (2026-06). Steps 01-03 working and tuned; 39-patient cohort validated.
  Final config: 01 per-patient dedup; 02b threshold p2-130 / geodesic cap (55 then; scaled
  to LA size since 06-10, see 02b section) / forbidden
  RV+PA+aorta +1.5 / recon_limited r2 recon2 / CLOSE=0; 03 mesh pad 4 / g0.7 / t60 /
  decimated-only. Resolved across the iterations: PA/RV leaks (v6 forbidden), open
  meshes (4-voxel pad), carina fusion (CLOSE=0), short distal PVs (threshold -50->130),
  over-smoothing (g1.0/t100 -> g0.7/t60), duplicate patients (dedup) + duplicate data
  (content-hash; user removing 1111 + 47xx samples -> clean ~33-case production set).
- IN PROGRESS (2026-07): scale-up run underway on the full data/ct drop (~756 unique
  cases, ~723 new beyond the 33 already converted). run_all.py running unattended
  through 01-03; 01 hardened to log-and-skip per-case errors instead of dying (see
  decision log). Watch for: series-selection no_match, PA/RV leaks, carina fusion,
  and 02_segment CPU throughput at this volume (~6 min/case estimate from the
  39-case cohort -- confirm it holds at ~750).
- STATE 2026-10-27: raw CT now ~2480 zips / ~2190 unique patients (drop grew to batch
  "3000 to 3119"). The user FLATTENED data/ct (batch subfolders -> loose zips); 01 lists
  entries at start, so zips moved while a run is going give FileNotFoundError (logged, the
  case is retried next run). 01 has converted ~2160 patients to NIfTI; segmentation
  (02/02b/03) is still only the original 680 (678 meshes; 1659_..legacy and imagecas_621
  have an LA mask but no mesh, not yet investigated). Remaining ~1500 cases run via the
  nightly window (~120 cases/night at ~6 min/case, i.e. roughly 12-13 nights).
  run_all.py runs ALL of 01 first, then 02, 02b, 03 over everything.
- STATE 2026-11-03: nightly runs since 10-28 raised seg_full 682 -> 939 (~257 cases in the
  nights that did not crash). 02/02b/03 are ordered, so LA masks (02b) and meshes (03) do
  not advance until ALL of 02 is done (still 680 / 678). ~300 new zips arrived (unique
  patients 2188 -> 2765; ~407 patients without NIfTI yet); 01 runs first each night
  (~1.6 min/case, a ~10 h night for 400 cases). 5 zips fail 01 every night with
  `BadZipFile: File is not a zip file` (1463_0___do92405598, 1473_0___do92393379,
  1681_0___do92391833, 30_0___do92390201, 337_0___do92391391) -> bad exports, need
  re-export. Remaining to segment ~1500 + new.
- CT STATUS 2026-11-04 (raw CT collection COMPLETE): request list `data/logs/RITM0432969_main.xlsx`
  (3,118 study IDs, 1..3119) vs Synedra AIM export `data/logs/ritm0432969 AIM ID.txt`
  (3,135 documents / 2,764 studies). 354 requested IDs are NOT in the AIM export (probably
  ablation-cohort patients without a CT; nothing to fetch, listed in the gitignored
  `data/logs/synedra_missing.csv`). All 2,764 studies on the AIM list have a readable zip.
  3,146 zip files (F: data/ct flat + D:/la-ct-raw flat) = 2,765 UNIQUE PATIENTS (2,764 + the
  off-list ID 2595); the rest are second studies per ID. The 5 bad exports above were
  re-exported/recopied 2026-11-03/04 and pass a full CRC test (337, 30, 1463, 1473, 1681).
  Bad zips that still fail but have a good second study: 536, 540 (good copy on D), 1653
  (truncated at the 4 GiB mark, second zip converted). NIfTI exists for 2,641 patients,
  so ~157 still need 01 (incl. 337, 1473, 1681; 30 and 1463 already have a NIfTI from
  their second zip). Segmentation: seg_full 939, LA masks
  + meshes still 678 (02b/03 wait for all of 02). Coverage chart: Artifact "CT Case
  Coverage" (claude.ai/artifact/SuafVS9nnF8qJLkJTZKP7K).
- STATE 2026-11-24: seg_full 939 -> 1633 (11-17) -> 2249 of 2748 NIfTI (499 left, ~5 nights).
  Nights 11-10..11-19 ran clean (~70-100 cases/night, 0 failures); the 11-20..24 weekend run
  stalled (see HANG PROTECTION above). 109 cases have ONE logged failure each (memory
  starvation, not bad data) and are retried automatically. LA masks 680 / meshes 678 still
  wait for 02 to finish. F: stable since the 11-10 reboot (only 2 benign disk 153 retries).
- STATE 2026-12-01: 02 DONE (seg_full 2748/2748). LA masks 2433 (315 missing, 02b skip fix
  in place), meshes 678 (the 65 June ones re-made 12-01, geometry unchanged; old copies in
  derivatives/_scrap/meshes_june2026_backup). Expected: masks done the night of 12-01,
  meshes about a night later. 33 of the NIfTIs are public ImageCAS cases (imagecas_*), not
  Bern patients. QC to eyeball: 14 masks > 300 mL, imagecas_607/613 mesh much smaller than
  mask (607: -14%), 2378/2688 pcct cover only ~62 mm in z (LA roof/floor may be cut).
  CHECKED 2026-12-08 (empty/tiny masks): 843 + imagecas_621 fixed by 02b la_component
  (199 / 105 mL, re-meshed). Wrong series picked by 01: 1659 (legacy picker needs 0.75 mm,
  missed a 0.6 mm I30f contrast series at a lower AcqNum; picked a native one), 1726 (pcct
  tie-break "lowest SeriesNumber" took a 127-slice / 38 mm partial recon over the full
  529-slice one). Not recoverable from the zip: 1937 (no contrast series at all), 365
  (contrast only in thorax-FOV recons, 386/500 mm), 1323 (pcct, weak contrast, LA ~145 HU).
  01 no longer re-opens the no_match zips every night (see NO-MATCH CACHE).
- DECIDED 2026-12-08, same-patient multiple CTs: KEEP ALL (user: probably CTs before a redo
  ablation). 50 patients have 2-4 legacy NIfTIs (62 extra files). Probe 12-01: each zip has
  its own StudyInstanceUID, no shared series; in-world image correlation mostly low (median
  0.31), chosen phase differs in 46/50 -> separate scan sessions. SCAN ORDER IS NOT IN THE
  DATA: the anonymizer sets all dates/times to 19991111 111111, regenerates UIDs (2.25.*),
  drops PatientAge/BirthDate; the Synedra AIM export has "Erzeugt am" empty and
  "Einfuegedatum" = anonymization time (06-04..07-04 2026, monotone in the do-number).
  Weak hint only: in 244/287 pcct+legacy pairs the pcct zip has the LOWER do-number, so the
  export ran mostly newest-first (if pcct is always the later scan), 43 exceptions. Real
  order needs the study dates from whoever ran the export (do-number -> date, or days
  relative to the ablation). pcct + legacy of one patient are different scanners, i.e. also
  separate exams (see PER-PATIENT DEDUP IS OFF in the selection rules). Knowing which CT
  belongs to which procedure matters for the EAM mapping (procedure date -> CT).
  1726 re-queued 2026-12-09 (old outputs in derivatives/_scrap/redo_1726_20261209).
- CT <-> PROCEDURE LINK (`src/06_ct_procedure_link.py`, manual, seconds): CTs have no scan
  date, so each CT is linked to one of the patient's ablation procedures. Study-ID -> PID via
  RITM0432969_main.xlsx. DECIDED 2026-12-10 (user): THE SWISS-AF-PVI LIST
  (`data/logs/Pat Log_Swiss-AF-PVI.xlsx`: case number, registry Study ID, Pat. ID,
  intervention date) TAKES PRECEDENCE over the earlier heuristic. Its "case number" is NOT
  the CT study number (0 of 3104 shared numbers have the same PID): join via PID only.
  Rules: (1) one list date + one CT -> that CT (source=list), even if the scanner era
  disagrees (flagged era_ok=0); a patients_merged date within 60 days of the list date is the
  same procedure and the list date wins. (2) several CTs -> the single one whose scanner fits
  the list date. (3) otherwise SCANNER ERA (source=heuristic): pcct for procedures >=
  2022-06-01, legacy < 2023-02-01. Outputs: `derivatives/ct_procedure_link.csv` (no dates /
  PID), `data/logs/ct_procedure_dates.csv` (PHI: the date behind each linked CT) and
  `data/logs/swiss_af_pvi_log_clean.csv` (PHI: cleaned list + CT study number per patient;
  original xlsx untouched). Run 2026-12-10: 3051 CTs / 2759 patients: 2561 linked
  (2515 list, 46 heuristic; 70 list links with era_ok=0), 352 ct_gt_proc, 62 ambiguous, 28
  conflict, 5 no_procedure, 44 no_pid. Biggest remainder: patients with several CTs that all
  fit the one list date (mostly same scanner, image data differs) -> cannot tell which.
  SNAPSHOT: the 12-09 night stopped at 07:00 with 01 unfinished, re-run 06 later. Many of
  the sibling zips converted that night came out as pcct, so "287 legacy zips" above was a
  wrong assumption. OPEN: 9 pcct CTs have a list date before pcct existed but another
  procedure that fits (list kept, era_ok=0).
  NAMES/DOB in patients_merged.csv are not needed by any code: 06 never reads them, 04c only
  copies them into eam_crosswalk.csv (matches on date + PID, runs without them). The 1321
  rows without PID are Swiss-AF-PVI only, one date each; name/DOB is their only identity.
- NEXT MAJOR STEP after this run lands: evaluate DIVAID (open source, KIT-IBT) for PV
  clipping + EHRA/EACVI 15-segment regional parcellation -- likely replaces the planned
  vmtk PV centerline cuts AND provides the canonical regional frame for EAM/outcome.
- Residual medium PV stumps remain after r=2 opening (acceptable for a first geometry
  handoff; DIVAID's clipping is the intended fix). Mitral annulus plane cut still TBD.
- 03b_canonicalize NOT in run_all; run separately when canonical outputs are needed
  (derivatives/canonical/ goes stale after a re-mesh).
- Scaling to ~2000: CPU ~6 min/case ~= ~8 days. Options: cloud GPU (RunPod/Colab T4
  ~$0.30-0.50/hr) or local/HPC; consider Docker for portable deploy.
- Data governance: moving patient CT to home machines or across borders to Oxford
  needs explicit DTA coverage. Verify with the DPO before the first Oxford visit.

## Open questions for Oxford

- Mesh format: VTK, STL, or both? Target vertex count (drives decimation)?
- Coordinate / orientation convention (LPS vs RAS)?
- Regional model: is the EHRA/EACVI 15-segment scheme (DIVAID) the parcellation they want?
- Per-case quality metrics they want logged?
- Any GPU/HPC on their side for the 2000-case run, or cloud?
