"""Link each CT (NIfTI) to an ablation procedure of the same patient.

The CT DICOMs carry no scan date (anonymizer: all dates = 19991111), so the link rests on:
  Study-ID -> PID      data/logs/RITM0432969_main.xlsx    (PID, studien_id)
  PID -> intervention  data/logs/Pat Log_Swiss-AF-PVI.xlsx  THE LIST, takes precedence
  PID -> procedures    data/logs/patients_merged.csv      (prc_date1..5, adds other procedures)
NOTE: the list's "case number" is NOT the CT study number. They only join via PID.

Rules, in order:
  1. The CT of a patient with one list intervention belongs to that intervention (source=list).
     A patients_merged date within SAME_PROC_DAYS of a list date is the same procedure and
     the list date replaces it.
  2. Several CTs, one list intervention: the one CT whose scanner fits that date gets it
     (source=list); the others go to the remaining procedures by rule 3.
  3. Everything else (patient not on the list, or the list cannot tell which CT): scanner
     era (source=heuristic). pcct only exists from ~mid 2022, legacy (Flash) until ~end 2022;
     the windows overlap in a grey zone. Estimated 2026-12-09, agrees with 96% of
     single-CT single-procedure patients.

  status unique     : exactly one procedure assigned
  status ambiguous  : several procedures remain possible -> `candidates`, no procedure_index
  status conflict   : no assignment satisfies the era rule
  status ct_gt_proc : more CTs than procedures (procedure list incomplete or repeat CT)
  status no_procedure / no_pid : nothing to link to (imagecas_* public cases land in no_pid)

Outputs:
  derivatives/ct_procedure_link.csv   (no dates, no PID, keyed by Study-ID)
      case;study_id;profile;n_ct;n_proc;status;procedure_index;candidates;export_rank;
      era_ok;source
  data/logs/swiss_af_pvi_log_clean.csv   (PHI, gitignored) the cleaned list plus the CT
      study number of each patient
  data/logs/ct_procedure_dates.csv       (PHI, gitignored) the date behind each linked CT
      case;study_id;procedure_index;procedure_date;source;era_ok
era_ok = 0 when the assigned scanner did not exist (yet / any more) on that date: worth a look.
procedure_index = 1-based position of the procedure in chronological order of that patient.
export_rank = rank of the do-number among the patient's CTs (1 = lowest). Weak hint, unused.
Re-run any time (seconds): `python src/06_ct_procedure_link.py`.
"""
import csv
import datetime as dt
import itertools
import collections
import re
from pathlib import Path

import openpyxl
import pandas as pd

NIFTI_DIR    = Path("derivatives/nifti")
MAIN_XLSX    = Path("data/logs/RITM0432969_main.xlsx")
PM_CSV       = Path("data/logs/patients_merged.csv")
PATLOG_XLSX  = Path("data/logs/Pat Log_Swiss-AF-PVI.xlsx")
PATLOG_CLEAN = Path("data/logs/swiss_af_pvi_log_clean.csv")
OUT_CSV      = Path("derivatives/ct_procedure_link.csv")
DATES_CSV    = Path("data/logs/ct_procedure_dates.csv")

PCCT_START     = pd.Timestamp("2022-06-01")   # earliest procedure a pcct CT may precede
LEGACY_END     = pd.Timestamp("2023-02-01")   # procedures from here on: legacy CT not expected
SAME_PROC_DAYS = 60        # two dates closer than this are one procedure (no redo that early)
EARLIEST_YEAR  = 2015      # list dates before this are typos

STUDY_ID_RE = re.compile(r"^[A-Za-z]+-[A-Za-z]+-\d{2}-\d{6}-[A-Za-z]+$")


# ---------------------------------------------------------------------------
# Swiss-AF-PVI list
# ---------------------------------------------------------------------------

def clean_row(case_no, study_id, pid, date):
    """One raw list row -> dict with blanked bad values and a note saying why."""
    notes = []
    sid = str(study_id or "").strip()
    if sid and not STUDY_ID_RE.match(sid):
        notes.append(f"no study ID, cell says: {' '.join(sid.split())}")
        sid, date = "", None                      # free text there = no regular PVI
    elif not sid:
        notes.append("no study ID")
    p = str(pid if pid is not None else "").strip()
    if not p.isdigit():
        notes.append("no PID")
        p = ""
    d = None
    if isinstance(date, dt.datetime):
        if EARLIEST_YEAR <= date.year <= dt.date.today().year + 1:
            d = pd.Timestamp(date.date())
        else:
            notes.append(f"implausible date (year {date.year})")
    elif date not in (None, ""):
        notes.append(f"no date, cell says: {' '.join(str(date).split())}")
    else:
        notes.append("no date")
    return {"case_number": case_no, "swiss_af_pvi_id": sid, "pid": p, "date": d,
            "note": "; ".join(notes)}


def load_patlog():
    """Cleaned rows of the list; empty rows dropped."""
    ws = openpyxl.load_workbook(PATLOG_XLSX, read_only=True, data_only=True).active
    it = ws.iter_rows(values_only=True)
    hdr = [str(h).strip() for h in next(it)]
    col = [hdr.index(n) for n in ("case number", "Study ID", "Pat. ID", "Interventions Datum")]
    rows = []
    for r in it:
        vals = [r[i] if i < len(r) else None for i in col]
        if all(v in (None, "") for v in vals):
            continue
        rows.append(clean_row(*vals))
    n_pid = collections.Counter(r["pid"] for r in rows if r["pid"])
    for r in rows:
        if n_pid[r["pid"]] > 1:
            r["note"] = "; ".join(filter(None, [r["note"], f"PID on {n_pid[r['pid']]} rows"]))
    return rows


def write_clean_patlog(rows, pid2cts):
    with open(PATLOG_CLEAN, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["case_number", "swiss_af_pvi_id", "pid", "intervention_date",
                    "ct_study_number", "n_ct", "note"])
        for r in rows:
            sids = pid2cts.get(r["pid"], {})
            w.writerow([r["case_number"], r["swiss_af_pvi_id"], r["pid"],
                        r["date"].date().isoformat() if r["date"] is not None else "",
                        "|".join(sorted(sids, key=int)), sum(sids.values()) or "", r["note"]])


# ---------------------------------------------------------------------------
# Linking
# ---------------------------------------------------------------------------

def merge_dates(listed, other):
    """All procedures of a patient. List dates win over near-identical other dates."""
    extra = [d for d in other
             if all(abs((d - l).days) > SAME_PROC_DAYS for l in listed)]
    return sorted(set(listed) | set(extra))


def compatible(profile, date):
    """May a CT of this scanner profile belong to a procedure on `date`?"""
    if profile == "pcct":
        return date >= PCCT_START
    if profile == "legacy":
        return date < LEGACY_END
    return True                                   # unknown profile: no era constraint


def link_by_era(cts, dates):
    """cts: list of (case, profile, do_number); dates: sorted procedure dates.
    Returns (status, {case: procedure_index or None}, {case: [candidate indexes]})."""
    n_ct, n_proc = len(cts), len(dates)
    allidx = list(range(1, n_proc + 1))
    if n_proc == 0:
        return "no_procedure", {c[0]: None for c in cts}, {c[0]: [] for c in cts}
    if n_ct > n_proc:
        return "ct_gt_proc", {c[0]: None for c in cts}, {c[0]: allidx for c in cts}
    if n_ct == 1 and n_proc == 1:                 # the only possible pair, whatever the era
        return "unique", {cts[0][0]: 1}, {cts[0][0]: [1]}
    # every injective assignment CT -> procedure that satisfies the era rule
    valid = []
    for perm in itertools.permutations(range(n_proc), n_ct):
        if all(compatible(cts[i][1], dates[p]) for i, p in enumerate(perm)):
            valid.append(perm)
    if not valid:
        return "conflict", {c[0]: None for c in cts}, {c[0]: allidx for c in cts}
    cand = {cts[i][0]: sorted({perm[i] + 1 for perm in valid}) for i in range(n_ct)}
    if len(valid) == 1:
        return "unique", {cts[i][0]: valid[0][i] + 1 for i in range(n_ct)}, cand
    # several valid assignments; a CT is still fixed if all of them agree on it
    idx = {c: (v[0] if len(v) == 1 else None) for c, v in cand.items()}
    status = "unique" if all(v is not None for v in idx.values()) else "ambiguous"
    return status, idx, cand


def link_patient(cts, listed, other):
    """listed: dates from the Swiss-AF-PVI list; other: dates from patients_merged.
    Returns (n_proc, dates, {case: (status, index, candidates, source)})."""
    dates = merge_dates(listed, other)
    anchor = None                                  # the CT the list pins down
    if len(set(listed)) == 1:
        li = dates.index(listed[0]) + 1
        fits = [c for c in cts if compatible(c[1], listed[0])]
        if len(cts) == 1:
            anchor = cts[0]
        elif len(fits) == 1:
            anchor = fits[0]
    out = {}
    if anchor is None:
        status, idx, cand = link_by_era(cts, dates)
        for c in cts:
            src = "heuristic" if idx[c[0]] is not None else ""
            out[c[0]] = (status, idx[c[0]], cand[c[0]], src)
        return len(dates), dates, out
    out[anchor[0]] = ("unique", li, [li], "list")
    rest = [c for c in cts if c is not anchor]
    if rest:
        left = [i for i in range(1, len(dates) + 1) if i != li]
        if not left:
            for c in rest:
                out[c[0]] = ("ct_gt_proc", None, [], "")
        else:
            status, idx, cand = link_by_era(rest, [dates[i - 1] for i in left])
            for c in rest:
                j = idx[c[0]]
                out[c[0]] = (status, left[j - 1] if j else None,
                             [left[k - 1] for k in cand[c[0]]], "heuristic" if j else "")
    return len(dates), dates, out


def load_procedures():
    main = pd.read_excel(MAIN_XLSX, dtype=str)
    sid2pid = {str(s).strip(): str(p).strip() for s, p in zip(main.studien_id, main.PID)}
    pm = pd.read_csv(PM_CSV, sep=None, engine="python", encoding="utf-8-sig", dtype=str)
    pcols = [c for c in pm.columns if c.startswith("prc_date")]
    other = {}
    for _, r in pm.iterrows():
        ds = pd.to_datetime([r[c] for c in pcols if isinstance(r[c], str) and r[c].strip()],
                            errors="coerce").dropna()
        other[str(r["PID"]).strip()] = sorted(set(ds))      # same date listed twice counts once
    return sid2pid, other


def main():
    sid2pid, other = load_procedures()
    patlog = load_patlog()
    listed = collections.defaultdict(set)
    for r in patlog:
        if r["pid"] and r["date"] is not None:
            listed[r["pid"]].add(r["date"])

    by = collections.defaultdict(list)
    for p in sorted(NIFTI_DIR.glob("*.nii.gz")):
        base = p.name[:-len(".nii.gz")]
        stem, _, prof = base.rpartition("__")
        case = stem or base
        sid = case.split("_0___")[0]
        do = case.split("_0___")[1][2:] if "_0___" in case else ""
        by[sid].append((case, prof if stem else "", do))

    rows, pid2cts, assigned = [], collections.defaultdict(dict), []
    for sid, cts in sorted(by.items()):
        cts.sort(key=lambda c: c[2])
        rank = {c[0]: i + 1 for i, c in enumerate(cts)}
        pid = sid2pid.get(sid)
        if pid is not None:
            pid2cts[pid][sid] = len(cts)
        if pid is None or (pid not in other and pid not in listed):
            n_proc, dates = "", []
            res = {c[0]: ("no_pid", None, [], "") for c in cts}
        else:
            n_proc, dates, res = link_patient(cts, sorted(listed.get(pid, [])),
                                              other.get(pid, []))
        for case, prof, _ in cts:
            status, i, cand, src = res[case]
            era_ok = "" if i is None else int(compatible(prof, dates[i - 1]))
            if i is not None:
                assigned.append([case, sid, i, dates[i - 1].date().isoformat(), src, era_ok])
            rows.append([case, sid, prof, len(cts), n_proc, status,
                         i if i is not None else "",
                         "|".join(map(str, cand)), rank[case], era_ok, src])

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_CSV, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["case", "study_id", "profile", "n_ct", "n_proc", "status",
                    "procedure_index", "candidates", "export_rank", "era_ok", "source"])
        w.writerows(rows)
    write_clean_patlog(patlog, pid2cts)
    with open(DATES_CSV, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["case", "study_id", "procedure_index", "procedure_date", "source", "era_ok"])
        w.writerows(assigned)

    c = collections.Counter(r[5] for r in rows)
    s = collections.Counter(r[10] for r in rows if r[6] != "")
    print(f"[link] {len(rows)} CTs of {len(by)} patients -> {OUT_CSV}")
    print(f"[link] status: {dict(c)}")
    print(f"[link] CTs with a procedure_index: {sum(s.values())} {dict(s)}")
    print(f"[link] of the list links, scanner era disagrees (era_ok=0): "
          f"{sum(1 for r in rows if r[10] == 'list' and r[9] == 0)}")
    print(f"[link] cleaned list: {len(patlog)} rows, "
          f"{sum(1 for r in patlog if r['note'])} with a note -> {PATLOG_CLEAN}")


if __name__ == "__main__":
    main()
