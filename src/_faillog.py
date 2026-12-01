"""Per-case failure log shared by the batch steps (02b, 03): one bad case or a passing
memory shortage must not stop the whole run. Failed cases have no output, so the next run
retries them automatically; the CSV (UTF-8 BOM, ';') is only for review."""
import time
from pathlib import Path

def log_fail(csv_path, case, err):
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    new = not csv_path.exists()
    with open(csv_path, "a", encoding="utf-8-sig" if new else "utf-8") as f:
        if new:
            f.write("time;case;error\n")
        msg = " ".join(str(err).replace(";", ",").split())[:200]
        f.write(f"{time.strftime('%Y-%m-%d %H:%M')};{case};{msg}\n")
