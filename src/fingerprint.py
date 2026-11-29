"""Hash every pipeline output so two runs can be compared exactly.

Run:  python -m src.fingerprint        (writes data/fingerprint.json and prints it)
      python -m src.fingerprint A.json B.json    (compare two fingerprints)
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA, REPORTS, MODELS = ROOT / "data", ROOT / "reports", ROOT / "models"


def _h(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def frame_hash(df: pd.DataFrame) -> str:
    return _h(df.to_csv(index=True, float_format="%.10g").encode())


def db_hash(path: Path) -> dict:
    out = {}
    con = sqlite3.connect(path)
    try:
        for (name,) in con.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"):
            if name == "audit_log":  # real-clock timestamps by design; verified by audit.verify
                continue
            rows = con.execute(f'SELECT * FROM "{name}" ORDER BY 1, 2').fetchall()
            out[f"db:{name}"] = _h(repr(rows).encode())
    finally:
        con.close()
    return out


def fingerprint() -> dict:
    fp = {}
    for p in sorted(DATA.glob("*.parquet")):
        fp[f"data:{p.name}"] = frame_hash(pd.read_parquet(p))
    for folder in (REPORTS, MODELS):
        for p in sorted(folder.glob("*")):
            if p.suffix in {".md", ".json"}:
                fp[f"{folder.name}:{p.name}"] = _h(p.read_bytes())
    if (DATA / "ringguard.db").exists():
        fp.update(db_hash(DATA / "ringguard.db"))
    return fp


def compare(a: dict, b: dict) -> list[str]:
    keys = sorted(set(a) | set(b))
    return [k for k in keys if a.get(k) != b.get(k)]


def main() -> None:
    if len(sys.argv) == 3:
        a, b = (json.loads(Path(p).read_text()) for p in sys.argv[1:])
        diff = compare(a, b)
        print(f"{len(a)} vs {len(b)} outputs; {len(diff)} differ")
        for k in diff:
            print("  DIFF", k)
        sys.exit(1 if diff else 0)
    fp = fingerprint()
    (DATA / "fingerprint.json").write_text(json.dumps(fp, indent=2))
    print(f"{len(fp)} outputs fingerprinted -> data/fingerprint.json")


if __name__ == "__main__":
    main()
