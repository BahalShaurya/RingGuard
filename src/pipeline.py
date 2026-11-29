"""Run the full RingGuard pipeline from nothing: data -> features/rules -> model -> rings.

Run:  python -m src.pipeline
"""
from __future__ import annotations

import time

from src import fingerprint, generate, model, report_phase3, rings


def run() -> None:
    steps = [("generate data", generate.main), ("rules + features report", report_phase3.main),
             ("train + evaluate", model.main), ("ring clustering", rings.main),
             ("fingerprint outputs", fingerprint.main)]
    for name, fn in steps:
        t = time.time()
        print(f"\n=== {name} ===", flush=True)
        fn()
        print(f"--- {name}: {time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    run()
