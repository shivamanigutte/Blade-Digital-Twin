#!/usr/bin/env python3
"""
Run the digital twin on a recorded sensor file.

CSV columns: cycles, strain, freq   (see data/sample_sensor_stream.csv)

    python scripts/run_twin_on_csv.py data/sample_sensor_stream.csv --out results/twin_output.csv
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import pandas as pd  # noqa: E402

from bladetwin import config as cfg  # noqa: E402
from bladetwin.digital_twin import BladeDigitalTwin  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--out", default="results/twin_output.csv")
    ap.add_argument("--stress", type=float, default=cfg.OP_STRESS)
    ap.add_argument("--fillet", type=float, default=cfg.OP_FILLET)
    ap.add_argument("--temp", type=float, default=cfg.OP_TEMP)
    ap.add_argument("--save-state", default=None, help="write the twin's final state to JSON")
    a = ap.parse_args()

    df = pd.read_csv(a.csv)
    twin = BladeDigitalTwin(stress=a.stress, fillet_r=a.fillet, temp_delta=a.temp)
    twin.ingest_many(df["cycles"], df["strain"], df["freq"])
    out = pd.DataFrame(twin.history)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    out.to_csv(a.out, index=False)
    last = out.iloc[-1]
    print(f"{len(out)} readings -> {a.out}")
    print(f"last: N={last.cycles:.0f}  a={last.a_mm:.2f} mm  RUL={last.rul_cycles:.0f} cycles  [{last.status}]")
    if a.save_state:
        twin.save_state(a.save_state)


if __name__ == "__main__":
    main()
