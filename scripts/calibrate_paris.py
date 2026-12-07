#!/usr/bin/env python3
"""
Find the Paris coefficient C that makes the nominal operating point fail after a
chosen number of cycles. Prints the value to paste into config.C_PARIS.

    python scripts/calibrate_paris.py --target-life 40000
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from scipy.optimize import brentq  # noqa: E402

from bladetwin import config as cfg  # noqa: E402
from bladetwin import physics as ph  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target-life", type=float, default=40_000.0)
    args = ap.parse_args()

    def miss(log_c):
        cfg.C_PARIS = 10 ** log_c
        life = ph.life_to_failure([cfg.OP_STRESS], [cfg.OP_FILLET], [cfg.OP_TEMP],
                                  n_max=3e6, dn=500.0)[0]
        return min(life, 3e6) - args.target_life

    log_c = brentq(miss, -12, -3, xtol=1e-4)
    print(f"C_PARIS = {10 ** log_c:.3e}   (nominal life ~ {args.target_life:.0f} cycles)")


if __name__ == "__main__":
    main()
