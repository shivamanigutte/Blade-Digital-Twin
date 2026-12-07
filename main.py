#!/usr/bin/env python3
"""Run the whole blade-root digital twin pipeline. See README.md for details."""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

from bladetwin import pipeline  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--epochs", type=int, default=3000, help="PINN training epochs (default 3000)")
    p.add_argument("--skip-cad", action="store_true")
    p.add_argument("--skip-mesh", action="store_true")
    p.add_argument("--skip-pinn", action="store_true", help="use the Paris-law integrator instead")
    p.add_argument("--fea", action="store_true", help="also run CalculiX (needs `ccx` on PATH)")
    p.add_argument("--render", action="store_true", help="PyVista 3D render of the mesh")
    p.add_argument("--calibration", help="JSON from scripts/calibrate_from_data.py to override Paris constants")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    pipeline.run(root=os.path.dirname(os.path.abspath(__file__)), epochs=args.epochs,
                 skip_cad=args.skip_cad, skip_mesh=args.skip_mesh, run_fea=args.fea,
                 skip_pinn=args.skip_pinn, render=args.render, seed=args.seed,
                 calibration=args.calibration)


if __name__ == "__main__":
    main()
