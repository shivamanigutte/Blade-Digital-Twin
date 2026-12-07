"""
End-to-end pipeline:
  1. CAD   - parametric blade root + crack  (needs cadquery)
  2. Mesh  - quadratic tets, refined at the crack front (needs gmsh)
  3. FEA   - CalculiX deck (+ optional solve)           (needs gmsh, optionally ccx)
  4. PINN  - train on Paris-law ground truth            (needs tensorflow)
  5. Twin  - EKF sensor fusion + RUL forecast, plots, metrics

Each optional stage is skipped with a clear message when its library is not
installed, so the physics + Kalman + plotting part always runs.
"""
from __future__ import annotations

import importlib.util
import json
import os
import time

import numpy as np

from . import config as cfg
from . import physics, twin, viz


def _has(module):
    return importlib.util.find_spec(module) is not None


def run(root=".", epochs=3000, skip_cad=False, skip_mesh=False, run_fea=False,
        skip_pinn=False, render=False, seed=42, calibration=None, log=print):
    root = os.path.abspath(root)
    path = lambda *p: os.path.join(root, *p)                 # noqa: E731
    for d in ("cad/step_files", "fea/mesh_files", "fea/calculix", "results", "docs", "models"):
        os.makedirs(path(d), exist_ok=True)
    step_file = path("cad/step_files/blade_root_3d.step")
    mesh_file = path("fea/mesh_files/blade_3d.msh")
    deck_file = path("fea/calculix/blade_root_3d.inp")
    summary = {}
    if calibration:
        from . import calibration as cal
        c = cal.apply_calibration(calibration)
        summary["paris_source"] = {"material": c.get("material"), "source": c.get("source"),
                                 "m": c["m"], "C": c["C"]}
        log(f"Using calibrated Paris law: m={c['m']:.3f}, C={c['C']:.3e} ({c.get('material')})")

    # 1. CAD ---------------------------------------------------------------
    log("[1/5] Parametric blade-root CAD with semi-elliptical crack")
    if skip_cad or not _has("cadquery"):
        log("  skipped" + ("" if skip_cad else " (cadquery not installed)"))
    else:
        from . import cad
        solid = cad.build_3d_blade_root(fillet_r=cfg.DEFAULT_FILLET_R, crack_depth_a=1.5,
                                        crack_half_len_c=3.0)
        cad.export_step(solid, step_file)
        log(f"  wrote {step_file}")

    # 2. Mesh --------------------------------------------------------------
    log("[2/5] Quadratic tetrahedral mesh with crack-front refinement")
    if skip_mesh or not _has("gmsh") or not os.path.exists(step_file):
        why = "requested" if skip_mesh else ("gmsh not installed" if not _has("gmsh")
                                             else "no STEP file yet")
        log(f"  skipped ({why})")
    else:
        from . import mesh
        summary["mesh_nodes"] = mesh.generate_3d_fea_mesh(step_file, mesh_file)

    # 3. FEA ---------------------------------------------------------------
    log("[3/5] CalculiX thermo-mechanical deck")
    if not _has("gmsh") or not os.path.exists(mesh_file):
        log("  skipped (needs the mesh from step 2)")
    else:
        from . import fea
        summary["fea_deck"] = fea.export_msh_to_calculix(mesh_file, deck_file)
        if run_fea:
            peak = fea.run_calculix_and_parse(deck_file, path("fea/calculix/fea_3d_results.csv"))
            if peak is not None:
                summary["fea_peak_von_mises_mpa"] = peak
        else:
            log("  deck only (add --fea to run CalculiX)")

    # 4. PINN --------------------------------------------------------------
    log("[4/5] Crack-growth model for the digital twin")
    t0 = time.time()
    dataset = physics.generate_dataset(seed=seed)
    history = None
    if skip_pinn or not _has("tensorflow"):
        log("  PINN skipped" + ("" if skip_pinn else " (tensorflow not installed)")
            + ": using the Paris-law integrator as the growth model")
        growth, label = twin.analytic_growth_model, "Paris-law model + EKF"
    else:
        from . import pinn
        log(f"  training PINN for {epochs} epochs on {len(dataset['data']['N'])} labelled "
            f"+ {len(dataset['colloc']['N'])} collocation points")
        model, history = pinn.train_pinn(dataset, epochs=epochs, log=log)
        val = physics.generate_dataset(seed=seed + 1, num_samples=200, num_collocation=1)["data"]
        summary["pinn_validation_mae_mm"] = pinn.evaluate(model, val)
        log(f"  validation MAE (mm): {summary['pinn_validation_mae_mm']}")
        pinn.save_weights(model, path("models/pinn.weights.h5"))
        growth, label = pinn.make_growth_model(model), "PINN + EKF digital twin"
        summary["train_seconds"] = round(time.time() - t0, 1)

    # 5. Twin --------------------------------------------------------------
    log("[5/5] Sensor fusion and remaining-useful-life forecast")
    res = twin.simulate_twin(growth, seed=seed)
    rmse = lambda x, y: float(np.sqrt(np.mean((x - y) ** 2)))   # noqa: E731
    summary.update({
        "true_life_cycles": round(res["life"]),
        "rmse_depth_unfiltered_mm": round(rmse(res["naive_a"], res["true_a"]), 4),
        "rmse_depth_ekf_mm": round(rmse(res["ekf_a"], res["true_a"]), 4),
    })
    mid = len(res["cycles"]) // 2
    summary["rul_error_at_half_life_cycles"] = round(float(res["rul_est"][mid] - res["rul_true"][mid]))
    plot_path = viz.plot_results(res, path("docs/digital_twin_rul_results.png"), label)
    figs = viz.make_all_figures(res, dataset, path("docs/figures"), history)
    log(f"  {len(figs)} extra figures in docs/figures/")
    with open(path("results/metrics.json"), "w") as f:
        json.dump(summary, f, indent=2)
    log(f"  plot: {plot_path}")
    log(f"  metrics: {json.dumps(summary)}")

    if render and _has("pyvista") and _has("meshio") and os.path.exists(mesh_file):
        viz.render_mesh_and_stress(mesh_file, path("docs/fea_3d_mesh_render.png"))
        log("  3D render saved to docs/fea_3d_mesh_render.png")
    return summary
