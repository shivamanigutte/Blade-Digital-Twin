"""
Closed-loop demo: a simulated blade streams noisy sensor data into the digital
twin and we score the twin against the known truth (only possible in simulation).
"""
from __future__ import annotations

import numpy as np

from . import config as cfg
from . import physics as ph
from .digital_twin import BladeDigitalTwin, analytic_growth_model, simulate_sensor_stream  # noqa: F401


def simulate_twin(growth_model, stress=cfg.OP_STRESS, fillet_r=cfg.OP_FILLET,
                  temp_delta=cfg.OP_TEMP, step=1000.0, seed=7, sensor_std=cfg.SENSOR_STD, filter_type='ekf'):
    stream = simulate_sensor_stream(stress, fillet_r, temp_delta, step, seed, sensor_std)
    twin = BladeDigitalTwin(growth_model, stress, fillet_r, temp_delta, sensor_std)
    rows = []
    for k, n in enumerate(stream["cycles"]):
        rows.append(twin.ingest(n, stream["strain"][k], stream["freq"][k]))
        if stream["true_a"][k] >= cfg.A_CRIT:
            break
    m = len(rows)
    out = {
        "cycles": stream["cycles"][:m],
        "true_a": stream["true_a"][:m], "true_c": stream["true_c"][:m],
        "ekf_a": np.array([r["a_mm"] for r in rows]), "ekf_c": np.array([r["c_mm"] for r in rows]),
        "std_a": np.array([r["std_a_mm"] for r in rows]),
        "rul_est": np.array([r["rul_cycles"] for r in rows]),
        "status": [r["status"] for r in rows],
        "life": stream["life"],
    }
    out["rul_true"] = np.maximum(stream["life"] - out["cycles"], 0.0)
    out["naive_a"] = np.array([float(ph.naive_depth_from_strain(s, stress))
                               for s in stream["strain"][:m]])
    out["twin"] = twin
    return out
