"""
Calibrate the Paris-law constants from public crack-growth data.

Two kinds of data are supported:
  * a da/dN vs delta-K table (what most papers and benchmarks publish)
  * a crack-length vs cycles curve a(N), plus the stress range (Virkler-style tests),
    which we convert to da/dN and delta-K first

The fit is a straight line on log-log axes (log da/dN = log C + m log dK) over
the Paris regime, with a bootstrap confidence interval and a hold-out check.
Internal units are the project's: dK in MPa*sqrt(m), da/dN in mm/cycle.
"""
from __future__ import annotations

import json

import numpy as np

from . import config as cfg

_DK_UNITS = {"mpa.sqrt(m)": 1.0, "mpa.sqrt(mm)": 1.0 / np.sqrt(1000.0), "ksi.sqrt(in)": 1.0989}
_DADN_UNITS = {"mm/cycle": 1.0, "m/cycle": 1000.0, "in/cycle": 25.4, "um/cycle": 1e-3}


def convert_units(dk, dadn, dk_unit="MPa.sqrt(m)", dadn_unit="mm/cycle"):
    dk = np.asarray(dk, dtype=float) * _DK_UNITS[dk_unit.lower()]
    dadn = np.asarray(dadn, dtype=float) * _DADN_UNITS[dadn_unit.lower()]
    return dk, dadn


def load_growth_table(path, dk_col=None, dadn_col=None, dk_unit="MPa.sqrt(m)", dadn_unit="mm/cycle"):
    """Read a CSV/TXT table. Columns are auto-detected from their names if not given."""
    import pandas as pd
    df = pd.read_csv(path, sep=None, engine="python")

    def pick(cands):
        for col in df.columns:
            name = str(col).lower().replace(" ", "")
            if any(c in name for c in cands):
                return col
        return None

    dk_col = dk_col or pick(("deltak", "dk", "δk", "sifrange"))
    dadn_col = dadn_col or pick(("da/dn", "dadn", "growthrate", "rate"))
    if dk_col is None or dadn_col is None:
        raise ValueError(f"Could not find the dK / da/dN columns in {list(df.columns)}; "
                         "pass --dk-col and --dadn-col")
    d = df[[dk_col, dadn_col]].apply(pd.to_numeric, errors="coerce").dropna()
    d = d[(d.iloc[:, 0] > 0) & (d.iloc[:, 1] > 0)]
    return convert_units(d.iloc[:, 0].values, d.iloc[:, 1].values, dk_unit, dadn_unit)


def dk_dadn_from_a_n(cycles, a_mm, stress_range, geometry_factor=1.12, window=5):
    """
    Turn a measured a(N) curve into (delta-K, da/dN) points.
    da/dN is a secant slope over `window` samples (less noisy than point-to-point);
    delta-K = Y * stress_range * sqrt(pi * a) at the window mid-point.
    """
    n, a = np.asarray(cycles, float), np.asarray(a_mm, float)
    i0, i1 = np.arange(0, len(n) - window), np.arange(window, len(n))
    dadn = (a[i1] - a[i0]) / (n[i1] - n[i0])
    a_mid = 0.5 * (a[i0] + a[i1]) / 1000.0
    dk = geometry_factor * stress_range * np.sqrt(np.pi * a_mid)
    ok = dadn > 0
    return dk[ok], dadn[ok]


def paris_fit(dk, dadn, dk_range=None, n_boot=500, seed=0):
    """Least-squares Paris fit. Returns dict with C, m, r2, n, and 95% bootstrap CIs."""
    dk, dadn = np.asarray(dk, float), np.asarray(dadn, float)
    if dk_range is not None:
        keep = (dk >= dk_range[0]) & (dk <= dk_range[1])
        dk, dadn = dk[keep], dadn[keep]
    if len(dk) < 5:
        raise ValueError("Need at least 5 points in the Paris regime to fit")
    x, y = np.log10(dk), np.log10(dadn)
    m, logc = np.polyfit(x, y, 1)
    resid = y - (m * x + logc)
    r2 = 1.0 - resid.var() / y.var()
    rng = np.random.default_rng(seed)
    ms, cs = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, len(x), len(x))
        if np.ptp(x[idx]) == 0:
            continue
        mb, lb = np.polyfit(x[idx], y[idx], 1)
        ms.append(mb); cs.append(lb)
    return {"m": float(m), "C": float(10 ** logc), "r2": float(r2), "n_points": int(len(x)),
            "m_ci95": [float(np.percentile(ms, 2.5)), float(np.percentile(ms, 97.5))],
            "log10C_ci95": [float(np.percentile(cs, 2.5)), float(np.percentile(cs, 97.5))],
            "scatter_factor": float(10 ** resid.std())}


def holdout_validation(dk, dadn, frac=0.3, seed=0):
    """Fit on a random (1-frac) of the points and report the error on the rest."""
    dk, dadn = np.asarray(dk, float), np.asarray(dadn, float)
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(dk))
    cut = int(len(dk) * (1 - frac))
    tr, te = idx[:cut], idx[cut:]
    fit = paris_fit(dk[tr], dadn[tr], n_boot=50)
    pred = fit["C"] * dk[te] ** fit["m"]
    log_err = np.log10(pred) - np.log10(dadn[te])
    return {"holdout_points": int(len(te)),
            "rmse_log10": float(np.sqrt(np.mean(log_err ** 2))),
            "typical_factor_error": float(10 ** np.sqrt(np.mean(log_err ** 2)))}


def save_calibration(fit, path, source, material, notes=""):
    out = dict(fit, source=source, material=material, notes=notes,
               units={"dK": "MPa*sqrt(m)", "da/dN": "mm/cycle"})
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    return out


def apply_calibration(path):
    """Overwrite the Paris constants in config from a saved calibration (this process only)."""
    with open(path) as f:
        cal = json.load(f)
    cfg.C_PARIS = cal["C"]
    cfg.PARIS_M = cal["m"]
    return cal
