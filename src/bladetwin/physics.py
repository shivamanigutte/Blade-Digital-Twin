"""
Pure-NumPy crack-growth physics.

This module is the "ground truth" side of the project. The PINN, the Kalman
filter and the synthetic dataset all lean on the same functions here, which is
what keeps them consistent with each other (an earlier version of this code
generated training data from one formula and enforced a *different* growth law
as the physics loss, so the two fought each other).

Nothing in here needs TensorFlow, so it is quick to test and easy to reuse.
"""
from __future__ import annotations

import numpy as np

from . import config as cfg

_MM_TO_M_SQRT = 1.0 / np.sqrt(1000.0)   # MPa*sqrt(mm) -> MPa*sqrt(m)


# --------------------------------------------------------------------------
# Stress intensity factors (simplified Newman-Raju)
# --------------------------------------------------------------------------
def stress_intensity(a, c, stress, fillet_r):
    """
    Stress intensity factors at the deepest point (K_a) and at the surface
    point (K_c) of a semi-elliptical surface crack, in MPa*sqrt(m).

    This is a deliberately simplified Newman-Raju style estimate:
      * the elliptic integral is approximated by Q = 1 + 1.464 (a/c)^1.65
        (valid for a/c <= 1, so the ratio is capped at 1),
      * the notch effect of the root fillet is a rough Kt = 1 + 2*sqrt(a/r),
      * finite-thickness corrections are ignored.
    Good enough for a portfolio-scale digital twin, not for certification.
    """
    a = np.maximum(np.asarray(a, dtype=float), 1e-5)
    c = np.maximum(np.asarray(c, dtype=float), 1e-5)
    ratio = np.minimum(a / c, 1.0)
    q = 1.0 + 1.464 * ratio ** 1.65
    kt = 1.0 + 2.0 * np.sqrt(a / np.maximum(fillet_r, 0.5))
    local_stress = stress * kt
    f_a = 1.12 / np.sqrt(q)
    f_c = f_a * np.sqrt(ratio) * 1.1
    root = np.sqrt(np.pi * a)
    k_a = f_a * local_stress * root * _MM_TO_M_SQRT
    k_c = f_c * local_stress * root * _MM_TO_M_SQRT
    return k_a, k_c


def paris_constant(temp_delta, c_paris=None):
    """Temperature-adjusted Paris coefficient C(T)."""
    c_paris = cfg.C_PARIS if c_paris is None else c_paris
    return c_paris * np.exp(cfg.BETA_T * (np.asarray(temp_delta, dtype=float) - cfg.T_REF))


def growth_rates(a, c, stress, fillet_r, temp_delta, m=None, c_paris=None):
    """Coupled Paris law: returns (da/dN, dc/dN) in mm/cycle."""
    m = cfg.PARIS_M if m is None else m
    k_a, k_c = stress_intensity(a, c, stress, fillet_r)
    c_eff = paris_constant(temp_delta, c_paris)
    return c_eff * k_a ** m, c_eff * k_c ** m


# --------------------------------------------------------------------------
# Integration of the growth law
# --------------------------------------------------------------------------
def integrate_growth(stress, fillet_r, temp_delta, n_grid, a0=cfg.A0, c0=cfg.C0,
                     a_cap=3.0 * cfg.A_CRIT):
    """
    Integrate the coupled Paris law with RK4 for a batch of operating points.

    Parameters are array-likes of the same length S (one entry per sample).
    `n_grid` is a 1-D increasing array of cycle counts starting at 0.
    Returns an array of shape (len(n_grid), S, 2) holding [a, c] at each N.
    Crack sizes are clipped at `a_cap` so runaway growth past failure cannot
    produce infinities.
    """
    stress, fillet_r, temp_delta = (np.atleast_1d(np.asarray(x, dtype=float))
                                    for x in (stress, fillet_r, temp_delta))
    n_grid = np.asarray(n_grid, dtype=float)
    s = stress.shape[0]
    state = np.stack([np.full(s, a0), np.full(s, c0)], axis=1)
    out = np.empty((len(n_grid), s, 2))
    out[0] = state

    def f(y):
        da, dc = growth_rates(y[:, 0], y[:, 1], stress, fillet_r, temp_delta)
        return np.stack([da, dc], axis=1)

    for i in range(1, len(n_grid)):
        h = n_grid[i] - n_grid[i - 1]
        k1 = f(state)
        k2 = f(state + 0.5 * h * k1)
        k3 = f(state + 0.5 * h * k2)
        k4 = f(state + h * k3)
        state = state + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        state = np.minimum(state, a_cap)
        out[i] = state
    return out


def life_to_failure(stress, fillet_r, temp_delta, a_crit=cfg.A_CRIT,
                    n_max=400_000.0, dn=250.0):
    """
    Cycles until crack depth reaches `a_crit`, for a batch of operating points.
    Returns inf where the crack has not reached it by `n_max`.
    """
    grid = np.arange(0.0, n_max + dn, dn)
    traj = integrate_growth(stress, fillet_r, temp_delta, grid)
    a = traj[:, :, 0]
    s = a.shape[1]
    life = np.full(s, np.inf)
    for j in range(s):
        hit = np.nonzero(a[:, j] >= a_crit)[0]
        if hit.size:
            i = hit[0]
            if i == 0:
                life[j] = 0.0
            else:
                frac = (a_crit - a[i - 1, j]) / (a[i, j] - a[i - 1, j])
                life[j] = grid[i - 1] + frac * dn
    return life


def remaining_life(a, c, stress, fillet_r, temp_delta, a_crit=cfg.A_CRIT,
                   max_cycles=2_000_000.0, max_da_step=0.02):
    """
    Remaining cycles until the crack depth hits `a_crit`, starting from the
    state (a, c). Scalar version with an adaptive step: each step grows the
    crack by at most `max_da_step` mm so the answer is stable near failure.
    Returns `max_cycles` if the crack is not predicted to reach it.
    """
    a, c = float(a), float(c)
    n = 0.0
    while a < a_crit and n < max_cycles:
        da, dc = growth_rates(a, c, stress, fillet_r, temp_delta)
        da, dc = float(da), float(dc)
        if da <= 0.0:
            return max_cycles
        step = min(max_da_step / da, 2000.0)
        # Heun (improved Euler) step: a bit more accurate than plain Euler
        a_mid, c_mid = a + da * step, c + dc * step
        da2, dc2 = growth_rates(a_mid, c_mid, stress, fillet_r, temp_delta)
        a += 0.5 * (da + float(da2)) * step
        c += 0.5 * (dc + float(dc2)) * step
        n += step
    return min(n, max_cycles)


# --------------------------------------------------------------------------
# Synthetic "FEA-like" dataset
# --------------------------------------------------------------------------
def generate_dataset(num_samples=400, num_collocation=800, seed=42):
    """
    Build the training data for the PINN.

    Ground truth comes from integrating the coupled Paris law, so the data
    and the physics residual are consistent by construction. Each sample is a
    random operating point (stress, fillet radius, temperature delta) observed
    at a random cycle count N *before* that point's failure life.

    Returns a dict of float32 arrays:
      data:  N, stress, fillet, temp, a, c            (num_samples, 1)
      colloc: N, stress, fillet, temp                 (num_collocation, 1)
    Collocation points carry no labels; the physics loss alone constrains them.
    """
    rng = np.random.default_rng(seed)

    def draw_conditions(n):
        stress = rng.uniform(*cfg.STRESS_RANGE, n)
        fillet = rng.uniform(*cfg.FILLET_RANGE, n)
        temp = rng.uniform(*cfg.TEMP_RANGE, n)
        life = life_to_failure(stress, fillet, temp)
        n_hi = np.minimum(cfg.N_MAX, 0.98 * life)
        cycles = rng.uniform(0.0, 1.0, n) * n_hi
        return stress, fillet, temp, cycles

    def col(x):
        return x.reshape(-1, 1).astype(np.float32)

    stress, fillet, temp, cycles = draw_conditions(num_samples)
    # Integrate each sample on a fine grid and interpolate at its own N
    grid = np.linspace(0.0, cfg.N_MAX, 241)
    traj = integrate_growth(stress, fillet, temp, grid)
    a = np.array([np.interp(cycles[j], grid, traj[:, j, 0]) for j in range(num_samples)])
    c = np.array([np.interp(cycles[j], grid, traj[:, j, 1]) for j in range(num_samples)])

    cs, cf, ct, cn = draw_conditions(num_collocation)
    return {
        "data": {"N": col(cycles), "stress": col(stress), "fillet": col(fillet),
                 "temp": col(temp), "a": col(a), "c": col(c)},
        "colloc": {"N": col(cn), "stress": col(cs), "fillet": col(cf), "temp": col(ct)},
    }


# --------------------------------------------------------------------------
# Synthetic sensor model (used by the Kalman filter)
# --------------------------------------------------------------------------
def sensor_model(a, c, nominal_stress):
    """
    h(x): maps hidden crack dimensions to two measurable quantities.
      1. strain-gauge reading near the root (dimensionless, grows with crack size)
      2. first-bending-mode frequency shift (arbitrary units, grows with a*c)
    These are illustrative surrogates. With real hardware you would calibrate
    them against FEA or bench data.
    """
    strain = (nominal_stress / 200.0) * (1.0 + 0.18 * np.power(a, 1.2) + 0.08 * c)
    freq = 0.05 * a * c
    return strain, freq


def naive_depth_from_strain(strain, nominal_stress):
    """
    What you'd get by trusting the strain gauge alone and guessing c = 2a.
    Used only as the "no filtering" baseline in plots.
    """
    grid = np.linspace(0.5, 12.0, 4000)
    s, _ = sensor_model(grid, 2.0 * grid, nominal_stress)
    return np.interp(strain, s, grid)
