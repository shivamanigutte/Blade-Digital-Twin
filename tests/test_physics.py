import numpy as np

from bladetwin import config as cfg
from bladetwin import physics as ph


def test_growth_is_positive_and_increases_with_stress():
    low = ph.growth_rates(2.0, 4.0, 200.0, 3.5, 450.0)[0]
    high = ph.growth_rates(2.0, 4.0, 280.0, 3.5, 450.0)[0]
    assert 0 < low < high


def test_hotter_and_sharper_fillet_shorten_life():
    base, hot, sharp = ph.life_to_failure([245, 245, 245], [3.5, 3.5, 2.5], [500, 600, 500])
    assert hot < base and sharp < base


def test_nominal_life_matches_calibration():
    life = ph.life_to_failure([cfg.OP_STRESS], [cfg.OP_FILLET], [cfg.OP_TEMP])[0]
    assert 38_000 < life < 42_000


def test_dataset_is_consistent_with_the_physics():
    ds = ph.generate_dataset(num_samples=30, num_collocation=10, seed=1)
    d = ds["data"]
    assert d["N"].shape == (30, 1) and ds["colloc"]["N"].shape == (10, 1)
    assert np.all(d["a"] >= cfg.A0 - 1e-6) and np.all(d["a"] < cfg.A_CRIT)
    # re-integrate one sample independently and compare
    j = 3
    grid = np.linspace(0.0, float(d["N"][j, 0]), 400)
    traj = ph.integrate_growth(d["stress"][j], d["fillet"][j], d["temp"][j], grid)
    assert abs(traj[-1, 0, 0] - d["a"][j, 0]) < 0.02


def test_remaining_life_agrees_with_integration():
    stress, fillet, temp = 245.0, 3.5, 500.0
    full = ph.life_to_failure([stress], [fillet], [temp])[0]
    rul = ph.remaining_life(cfg.A0, cfg.C0, stress, fillet, temp)
    assert abs(rul - full) / full < 0.02


def test_naive_inversion_roundtrip():
    strain, _ = ph.sensor_model(3.0, 6.0, 245.0)
    assert abs(ph.naive_depth_from_strain(strain, 245.0) - 3.0) < 0.01
