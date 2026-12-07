import numpy as np

from bladetwin import calibration as cal


def test_fit_recovers_known_constants():
    rng = np.random.default_rng(1)
    dk = np.logspace(np.log10(8), np.log10(40), 200)
    dadn = 2.5e-9 * dk ** 3.3 * 10 ** rng.normal(0, 0.05, dk.size)
    fit = cal.paris_fit(dk, dadn)
    assert abs(fit["m"] - 3.3) < 0.1 and fit["r2"] > 0.97
    assert fit["m_ci95"][0] < 3.3 < fit["m_ci95"][1]
    assert cal.holdout_validation(dk, dadn)["typical_factor_error"] < 1.3


def test_unit_conversion():
    dk, dadn = cal.convert_units([10.0], [1e-8], "MPa.sqrt(m)", "m/cycle")
    assert np.isclose(dadn[0], 1e-5)
    dk2, _ = cal.convert_units([1000.0], [1.0], "MPa.sqrt(mm)", "mm/cycle")
    assert np.isclose(dk2[0], 1000.0 / np.sqrt(1000.0))


def test_a_n_curve_roundtrip():
    c_true, m_true, y, ds = 3e-9, 3.0, 1.12, 80.0
    a, n, ns, as_ = 9.0, 0.0, [0.0], [9.0]
    for _ in range(3000):
        dk = y * ds * np.sqrt(np.pi * a / 1000.0)
        a += c_true * dk ** m_true * 100.0
        n += 100.0
        ns.append(n); as_.append(a)
    dk, dadn = cal.dk_dadn_from_a_n(ns, as_, ds, y)
    fit = cal.paris_fit(dk, dadn)
    assert abs(fit["m"] - m_true) < 0.1 and abs(np.log10(fit["C"] / c_true)) < 0.1


def test_table_loader_autodetects_columns(tmp_path):
    p = tmp_path / "t.csv"
    p.write_text("DeltaK;da/dN\n10;1e-6\n20;8e-6\n30;2.7e-5\n")
    dk, dadn = cal.load_growth_table(str(p), dadn_unit="mm/cycle")
    assert list(dk) == [10, 20, 30] and np.allclose(dadn, [1e-6, 8e-6, 2.7e-5])
