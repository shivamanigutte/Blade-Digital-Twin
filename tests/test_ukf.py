import numpy as np
from bladetwin.digital_twin import analytic_growth_model
from bladetwin.twin import simulate_twin


def test_ukf_tracks_crack_and_reduces_noise():
    out = simulate_twin(analytic_growth_model, seed=7, filter_type="ukf")
    est_key = next(k for k in out.keys() if "a" in k and k not in ("true_a", "naive_a", "status"))
    ukf_rmse = float(np.sqrt(np.mean((out[est_key] - out["true_a"]) ** 2)))
    naive_rmse = float(np.sqrt(np.mean((out["naive_a"] - out["true_a"]) ** 2)))
    assert ukf_rmse < naive_rmse
    assert out["status"][-1] == "CRITICAL"
