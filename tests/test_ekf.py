import numpy as np

from bladetwin import twin


def _rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def test_filter_beats_raw_sensor_and_forecasts_rul():
    res = twin.simulate_twin(twin.analytic_growth_model, seed=3)
    assert _rmse(res["ekf_a"], res["true_a"]) < 0.5 * _rmse(res["naive_a"], res["true_a"])
    mid = len(res["cycles"]) // 2
    assert abs(res["rul_est"][mid] - res["rul_true"][mid]) < 0.1 * res["life"]


def test_covariance_stays_symmetric_positive_definite():
    from bladetwin.ekf import CrackStateEKF
    ekf = CrackStateEKF()
    for k in range(1, 15):
        ekf.predict(twin.analytic_growth_model, (k - 1) * 1000.0, k * 1000.0, 245.0, 3.5, 500.0)
        ekf.update(np.array([[1.3], [0.2]]), 245.0)
        assert np.allclose(ekf.P, ekf.P.T, atol=1e-12)
        assert np.all(np.linalg.eigvalsh(ekf.P) > 0)


def test_digital_twin_streaming_alerts_and_persistence(tmp_path):
    from bladetwin.digital_twin import BladeDigitalTwin, simulate_sensor_stream
    s = simulate_sensor_stream(seed=5)
    tw = BladeDigitalTwin()
    recs = tw.ingest_many(s["cycles"], s["strain"], s["freq"])
    assert recs[0]["status"] == "OK" and recs[-1]["status"] == "CRITICAL"
    assert any(r["status"] == "WARNING" for r in recs)
    path = tmp_path / "state.json"
    tw.save_state(str(path))
    tw2 = BladeDigitalTwin().load_state(str(path))
    assert abs(tw2.ekf.x[0, 0] - tw.ekf.x[0, 0]) < 1e-12 and tw2.last_n == tw.last_n
