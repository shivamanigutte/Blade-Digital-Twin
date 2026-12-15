"""
The digital twin itself: a stateful object that mirrors one physical blade.

Feed it sensor readings as they arrive (`ingest`) and it keeps a running
estimate of the hidden crack state, how sure it is, and how many cycles remain
before the crack reaches the critical depth. It can be saved and reloaded so
the twin survives restarts, and it works on a live stream or a recorded CSV.

    twin = BladeDigitalTwin(stress=245, fillet_r=3.5, temp_delta=500)
    reading = twin.ingest(cycles=12000, strain=1.31, freq=0.21)
    print(reading["a_mm"], reading["rul_cycles"], reading["status"])
"""
from __future__ import annotations

import json

import numpy as np

from . import config as cfg
from . import physics as ph
from .ekf import CrackStateEKF, CrackStateUKF


def analytic_growth_model(n, stress, fillet_r, temp_delta):
    """Reference growth model: integrate the Paris law directly (no neural net)."""
    n = float(n)
    if n <= 0.0:
        return cfg.A0, cfg.C0
    grid = np.linspace(0.0, n, max(int(n // 50), 2) + 1)
    traj = ph.integrate_growth([stress], [fillet_r], [temp_delta], grid)
    return float(traj[-1, 0, 0]), float(traj[-1, 0, 1])


def status_from_rul(rul, a):
    if a >= cfg.A_CRIT or rul <= cfg.RUL_CRITICAL:
        return "CRITICAL"
    if rul <= cfg.RUL_WARNING:
        return "WARNING"
    return "OK"


class BladeDigitalTwin:
    def __init__(self, growth_model=analytic_growth_model, stress=cfg.OP_STRESS,
                 fillet_r=cfg.OP_FILLET, temp_delta=cfg.OP_TEMP, sensor_std=cfg.SENSOR_STD, filter_type='ekf'):
        self.growth_model = growth_model
        self.stress, self.fillet_r, self.temp_delta = stress, fillet_r, temp_delta
        self.ekf = CrackStateUKF(sensor_std=sensor_std) if str(filter_type).lower() == 'ukf' else CrackStateEKF(sensor_std=sensor_std)
        self.last_n = 0.0
        self.history = []

    def ingest(self, cycles, strain, freq):
        """Absorb one sensor reading taken at `cycles` and return the updated twin state."""
        cycles = float(cycles)
        if cycles > self.last_n:
            self.ekf.predict(self.growth_model, self.last_n, cycles,
                             self.stress, self.fillet_r, self.temp_delta)
        est = self.ekf.update(np.array([[strain], [freq]], dtype=float), self.stress)
        self.last_n = max(self.last_n, cycles)
        a, c = float(est[0, 0]), float(est[1, 0])
        rul = ph.remaining_life(a, c, self.stress, self.fillet_r, self.temp_delta)
        record = {"cycles": cycles, "a_mm": a, "c_mm": c,
                  "std_a_mm": float(np.sqrt(self.ekf.P[0, 0])),
                  "rul_cycles": float(rul), "status": status_from_rul(rul, a)}
        self.history.append(record)
        return record

    def ingest_many(self, cycles, strain, freq):
        return [self.ingest(n, s, f) for n, s, f in zip(cycles, strain, freq)]

    # -- persistence --------------------------------------------------------
    def save_state(self, path):
        state = {"x": self.ekf.x.tolist(), "P": self.ekf.P.tolist(), "last_n": self.last_n,
                 "operating_point": [self.stress, self.fillet_r, self.temp_delta],
                 "history": self.history}
        with open(path, "w") as f:
            json.dump(state, f, indent=2)

    def load_state(self, path):
        with open(path) as f:
            state = json.load(f)
        self.ekf.x = np.array(state["x"], dtype=float)
        self.ekf.P = np.array(state["P"], dtype=float)
        self.last_n = state["last_n"]
        self.stress, self.fillet_r, self.temp_delta = state["operating_point"]
        self.history = state["history"]
        return self


def simulate_sensor_stream(stress=cfg.OP_STRESS, fillet_r=cfg.OP_FILLET, temp_delta=cfg.OP_TEMP,
                           step=1000.0, seed=7, sensor_std=cfg.SENSOR_STD):
    """Fake 'real blade': true crack growth plus noisy strain and frequency readings."""
    rng = np.random.default_rng(seed)
    life = float(ph.life_to_failure([stress], [fillet_r], [temp_delta])[0])
    cycles = np.arange(0.0, life * 1.02 + step, step)
    fine = np.arange(0.0, cycles[-1] + 1.0, step / 10.0)
    truth = ph.integrate_growth([stress], [fillet_r], [temp_delta], fine)[::10, 0, :][: len(cycles)]
    cycles = cycles[: len(truth)]
    strain, freq = ph.sensor_model(truth[:, 0], truth[:, 1], stress)
    noise = rng.normal(0.0, sensor_std, size=(len(cycles), 2))
    return {"cycles": cycles, "strain": strain + noise[:, 0], "freq": freq + noise[:, 1],
            "true_a": truth[:, 0], "true_c": truth[:, 1], "life": life}
