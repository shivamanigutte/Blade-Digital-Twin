"""
Extended Kalman Filter that tracks the hidden crack state x = [a, c] (mm).

How the pieces fit together:
  * Prediction: advance the state with a growth model. In the full pipeline
    that model is the trained PINN (it returns the crack size at a given cycle
    count), so the PINN supplies the *mean* growth over each interval.
  * The Jacobian F of the transition is not "identity plus a fudge factor":
    it comes from the Paris-law rates, so the filter knows that a bigger
    crack grows faster and its uncertainty inflates accordingly.
  * Update: correct the state with two noisy synthetic sensors (strain and
    frequency shift) using the standard EKF equations with a Joseph-form
    covariance update, which stays symmetric and positive definite.

The growth model is any callable `(N, stress, fillet, temp) -> (a, c)`, so you
can plug in the PINN, or the analytic integrator for tests.
"""
from __future__ import annotations

import numpy as np

from . import config as cfg
from . import physics as ph


class CrackStateEKF:
    def __init__(self, initial_a=cfg.A0, initial_c=cfg.C0, process_std=0.01,
                 sensor_std=cfg.SENSOR_STD, initial_std=0.15):
        self.x = np.array([[initial_a], [initial_c]], dtype=np.float64)
        self.P = np.eye(2) * initial_std ** 2
        self.Q = np.eye(2) * process_std ** 2                  # model uncertainty per step
        self.R = np.diag(np.square(np.asarray(sensor_std, dtype=float)))  # variances, not std devs

    # ------------------------------------------------------------------
    def _transition_jacobian(self, stress, fillet_r, temp_delta, delta_n, eps=1e-4):
        """F = I + dN * d(rate)/d(state), by finite differences on the Paris rates."""
        a, c = self.x[0, 0], self.x[1, 0]
        base = np.array(ph.growth_rates(a, c, stress, fillet_r, temp_delta), dtype=float)
        jac = np.zeros((2, 2))
        for i, (da, dc) in enumerate(((eps, 0.0), (0.0, eps))):
            pert = np.array(ph.growth_rates(a + da, c + dc, stress, fillet_r, temp_delta),
                            dtype=float)
            jac[:, i] = (pert - base) / eps
        return np.eye(2) + delta_n * jac

    def predict(self, growth_model, n_prev, n_next, stress, fillet_r, temp_delta):
        """Advance the estimate from cycle `n_prev` to `n_next`."""
        a0, c0 = growth_model(n_prev, stress, fillet_r, temp_delta)
        a1, c1 = growth_model(n_next, stress, fillet_r, temp_delta)
        # Growth never reverses a crack; clamp tiny negative increments from the network
        self.x[0, 0] += max(a1 - a0, 0.0)
        self.x[1, 0] += max(c1 - c0, 0.0)
        f = self._transition_jacobian(stress, fillet_r, temp_delta, n_next - n_prev)
        self.P = f @ self.P @ f.T + self.Q
        return self.x.copy()

    # ------------------------------------------------------------------
    def observation_model(self, state, nominal_stress):
        a, c = float(state[0, 0]), float(state[1, 0])
        strain, freq = ph.sensor_model(a, c, nominal_stress)
        return np.array([[strain], [freq]], dtype=np.float64)

    def _obs_jacobian(self, nominal_stress, eps=1e-5):
        h0 = self.observation_model(self.x, nominal_stress)
        jac = np.zeros((2, 2))
        for i in range(2):
            pert = self.x.copy()
            pert[i, 0] += eps
            jac[:, i:i + 1] = (self.observation_model(pert, nominal_stress) - h0) / eps
        return jac, h0

    def update(self, z_measured, nominal_stress):
        h, h0 = self._obs_jacobian(nominal_stress)
        innovation = z_measured - h0
        s = h @ self.P @ h.T + self.R
        k = self.P @ h.T @ np.linalg.inv(s)
        self.x = self.x + k @ innovation
        # keep the estimate physical
        self.x[0, 0] = max(self.x[0, 0], 1e-3)
        self.x[1, 0] = max(self.x[1, 0], 1e-3)
        ikh = np.eye(2) - k @ h
        self.P = ikh @ self.P @ ikh.T + k @ self.R @ k.T      # Joseph form
        return self.x.copy()
