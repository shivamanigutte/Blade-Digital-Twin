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


class CrackStateUKF:
    """Merwe-scaled Unscented Kalman Filter (UKF) for nonlinear crack-state estimation."""

    def __init__(self, x0=None, P0=None, Q=None, R=None, alpha=0.1, beta=2.0, kappa=0.0):
        self.x = np.array([cfg.A0, cfg.C0] if x0 is None else x0, dtype=float)
        self.P = np.diag([1e-4, 1e-4]) if P0 is None else np.array(P0, dtype=float)
        self.Q = np.diag([2e-6, 4e-6]) if Q is None else np.array(Q, dtype=float)
        self.R = np.diag(np.square(cfg.SENSOR_STD)) if R is None else np.array(R, dtype=float)
        self.n_dim = 2
        self.lam = alpha ** 2 * (self.n_dim + kappa) - self.n_dim
        self.Wm = np.full(2 * self.n_dim + 1, 0.5 / (self.n_dim + self.lam))
        self.Wc = np.full(2 * self.n_dim + 1, 0.5 / (self.n_dim + self.lam))
        self.Wm[0] = self.lam / (self.n_dim + self.lam)
        self.Wc[0] = self.Wm[0] + (1.0 - alpha ** 2 + beta)

    def _sigma_points(self, mean, cov):
        cov_reg = cov + 1e-12 * np.eye(self.n_dim)
        sqrt_P = np.linalg.cholesky((self.n_dim + self.lam) * cov_reg)
        sigmas = np.zeros((2 * self.n_dim + 1, self.n_dim), dtype=float)
        sigmas[0] = mean
        for i in range(self.n_dim):
            sigmas[i + 1] = mean + sqrt_P[:, i]
            sigmas[self.n_dim + i + 1] = mean - sqrt_P[:, i]
        return sigmas

    @staticmethod
    def _observation_model(state, nominal_stress):
        strain, freq = ph.sensor_model(float(state[0]), float(state[1]), nominal_stress)
        return np.array([float(strain), float(freq)], dtype=float)

    def predict(self, growth_model, n_prev, n_next, stress, fillet_r, temp_delta):
        a0, c0 = growth_model(n_prev, stress, fillet_r, temp_delta)
        a1, c1 = growth_model(n_next, stress, fillet_r, temp_delta)
        da = max(float(a1 - a0), 0.0)
        dc = max(float(c1 - c0), 0.0)

        sigmas = self._sigma_points(self.x, self.P)
        sigmas_f = np.zeros_like(sigmas)
        for i, s in enumerate(sigmas):
            scale_a = (max(s[0], 1e-4) / max(self.x[0], 1e-4)) ** 1.15
            scale_c = (max(s[1], 1e-4) / max(self.x[1], 1e-4)) ** 1.15
            sigmas_f[i, 0] = max(s[0] + da * scale_a, 1e-4)
            sigmas_f[i, 1] = max(s[1] + dc * scale_c, 1e-4)

        x_pred = np.sum(self.Wm[:, None] * sigmas_f, axis=0)
        P_pred = self.Q.copy()
        for i in range(len(sigmas_f)):
            diff = sigmas_f[i] - x_pred
            P_pred += self.Wc[i] * np.outer(diff, diff)

        self.x = x_pred
        self.P = P_pred
        return self.x.copy()

    def update(self, z_measured, nominal_stress):
        sigmas = self._sigma_points(self.x, self.P)
        Z_sig = np.array([self._observation_model(s, nominal_stress) for s in sigmas])
        z_pred = np.sum(self.Wm[:, None] * Z_sig, axis=0)

        S = self.R.copy()
        Pxz = np.zeros((self.n_dim, 2), dtype=float)
        for i in range(len(sigmas)):
            dz = Z_sig[i] - z_pred
            dx = sigmas[i] - self.x
            S += self.Wc[i] * np.outer(dz, dz)
            Pxz += self.Wc[i] * np.outer(dx, dz)

        K = Pxz @ np.linalg.inv(S)
        y = np.asarray(z_measured, dtype=float) - z_pred
        self.x = self.x + K @ y
        self.x[0] = max(self.x[0], 1e-4)
        self.x[1] = max(self.x[1], 1e-4)
        self.P = self.P - K @ S @ K.T
        return self.x.copy()
