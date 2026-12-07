"""
Physics-informed neural network (TensorFlow / Keras) for 3D semi-elliptical
crack growth.

Inputs : [N_cycles, nominal_stress, fillet_radius, temp_delta]
Outputs: [crack_depth_a, surface_half_length_c]   (mm)

What the loss is made of:
  * data loss      - match the (synthetic) FEA-style ground truth for a and c
  * physics loss   - da/dN and dc/dN from autodiff must match the coupled Paris
                     law, evaluated at labelled points AND at extra unlabelled
                     "collocation" points
Design choices that fix problems in the first version:
  * inputs are normalised inside the model (raw cycle counts of ~1e4 pushed the
    tanh units straight into saturation)
  * the initial condition a(0)=a0, c(0)=c0 is built into the output layer, so
    there is no initial-condition loss to balance
  * physics residuals are scaled to O(1); otherwise 1e-4 mm/cycle squared is
    invisible next to the data loss
  * the physics uses the same stress-intensity function and units as the data
    generator (see physics.py), so the two terms agree instead of competing
"""
from __future__ import annotations

import numpy as np
import tensorflow as tf

from . import config as cfg

# Normalisation constants: map each input range to roughly [-1, 1]
_IN_MEAN = np.array([cfg.N_MAX / 2, np.mean(cfg.STRESS_RANGE),
                     np.mean(cfg.FILLET_RANGE), np.mean(cfg.TEMP_RANGE)], dtype=np.float32)
_IN_SCALE = np.array([cfg.N_MAX / 2, np.ptp(cfg.STRESS_RANGE) / 2,
                      np.ptp(cfg.FILLET_RANGE) / 2, np.ptp(cfg.TEMP_RANGE) / 2], dtype=np.float32)
_OUT_SCALE = 5.0   # mm, rough size of the crack growth we expect to learn


class Coupled3DFracturePINN(tf.keras.Model):
    def __init__(self, hidden_units=64, depth=3, **kwargs):
        super().__init__(**kwargs)
        self.hidden = [tf.keras.layers.Dense(hidden_units, activation="tanh")
                       for _ in range(depth)]
        self.out_layer = tf.keras.layers.Dense(2)

    def call(self, inputs):
        inputs = tf.cast(inputs, tf.float32)
        x = (inputs - _IN_MEAN) / _IN_SCALE
        for layer in self.hidden:
            x = layer(x)
        raw = tf.nn.softplus(self.out_layer(x))          # strictly positive
        n_hat = inputs[:, 0:1] / cfg.N_MAX               # 0 at N=0 -> a(0)=a0 exactly
        a = cfg.A0 + n_hat * _OUT_SCALE * raw[:, 0:1]
        c = cfg.C0 + n_hat * _OUT_SCALE * raw[:, 1:2]
        return tf.concat([a, c], axis=1)


def stress_intensity_tf(a, c, stress, fillet_r):
    """TensorFlow twin of physics.stress_intensity (kept in sync by a unit test)."""
    a = tf.maximum(a, 1e-5)
    c = tf.maximum(c, 1e-5)
    ratio = tf.minimum(a / c, 1.0)
    q = 1.0 + 1.464 * tf.pow(ratio, 1.65)
    kt = 1.0 + 2.0 * tf.sqrt(a / tf.maximum(fillet_r, 0.5))
    local = stress * kt
    f_a = 1.12 / tf.sqrt(q)
    f_c = f_a * tf.sqrt(ratio) * 1.1
    root = tf.sqrt(np.float32(np.pi) * a) * np.float32(1.0 / np.sqrt(1000.0))
    return f_a * local * root, f_c * local * root


def physics_loss(model, n, stress, fillet_r, temp):
    """Mean squared Paris-law residual, scaled so a perfect fit gives ~0 and typical errors ~1."""
    with tf.GradientTape(persistent=True) as inner:
        inner.watch(n)
        out = model(tf.concat([n, stress, fillet_r, temp], axis=1))
        a, c = out[:, 0:1], out[:, 1:2]
    da_dn = inner.gradient(a, n)
    dc_dn = inner.gradient(c, n)
    del inner

    k_a, k_c = stress_intensity_tf(a, c, stress, fillet_r)
    c_eff = cfg.C_PARIS * tf.exp(cfg.BETA_T * (temp - cfg.T_REF))
    # (rate error in mm/cycle) * N_MAX = error in mm accumulated over a full range
    res_a = (da_dn - c_eff * tf.pow(k_a, cfg.PARIS_M)) * cfg.N_MAX / _OUT_SCALE
    res_c = (dc_dn - c_eff * tf.pow(k_c, cfg.PARIS_M)) * cfg.N_MAX / _OUT_SCALE
    return tf.reduce_mean(tf.square(res_a) + tf.square(res_c))


@tf.function
def train_step(model, optimizer, data, colloc, physics_weight):
    """One full-batch optimisation step. `data` and `colloc` are dicts of (n, 1) tensors."""
    with tf.GradientTape() as tape:
        pred = model(tf.concat([data["N"], data["stress"], data["fillet"], data["temp"]], axis=1))
        data_loss = tf.reduce_mean(
            tf.square((data["a"] - pred[:, 0:1]) / _OUT_SCALE)
            + tf.square((data["c"] - pred[:, 1:2]) / _OUT_SCALE))
        # physics is enforced at labelled points and at the extra collocation points
        n_all = tf.concat([data["N"], colloc["N"]], axis=0)
        s_all = tf.concat([data["stress"], colloc["stress"]], axis=0)
        f_all = tf.concat([data["fillet"], colloc["fillet"]], axis=0)
        t_all = tf.concat([data["temp"], colloc["temp"]], axis=0)
        phys_loss = physics_loss(model, n_all, s_all, f_all, t_all)
        total = data_loss + physics_weight * phys_loss
    grads = tape.gradient(total, model.trainable_variables)
    optimizer.apply_gradients(zip(grads, model.trainable_variables))
    return total, data_loss, phys_loss


def to_tensors(block):
    return {k: tf.constant(v, dtype=tf.float32) for k, v in block.items()}


def train_pinn(dataset, epochs=3000, learning_rate=2e-3, hidden_units=64,
               physics_weight=0.05, seed=0, log_every=500, log=print):
    """Train the PINN on `dataset` (from physics.generate_dataset). Returns (model, history)."""
    tf.keras.utils.set_random_seed(seed)
    model = Coupled3DFracturePINN(hidden_units=hidden_units)
    model(tf.zeros((1, 4)))                                # build the weights
    schedule = tf.keras.optimizers.schedules.ExponentialDecay(
        learning_rate, decay_steps=max(epochs // 5, 1), decay_rate=0.5)
    optimizer = tf.keras.optimizers.Adam(schedule)
    data, colloc = to_tensors(dataset["data"]), to_tensors(dataset["colloc"])
    w = tf.constant(physics_weight, dtype=tf.float32)
    history = []
    for epoch in range(1, epochs + 1):
        total, d_loss, p_loss = train_step(model, optimizer, data, colloc, w)
        history.append((float(total), float(d_loss), float(p_loss)))
        if log_every and epoch % log_every == 0:
            log(f"  epoch {epoch:05d} | total {float(total):.5f} | "
                f"data {float(d_loss):.6f} | physics {float(p_loss):.6f}")
    return model, history


def evaluate(model, block):
    """Mean absolute error (mm) of a and c on a labelled block (e.g. a validation set)."""
    inp = np.concatenate([block["N"], block["stress"], block["fillet"], block["temp"]], axis=1)
    pred = model(tf.constant(inp, dtype=tf.float32)).numpy()
    return {"mae_a": float(np.mean(np.abs(pred[:, 0:1] - block["a"]))),
            "mae_c": float(np.mean(np.abs(pred[:, 1:2] - block["c"])))}


def make_growth_model(model):
    """Wrap a trained PINN as the callable the EKF expects: (N, stress, fillet, temp) -> (a, c)."""
    def growth(n, stress, fillet_r, temp_delta):
        x = tf.constant([[n, stress, fillet_r, temp_delta]], dtype=tf.float32)
        a, c = model(x).numpy()[0]
        return float(a), float(c)
    return growth


def save_weights(model, path):
    model.save_weights(path)


def load_pinn(path, hidden_units=64):
    model = Coupled3DFracturePINN(hidden_units=hidden_units)
    model(tf.zeros((1, 4)))
    model.load_weights(path)
    return model
