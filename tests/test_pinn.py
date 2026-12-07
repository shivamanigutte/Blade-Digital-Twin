import numpy as np
import pytest

tf = pytest.importorskip("tensorflow")

from bladetwin import physics as ph          # noqa: E402
from bladetwin import pinn                   # noqa: E402


def test_tf_and_numpy_stress_intensity_agree():
    a = np.array([[1.0], [3.0], [5.5]], np.float32)
    c = np.array([[2.0], [4.0], [5.0]], np.float32)
    s = np.full_like(a, 240.0)
    r = np.full_like(a, 3.5)
    ka_tf, kc_tf = pinn.stress_intensity_tf(tf.constant(a), tf.constant(c), tf.constant(s), tf.constant(r))
    ka, kc = ph.stress_intensity(a, c, s, r)
    assert np.allclose(ka_tf.numpy(), ka, rtol=1e-4) and np.allclose(kc_tf.numpy(), kc, rtol=1e-4)


def test_initial_condition_is_exact():
    model = pinn.Coupled3DFracturePINN()
    out = model(tf.constant([[0.0, 240.0, 3.5, 450.0]])).numpy()[0]
    assert np.allclose(out, [1.0, 2.0])


def test_short_training_reduces_loss():
    ds = ph.generate_dataset(num_samples=64, num_collocation=64, seed=0)
    _, history = pinn.train_pinn(ds, epochs=150, log_every=0)
    assert history[-1][0] < history[0][0]
