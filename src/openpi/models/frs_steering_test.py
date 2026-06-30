"""Numerical tests for the Flow Reversal Steering (FRS) integration convention in `Pi0.sample_actions`.

These do not load the model; they replicate the exact Euler loops used in `pi0.py` against
controllable velocity fields. The point is to pin down the timestep convention -- the single most
error-prone part of FRS -- independently of the (heavy) transformer that produces the real velocity
field. openpi denoises from t=1 (noise) to t=0 (action) with `dt = -1/K`, so the FRS inversion must
run the *opposite* way (t: 0 -> 1) with a positive step.
"""

import numpy as np


def forward_denoise(noise, velocity, num_steps):
    """Replicates the denoising loop in `Pi0.sample_actions` (t: 1 -> 0, dt = -1/K)."""
    dt = -1.0 / num_steps
    x, t = noise, 1.0
    while t >= -dt / 2:  # robust to floating-point error, same as pi0.py
        x = x + dt * velocity(x, t)
        t = t + dt
    return x


def reverse_invert(reference, velocity, num_steps):
    """Replicates the FRS inversion loop added to `Pi0.sample_actions` (t: 0 -> 1, +h)."""
    h = 1.0 / num_steps
    x = reference
    for i in range(num_steps):
        t = i * h  # 0, h, ..., (K-1)h
        x = x + h * velocity(x, t)
    return x


def test_constant_field_inversion_is_exact():
    """For a constant velocity field, forward-denoise(reverse-invert(a_ref)) reconstructs a_ref exactly.

    This is the strict check on the indexing: any off-by-one or sign error in the reverse loop breaks
    exact reconstruction here. (reverse adds +c over K steps; forward subtracts c over K steps.)
    """
    rng = np.random.default_rng(0)
    c = rng.normal(size=(50, 32)).astype(np.float32)
    a_ref = rng.normal(size=(50, 32)).astype(np.float32)

    def velocity(x, t):
        return c

    noise = reverse_invert(a_ref, velocity, num_steps=10)
    recon = forward_denoise(noise, velocity, num_steps=10)
    np.testing.assert_allclose(recon, a_ref, atol=1e-5)


def test_steered_axis_sign_is_preserved():
    """With a mild contractive (in-distribution) field, the steered output keeps the hint's sign.

    Models a policy whose flow pulls actions toward a data manifold: v has an x-dependent term so
    reconstruction is approximate (the intended FRS "correction"), but a clear +0.15 hint on axis 0
    must still yield a positive mean on axis 0 -- the core behavioral guarantee from the doc's
    verification snippet.
    """
    rng = np.random.default_rng(1)

    def velocity(x, t):
        # Constant drift toward noise plus a small contraction; smooth and bounded.
        return 0.3 * np.ones_like(x) - 0.2 * x

    base_noise = rng.normal(size=(50, 32)).astype(np.float32)
    base_action = forward_denoise(base_noise, velocity, num_steps=10)

    a_ref = np.zeros((50, 32), dtype=np.float32)
    a_ref[:, 0] = 0.15  # "move +x" hint
    steered = forward_denoise(reverse_invert(a_ref, velocity, num_steps=10), velocity, num_steps=10)

    # Sign of the steered axis matches the hint, and it is clearly more positive than the base policy.
    assert steered[:, 0].mean() > 0
    assert steered[:, 0].mean() > base_action[:, 0].mean()


def test_dense_chunk_biases_each_axis_independently():
    """A dense, time-varying, multi-axis reference (the demonstration form) biases each set axis in its
    own direction. This is the Phase-0 behavioral guarantee: feeding a per-step chunk through the same
    invert+denoise loops steers all populated axes at once, not just a single constant hint.
    """

    def velocity(x, t):
        # Per-axis-independent contractive field, so an unset axis of the steered chunk is itself the
        # neutral f(0) reference -- the clean baseline for "did this axis get pushed?".
        return 0.3 * np.ones_like(x) - 0.2 * x

    # Opposite signs on two different axes, and a time-varying (ramped) value on a third.
    a_ref = np.zeros((50, 32), dtype=np.float32)
    a_ref[:, 0] = +0.15
    a_ref[:, 1] = -0.15
    a_ref[:, 2] = np.linspace(0.0, 0.2, 50, dtype=np.float32)
    steered = forward_denoise(reverse_invert(a_ref, velocity, num_steps=10), velocity, num_steps=10)

    neutral = steered[:, 5].mean()  # an unset axis = f(0), the no-steering baseline
    assert steered[:, 0].mean() > neutral  # +axis-0 hint pushes positive
    assert steered[:, 1].mean() < neutral  # -axis-1 hint pushes negative
    assert steered[:, 2].mean() > neutral  # ramped +axis-2 hint pushes positive
