"""Unit tests for `Policy._make_reference` -- the protocol surface that turns a steering spec into a
(action_horizon, action_dim) FRS reference chunk.

These exercise the method's pure array logic without loading a model: `_make_reference` only reads
`self._model.action_horizon` and `self._model.action_dim`, so a tiny stand-in suffices. Covers both
the legacy sparse `[[axis, value]]` form (keyboard Flow Control) and the new dense `(T, D)` chunk form
(demonstration steering).
"""

import types

import numpy as np
import pytest

from openpi.policies.policy import Policy

HORIZON, DIM = 50, 32


def _fake_policy(action_horizon=HORIZON, action_dim=DIM):
    """A minimal object exposing just what `_make_reference` reads."""
    return types.SimpleNamespace(_model=types.SimpleNamespace(action_horizon=action_horizon, action_dim=action_dim))


def make_reference(steering):
    return Policy._make_reference(_fake_policy(), steering)


def test_none_and_empty_return_none():
    assert make_reference(None) is None
    assert make_reference([]) is None


def test_sparse_pairs_set_constant_columns():
    ref = make_reference([[0, 0.15], [6, -1.0]])
    assert ref.shape == (HORIZON, DIM)
    # Each pair fills its whole column with the constant value.
    np.testing.assert_allclose(ref[:, 0], 0.15)
    np.testing.assert_allclose(ref[:, 6], -1.0)
    # Everything else is zero.
    untouched = [c for c in range(DIM) if c not in (0, 6)]
    np.testing.assert_array_equal(ref[:, untouched], 0.0)


def test_sparse_axis_out_of_range_raises():
    with pytest.raises(ValueError, match="out of range"):
        make_reference([[DIM, 0.15]])


def test_dense_env_width_chunk_is_padded_into_first_dims():
    # A (T, 7) demonstration chunk: env action width, fewer steps than the horizon.
    chunk = np.zeros((20, 7), dtype=np.float32)
    chunk[:, 0] = 0.1  # +x intent
    chunk[:, 2] = -0.2  # down intent
    ref = make_reference(chunk)
    assert ref.shape == (HORIZON, DIM)
    np.testing.assert_allclose(ref[:20, 0], 0.1)
    np.testing.assert_allclose(ref[:20, 2], -0.2)
    # Tail timesteps (no demo data) stay zero -> FRS/policy fills them in.
    np.testing.assert_array_equal(ref[20:], 0.0)
    # Padding dims beyond the env width stay zero.
    np.testing.assert_array_equal(ref[:, 7:], 0.0)


def test_dense_full_width_chunk_passes_through():
    chunk = np.random.default_rng(0).normal(size=(HORIZON, DIM)).astype(np.float32)
    ref = make_reference(chunk)
    np.testing.assert_allclose(ref, chunk)


def test_dense_chunk_longer_than_horizon_is_truncated():
    chunk = np.ones((HORIZON + 30, 7), dtype=np.float32)
    ref = make_reference(chunk)
    assert ref.shape == (HORIZON, DIM)
    np.testing.assert_allclose(ref[:, :7], 1.0)


def test_dense_chunk_too_wide_raises():
    with pytest.raises(ValueError, match="exceeds action_dim"):
        make_reference(np.zeros((10, DIM + 1), dtype=np.float32))


def test_list_of_lists_dense_chunk_is_accepted():
    # Dense chunks may arrive as plain nested lists (not just ndarrays); width != 2 -> treated as dense.
    ref = make_reference([[0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]] * 5)
    assert ref.shape == (HORIZON, DIM)
    np.testing.assert_allclose(ref[:5, 0], 0.1)
