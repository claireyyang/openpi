from collections.abc import Sequence
import logging
import pathlib
import time
from typing import Any, TypeAlias

import flax
import flax.traverse_util
import jax
import jax.numpy as jnp
import numpy as np
from openpi_client import base_policy as _base_policy
import torch
from typing_extensions import override

from openpi import transforms as _transforms
from openpi.models import model as _model
from openpi.shared import array_typing as at
from openpi.shared import nnx_utils

BasePolicy: TypeAlias = _base_policy.BasePolicy


class Policy(BasePolicy):
    def __init__(
        self,
        model: _model.BaseModel,
        *,
        rng: at.KeyArrayLike | None = None,
        transforms: Sequence[_transforms.DataTransformFn] = (),
        output_transforms: Sequence[_transforms.DataTransformFn] = (),
        sample_kwargs: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
        pytorch_device: str = "cpu",
        is_pytorch: bool = False,
    ):
        """Initialize the Policy.

        Args:
            model: The model to use for action sampling.
            rng: Random number generator key for JAX models. Ignored for PyTorch models.
            transforms: Input data transformations to apply before inference.
            output_transforms: Output data transformations to apply after inference.
            sample_kwargs: Additional keyword arguments to pass to model.sample_actions.
            metadata: Additional metadata to store with the policy.
            pytorch_device: Device to use for PyTorch models (e.g., "cpu", "cuda:0").
                          Only relevant when is_pytorch=True.
            is_pytorch: Whether the model is a PyTorch model. If False, assumes JAX model.
        """
        self._model = model
        self._input_transform = _transforms.compose(transforms)
        self._output_transform = _transforms.compose(output_transforms)
        self._sample_kwargs = sample_kwargs or {}
        self._metadata = metadata or {}
        self._is_pytorch_model = is_pytorch
        self._pytorch_device = pytorch_device

        if self._is_pytorch_model:
            self._model = self._model.to(pytorch_device)
            self._model.eval()
            self._sample_actions = model.sample_actions
        else:
            # JAX model setup
            self._sample_actions = nnx_utils.module_jit(model.sample_actions)
            self._rng = rng or jax.random.key(0)

    @override
    def infer(self, obs: dict, *, noise: np.ndarray | None = None) -> dict:  # type: ignore[misc]
        # Flow Reversal Steering: an optional `steering` spec may ride along inside the obs dict (e.g.
        # sent over the websocket by an interactive client). Pop it out before the input transform --
        # which only understands observation/action keys -- and turn it into a coarse reference action
        # chunk in the model's (normalized, padded) action space. See `Pi0.sample_actions(reference=...)`.
        steering = obs.get("steering") if isinstance(obs, dict) else None
        if steering is not None:
            obs = {k: v for k, v in obs.items() if k != "steering"}
        reference = self._make_reference(steering)

        # Make a copy since transformations may modify the inputs in place.
        inputs = jax.tree.map(lambda x: x, obs)
        inputs = self._input_transform(inputs)
        if not self._is_pytorch_model:
            # Make a batch and convert to jax.Array.
            inputs = jax.tree.map(lambda x: jnp.asarray(x)[np.newaxis, ...], inputs)
            self._rng, sample_rng_or_pytorch_device = jax.random.split(self._rng)
        else:
            # Convert inputs to PyTorch tensors and move to correct device
            inputs = jax.tree.map(lambda x: torch.from_numpy(np.array(x)).to(self._pytorch_device)[None, ...], inputs)
            sample_rng_or_pytorch_device = self._pytorch_device

        # Prepare kwargs for sample_actions
        sample_kwargs = dict(self._sample_kwargs)
        if noise is not None:
            noise = torch.from_numpy(noise).to(self._pytorch_device) if self._is_pytorch_model else jnp.asarray(noise)

            if noise.ndim == 2:  # If noise is (action_horizon, action_dim), add batch dimension
                noise = noise[None, ...]  # Make it (1, action_horizon, action_dim)
            sample_kwargs["noise"] = noise

        if reference is not None:
            if self._is_pytorch_model:
                raise NotImplementedError("Flow Reversal Steering is only implemented for JAX models.")
            reference = jnp.asarray(reference)
            if reference.ndim == 2:  # (action_horizon, action_dim) -> add batch dimension
                reference = reference[None, ...]
            sample_kwargs["reference"] = reference

        observation = _model.Observation.from_dict(inputs)
        start_time = time.monotonic()
        outputs = {
            "state": inputs["state"],
            "actions": self._sample_actions(sample_rng_or_pytorch_device, observation, **sample_kwargs),
        }
        model_time = time.monotonic() - start_time
        if self._is_pytorch_model:
            outputs = jax.tree.map(lambda x: np.asarray(x[0, ...].detach().cpu()), outputs)
        else:
            outputs = jax.tree.map(lambda x: np.asarray(x[0, ...]), outputs)

        outputs = self._output_transform(outputs)
        outputs["policy_timing"] = {
            "infer_ms": model_time * 1000,
        }
        return outputs

    def _make_reference(self, steering: Any | None) -> np.ndarray | None:
        """Build a coarse reference action chunk for Flow Reversal Steering from a steering spec.

        Two spec forms are accepted, both interpreted in the model's *normalized* action space (the
        space ``sample_actions`` operates in), so ~0.1-0.2 is a reasonable coarse-hint magnitude:

        1. **Sparse** -- a sequence of ``[axis, value]`` pairs (e.g. ``[[0, 0.15]]``): apply a constant
           ``value`` across the whole chunk on ``axis``. This is the keyboard Flow Control form. Unset
           axes stay zero so the policy fills them in via the FRS projection.
        2. **Dense** -- a 2D ``(T, D)`` array of per-step action deltas, where ``D`` is the env action
           width (e.g. 7) or the full ``action_dim``. This is the demonstration form: a time-varying,
           multi-axis reference. It is placed into the first ``D`` dims (padded with zeros) and the
           first ``T`` timesteps (``T`` capped at ``action_horizon``; a shorter ``T`` leaves the tail
           at zero for the policy to fill).

        The two are distinguished by row width: sparse rows are ``(axis, value)`` pairs of width 2,
        so any 2D array whose last dim is not 2 is treated as a dense chunk. Returns ``None`` when no
        steering is requested.
        """
        if steering is None:
            return None
        action_horizon = self._model.action_horizon
        action_dim = self._model.action_dim

        arr = np.asarray(steering, dtype=np.float32)
        if arr.size == 0:
            return None

        # Dense chunk form: (T, D) with D != 2 (width-2 rows are the sparse [axis, value] form).
        if arr.ndim == 2 and arr.shape[1] != 2:
            width = arr.shape[1]
            if width > action_dim:
                raise ValueError(f"Steering chunk width {width} exceeds action_dim {action_dim}.")
            reference = np.zeros((action_horizon, action_dim), dtype=np.float32)
            t = min(arr.shape[0], action_horizon)
            reference[:t, :width] = arr[:t]
            return reference

        # Sparse form: a list of [axis, value] pairs.
        if arr.ndim != 2 or arr.shape[1] != 2:
            raise ValueError(f"Steering must be [[axis, value], ...] pairs or a 2D (T, D) chunk; got shape {arr.shape}.")
        reference = np.zeros((action_horizon, action_dim), dtype=np.float32)
        for axis, value in arr:
            axis = int(axis)
            if not 0 <= axis < action_dim:
                raise ValueError(f"Steering axis {axis} is out of range [0, {action_dim}).")
            reference[:, axis] = float(value)
        return reference

    @property
    def metadata(self) -> dict[str, Any]:
        return self._metadata


class PolicyRecorder(_base_policy.BasePolicy):
    """Records the policy's behavior to disk."""

    def __init__(self, policy: _base_policy.BasePolicy, record_dir: str):
        self._policy = policy

        logging.info(f"Dumping policy records to: {record_dir}")
        self._record_dir = pathlib.Path(record_dir)
        self._record_dir.mkdir(parents=True, exist_ok=True)
        self._record_step = 0

    @override
    def infer(self, obs: dict) -> dict:  # type: ignore[misc]
        results = self._policy.infer(obs)

        data = {"inputs": obs, "outputs": results}
        data = flax.traverse_util.flatten_dict(data, sep="/")

        output_path = self._record_dir / f"step_{self._record_step}"
        self._record_step += 1

        np.save(output_path, np.asarray(data))
        return results
