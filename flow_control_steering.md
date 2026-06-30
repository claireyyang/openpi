# Coding Agent Context: Flow Control on π0.5 (FRS Human Keyboard Steering)

> ✅ **Status: implemented.** This doc has been reconciled with the actual code. The biggest correction
> is the **flow direction**: openpi uses `t=1`=noise, `t=0`=action and denoises `t: 1→0`, so the FRS
> inversion runs `t: 0→1` with a **positive** step — the *opposite* of this doc's original pseudocode.
> Other corrections: model action space is **(50, 32)** normalized/padded (not (50,7)); the system is
> **client/server over websocket** (steering rides in the obs dict), not a local policy in `main.py`.
> Files touched: `src/openpi/models/pi0.py`, `src/openpi/policies/policy.py`,
> `examples/libero/main.py`, `examples/libero/requirements.in`, plus `frs_steering_test.py` (new).
> Sections below marked ⚠️ are the corrected ones.

## What You Are Building

You are implementing **Flow Control**: a human-in-the-loop intervention mode for the **π0.5** vision-language-action model running in the **LIBERO** simulation environment. The user presses keyboard keys during a rollout to provide corrective directional hints. These hints are fed into a **Flow Reversal Steering (FRS)** pass that biases the policy's action sampling toward the indicated direction while keeping actions in-distribution.

This is the simplest mode of FRS — no VLM, no training, no reward signal. It is purely an inference-time modification.

**Paper:** "Improving Robotic Generalist Policies via Flow Reversal Steering" (arXiv:2606.13675, Tang et al., Stanford/Berkeley, June 2026)  
**Codebase:** https://github.com/Physical-Intelligence/openpi (`main` branch)  
**Sim:** LIBERO (MuJoCo-based tabletop manipulation), integrated in `examples/libero/`

---

## Background: Flow Matching in π0.5

> ⚠️ **Convention note (read this first).** This document originally described the flow with `t=0`
> as noise and `t=1` as the action. **openpi uses the opposite convention.** The text below has been
> corrected to match the actual code in [`src/openpi/models/pi0.py`](src/openpi/models/pi0.py). The
> comment at [pi0.py:226-228](src/openpi/models/pi0.py#L226-L228) says it plainly: *"we use the
> convention more common in diffusion literature, where t=1 is noise and t=0 is the target
> distribution. yes, this is the opposite of the pi0 paper, and I'm sorry."*

π0.5 uses a **flow matching** action head. At inference (`Pi0.sample_actions`), it samples an action chunk by:

1. Drawing noise `x_1 ~ N(0, I)` of shape `(action_horizon, action_dim)`. **For the `pi05_libero` checkpoint this is `(50, 32)`** — the model action space is 32-dimensional and zero-padded; the env-facing 7-DoF action (dx, dy, dz, droll, dpitch, dyaw, gripper) is sliced out *after* inference by the `LiberoOutputs` transform. See [Action Space Details](#action-space-details).
2. Integrating a learned velocity field `v_θ(x_t, t | obs)` **backward in time from `t=1` (noise) to `t=0` (action)** using Euler steps with `dt = -1/K` (K=10 default, `num_steps` arg):

```
x_{t+dt} ← x_t + dt · v_θ(x_t, t | obs),  dt = -1/K,  for t ∈ {1, 1-h, 1-2h, ..., h}   (h = 1/K)
```

The output `x_0` is the action chunk to execute. The velocity field `v_θ` is a large transformer conditioned on the current observation (images + proprioception + language instruction). It is trained so that along the path `x_t = t·noise + (1-t)·action`, the target velocity is `u_t = noise - action` (see `Pi0.compute_loss`, [pi0.py:199-200](src/openpi/models/pi0.py#L199-L200)).

The key property: **flow denoising is deterministic given the noise `x_1`**. There is a fixed bijective correspondence between the noise `x_1` and the output action `x_0`.

---

## Flow Reversal Steering (FRS): Core Idea

FRS exploits this bijectivity. Given a **coarse reference action** `a_ref` (e.g., a constant chunk pointing "move right"), it:

1. **Inverts** the flow to find the noise `x̂_1` whose normal denoising would approximately yield `a_ref`
2. **Denoises** `x̂_1` normally to get the final steered action `x̂_0`

The result is an action that is:
- **Biased toward** the reference direction (inherits its rough intent)
- **In-distribution** for the policy (the policy's affordances and scene context still dominate)
- **Not a perfect reconstruction** of `a_ref` — integration error at finite K ensures the policy "corrects" the coarse hint

### Equations (openpi convention: t=1 is noise, t=0 is action)

Because normal denoising runs `t: 1 → 0`, the inversion runs the **opposite** way (`t: 0 → 1`) with a **positive** step. The reference action lives at `t=0` (it's an *action*), and we integrate up to the noise at `t=1`.

**Flow Inversion** (t: 0 → 1, positive Euler step `+h`):
```
x_{t+h} ← x_t + h · v_θ(x_t, t | obs),  h = 1/K,  for t ∈ {0, h, 2h, ..., 1-h}
starting from x_0 = a_ref
result: x̂_1   (the recovered noise)
```

**Flow Denoising** (t: 1 → 0, `dt = -1/K`, identical to the base policy):
```
x_{t+dt} ← x_t + dt · v_θ(x_t, t | obs),  for t ∈ {1, 1-h, ..., h}
starting from x_1 = x̂_1
result: x̂_0   (the steered action to execute)
```

**Why this direction is correct:** `v_θ ≈ dx/dt` along a path that runs from the action (`t=0`) toward the noise (`t=1`). To recover the noise from `a_ref`, integrate `dx/dt` in the **increasing-t** direction (`+h`). To then produce an action, denoise in the **decreasing-t** direction (`dt<0`). The sign of the reverse step is always the opposite of the denoising step. The doc's earlier `a_t - h·v` reverse step was for the (wrong) `t=0`-is-noise convention.

**Sanity check on the indexing:** for a *constant* velocity field, inversion adds `+c` over K steps and denoising subtracts `c` over K steps, so `denoise(invert(a_ref)) == a_ref` exactly. This is pinned by [`src/openpi/models/frs_steering_test.py`](src/openpi/models/frs_steering_test.py) — any off-by-one or sign error breaks it.

**Note:** This does NOT modify `v_θ` at all. It is purely a change to the integration starting point and direction. `v_θ` is evaluated 2K times total (K inversion + K denoising) vs K times for the base policy, but the observation is encoded into the KV cache **once** and reused by both passes.

---

## Flow Control: Keyboard Interface

In **Flow Control**, the human provides `a_ref` via keyboard presses. The mapping is:

| Key | Axis | Direction |
|-----|------|-----------|
| `W` / `↑` | x (forward/back) | +x (move end-effector forward) |
| `S` / `↓` | x | -x (move end-effector backward) |
| `A` / `←` | y (left/right) | +y (move right) |
| `D` / `→` | y | -y (move left) |
| `Q` | z (up/down) | +z (move up) |
| `E` | z | -z (move down) |
| `G` | gripper | toggle/close |
| *(no key)* | — | base policy (sample from N(0,I), no steering) |

**How `a_ref` is actually constructed (two layers):**

The keyboard→axis mapping is LIBERO-specific, so it lives **client-side** in [`examples/libero/main.py`](examples/libero/main.py) as `STEERING_KEYMAP`. The client only sends a compact spec over the websocket — a list of `[axis, value]` pairs — not the full array:

```python
# examples/libero/main.py — the actual keymap (axis indices into the model action space)
STEERING_KEYMAP = {
    "w": (0, +1.0), "s": (0, -1.0),   # forward / backward (dx)
    "a": (1, +1.0), "d": (1, -1.0),   # left / right (dy)
    "q": (2, +1.0), "e": (2, -1.0),   # up / down (dz)
    "g": (6, +1.0),                    # gripper
}
# when key "w" is held with magnitude 0.15, the client puts this in the obs dict:
#   element["steering"] = [[0, 0.15]]
```

The zero-padded **`(action_horizon, action_dim)` = `(50, 32)`** reference chunk is then built **server-side** in [`Policy._make_reference`](src/openpi/policies/policy.py) (it knows `model.action_horizon`/`action_dim`), so model-space knowledge stays in the core and the LIBERO example stays generic:

```python
# src/openpi/policies/policy.py — Policy._make_reference(steering)
reference = np.zeros((action_horizon, action_dim), dtype=np.float32)  # (50, 32)
for axis, value in steering:          # e.g. [[0, 0.15]]
    reference[:, int(axis)] = float(value)
# unset axes (incl. wrist 3,4,5 and all padding) stay zero; FRS fills them in.
```

The values are interpreted in the model's **normalized** action space (the space `sample_actions` operates in) — *not* raw env units. Only translation axes (0,1,2) and the gripper (6) are steered; wrist axes (3,4,5) are left at zero.

**Magnitude tuning:** Start with `0.1`–`0.2` (`--args.steering-magnitude`). ~0.15 is a reasonable "coarse hint" scale in normalized space. Too large → out-of-distribution inversion. Too small → steering effect is imperceptible.

---

## FRS Implementation (as built)

FRS is implemented **inside `Pi0.sample_actions`** as an optional `reference` kwarg, rather than as a
separate function. This is the natural fit because `sample_actions` already (a) encodes the
observation into a KV cache once, and (b) accepts a `noise` kwarg — so FRS is literally "compute the
noise by inverting `a_ref`, then run the existing denoiser." The existing per-step velocity evaluation
was factored into a `velocity(x_t, time)` closure shared by both passes.

```python
# src/openpi/models/pi0.py — Pi0.sample_actions (abridged)
def sample_actions(self, rng, observation, *, num_steps=10, noise=None, reference=None):
    observation = _model.preprocess_observation(None, observation, train=False)
    dt = -1.0 / num_steps                      # denoising runs t: 1 -> 0
    batch_size = observation.state.shape[0]

    # encode obs into the KV cache ONCE; reused by every velocity() call below
    prefix_tokens, prefix_mask, prefix_ar_mask = self.embed_prefix(observation)
    ...
    _, kv_cache = self.PaliGemma.llm([prefix_tokens, None], ...)

    def velocity(x_t, time):                   # v_theta(x_t, t | obs), uses kv_cache
        ...
        return self.action_out_proj(suffix_out[:, -self.action_horizon:])

    # --- FRS inversion: a_ref (t=0) -> noise (t=1), positive step ---
    if reference is not None:
        h = 1.0 / num_steps
        def reverse_step(i, x_t):
            time = i * h                       # t = 0, h, ..., (K-1)h
            return x_t + h * velocity(x_t, jnp.asarray(time, dtype=jnp.float32))
        noise = jax.lax.fori_loop(0, num_steps, reverse_step, reference)
    elif noise is None:
        noise = jax.random.normal(rng, (batch_size, self.action_horizon, self.action_dim))

    # --- normal denoising: noise (t=1) -> action (t=0), dt < 0 ---
    def step(carry):
        x_t, time = carry
        return x_t + dt * velocity(x_t, time), time + dt
    def cond(carry):
        x_t, time = carry
        return time >= -dt / 2                  # stop just above t=0, fp-robust
    x_0, _ = jax.lax.while_loop(cond, step, (noise, 1.0))
    return x_0
```

**Key points vs. the original pseudocode:**
- The reverse step is `x + h·v` (positive), the denoise step is `x + dt·v` with `dt = -1/K`. Opposite signs, as required by the `t=1`-is-noise convention.
- `reference` (and `noise`) flow in from `Policy.infer`, which adds the batch dim and converts to a JAX array (mirrors the existing `noise` plumbing). Branching on `reference is None` recompiles each path once under `nnx.jit`, then both are cached — no per-call recompilation.
- PyTorch models are not supported (raises `NotImplementedError`); `pi05_libero` is JAX.

---

## openpi Codebase: Where It Was Implemented

The repo is **client/server**: the LIBERO env runs in one process (Python 3.8 venv), the policy runs
in another (the main JAX venv, with the GPU), and they talk over a websocket. `main.py` does **not**
hold the policy. Steering therefore has to travel over the wire inside the observation dict.

```
openpi/
├── src/openpi/
│   ├── models/
│   │   ├── pi0.py                 ← (EDITED) flow head; `velocity()` closure + `reference` kwarg in sample_actions
│   │   └── frs_steering_test.py   ← (NEW) numpy test pinning the timestep convention
│   ├── policies/
│   │   └── policy.py              ← (EDITED) Policy.infer pops `steering`; Policy._make_reference builds the chunk
│   └── serving/
│       └── websocket_policy_server.py  ← server: unpacks obs dict, calls policy.infer(obs) (unchanged)
├── examples/
│   └── libero/
│       ├── main.py                ← (EDITED) --steering: pynput listener + cv2 viewer + STEERING_KEYMAP
│       ├── requirements.in        ← (EDITED) added pynput
│       └── README.md              ← (EDITED) Flow Control run instructions
└── packages/openpi-client/
    └── .../websocket_client_policy.py  ← client.infer(obs) msgpack-packs the whole dict (unchanged)
```

### The actual data path for a steering hint

1. **`main.py`** (client): `pynput` sets the held key; `STEERING_KEYMAP` → `element["steering"] = [[axis, value]]`. Sent via `client.infer(element)`.
2. **`websocket_client_policy.py` / `websocket_policy_server.py`**: msgpack-pack the dict, send, unpack, `policy.infer(obs)`. **No protocol change needed** — `steering` is just another dict key.
3. **`Policy.infer`** ([policy.py](src/openpi/policies/policy.py)): pops `steering` *before* the input transform (which only understands obs/action keys), builds the `(50,32)` reference via `_make_reference`, passes it as `sample_kwargs["reference"]`.
4. **`Pi0.sample_actions`** ([pi0.py](src/openpi/models/pi0.py)): runs the inversion + denoising described above.

The existing `noise` kwarg path (`infer(obs, *, noise=...)`) is **local-only** — it is not reachable
over the websocket because the server calls `policy.infer(obs)` positionally. That's why steering is
carried inside the obs dict rather than as an `infer` kwarg.

### openpi uses JAX

The model is JAX/Flax. Relevant consequences, all handled:
- The velocity call is JIT-compiled; the full K-step inversion is written with `jax.lax.fori_loop` and the denoiser with `jax.lax.while_loop`, so both run inside one compiled `sample_actions`. No mid-pass Python breakout.
- JAX arrays are immutable; the loops use `x = x + ...`.
- `main.py` ↔ env is numpy; conversion to JAX happens in `Policy.infer` (`jnp.asarray(...)[None, ...]`), same boundary as `noise`.

### PyTorch

Not implemented. `Policy.infer` raises `NotImplementedError` if a `reference` is supplied to a PyTorch
model. The `pi05_libero` checkpoint is JAX, so this is not on the critical path.

---

## Rollout Loop with Flow Control (as built in `examples/libero/main.py`)

Steering is opt-in via `--args.steering`. The base eval harness is **headless** (`OffScreenRenderEnv`
writing mp4s), so interactive mode adds a live `cv2` window to steer against. The relevant additions:

```python
# module level — keyboard state set by a focus-independent system listener
STEERING_KEYMAP = {"w": (0, +1.0), "s": (0, -1.0), "a": (1, +1.0), "d": (1, -1.0),
                   "q": (2, +1.0), "e": (2, -1.0), "g": (6, +1.0)}
_pressed_key = None  # set by pynput on_press/on_release

def _current_steering(magnitude):
    mapping = STEERING_KEYMAP.get(_pressed_key)
    if mapping is None:
        return None                      # no key held -> autonomous base policy
    axis, sign = mapping
    return [[axis, sign * magnitude]]

# inside the rollout loop, only when re-planning (action_plan empty):
element = {"observation/image": img, "observation/wrist_image": wrist_img,
           "observation/state": state, "prompt": str(task_description)}
if args.steering:
    _show_frame(obs)                     # cv2 live view (also called every step)
    steer = _current_steering(args.steering_magnitude)
    if steer is not None:
        element["steering"] = steer      # rides over the websocket; server runs FRS
action_chunk = client.infer(element)["actions"]   # same call, steered or not
action_plan.extend(action_chunk[: args.replan_steps])
```

**Notes:**
- `pynput` is a system-level listener, so keys are captured regardless of which window has focus (the `cv2` view is just for the human's eyes).
- The default LIBERO loop already re-plans every `--args.replan-steps` steps (default 5). Lower it (4–8) for snappier steering. The key is polled *once per chunk*; mid-chunk direction changes take effect on the next re-plan.
- For a usable interactive session, set `--args.num-trials-per-task 1` (the harness otherwise runs 50 trials × all tasks).

---

## LIBERO Setup

LIBERO requires a separate Python 3.8 environment from the main openpi env.

```bash
# From the openpi repo root:
uv venv --python 3.8 examples/libero/.venv
source examples/libero/.venv/bin/activate
uv pip sync examples/libero/requirements.txt third_party/libero/requirements.txt \
    --extra-index-url https://download.pytorch.org/whl/cu113 \
    --index-strategy=unsafe-best-match
uv pip install -e packages/openpi-client
uv pip install -e third_party/libero
export PYTHONPATH=$PYTHONPATH:$PWD/third_party/libero

# Terminal 1 — policy server (main JAX venv, GPU):
uv run scripts/serve_policy.py --env LIBERO

# Terminal 2 — LIBERO client (this venv). Plain eval:
python examples/libero/main.py
# or: MUJOCO_GL=glx python examples/libero/main.py

# Interactive Flow Control (live window + keyboard steering):
python examples/libero/main.py --args.steering \
    --args.steering-magnitude 0.15 --args.replan-steps 4 --args.num-trials-per-task 1
```

The server needs **no** steering-specific flags — the steering hint rides along in the observation.

**Pre-trained π0.5 LIBERO checkpoint:**
```
gs://openpi-assets/checkpoints/pi05_libero/
```
Load with the `pi05_libero` config. This checkpoint was trained specifically for LIBERO.

**GPU requirements:**
- Inference only: >8GB VRAM (RTX 4090 sufficient)
- No fine-tuning needed for Flow Control

---

## Action Space Details

> ⚠️ **Two action spaces.** The *model* operates on a **32-dim, normalized, zero-padded** action chunk
> (`action_dim=32`, `action_horizon=50` — see [pi0_config.py:25-26](src/openpi/models/pi0_config.py#L25-L26)).
> The **first 7 dims** carry the real LIBERO action; `LiberoOutputs` slices `[..., :7]` and unnormalizes
> *after* inference. **`a_ref` is built in the 32-dim normalized model space** (axes 0–6 meaningful,
> 7–31 left at zero), because that is the space `sample_actions` — and therefore the FRS inversion —
> operates in. Steering values like `0.15` are in normalized units, not raw meters/radians.

The first 7 model dims correspond to π0.5's LIBERO action, **7-DoF end-effector deltas**:

| Index | Dimension | Description |
|-------|-----------|-------------|
| 0 | dx | forward/backward translation |
| 1 | dy | left/right translation |
| 2 | dz | up/down translation |
| 3 | droll | wrist roll |
| 4 | dpitch | wrist pitch |
| 5 | dyaw | wrist yaw |
| 6 | gripper | gripper open/close (binary or continuous) |

Actions are **normalized** (roughly [-1, 1] range after the policy's output normalization). The steering magnitude of ~0.15 is relative to this normalized scale.

For keyboard steering, only steer axes 0–2 (translation). Leave axes 3–5 (wrist rotation) at zero in `a_ref` — the policy will fill in appropriate wrist orientations via the FRS projection.

**Action padding (Appendix D.3 of the paper):** If the reference action dimensionality doesn't match the policy's expected action chunk shape, zero-pad the remaining dimensions. This is already handled if you construct `a_ref` with the full `action_dim=7`.

---

## Hyperparameters

| Parameter | Value | Notes |
|-----------|-------|-------|
| K (integration steps) | 10 | `num_steps` in `sample_actions`; h = 0.1 |
| Steering magnitude | 0.1–0.2 | `--args.steering-magnitude`; 0.15 to start |
| `action_horizon` × `action_dim` | 50 × 32 | model space; env action is the first 7 dims |
| Re-plan steps | 4–8 (interactive) | `--args.replan-steps`; shorter = more responsive |
| Action axes steered | 0,1,2 (translation), 6 (gripper) | wrist axes 3,4,5 left at zero |

---

## What FRS Does and Does Not Do

**Does:**
- Biases the policy toward the indicated direction
- Keeps actions in-distribution (the policy's learned affordances still apply)
- Automatically handles wrist orientation, grasping approach, etc.
- Works with no fine-tuning, no reward, no VLM

**Does NOT:**
- Precisely move the robot in exactly the indicated direction — FRS "projects" the hint into the policy's prior, so the actual motion is a blend of your hint and what the policy considers reasonable
- Guarantee the robot moves at all if the hint is semantically inconsistent with the scene (e.g., "move right" when there's a wall)
- Guarantee precise gripper behavior — the `G` key steers axis 6 like any other axis (a soft hint into the prior), it is **not** a hard open/close toggle. If you need deterministic gripper control, override the gripper dim of the executed action directly instead of relying on FRS.

---

## Common Pitfalls

1. **Timestep convention (the big one):** openpi denoises `t: 1→0` with `dt = -1/K`. The FRS inversion must therefore go `t: 0→1` with a **positive** `+h` step (sign opposite to denoising). The original doc's `x - h·v` reverse step assumed the wrong (`t=0`-is-noise) convention and would invert your steering. `frs_steering_test.py` pins this — run it if you touch the loops.

2. **JIT recompilation:** Branching on `reference is None` inside `sample_actions` compiles two paths under `nnx.jit`, each cached after first use. Don't restructure this into a Python-level dispatch that rebuilds the jitted function per call.

3. **Observation format:** steering reuses the exact same `obs` dict and input transform as normal inference — `Policy.infer` just pops the extra `steering` key before transforming. Don't re-normalize the obs differently for the two paths.

4. **Steering feels too weak:** Increase `--args.steering-magnitude`. FRS at K=10 doesn't perfectly reconstruct `a_ref` — the integration error is intentional but makes the effect softer than the raw magnitude. If still weak at 0.3, confirm `a_ref` is in the model's **normalized** action space (it is, by construction in `_make_reference`) and that you're steering the intended axis.

5. **Keyboard not responding:** `pynput` is a system-level listener, so the `cv2` window doesn't need focus. If keys still don't register on Linux, pynput may need an X11 session / accessibility permissions.

6. **Python 3.8 vs newer:** LIBERO forces Python 3.8. Run `main.py` inside the LIBERO venv (not the JAX server venv). `pynput` and `opencv-python` must be installed there (both are in `examples/libero/requirements.in`).

7. **Wrong action space for `a_ref`:** Build the reference in the **32-dim normalized model space**, not the 7-dim raw env space. `_make_reference` does this; if you hand-roll a reference, a `(50,7)` array or raw-unit values will steer wrong or error.

---

## Verifying It Works

**1. Convention/indexing (no GPU, runs in ~0.1s):**

```bash
uv run pytest src/openpi/models/frs_steering_test.py
```

This replicates both Euler loops against controllable velocity fields. The constant-field case asserts
`denoise(invert(a_ref)) == a_ref` exactly — the strict check that the reverse pass is the numerical
inverse of openpi's denoiser. A second test asserts the steered axis keeps the hint's sign.

**2. End-to-end against the real policy** (server running). With a model and `obs` loaded, exercise the
same path the websocket uses by passing the `steering` key straight to `Policy.infer`:

```python
base    = policy.infer(obs)["actions"]                          # no steering
steered = policy.infer({**obs, "steering": [[0, 0.15]]})["actions"]  # "move +x" hint

print("base    dx mean:", base[:, 0].mean())     # ~0
print("steered dx mean:", steered[:, 0].mean())  # clearly more positive than base
```

> Note: these are **post-output-transform** (unnormalized, 7-dim env) actions, so the magnitude won't
> match the 0.15 normalized hint — what matters is that `steered`'s axis-0 mean is clearly more
> positive than `base`'s, and that the other axes still look like sensible robot motion (not garbage).
> The steered action is *not* meant to equal `a_ref`. If the sign is wrong or it's near zero, re-check
> the timestep convention (pitfall #1) and that you're steering the intended axis.

**3. Live:** run the interactive client, hold `W`, and confirm the end-effector drifts the way you
expect on screen. If a key feels inverted relative to the world frame, flip its sign in
`STEERING_KEYMAP` — model axis signs follow the training-data frame, which this doc can't verify for you.

---

## References

- **FRS Paper:** Tang et al., "Improving Robotic Generalist Policies via Flow Reversal Steering," arXiv:2606.13675 (2026) — https://arxiv.org/abs/2606.13675
- **Project page + pseudocode:** https://flow-reversal-steering.github.io
- **openpi repo:** https://github.com/Physical-Intelligence/openpi
- **DSRL repo** (related, uses same openpi+LIBERO stack): https://github.com/nakamotoo/dsrl_pi0
- **LIBERO benchmark:** https://libero-project.github.io
- **π0.5 paper:** arXiv:2504.16054