# Design Doc: Recorded Human Demonstration → Strategy (FRS Demo Steering)

> 🟢 **Status: Phases 0–2 implemented; Phases 3–4 pending.** This extends the keyboard Flow Control
> system documented in [`flow_control_steering.md`](flow_control_steering.md). Read that first: it
> explains the FRS math, the `t=1`-is-noise convention, the (50, 32) action space, and the client/server
> websocket path. This doc reuses all of that and changes only **how the `reference` chunk is
> produced** — from a single held key to a progress-aligned slice of a recorded human demonstration.
>
> **What's built (see §5 for the phase map):** the `steering` protocol + `_make_reference` now accept a
> dense, time-varying chunk ([policy.py](src/openpi/policies/policy.py), tests in
> [reference_chunk_test.py](src/openpi/policies/reference_chunk_test.py) and
> [frs_steering_test.py](src/openpi/models/frs_steering_test.py)); and
> [examples/libero/demo_steering.py](examples/libero/demo_steering.py) canonicalizes a real HaMeR/MANO
> `.npz` into a coarse 7-DoF trajectory and paces it through the rollout, wired into
> [main.py](examples/libero/main.py) as `--demo-steering`. Sections marked ✅ reflect built code;
> sections marked 🔲 are still design (need the physical rig — `R_cal`, ZED intrinsics).
>
> The capture stack: a **ZED stereo camera** (SVO2 → AVI, optionally with depth) feeding a
> **HaMeR / MANO** hand reconstruction, stored as `.npz` (schema in §8, validated against
> `wave_hi_twisty_plate_mano.npz`).
>
> **Two facts from the real data drive the design (see §8):** (1) the only positional signal is a
> HaMeR *weak-perspective* camera `[s, tx, ty]` — **there is no metric 3D hand position**; the clean,
> fully-3D signals are wrist **orientation** (`global_orient`) and finger **grasp** (`hand_pose`).
> (2) The ZED's two lenses make every physical hand appear **twice per frame** — detections must be
> de-duplicated before anything else.
>
> ⚠️ **Directions are provisional until Phase 3.** The built pipeline does not yet apply `R_cal` (§C),
> so the canonicalized motion is in the tracker's own frame — enough to validate the end-to-end path,
> but the arm won't move in the human's intended *world* directions until the rig calibration lands.

---

## 1. Goal & Motivation

Keyboard Flow Control works, but the human has to steer **every replan** — it is effectively
teleoperation with a smoothing prior. The effort doesn't accumulate: nothing learned in trial *N*
helps trial *N+1*.

**This proposal:** let a human give a small number of **demonstrations once** (recorded via camera +
hand tracking), then use those demonstrations to **inform the policy throughout autonomous rollouts**
— with no human in the loop at run time. The demonstration becomes a reusable **policy prior**, not a
live control signal.

Concretely, at each replan we take the slice of the demonstration matching the robot's **progress
through the task** and feed the human's hand motion there to FRS as the `reference` chunk. FRS then
biases the policy toward the human's strategy while keeping actions in-distribution — exactly as it
does for a keyboard hint, but with a richer, time-varying, full-6-DoF reference.

**Why this is a small change to the model and a larger change to the client:** the FRS path in
[`Pi0.sample_actions`](src/openpi/models/pi0.py#L217) already accepts an arbitrary
`(action_horizon, action_dim)` reference and inverts it. The keyboard keymap is a degenerate case
that fills **one axis with a constant**. A demonstration is just a **richer reference chunk** — every
axis, varying over time. The work is in *producing* that chunk, not consuming it.

### ⚠️ What kind of demonstration this is — and what it is NOT

This is **not** teleoperation and **not** a precise trajectory to be tracked. The human gestures
**coarsely with their own hands, in their own space and at their own rough scale**, to convey *intent*
— "reach over there, then lift, then close, then move it left." We capture the rough shape, direction,
and ordering of that gesture, not a metrically accurate path.

This matters because it is a **perfect impedance match to FRS**, which is *designed* to take a coarse
hint and project it back onto the policy's in-distribution prior (see "What FRS Does and Does Not Do"
in [`flow_control_steering.md`](flow_control_steering.md)). The consequences ripple through the whole
design and mostly *relax* requirements:

- **Absolute scale is irrelevant** — only direction and relative timing carry intent (→ §D becomes
  direction-only normalization, which is now the *correct* choice, not a fallback).
- **Frame calibration can be coarse** — we need "which way is roughly left/up/forward," not a precise
  `R_cal` (→ §C is a rough alignment, not a careful Procrustes fit).
- **Orientation precision is optional** — a coarse wrist-intent ("rotate-ish this way") is enough; FRS
  fills in the achievable wrist motion (→ §B orientation handling is best-effort, not exact).
- **The demo is NOT in the robot's state space**, so the robot's EEF pose cannot be matched against it
  pose-for-pose. Alignment is about *where the robot is in the task's progression*, not pose lookup
  (→ §F/§G are progress/phase alignment, not nearest-neighbor retrieval).

---

## 2. How It Reuses (and Minimally Extends) FRS

| Layer | Keyboard Flow Control | Demo Steering (✅ built) |
|-------|-------------------------------|--------------------------|
| Human input | held key, every replan | recorded demo, once |
| `steering` payload over websocket | `[[axis, value]]` pairs | dense `(T, D)` chunk (`D` = 7 or `action_dim`) |
| `reference` built in | `Policy._make_reference` ([policy.py:125](src/openpi/policies/policy.py#L125)) | ✅ same function, now accepts both forms |
| FRS inversion + denoise | `Pi0.sample_actions(reference=...)` ([pi0.py:280](src/openpi/models/pi0.py#L280)) | **unchanged** |
| Axes steered | 0,1,2 (translation), 6 (gripper) | 0–5 (translation **+ wrist orientation**) and 6 |

The **only core change** was generalizing the `steering` protocol and `_make_reference` to carry a
time-varying, multi-axis chunk (the dense path is distinguished from the legacy `[[axis, value]]` pairs
by row width — pairs are width-2). `Pi0.sample_actions` did not change at all. The new complexity lives
entirely client-side, in [examples/libero/demo_steering.py](examples/libero/demo_steering.py).

---

## 3. Pipeline Overview

```
                 ┌─────────────────────── OFFLINE (once per demo) ───────────────────────┐
  ZED stereo     │  parse+dedup    canonicalize        scale            store            │
  → HaMeR .npz ──┼─► DemoSource ──► coarse 7-DoF ────► direction- ─────► Demo Bank (.npz) │
  (§8 schema)    │  (§A: 1 track)   delta traj (§B)    only (§D)         (§E)             │
                 └────────────────────────────────────────────────────────────────────────┘
                                                                              │
                 ┌────────────────────── ONLINE (every replan) ───────────────┼──────────┐
  rollout obs ───┼─► estimate task progress p ∈ [0,1] ──► window demo[p:p+Δ] ──► coarse   │
  (main.py)      │                                                            │  intent   │
                 │                                              reference chunk│           │
                 │                                                            ▼           │
                 │                    element["steering"] = chunk ──► websocket ──► FRS    │
                 └──────────────────────────────────────────────────────────────────────┘
```

Five stages, detailed below: **(A)** capture, **(B)** canonicalize, **(C)** coarse frame alignment,
**(D)** direction-only scaling, **(E)** store; then runtime **(F)** progress estimation +
**(G)** intent-window selection.

### ✅ The loader API (isolates the parser)

Implemented in [examples/libero/demo_steering.py](examples/libero/demo_steering.py) as plain functions
over arrays (a `HandSample`/`Protocol` abstraction proved unnecessary — the canonicalizer works on the
`.npz` arrays directly). `load_demo` is the one entry point and **dispatches on the file's keys**, so it
handles the raw HaMeR format and any pre-canonicalized bank alike:

```python
# examples/libero/demo_steering.py
def load_demo(path, *, is_right=True) -> np.ndarray:   # -> coarse (T, 7) action trajectory
    # "actions" key       -> already-canonical bank, returned as-is
    # "global_orient" key -> raw HaMeR .npz, canonicalized here (§A select+dedup, §B deltas, §D scale)

def reference_window(actions, steps_done, task_horizon, window_len) -> np.ndarray:  # -> (window_len, 7)
    # the §F v1 + §G runtime slice, paced by rollout progress
```

A different tracker (MediaPipe, WiLoR, a VR controller) just needs its own branch/adapter producing the
same coarse `(T, 7)` trajectory; nothing downstream changes.

**🔲 Remaining rig-specific values (needed only for *metric* depth, which §D mostly avoids):**
- **ZED intrinsics + stereo baseline** — required *only* if you want to triangulate true depth from the
  left/right detections instead of using `s` as a coarse depth proxy (§B.3 v2). Available from the ZED
  SDK / SVO2 calibration.
- **Camera placement vs. robot/world frame** — feeds the coarse `R_cal` in §C (which way is
  forward/left/up). Needed for any version, but coarse.
- **AVI vs. depth export** — the `.npz` is already the processed HaMeR output, so the AVI/SVO2 is only
  needed if you re-run tracking or want SDK depth. The depth-enabled SVO2 is the cleanest route to a
  real forward/back axis if the `s`-proxy proves too crude.

A different tracker (MediaPipe, WiLoR, a VR controller) just needs its own adapter producing
`HandSample`s; nothing downstream changes.

---

## A. ✅ Parse + Select + Stereo-Dedup (HaMeR `.npz` → one clean per-frame track)

Implemented in `_canonicalize_hamer` ([demo_steering.py](examples/libero/demo_steering.py)). The
capture itself (human gestures the task by hand, ZED records SVO2, HaMeR produces the `.npz`) is done
upstream. This step turns the **multi-detection** `.npz` into a single clean per-frame hand track.
Three sub-steps, in order (see §8 for the schema and the measured structure):

1. **Select the acting hand.** Filter `is_right` to the hand doing the task (right hand in the example
   file). Make it a config flag — some tasks/users will use the left.
2. **Collapse the stereo pair.** Each physical hand appears **once per ZED lens**, so a frame typically
   has ~2 detections of the acting hand (measured: 762/770 frames have exactly 2 right-hand dets). The
   `hand` slot index is **not** a stable view/identity label (the right hand is slot 1 in one frame,
   slot 3 in the next), so dedup by *frame*, not by slot:
   - **v1 (recommended, coarse):** average the pair — mean of `cam`, and a rotation average of
     `global_orient` (e.g. SVD-orthogonalized mean, or SLERP of the two). Denoises and is plenty for
     coarse intent.
   - **v2 (metric depth):** treat the two lenses as a stereo pair and **triangulate** the root from the
     `tx` disparity using the ZED baseline+intrinsics (🔲) — the principled way to recover a real
     forward/back axis. Only worth it if the `s`-proxy (§B.3) is too crude.
3. **Order by `frame`.** Frames are 1-indexed and a few are missing (1 frame had 0 right-hand dets, 7
   had only 1). The built code orders by `frame` and **leaves gaps as-is** — a missing frame just means
   a slightly larger delta to its successor, harmless for a coarse hint. (Interpolating short gaps is a
   cheap future refinement if jitter shows up.)

Output: per-frame `rot` / `cam` / `grasp` arrays, ready for §B. Keep the raw `.npz` around — §C
alignment and §D scaling will be re-tuned, and re-deriving from raw is cheaper than re-recording.

---

## B. ✅ Canonicalize → EEF-frame 7-DoF delta trajectory

Implemented in `_canonicalize_hamer` ([demo_steering.py](examples/libero/demo_steering.py)). The
policy's action is a **7-DoF end-effector delta** per step:
`[dx, dy, dz, droll, dpitch, dyaw, gripper]` (see Action Space Details in
[`flow_control_steering.md`](flow_control_steering.md)). We turn the per-frame hand track into
**per-step deltas** in that convention.

> ⚠️ **`R_cal` is not applied yet** (Phase 3). The built code computes deltas in the tracker frame and
> uses them directly, so directions are provisional (see banner). The `R_cal`-rotation steps below are
> written as the design target; the code currently skips them.

1. **Resample** the per-frame track to the control rate. The demo's natural pacing will *not* match the
   rollout — that's fine, §F/§G handle pacing; here we just need a uniform grid.
2. **Orientation deltas (axes 3,4,5 — the strong signal).** `global_orient` is a per-frame wrist
   rotation matrix in the camera frame. Compute the relative rotation between consecutive frames,
   `R_rel = R[k]ᵀ R[k+1]`, rotate into the robot frame via the coarse `R_cal` (§C), then convert to the
   **action's orientation-delta convention** (LIBERO/robosuite axis-angle deltas; mirror
   [`_quat2axisangle`](examples/libero/main.py#L290)). This is the part this data captures *best* and
   the part the keyboard couldn't do at all.
3. **Translation deltas (axes 0,1,2 — the weak signal).** There is **no metric position** — only the
   weak-perspective `cam = [s, tx, ty]`. Build a coarse 3-vector proxy and difference it:
   - `tx, ty` → the two **image-plane** translation axes (deltas `d_tx, d_ty`).
   - `s` (apparent scale) → the **depth / forward-back** axis: larger `s` ≈ closer to camera. Use
     `Δ(−s)` or `Δ(1/s)` as the coarse depth-delta (sign resolved by `R_cal` in §C).
   - **v2:** if you triangulated true depth in §A.2, use that metric `z` instead of the `s`-proxy.
   - Map this `(d_tx, d_ty, d_depth)` proxy through `R_cal` to the robot translation axes. Treat it as
     **direction-only** (§D) — weak-perspective translation is not metrically trustworthy.
4. **Gripper (axis 6).** Derive a 0..1 `grasp` from `hand_pose` (the 15 finger-joint rotations) — e.g.
   thumb–index proximity via MANO forward kinematics, or a simpler aggregate finger-flexion angle. Map
   to the gripper axis sign/scale (calibration in §D); per `flow_control_steering.md` the gripper is a
   soft hint, not a hard toggle.

Output: `demo_actions ∈ (T, 7)` — a coarse delta trajectory in the **robot action convention**. Because
the demo conveys intent (not a tracked path), treat `T` as a **normalized progress axis** `p ∈ [0, 1]`,
not wall-clock time: §F advances through it by the robot's task progress, not by elapsed seconds. There
is no robot-comparable `demo_states` — the gesture is in the human's own space (see §F).

---

## C. Coarse Frame Alignment (tracker frame → robot action frame)

Because the demo conveys *intent*, this only needs to get **directions roughly right** ("which way is
forward/left/up"), not a precise transform — FRS tolerates a coarse hint. It is a light generalization
of the keyboard sign-calibration you already did: that established, per translation axis, a **sign**
mapping action-axis → world motion (via
[`calibrate_steering.py`](examples/libero/calibrate_steering.py)) on the 180°-flipped agentview. Here
we want an approximate rotation relating the hand tracker's frame to the robot's action frame:

```
d_action_translation = R_cal · d_hand_translation        # R_cal ∈ SO(3)
d_action_rotation    = (convention map) ∘ R_cal-conjugation of d_hand_rotation
```

- For a fixed camera, `R_cal` is a constant 3×3 rotation (plus the agentview 180° flip already baked
  into training — see the `[::-1, ::-1]` in [`main.py`](examples/libero/main.py#L188)).
  Here `d_hand_translation` is the `(d_tx, d_ty, d_depth)` weak-perspective proxy from §B.3, **not**
  metric xyz. The image-plane axes (`tx,ty`) are reliable directions; the **depth axis (`s`-proxy) is
  the least certain** — if forward/back feels wrong or dead, that's the axis to suspect, and the
  stereo-triangulation route (§A.2 v2) is the fix.
- **Recommended calibration procedure:** have the human make three slow, axis-aligned hand moves
  ("push away from you", "move left", "move up") and one wrist roll, record them, and solve for the
  `R_cal` that best maps observed hand deltas onto the intended action axes (a small least-squares /
  Procrustes fit). This is the principled version of "hold W and see which way it goes" — and it's how
  you'll pin down the ambiguous depth-axis sign in particular.
- ⚠️ The agentview 180° flip is exactly why your W key needed flipping. Bake the flip into `R_cal`
  once here so per-axis sign confusion doesn't resurface across all 6 DoF.

**🔲 TBD dependency:** `R_cal` depends on physical camera placement relative to the robot/world frame.
Define it once per capture rig.

---

## D. ✅ Scale to the Model's Normalized Action Space

Implemented (`_unit_scale` in [demo_steering.py](examples/libero/demo_steering.py)). FRS reference
values live in the **normalized** action space (~0.1–0.2 is a coarse-hint scale), *not* raw
meters/radians — see Action Space Details and "Magnitude tuning" in
[`flow_control_steering.md`](flow_control_steering.md). The built approach is the direction-only v1:
divide the translation block and the orientation block each by a single scalar (their median step
norm) so the typical per-step magnitude is ~1, then [main.py](examples/libero/main.py) multiplies the
whole chunk by `--demo-steering-magnitude` (default 0.15) — the same tuning knob as the keyboard path.
The gripper command is already in `[-1, 1]`.

- **Translation vs. orientation differ here.** Translation comes from the weak-perspective `cam`
  proxy, so its *magnitude* is meaningless — treat it strictly direction-only. **Orientation** deltas
  (from `global_orient`) are genuinely metric in angle, so you *can* preserve their relative magnitude;
  just clip to a sane per-step cap so a fast wrist flick doesn't blow past the coarse-hint scale.
- Reuse the calibration insight: [`calibrate_steering.py`](examples/libero/calibrate_steering.py)
  measured ~0.07 m world displacement per raw 0.3 action delta per axis — that gives a raw→world
  factor; compose with the policy's input normalization to get hand-units → normalized-action.
- **Simplest robust v1:** don't trust absolute scale. **Normalize each demo's delta sequence to a
  target coarse-hint magnitude** (e.g. rescale so the per-step translation norm averages ~0.15 in
  normalized space), preserving *direction and relative timing* but discarding absolute speed. FRS
  only needs the hint's direction; it pulls magnitude back toward the prior anyway. This also sidesteps
  the monocular-vs-metric ambiguity from the 🔲 camera-format TBD.
- Expose a single `demo_steering_magnitude` knob mirroring `steering_magnitude`, so the demo path has
  the same "too weak → turn it up" tuning story as the keyboard path.

---

## E. Demo Bank Storage Format

The built loader operates two ways: it canonicalizes a **raw HaMeR `.npz` on the fly**, or it reads a
**pre-canonicalized bank** keyed simply by `actions`. The minimal bank that `load_demo` consumes today:

```python
{
  "actions":  float32 (T, 7),    # §B/§D: coarse, direction-normalized EEF-frame delta trajectory
}
```

That's all that's required — progress is derived at runtime from rollout step count (§F v1), not stored.
The richer fields below are **future** (Phase 4), for phase-gating and provenance; nothing reads them yet:

```python
  "phases":   optional list,     # §F v2: coarse segment boundaries (reach|grasp|transport|place)
  "norm":     float32 (7,),      # §D: scale applied, for reproducibility
  "meta":     {task, prompt, source_lib, R_cal, fps, created_utc}
```

There is **no** robot-comparable `states` array: the gesture is in the human's space, so it is indexed
by task **progress**, not matched by pose (§F).

---

## F. Runtime Alignment by Task Progress (the "strategy" core)

The demo is a coarse intent gesture in the human's own space, so we **cannot** match the robot's EEF
pose against it pose-for-pose (there is no shared frame — that was the original mistake this revision
corrects). Instead, the question is: **how far along the task's progression is the robot right now?**
Map that to a position `p ∈ [0, 1]` along the gesture, take the gesture's motion over the next slice,
and feed it to FRS as the coarse direction-of-intent.

```python
# examples/libero/demo_steering.py — reference_window(), called each replan in main.py
p = min(max(steps_done / task_horizon, 0.0), 1.0)   # F v1: paced by rollout step count
i = min(int(p * (T - 1)), T - 1)
window = actions[i : i + window_len]                 # coarse intent over the next window; zero-padded at the tail
# main.py: element["steering"] = (window * demo_steering_magnitude).astype(np.float32)  -> websocket -> FRS
```

**How to estimate progress (`p`), simplest first:**

- **✅ v1 — paced advance (built):** `p = steps_done / task_horizon` (task_horizon = the suite's
  `max_steps`), so the gesture spans the rollout. Dead simple, no perception. Because the hint is coarse
  and FRS self-corrects, this is often enough to convey "reach, then lift, then place" in order. Risk:
  if the robot stalls, intent runs ahead — mitigated by the phase gating below.
- **v2 — phase gating:** segment the gesture into a few coarse phases (reach / grasp / transport /
  place — the `phases` field in §E) and advance `p` only when an **observable robot event** marks a
  transition: gripper close/open (`obs["robot0_gripper_qpos"]`), contact, or height threshold. This
  keeps the intent synchronized to what the robot has actually accomplished, not the clock. This is
  the recommended target — it's the cheapest signal that makes it a real *strategy* rather than a
  timed playback.
- **v3 (only if needed) — calibrated coarse pose matching:** if §C also fits a rough position offset +
  scale (not just rotation), the gesture maps into a coarse *world-space* path, and you can then loosely
  match the robot's EEF world pose to it. This re-enables pose-based progress, but it is strictly a
  refinement — don't reach for it until v1/v2 prove insufficient.

**Multiple demos / tasks:** filter the bank by `prompt`/task. With several demos for one task, pick one
per rollout (e.g. the one whose start phase best fits the initial scene) rather than blending — blending
coarse gestures muddies the intent.

---

## G. Monotonicity, Tail, and Fallback

- **✅ Monotonic progress:** `p` only advances — built-in, since it's derived from the monotonic
  rollout step count. The intent marches through the task, not oscillating.
- **✅ Tail handling:** near the gesture end the window `[i:i+window_len]` runs out — the built code
  **zero-pads the tail**, handing those steps back to FRS/policy.
- **Confidence fallback (future):** when progress estimation is unsure (v2: no clear phase signal; v3:
  robot pose far from the coarse path), send **no** `steering` and let the autonomous policy drive —
  exactly the `steer is None` path today. The demo is a *prior to lean on when confident*, not a leash.

---

## 4. ✅ Protocol / Code Changes (as built)

Minimal surface, mirroring how `steering` was added originally:

1. **`steering` payload** — now carries a **dense `(T, D)` chunk** (`D` = 7 or `action_dim`) in addition
   to the legacy `[[axis, value]]` pairs. The dense form is the literal FRS input; it serializes over
   the existing `msgpack_numpy` path with no protocol bump (wire size ≈ 6 KB, negligible vs. images).
2. **`Policy._make_reference`** ([policy.py:125](src/openpi/policies/policy.py#L125)) — accepts both
   forms, distinguished by row width (pairs are width-2). A dense chunk is placed into the first `D`
   dims and first `T` timesteps and zero-padded to `(action_horizon, action_dim)`. The array-unsafe
   `if not steering` guard was fixed so a numpy chunk doesn't raise. Keyboard path unchanged.
   Tests: [reference_chunk_test.py](src/openpi/policies/reference_chunk_test.py),
   [frs_steering_test.py](src/openpi/models/frs_steering_test.py).
3. **`Pi0.sample_actions`** — **no change** (already consumes an arbitrary reference chunk).
4. **`examples/libero/main.py`** — `--demo-steering --demo-bank <path>` mode: loads the demo, emits a
   `reference_window` each replan scaled by `--demo-steering-magnitude`, sets `element["steering"]`.
   Mutually exclusive with keyboard `steering` (demo wins; the keyboard listener stays off).
5. **`examples/libero/demo_steering.py`** — single module (not a package): `load_demo` (A/B/C/D offline:
   parse/dedup → coarse 7-DoF chunk, dispatching on `.npz` keys) and `reference_window` (F/G progress).
   Keeps demo logic out of `main.py`.

---

## 5. Phased Implementation Plan

Ordered so the **hardware-independent** core was proven before the 🔲 rig work.

- **✅ Phase 0 — protocol:** extended `steering` + `_make_reference` to accept a dense chunk; added unit
  tests that a hand-authored chunk builds the right reference and that a dense multi-axis chunk biases
  each axis through the FRS loops ([reference_chunk_test.py](src/openpi/policies/reference_chunk_test.py),
  [frs_steering_test.py](src/openpi/models/frs_steering_test.py)). Proves the consumption path with zero
  hand tracking.
- **✅ Phase 1 + 2 — HaMeR `.npz` → progress-aligned steering (no rig):** rather than fabricate a demo,
  the real `wave_hi_twisty_plate_mano.npz` is canonicalized directly — §A (parse + select +
  stereo-dedup) and §B (MANO → coarse 7-DoF deltas) in [demo_steering.py](examples/libero/demo_steering.py)
  — then paced through the rollout via §F v1 + §G and sent over the wire from
  [main.py](examples/libero/main.py). Verified: canonicalizes to `(768, 7)`, direction-normalized,
  windowing pages correctly with tail zero-padding. **No camera rig required — the `.npz` already
  exists.** (The original two phases merged: the real file is used directly, so there is no separate
  hardware-free playback step.)
- **🔲 Phase 3 — coarse frame alignment + depth decision (needs the rig):** run the §C axis-move
  calibration to solve `R_cal` and **apply it in §B** (the built canonicalizer currently skips it, so
  directions are provisional); decide whether the `s`-depth proxy suffices or you need stereo
  triangulation (§A.2 v2 / ZED intrinsics). Close the loop: human demo → rollout follows it in *world*
  directions.
  > **Intentionally deferred until the camera is in its final mounted position.** `R_cal` encodes the
  > camera's orientation relative to the robot frame, so it must be re-fit whenever the camera moves —
  > calibrating against a temporary placement is throwaway work. A first set of calibration gestures
  > (push-away / left / up / wrist-roll, right hand) was recorded as a trial run, but the real
  > calibration waits for the final rig.
- **🔲 Phase 4 — quality:** phase gating on robot events (§F v2), optional calibrated coarse pose
  matching (§F v3), multi-demo banks, confidence-fallback tuning, gap interpolation (§A.3).

> The next milestone is **Phase 3**: it needs the physical rig (camera placement → `R_cal`) and is what
> turns the validated end-to-end path into motion in the human's intended world directions.

---

## 6. Key Risks & Open Questions

| Risk / question | Mitigation / where decided |
|-----------------|----------------------------|
| No metric 3D position (weak-perspective `cam` only) | Translation is direction-only intent (§D); orientation+grasp carry the real signal (§B). Stereo triangulation (§A.2 v2) if depth axis is needed |
| Depth/forward axis is the weakest (`s`-proxy) | Pin its sign in §C calibration; escalate to triangulation (§A.2 v2) if dead/wrong |
| Stereo double-detection (2 lenses) | Dedup by `frame`+`is_right`, average the pair (§A.2); `hand` slot is NOT a stable view label |
| Orientation precision | A *strength* of this data (`global_orient`); convention via `_quat2axisangle` (§B); the keyboard couldn't do this at all |
| Demo pacing ≠ rollout pacing | Progress-indexed, not time-indexed (§F); phase gating on robot events (§F v2) |
| Robot stalls / intent runs ahead | Phase gating advances `p` only on observed transitions (§F v2); monotonic with slack (§G) |
| FRS pulls the strategy back too hard → demo ignored | Same `magnitude` tuning story as keyboard (§D); FRS is a *prior*, not a controller — by design it won't track exactly |
| Coarse gesture too vague to convey the plan | Phase labels (§E) give structure; pick one demo per rollout, don't blend (§F) |
| Tracking jitter / dropped frames | Offline capture, so latency is moot; stereo pair averaged (✅ §A); gaps left as-is for now, interpolation is a Phase-4 refinement |

---

## 7. Relationship to the Existing System

This is **strictly additive** to [`flow_control_steering.md`](flow_control_steering.md):
- The FRS math, convention, and `sample_actions` path are untouched and already verified by
  [`frs_steering_test.py`](src/openpi/models/frs_steering_test.py).
- Keyboard Flow Control keeps working; demo steering is a parallel opt-in mode that produces the same
  `reference` chunk by a different means.
- The calibration intuition transfers directly: the per-axis sign work
  ([`calibrate_steering.py`](examples/libero/calibrate_steering.py)) generalizes to the `R_cal`
  rotation fit in §C.

---

## 8. Capture Data Format (HaMeR `.npz`, measured)

Schema as observed in `wave_hi_twisty_plate_mano.npz` (3052 detection rows over 770 video frames).
Each row is **one hand detection in one ZED lens**; rows are *not* unique per frame (see §A).

| Key | Shape | Dtype | Meaning / use |
|-----|-------|-------|---------------|
| `frame` | `(N,)` | int64 | Source video frame index (1-based, 1..771). Group/order by this. |
| `hand` | `(N,)` | int64 | Per-frame detection **slot** (0..6). **Unstable** — not a hand identity or lens label. Don't key off it. |
| `is_right` | `(N,)` | float32 | 1.0 = right hand, 0.0 = left. **Select the acting hand with this** (§A.1). |
| `global_orient` | `(N,1,3,3)` | float16 | **Wrist rotation matrix** in camera frame → orientation deltas, axes 3,4,5 (§B.2). *Strong signal.* |
| `hand_pose` | `(N,15,3,3)` | float16 | 15 finger-joint rotation matrices (MANO) → derive grasp 0..1 → gripper axis 6 (§B.4). |
| `betas` | `(N,10)` | float16 | MANO **shape** params (per-person constant). **Ignore** for steering. |
| `cam` | `(N,3)` | float16 | Weak-perspective `[s, tx, ty]`: `tx,ty`=image-plane translation, `s`=scale (inverse-depth proxy). **No metric xyz** (§B.3). |

**Measured structure (drives §A):**
- ~4 detections/frame = **2 hands × 2 ZED lenses** (710/770 frames have exactly 4).
- Per acting hand: **2 near-duplicate detections/frame** (762/770) — the stereo pair. Their `tx` matches
  closely, `s` differs (that difference is the stereo disparity); rotation differs only ~9°.
- A few frames are degenerate (1 frame with 0 right-hand dets, 7 with only 1) → gap handling (§A.3).
- Ranges: `s ∈ [3.0, 9.3]`, `tx ∈ [-0.17, 0.17]`, `ty ∈ [-0.10, 0.07]` — translation signal exists but
  is image-plane + scale, not metric.

**Not in the `.npz` (live in the SVO2/ZED SDK if needed):** true per-pixel depth, camera intrinsics,
stereo baseline. Only required for the metric-depth path (§A.2 v2); the coarse design runs without them.

---

## References

- Keyboard Flow Control design + FRS internals: [`flow_control_steering.md`](flow_control_steering.md)
- FRS Paper: Tang et al., arXiv:2606.13675 (2026)
- openpi: https://github.com/Physical-Intelligence/openpi
- HaMeR (hand reconstruction; `global_orient`/`hand_pose`/`betas`/`cam` outputs): https://geopavlakos.github.io/hamer/
- MANO hand model (15 articulated joints + shape `betas`): https://mano.is.tue.mpg.de/
