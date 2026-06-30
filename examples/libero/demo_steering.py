"""Demonstration steering: drive Flow Reversal Steering from a recorded coarse human hand gesture
instead of a held key. See ``demo_strategy_steering.md`` (§A/§B/§D/§F) for the full design.

`load_demo` turns a recorded gesture into a coarse per-step 7-DoF action trajectory
``[dx, dy, dz, droll, dpitch, dyaw, gripper]`` (axes 0-5 are per-step deltas, axis 6 is a gripper
command). It accepts either an already-canonical bank (``actions`` key) or a raw HaMeR/MANO ``.npz``
(``global_orient`` / ``hand_pose`` / ``cam`` / ``is_right`` -- schema in design §8), which it
canonicalizes on the fly: select the acting hand, average the ZED stereo pair per frame (§A), derive
wrist-orientation deltas + a weak-perspective translation proxy + a grasp command (§B), and
direction-normalize (§D).

`reference_window` emits the reference chunk for one replan, advancing through the gesture by rollout
progress (§F v1, paced).

⚠️ Frame alignment (``R_cal``) and axis signs are NOT yet calibrated (design §C, Phase 3), so the
canonicalized *directions* are PROVISIONAL. This is enough to validate the end-to-end steering path;
the robot won't move in the human's intended world directions until ``R_cal`` is fit.
"""

import numpy as np


def _rotmat_to_rotvec(R: np.ndarray) -> np.ndarray:
    """Rotation matrix -> axis-angle vector. R: (..., 3, 3) -> (..., 3). Small-angle safe."""
    tr = np.clip((np.trace(R, axis1=-2, axis2=-1) - 1.0) / 2.0, -1.0, 1.0)
    angle = np.arccos(tr)[..., None]  # (..., 1)
    axis = np.stack(
        [R[..., 2, 1] - R[..., 1, 2], R[..., 0, 2] - R[..., 2, 0], R[..., 1, 0] - R[..., 0, 1]], axis=-1
    )  # 2*sin(angle)*unit_axis
    n = np.linalg.norm(axis, axis=-1, keepdims=True)
    return np.where(n < 1e-8, 0.0, axis / np.maximum(n, 1e-9)) * angle


def _average_rotations(Rs: np.ndarray) -> np.ndarray:
    """Orthonormalized mean of a small set of rotation matrices (k, 3, 3) -> (3, 3). Used to fuse the
    ZED stereo pair (~2 near-duplicate detections of the same hand per frame)."""
    u, _, vt = np.linalg.svd(Rs.mean(axis=0))
    R = u @ vt
    if np.linalg.det(R) < 0:  # reflect back into SO(3)
        u[:, -1] *= -1
        R = u @ vt
    return R


def _grasp_from_pose(hand_pose: np.ndarray) -> float:
    """Coarse 0..1-ish closure from the 15 MANO finger-joint rotations: more flexion -> larger angle."""
    return float(np.linalg.norm(_rotmat_to_rotvec(hand_pose), axis=-1).mean())


def _unit_scale(x: np.ndarray) -> np.ndarray:
    """Direction-only normalization (§D): divide by a single scalar (median step norm) so the typical
    per-step magnitude is ~1, preserving direction and relative speed but discarding absolute scale."""
    n = np.linalg.norm(x, axis=-1)
    s = np.median(n[n > 1e-8]) if np.any(n > 1e-8) else 1.0
    return x / max(float(s), 1e-6)


def _canonicalize_hamer(d, *, is_right: bool = True) -> np.ndarray:
    """Raw HaMeR/MANO .npz -> coarse (T, 7) action trajectory. Implements design §A (select + stereo
    dedup) and §B (orientation deltas, weak-perspective translation proxy, grasp)."""
    sel = d["is_right"] == (1.0 if is_right else 0.0)
    frame = d["frame"][sel]
    global_orient = d["global_orient"][sel, 0].astype(np.float32)  # (N, 3, 3) wrist rotation
    hand_pose = d["hand_pose"][sel].astype(np.float32)  # (N, 15, 3, 3)
    cam = d["cam"][sel].astype(np.float32)  # (N, 3) weak-perspective [s, tx, ty]
    grasp = np.array([_grasp_from_pose(h) for h in hand_pose], dtype=np.float32)

    # §A: collapse the stereo pair -- group detections by source frame and average them. `hand` slot
    # is not a stable view label, so we key on `frame` only. (Gaps are left as-is: a missing frame just
    # means a slightly larger delta to its successor, harmless for a coarse hint.)
    frames = np.unique(frame)
    rot = np.stack([_average_rotations(global_orient[frame == f]) for f in frames])
    cam = np.stack([cam[frame == f].mean(axis=0) for f in frames])
    grasp = np.array([grasp[frame == f].mean() for f in frames], dtype=np.float32)

    # §B.3: translation proxy from weak-perspective cam. tx,ty = image-plane; -s = depth proxy (larger
    # apparent scale ~ closer). Signs are provisional until R_cal (§C).
    pos = np.stack([cam[:, 1], cam[:, 2], -cam[:, 0]], axis=1)  # (F, 3)
    d_pos = np.diff(pos, axis=0)  # (F-1, 3)

    # §B.2: wrist orientation deltas -> axis-angle, the strong signal here.
    r_rel = np.einsum("nij,njk->nik", rot[:-1].transpose(0, 2, 1), rot[1:])
    d_rot = _rotmat_to_rotvec(r_rel)  # (F-1, 3)

    # §B.4: gripper command (axis 6 is an absolute command, not a delta). Map closure to [-1, 1].
    g = grasp[1:]
    lo, hi = np.percentile(g, 5), np.percentile(g, 95)
    g_cmd = np.clip(2.0 * (g - lo) / max(hi - lo, 1e-6) - 1.0, -1.0, 1.0).astype(np.float32)

    # §D: direction-only normalization, per block (translation vs. orientation scale differently).
    actions = np.concatenate([_unit_scale(d_pos), _unit_scale(d_rot), g_cmd[:, None]], axis=1)
    return actions.astype(np.float32)


def load_demo(path: str, *, is_right: bool = True) -> np.ndarray:
    """Load a demo gesture as a coarse (T, 7) action trajectory.

    Accepts an already-canonical bank (``actions`` key) or a raw HaMeR ``.npz`` (canonicalized here).
    """
    d = np.load(path, allow_pickle=True)
    if "actions" in d.files:
        return d["actions"].astype(np.float32)
    if "global_orient" in d.files:
        return _canonicalize_hamer(d, is_right=is_right)
    raise ValueError(f"{path}: unrecognized demo .npz (expected an 'actions' key or HaMeR 'global_orient').")


def reference_window(actions: np.ndarray, steps_done: int, task_horizon: int, window_len: int) -> np.ndarray:
    """Reference chunk for one replan (design §F v1 + §G).

    Progress ``p = steps_done / task_horizon`` (clamped to [0, 1]) indexes into the gesture; we return
    the next ``window_len`` per-step deltas, zero-padded at the tail. ``steps_done`` is monotonic, so
    ``p`` is too (§G). The server pads/truncates this to the model's action horizon.
    """
    T = len(actions)
    p = min(max(steps_done / max(task_horizon, 1), 0.0), 1.0)
    i = min(int(p * (T - 1)), T - 1)
    window = actions[i : i + window_len]
    if len(window) < window_len:
        window = np.concatenate(
            [window, np.zeros((window_len - len(window), actions.shape[1]), dtype=np.float32)], axis=0
        )
    return window.astype(np.float32)
