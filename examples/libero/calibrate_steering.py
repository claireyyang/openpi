"""Calibrate the Flow Control keymap by measuring how each raw action axis moves the robot.

This drives the LIBERO env *directly* with a constant action delta -- no policy, no Flow Reversal
Steering -- and reports the end-effector's world-frame displacement. That isolates the one thing the
keymap sign actually depends on: how the env interprets each action dimension. (Normalization is a
monotonic, sign-preserving map, so the model's normalized axes share these signs.)

Run it in the LIBERO venv (same one as main.py):

    python examples/libero/calibrate_steering.py
    python examples/libero/calibrate_steering.py --task-suite-name libero_object --delta 0.4

Then set the signs in main.py's STEERING_KEYMAP so that each key produces the motion you intend
*as seen in the rollout window* (the final arbiter is still the live visual test).
"""

import dataclasses
import logging

from libero.libero import benchmark
from libero.libero import get_libero_path
from libero.libero.envs import OffScreenRenderEnv
import numpy as np
import tyro

LIBERO_ENV_RESOLUTION = 256

# Axes we steer from the keyboard. Wrist axes (3,4,5) are left to the policy/FRS.
TRANSLATION_AXES = {0: "action axis 0 (W/S)", 1: "action axis 1 (A/D)", 2: "action axis 2 (Q/E)"}
GRIPPER_AXIS = 6


@dataclasses.dataclass
class Args:
    task_suite_name: str = "libero_spatial"  # libero_spatial, libero_object, libero_goal, libero_10, libero_90
    task_id: int = 0
    episode_idx: int = 0
    delta: float = 0.3  # raw (un-normalized) action magnitude to probe with
    hold_steps: int = 20  # how many steps to hold the constant action
    settle_steps: int = 20  # let dropped objects settle before probing
    seed: int = 7


def _get_libero_env(task, resolution, seed):
    task_description = task.language
    import pathlib

    task_bddl_file = pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    env = OffScreenRenderEnv(bddl_file_name=task_bddl_file, camera_heights=resolution, camera_widths=resolution)
    env.seed(seed)
    return env, task_description


def _reset_and_settle(env, initial_state, settle_steps):
    env.reset()
    obs = env.set_init_state(initial_state)
    # Hold still (gripper open) so objects fall and the arm stabilizes, mirroring main.py's wait.
    still = [0.0] * 6 + [-1.0]
    for _ in range(settle_steps):
        obs, _, _, _ = env.step(still)
    return obs


def _probe_axis(env, initial_state, args, axis, value):
    obs = _reset_and_settle(env, initial_state, args.settle_steps)
    start = np.asarray(obs["robot0_eef_pos"], dtype=np.float64).copy()
    start_grip = np.asarray(obs["robot0_gripper_qpos"], dtype=np.float64).copy()

    action = [0.0] * 7
    action[6] = -1.0  # keep gripper open while probing translation
    if axis == GRIPPER_AXIS:
        action[6] = value
    else:
        action[axis] = value

    for _ in range(args.hold_steps):
        obs, _, _, _ = env.step(action)

    end = np.asarray(obs["robot0_eef_pos"], dtype=np.float64)
    end_grip = np.asarray(obs["robot0_gripper_qpos"], dtype=np.float64)
    return end - start, end_grip - start_grip


def main(args: Args) -> None:
    logging.basicConfig(level=logging.INFO)
    np.random.seed(args.seed)

    task_suite = benchmark.get_benchmark_dict()[args.task_suite_name]()
    task = task_suite.get_task(args.task_id)
    initial_states = task_suite.get_task_init_states(args.task_id)
    env, task_description = _get_libero_env(task, LIBERO_ENV_RESOLUTION, args.seed)
    initial_state = initial_states[args.episode_idx]

    print(f"\nTask: {task_description}")
    print(f"Probing with raw delta = +{args.delta} held for {args.hold_steps} steps.\n")
    print("World frame: +x / +y / +z are the env's world axes (NOT screen-relative).")
    print("=" * 72)

    for axis, label in TRANSLATION_AXES.items():
        disp, _ = _probe_axis(env, initial_state, args, axis, +args.delta)
        dom = int(np.argmax(np.abs(disp)))
        dom_name = "xyz"[dom]
        sign = "+" if disp[dom] >= 0 else "-"
        print(
            f"{label}:  EEF world displacement (dx,dy,dz) = "
            f"({disp[0]:+.4f}, {disp[1]:+.4f}, {disp[2]:+.4f})  "
            f"-> moves mostly along {sign}{dom_name}"
        )

    # Gripper: report the qpos change so you can tell +value = open vs close.
    g_disp, g_grip = _probe_axis(env, initial_state, args, GRIPPER_AXIS, +args.delta)
    direction = "CLOSE" if g_grip.sum() < 0 else "OPEN"
    print(
        f"action axis 6 (G):  gripper qpos change = {np.round(g_grip, 4).tolist()}  "
        f"-> +value tends to {direction} the gripper"
    )
    print("=" * 72)
    print(
        "\nMap your intended key meaning to the (axis, sign) that produces it in the rollout view,\n"
        "then edit STEERING_KEYMAP in examples/libero/main.py. Flip a key's sign if it feels inverted.\n"
    )
    env.close()


if __name__ == "__main__":
    main(tyro.cli(Args))
