import collections
import dataclasses
import logging
import math
import pathlib
from typing import Optional

import imageio
from libero.libero import benchmark
from libero.libero import get_libero_path
from libero.libero.envs import OffScreenRenderEnv
import numpy as np
from openpi_client import image_tools
from openpi_client import websocket_client_policy as _websocket_client_policy
import tqdm
import tyro

LIBERO_DUMMY_ACTION = [0.0] * 6 + [-1.0]
LIBERO_ENV_RESOLUTION = 256  # resolution used to render training data

# --- Flow Control: keyboard steering state ---
# Maps a held key to a (model action axis, sign). LIBERO actions are 7-DoF end-effector deltas
# [dx, dy, dz, droll, dpitch, dyaw, gripper]; we steer only translation (axes 0,1,2) and the gripper
# (axis 6) and let Flow Reversal Steering fill in wrist orientation. Axis indices line up with the
# model's first 7 action dims (the rest are zero-padding), so they index the reference chunk directly.
STEERING_KEYMAP = {
    "w": (0, -1.0),  # forward  (-dx): away-from-viewer on the 180°-flipped agentview
    "s": (0, +1.0),  # backward (+dx): toward-viewer
    "a": (1, +1.0),  # left     (+dy)
    "d": (1, -1.0),  # right    (-dy)
    "q": (2, +1.0),  # up       (+dz)
    "e": (2, -1.0),  # down     (-dz)
    "g": (6, +1.0),  # gripper
}

# Set by the pynput listener; read once per action chunk (mid-chunk changes take effect on replan).
_pressed_key: Optional[str] = None


def _start_keyboard_listener():
    """Start a system-level (focus-independent) keyboard listener for Flow Control steering."""
    from pynput import keyboard as kb

    def on_press(key):
        global _pressed_key
        try:
            _pressed_key = key.char.lower()
            logging.info(f"[steering] key captured: {_pressed_key!r}")
        except AttributeError:
            pass  # special key (shift, arrows, etc.) -- ignored

    def on_release(key):
        global _pressed_key
        _pressed_key = None

    listener = kb.Listener(on_press=on_press, on_release=on_release)
    listener.start()
    return listener


def _current_steering(magnitude: float):
    """Translate the currently-held key into a steering spec, or None for autonomous (base) policy."""
    mapping = STEERING_KEYMAP.get(_pressed_key)
    if mapping is None:
        return None
    axis, sign = mapping
    return [[axis, sign * magnitude]]


def _show_frame(obs) -> None:
    """Render the current agent-view frame to an on-screen window so the human can steer live."""
    import cv2

    # Match the 180-degree rotation applied to the policy's input images.
    frame = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
    cv2.imshow("LIBERO Flow Control", cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    cv2.waitKey(1)


@dataclasses.dataclass
class Args:
    #################################################################################################################
    # Model server parameters
    #################################################################################################################
    host: str = "0.0.0.0"
    port: int = 8000
    resize_size: int = 224
    replan_steps: int = 5

    #################################################################################################################
    # LIBERO environment-specific parameters
    #################################################################################################################
    task_suite_name: str = (
        "libero_spatial"  # Task suite. Options: libero_spatial, libero_object, libero_goal, libero_10, libero_90
    )
    num_steps_wait: int = 10  # Number of steps to wait for objects to stabilize i n sim
    num_trials_per_task: int = 50  # Number of rollouts per task

    #################################################################################################################
    # Utils
    #################################################################################################################
    video_out_path: str = "data/libero/videos"  # Path to save videos

    seed: int = 7  # Random Seed (for reproducibility)

    #################################################################################################################
    # Flow Control: interactive keyboard steering (Flow Reversal Steering)
    #################################################################################################################
    steering: bool = False  # Enable live keyboard steering + on-screen viewer (requires pynput + opencv-python)
    steering_magnitude: float = 0.15 #0.8  # Coarse-hint magnitude in the model's normalized action space (~0.1-0.2)

    # Demonstration steering (Flow Control from a recorded coarse human gesture instead of a held key).
    # See examples/libero/demo_steering.py and demo_strategy_steering.md (§F). Mutually exclusive with
    # live keyboard `steering`; when both are set, demo steering wins.
    demo_steering: bool = False  # Drive FRS from a recorded demo .npz (HaMeR/MANO or pre-canonicalized)
    demo_bank: str = ""  # Path to the demo .npz (e.g. wave_hi_twisty_plate_mano.npz)
    demo_steering_magnitude: float = 0.15  # Scales the (direction-normalized) demo chunk; see keyboard tuning story
    demo_window: int = 50  # Demo steps sent as the reference window each replan (server pads to action_horizon)


def eval_libero(args: Args) -> None:
    # Set random seed
    np.random.seed(args.seed)

    # Initialize LIBERO task suite
    benchmark_dict = benchmark.get_benchmark_dict()
    task_suite = benchmark_dict[args.task_suite_name]()
    num_tasks_in_suite = task_suite.n_tasks
    logging.info(f"Task suite: {args.task_suite_name}")

    pathlib.Path(args.video_out_path).mkdir(parents=True, exist_ok=True)

    if args.task_suite_name == "libero_spatial":
        max_steps = 220  # longest training demo has 193 steps
    elif args.task_suite_name == "libero_object":
        max_steps = 280  # longest training demo has 254 steps
    elif args.task_suite_name == "libero_goal":
        max_steps = 300  # longest training demo has 270 steps
    elif args.task_suite_name == "libero_10":
        max_steps = 520  # longest training demo has 505 steps
    elif args.task_suite_name == "libero_90":
        max_steps = 400  # longest training demo has 373 steps
    else:
        raise ValueError(f"Unknown task suite: {args.task_suite_name}")

    client = _websocket_client_policy.WebsocketClientPolicy(args.host, args.port)

    demo_actions = None
    if args.demo_steering:
        import demo_steering as _demo_steering

        if not args.demo_bank:
            raise ValueError("--demo-steering requires --demo-bank <path to demo .npz>")
        demo_actions = _demo_steering.load_demo(args.demo_bank)
        logging.info(
            f"Demo steering ENABLED from {args.demo_bank}: {demo_actions.shape[0]} coarse steps, "
            f"window={args.demo_window}, magnitude={args.demo_steering_magnitude}. "
            "(Directions are PROVISIONAL until R_cal is calibrated -- see demo_strategy_steering.md §C.)"
        )

    keyboard_listener = None
    if args.steering and not args.demo_steering:
        keyboard_listener = _start_keyboard_listener()
        logging.info(
            "Flow Control steering ENABLED. Hold a key during the rollout to steer:\n"
            "  W/S = forward/back (x)   A/D = left/right (y)   Q/E = up/down (z)   G = gripper\n"
            "  (no key = autonomous base policy)"
        )

    # Start evaluation
    total_episodes, total_successes = 0, 0
    for task_id in tqdm.tqdm(range(num_tasks_in_suite)):
        # Get task
        task = task_suite.get_task(task_id)

        # Get default LIBERO initial states
        initial_states = task_suite.get_task_init_states(task_id)

        # Initialize LIBERO environment and task description
        env, task_description = _get_libero_env(task, LIBERO_ENV_RESOLUTION, args.seed)

        # Start episodes
        task_episodes, task_successes = 0, 0
        for episode_idx in tqdm.tqdm(range(args.num_trials_per_task)):
            logging.info(f"\nTask: {task_description}")

            # Reset environment
            env.reset()
            action_plan = collections.deque()

            # Set initial states
            obs = env.set_init_state(initial_states[episode_idx])

            # Setup
            t = 0
            replay_images = []

            logging.info(f"Starting episode {task_episodes+1}...")
            while t < max_steps + args.num_steps_wait:
                try:
                    # IMPORTANT: Do nothing for the first few timesteps because the simulator drops objects
                    # and we need to wait for them to fall
                    if t < args.num_steps_wait:
                        obs, reward, done, info = env.step(LIBERO_DUMMY_ACTION)
                        t += 1
                        continue

                    # Get preprocessed image
                    # IMPORTANT: rotate 180 degrees to match train preprocessing
                    img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
                    wrist_img = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
                    img = image_tools.convert_to_uint8(
                        image_tools.resize_with_pad(img, args.resize_size, args.resize_size)
                    )
                    wrist_img = image_tools.convert_to_uint8(
                        image_tools.resize_with_pad(wrist_img, args.resize_size, args.resize_size)
                    )

                    # Save preprocessed image for replay video
                    replay_images.append(img)

                    # Show a live window so the human can see what they're steering.
                    if args.steering or args.demo_steering:
                        _show_frame(obs)

                    if not action_plan:
                        # Finished executing previous action chunk -- compute new chunk
                        # Prepare observations dict
                        element = {
                            "observation/image": img,
                            "observation/wrist_image": wrist_img,
                            "observation/state": np.concatenate(
                                (
                                    obs["robot0_eef_pos"],
                                    _quat2axisangle(obs["robot0_eef_quat"]),
                                    obs["robot0_gripper_qpos"],
                                )
                            ),
                            "prompt": str(task_description),
                        }

                        # Flow Control: attach a steering hint (if any). The server turns it into a
                        # reference action chunk and runs Flow Reversal Steering; with no hint it falls
                        # back to the autonomous base policy.
                        if args.demo_steering:
                            # Demonstration steering: window into the recorded gesture, paced by rollout
                            # progress (demo_strategy_steering.md §F v1). Dense (window, 7) chunk.
                            steps_done = max(t - args.num_steps_wait, 0)
                            chunk = _demo_steering.reference_window(
                                demo_actions, steps_done, max_steps, args.demo_window
                            )
                            element["steering"] = (chunk * args.demo_steering_magnitude).astype(np.float32)
                            logging.info(
                                f"[demo-steering] replan at step {steps_done}/{max_steps} "
                                f"(p={min(steps_done / max(max_steps, 1), 1.0):.2f})"
                            )
                        elif args.steering:
                            steer = _current_steering(args.steering_magnitude)
                            if steer is not None:
                                element["steering"] = steer
                                logging.info(f"[steering] replan with hint: key={_pressed_key!r} -> {steer}")
                            else:
                                logging.info("[steering] replan autonomous (no key held)")

                        # Query model to get action
                        action_chunk = client.infer(element)["actions"]
                        assert (
                            len(action_chunk) >= args.replan_steps
                        ), f"We want to replan every {args.replan_steps} steps, but policy only predicts {len(action_chunk)} steps."
                        action_plan.extend(action_chunk[: args.replan_steps])

                    action = action_plan.popleft()

                    # Execute action in environment
                    obs, reward, done, info = env.step(action.tolist())
                    if done:
                        task_successes += 1
                        total_successes += 1
                        break
                    t += 1

                except Exception as e:
                    logging.error(f"Caught exception: {e}")
                    break

            task_episodes += 1
            total_episodes += 1

            # Save a replay video of the episode
            suffix = "success" if done else "failure"
            task_segment = task_description.replace(" ", "_")
            imageio.mimwrite(
                pathlib.Path(args.video_out_path) / f"rollout_{task_segment}_{suffix}.mp4",
                [np.asarray(x) for x in replay_images],
                fps=10,
            )

            # Log current results
            logging.info(f"Success: {done}")
            logging.info(f"# episodes completed so far: {total_episodes}")
            logging.info(f"# successes: {total_successes} ({total_successes / total_episodes * 100:.1f}%)")

        # Log final results
        logging.info(f"Current task success rate: {float(task_successes) / float(task_episodes)}")
        logging.info(f"Current total success rate: {float(total_successes) / float(total_episodes)}")

    logging.info(f"Total success rate: {float(total_successes) / float(total_episodes)}")
    logging.info(f"Total episodes: {total_episodes}")

    if keyboard_listener is not None:
        keyboard_listener.stop()
        import cv2

        cv2.destroyAllWindows()


def _get_libero_env(task, resolution, seed):
    """Initializes and returns the LIBERO environment, along with the task description."""
    task_description = task.language
    task_bddl_file = pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    env_args = {"bddl_file_name": task_bddl_file, "camera_heights": resolution, "camera_widths": resolution}
    env = OffScreenRenderEnv(**env_args)
    env.seed(seed)  # IMPORTANT: seed seems to affect object positions even when using fixed initial state
    return env, task_description


def _quat2axisangle(quat):
    """
    Copied from robosuite: https://github.com/ARISE-Initiative/robosuite/blob/eafb81f54ffc104f905ee48a16bb15f059176ad3/robosuite/utils/transform_utils.py#L490C1-L512C55
    """
    # clip quaternion
    if quat[3] > 1.0:
        quat[3] = 1.0
    elif quat[3] < -1.0:
        quat[3] = -1.0

    den = np.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(den, 0.0):
        # This is (close to) a zero degree rotation, immediately return
        return np.zeros(3)

    return (quat[:3] * 2.0 * math.acos(quat[3])) / den


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    tyro.cli(eval_libero)
