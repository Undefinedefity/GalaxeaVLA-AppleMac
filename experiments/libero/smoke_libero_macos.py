"""Render a short, model-free LIBERO episode on macOS."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import rootutils

rootutils.setup_root(__file__, indicator=".python-version", pythonpath=True)

from experiments.libero.libero_eval_utils import (  # noqa: E402
    LIBERO_DUMMY_ACTION,
    ensure_libero_config,
    ensure_libero_import,
    extract_libero_images,
    get_libero_env,
    load_libero_init_states,
    save_rollout_video,
)

logger = logging.getLogger(__name__)


def _validate_observation(obs: dict, resolution: int) -> dict[str, list[int]]:
    expected_image_shape = (resolution, resolution, 3)
    required_shapes = {
        "agentview_image": expected_image_shape,
        "robot0_eye_in_hand_image": expected_image_shape,
        "robot0_eef_pos": (3,),
        "robot0_eef_quat": (4,),
    }
    actual: dict[str, list[int]] = {}
    for key, expected in required_shapes.items():
        if key not in obs:
            raise ValueError(f"LIBERO observation is missing {key!r}")
        shape = tuple(np.asarray(obs[key]).shape)
        if shape != expected:
            raise ValueError(f"LIBERO {key} shape is {shape}, expected {expected}")
        actual[key] = list(shape)

    gripper_shape = tuple(np.asarray(obs.get("robot0_gripper_qpos")).shape)
    if not gripper_shape or int(np.prod(gripper_shape)) < 1:
        raise ValueError(f"Invalid robot0_gripper_qpos shape: {gripper_shape}")
    actual["robot0_gripper_qpos"] = list(gripper_shape)
    return actual


def run_smoke(args: argparse.Namespace) -> dict:
    ensure_libero_import()
    ensure_libero_config()
    from libero.libero import benchmark

    suite = benchmark.get_benchmark_dict()[args.suite]()
    if not 0 <= args.task_id < suite.n_tasks:
        raise ValueError(f"task_id must be in [0, {suite.n_tasks}), got {args.task_id}")

    task = suite.get_task(args.task_id)
    initial_states = load_libero_init_states(suite, args.task_id)
    if len(initial_states) == 0:
        raise ValueError("LIBERO init-state file is empty")

    env, task_description = get_libero_env(task, args.resolution, args.seed)
    frames: list[dict[str, np.ndarray]] = []
    steps_completed = 0
    try:
        env.reset()
        obs = env.set_init_state(initial_states[0])
        shapes = _validate_observation(obs, args.resolution)
        frames.append(extract_libero_images(obs))
        for _ in range(args.steps):
            obs, _reward, done, _info = env.step(LIBERO_DUMMY_ACTION)
            _validate_observation(obs, args.resolution)
            frames.append(extract_libero_images(obs))
            steps_completed += 1
            if done:
                break
    finally:
        env.close()

    video_path = save_rollout_video(
        args.output_dir,
        task_description,
        episode_idx=0,
        success=False,
        replay_images=frames,
        fps=10,
        source_fps=20,
    )
    if video_path is None or not video_path.is_file() or video_path.stat().st_size == 0:
        raise RuntimeError("LIBERO smoke video was not created")

    result = {
        "suite": args.suite,
        "task_id": args.task_id,
        "task_description": task_description,
        "resolution": args.resolution,
        "steps_requested": args.steps,
        "steps_completed": steps_completed,
        "observation_shapes": shapes,
        "video": str(video_path.resolve()),
    }
    summary_path = args.output_dir / "smoke_summary.json"
    summary_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    logger.info("LIBERO smoke passed; video=%s summary=%s", video_path, summary_path)
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Model-free LIBERO offscreen rendering smoke")
    parser.add_argument("--suite", default="libero_goal")
    parser.add_argument("--task_id", type=int, default=0)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--resolution", type=int, default=256)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--output_dir", type=Path, default=Path("outputs/libero_macos_smoke")
    )
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    run_smoke(args)


if __name__ == "__main__":
    main()
