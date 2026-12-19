import numpy as np

from experiments.libero.libero_eval_utils import (
    build_libero_raw_obs,
    compose_libero_live_frame,
    compose_libero_video_frame,
    resample_video_frame_indices,
)


def test_live_frame_contains_two_scaled_cameras_and_header():
    obs = {
        "agentview_image": np.full((720, 720, 3), 10, dtype=np.uint8),
        "robot0_eye_in_hand_image": np.full((720, 720, 3), 20, dtype=np.uint8),
    }

    frame = compose_libero_live_frame(
        obs,
        "open the drawer",
        step=12,
        image_resolution=256,
    )

    assert frame.dtype == np.uint8
    assert frame.shape == (570, 1024, 3)
    assert np.all(frame[-1, 0] == 10)
    assert np.all(frame[-1, -1] == 20)


def test_high_resolution_recording_is_separate_from_model_input():
    obs = {
        "agentview_image": np.full((720, 720, 3), 10, dtype=np.uint8),
        "robot0_eye_in_hand_image": np.full((720, 720, 3), 20, dtype=np.uint8),
        "robot0_eef_pos": np.zeros(3, dtype=np.float32),
        "robot0_eef_quat": np.array([0, 0, 0, 1], dtype=np.float32),
        "robot0_gripper_qpos": np.array([0.02, -0.02], dtype=np.float32),
    }

    raw_obs, recording_images = build_libero_raw_obs(
        obs,
        "open the drawer",
        image_resolution=256,
    )

    assert raw_obs["images"]["image"].shape == (3, 256, 256)
    assert raw_obs["images"]["wrist_image"].shape == (3, 256, 256)
    assert recording_images["image"].shape == (720, 720, 3)
    assert recording_images["wrist_image"].shape == (720, 720, 3)


def test_video_fps_resampling_preserves_timeline_duration():
    assert resample_video_frame_indices(4, source_fps=20, target_fps=60) == [
        0,
        0,
        0,
        1,
        1,
        1,
        2,
        2,
        2,
        3,
        3,
        3,
    ]
    assert resample_video_frame_indices(4, source_fps=20, target_fps=10) == [0, 2]


def test_recorded_frame_contains_policy_frequency_overlay():
    replay_frame = {
        "image": np.full((256, 256, 3), 10, dtype=np.uint8),
        "wrist_image": np.full((256, 256, 3), 20, dtype=np.uint8),
        "telemetry": {
            "step": 12,
            "inference_ms": 500.0,
            "inference_call": 2,
            "action_chunk_step": 3,
            "action_chunk_size": 10,
        },
    }

    frame = compose_libero_video_frame(
        replay_frame,
        "open the drawer",
        source_fps=20,
        target_fps=60,
    )

    assert frame.shape == (256, 512, 3)
    assert frame.dtype == np.uint8
    assert not np.all(frame[10, 10] == 10)
    assert np.all(frame[-1, 0] == 10)
    assert np.all(frame[-1, -1] == 20)
