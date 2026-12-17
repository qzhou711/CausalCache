from __future__ import annotations

from collections import Counter

import pytest
import torch

from experiments.robotwin.mddit_calibration import (
    PHASE_NAMES,
    RoboTwinMDDiTCalibrationCapture,
)


def _infer_kwargs() -> dict[str, object]:
    return {
        "context": torch.randn(1, 8, 16),
        "context_mask": torch.ones(1, 8, dtype=torch.bool),
        "input_image": torch.randn(1, 3, 32, 32),
        "proprio": torch.randn(1, 14),
        "initial_action_noise": torch.randn(1, 24, 14),
        "action_horizon": 24,
        "negative_prompt": "",
        "text_cfg_scale": 1.0,
        "num_inference_steps": 10,
        "sigma_shift": None,
        "seed": 0,
        "rand_device": "cpu",
        "tiled": False,
        "num_video_frames": 3,
    }


def test_temporal_balanced_capture_commits_two_slots(tmp_path) -> None:
    capture = RoboTwinMDDiTCalibrationCapture(
        bank_dir=tmp_path,
        task_name="adjust_bottle",
        task_config="demo_clean",
        run_id="test",
        max_samples=10,
    )
    kwargs = _infer_kwargs()
    prediction = {"action": torch.randn(24, 14)}

    for episode_idx, chunks in ((1, 9), (2, 11)):
        for chunk_idx in range(chunks):
            capture.stage(
                instruction="adjust the bottle",
                infer_kwargs=kwargs,
                prediction=prediction,
                episode_idx=episode_idx,
                env_step=chunk_idx * 8,
                chunk_idx=chunk_idx,
            )
        assert capture.finalize_episode() == 5

    samples = sorted((tmp_path / "samples").glob("*.pt"))
    assert len(samples) == 10
    payloads = [
        torch.load(path, map_location="cpu", weights_only=False) for path in samples
    ]
    assert Counter(str(row["phase"]) for row in payloads) == Counter(
        {phase: 2 for phase in PHASE_NAMES}
    )
    assert {
        (str(row["phase"]), int(row["phase_slot"])) for row in payloads
    } == {(phase, slot) for phase in PHASE_NAMES for slot in (0, 1)}
    assert capture.complete


def test_short_episode_commits_each_unique_chunk(tmp_path) -> None:
    capture = RoboTwinMDDiTCalibrationCapture(
        bank_dir=tmp_path,
        task_name="adjust_bottle",
        task_config="demo_randomized",
        run_id="short",
        max_samples=10,
    )
    kwargs = _infer_kwargs()
    prediction = {"action": torch.randn(24, 14)}
    for chunk_idx in range(4):
        capture.stage(
            instruction="adjust the bottle",
            infer_kwargs=kwargs,
            prediction=prediction,
            episode_idx=1,
            env_step=chunk_idx * 8,
            chunk_idx=chunk_idx,
        )
    assert capture.finalize_episode() == 4
    samples = sorted((tmp_path / "samples").glob("*.pt"))
    assert len(samples) == 4
    payloads = [
        torch.load(path, map_location="cpu", weights_only=False) for path in samples
    ]
    assert [row["phase_idx"] for row in payloads] == [0, 1, 3, 4]
    assert all(row["episode_num_chunks"] == 4 for row in payloads)
    assert not list((tmp_path / "staging").glob("*.pt"))


def test_opt_in_full_trajectory_does_not_truncate_at_quintile_quota(tmp_path, monkeypatch):
    monkeypatch.setenv("ROBOTWIN_MDDIT_CAPTURE_ALL_CHUNKS", "1")
    capture = RoboTwinMDDiTCalibrationCapture(
        bank_dir=tmp_path, task_name="adjust_bottle", task_config="demo_clean",
        run_id="dense", max_samples=5,
    )
    kwargs = _infer_kwargs()
    prediction = {"action": torch.randn(24, 14)}
    for episode, count in ((1, 9), (2, 3)):
        for chunk in range(count):
            capture.stage(instruction="adjust bottle", infer_kwargs=kwargs, prediction=prediction,
                          episode_idx=episode, env_step=chunk * 24, chunk_idx=chunk)
        assert capture.finalize_episode() == count
    samples = [torch.load(p, weights_only=False) for p in (tmp_path / "samples").glob("*.pt")]
    assert len(samples) == 12
    assert not capture.complete
    assert all(s["capture_mode"] == "full_trajectory" and s["phase_slot"] == -1 for s in samples)
    assert not list((tmp_path / "staging").glob("*.pt"))
    for episode, count in ((1, 9), (2, 3)):
        selected = sorted((s for s in samples if s["episode_idx"] == episode), key=lambda s: s["chunk_idx"])
        assert [s["chunk_idx"] for s in selected] == list(range(count))
        assert all(s["episode_num_chunks"] == count for s in selected)
        assert selected[0]["normalized_progress"] == 0
        assert selected[-1]["normalized_progress"] == 1


def test_dense_and_window_capture_cannot_mix(tmp_path, monkeypatch):
    monkeypatch.setenv("ROBOTWIN_MDDIT_CAPTURE_ALL_CHUNKS", "1")
    monkeypatch.setenv("ROBOTWIN_MDDIT_CAPTURE_WINDOW_MANIFEST", "must_not_be_read.jsonl")
    with pytest.raises(ValueError, match="mutually exclusive"):
        RoboTwinMDDiTCalibrationCapture(bank_dir=tmp_path, task_name="adjust_bottle",
                                       task_config="demo_clean", run_id="test")
