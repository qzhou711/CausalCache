import itertools
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from smolvla_cache.objective import JOINTS, action_to_radians, compile_mask, cvar
from smolvla_cache.runtime import ResidualCache, validate_mask


def test_mask_contract():
    mask = validate_mask([[0, 0], [1, 0]], 2, 2)
    assert mask.dtype == bool and mask.sum() == 1
    for invalid in ([[1, 0], [0, 0]], [[0, 0], [2, 0]], [[0, 0]], [[0, 0], [np.nan, 0]]):
        with pytest.raises(ValueError):
            validate_mask(invalid, 2, 2)


def test_cvar_fractional_boundary_and_ties():
    assert cvar([0, 1, 2, 3], .5) == 2.5
    assert cvar([0, 1, 2, 3], .625) == pytest.approx(8 / 3)
    assert cvar([2] * 8) == pytest.approx(2)
    assert cvar(range(8), .9) == pytest.approx(7)
    assert cvar(range(8), 0) == pytest.approx(3.5)


def test_compiler_matches_brute_force_and_protects_only_s1():
    costs = np.array([[1, 0, 3, 4], [0, 2, 4, 3], [1, 1, 0, 3]], dtype=float)
    mask, info = compile_mask(costs, 2, steps=3, layers=2, alpha=.5)
    optimal = min(cvar(costs[:, list(pair)].sum(axis=1), .5)
                  for pair in itertools.combinations(range(4), 2))
    assert mask[0].sum() == 0 and mask.sum() == 2
    assert info["surrogate_cvar"] == pytest.approx(optimal)
    # There is no hidden terminal/staleness protection.
    maximum, _ = compile_mask(costs, 4, 3, 2)
    np.testing.assert_equal(maximum, [[0, 0], [1, 1], [1, 1]])
    empty, _ = compile_mask(costs, 0, 3, 2)
    assert empty.sum() == 0


def test_so101_conversion_matches_motor_round_trip():
    calibration = {name: {"range_min": 1000, "range_max": 3000, "drive_mode": 0} for name in JOINTS}
    action = np.array([[-100, -50, 0, 50, 100, 20]], dtype=float)
    np.testing.assert_allclose(action_to_radians(action, calibration),
                               np.array([[-1000, -500, 0, 500, 1000]]) * 2 * np.pi / 4095)
    action[:, 5] = 90
    np.testing.assert_equal(action_to_radians(action, calibration),
                            action_to_radians(np.array([[-100, -50, 0, 50, 100, 0]]), calibration))
    assert action_to_radians(np.full((2, 6), 1000), calibration).max() <= np.pi


def test_chunk_reset_even_after_failure_and_budget_guard():
    expert = SimpleNamespace(num_expert_layers=2, forward=lambda **kwargs: None)
    policy = SimpleNamespace(training=False, config=SimpleNamespace(num_steps=2),
                             model=SimpleNamespace(vlm_with_expert=expert, sample_actions=lambda: None))
    control = ResidualCache(policy)
    control.set_mask([[0, 0], [1, 0]])
    with torch.inference_mode():
        with pytest.raises(RuntimeError, match="test failure"):
            with control.chunk():
                control.residuals[0] = torch.ones(2)
                raise RuntimeError("test failure")
        assert not control.running and control.residuals == []
        with pytest.raises(RuntimeError, match="count"):
            with control.chunk():
                pass
        with control.chunk():
            assert control.residuals == [None, None]
            control.step, control.count_cache, control.count_compute = 2, 1, 3
        assert control.last_stats["cached_blocks"] == 1
    with pytest.raises(RuntimeError, match="no-grad"):
        with control.chunk():
            pass


def test_fk_known_pose_and_gripper_independence(tmp_path):
    pytest.importorskip("pytorch_kinematics")
    import json
    from smolvla_cache.objective import SO101Pose
    # Known analytic chain: five z joints, followed by a 1 m tool offset.
    xml = '<robot name="test"><link name="base"/>'
    parent = "base"
    for name in JOINTS:
        child = name + "_link"
        xml += (f'<link name="{child}"/><joint name="{name}" type="revolute">'
                f'<parent link="{parent}"/><child link="{child}"/><axis xyz="0 0 1"/>'
                '<limit lower="-3.2" upper="3.2" effort="10" velocity="10"/></joint>')
        parent = child
    xml += (f'<link name="gripper_frame_link"/><joint name="tool" type="fixed">'
            f'<parent link="{parent}"/><child link="gripper_frame_link"/>'
            '<origin xyz="1 0 0"/></joint></robot>')
    urdf = tmp_path / "robot.urdf"
    urdf.write_text('<?xml version="1.0" encoding="utf-8"?>' + xml)
    calibration = {name: {"range_min": 1000, "range_max": 3000, "drive_mode": 0} for name in JOINTS}
    config = tmp_path / "calibration.json"
    config.write_text(json.dumps(calibration))
    pose = SO101Pose(urdf, config)
    action = np.zeros((1, 6))
    np.testing.assert_allclose(pose.transform(action)[0], np.eye(4) + np.array(
        [[0, 0, 0, 1], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]), atol=1e-12)
    action[0, 0] = 50
    theta = action_to_radians(action, calibration).sum()
    np.testing.assert_allclose(pose.transform(action)[0, :3, 3], [np.cos(theta), np.sin(theta), 0], atol=1e-12)
    difference = pose.components(action, np.zeros_like(action))
    assert difference[1] == pytest.approx(theta ** 2)
    action[0, 5] = 100
    np.testing.assert_allclose(pose.components(action, np.zeros_like(action)), difference)


def test_cached_residual_is_last_real_not_recomputed_or_carried_between_chunks():
    from smolvla_cache.runtime import _cached_forward

    layer = SimpleNamespace(self_attn=SimpleNamespace(o_proj=torch.nn.Linear(2, 2, bias=False)),
                            post_attention_layernorm=torch.nn.Identity(), mlp=torch.nn.Identity())
    with torch.no_grad():
        layer.self_attn.o_proj.weight.copy_(torch.eye(2))
    attention_calls = []

    def attention(layers, inputs, index, positions, mask, batch, head_dim, **kwargs):
        attention_calls.append(index)
        return [inputs[1] * 2], kwargs["past_key_values"]

    expert = SimpleNamespace(num_expert_layers=1, forward=lambda **kwargs: ("prefix", {}),
                             attention_mode="cross_attn", self_attn_every_n_layers=2,
                             get_vlm_model=lambda: SimpleNamespace(text_model=None),
                             lm_expert=SimpleNamespace(norm=torch.nn.Identity()),
                             get_model_layers=lambda _: [[None], [layer]],
                             vlm=SimpleNamespace(config=SimpleNamespace(text_config=SimpleNamespace(head_dim=2))),
                             forward_attn_layer=attention, forward_cross_attn_layer=attention)
    policy = SimpleNamespace(training=False, config=SimpleNamespace(num_steps=3),
                             model=SimpleNamespace(vlm_with_expert=expert, sample_actions=lambda: None))
    control = ResidualCache(policy)
    control.set_mask([[0], [1], [1]])
    kv = {0: {"constant": torch.ones(2)}}
    with torch.inference_mode(), control.chunk():
        for step, value in enumerate([1., 7., -3.]):
            hidden = torch.full((1, 1, 2), value)
            outputs, returned_kv = _cached_forward(
                expert, control, inputs_embeds=[None, hidden], past_key_values=kv,
                use_cache=True, fill_kv_cache=False, position_ids=None, attention_mask=None)
            # Real layer maps x -> 6x; later cached steps add the first residual 5.
            expected = 6. if step == 0 else value + 5
            torch.testing.assert_close(outputs[1], torch.full_like(hidden, expected))
            assert returned_kv is kv
    assert attention_calls == [0]
    assert control.last_stats["cached_blocks"] == 2
