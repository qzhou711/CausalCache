import types
import unittest

import torch
import torch.nn as nn

from fastwam.models.wan22.mot import MoT


class _Block(nn.Module):
    def __init__(self, delta):
        super().__init__()
        self.delta = float(delta)


class _Expert(nn.Module):
    def __init__(self, deltas):
        super().__init__()
        self.blocks = nn.ModuleList([_Block(delta) for delta in deltas])
        self.num_heads = 1
        self.attn_head_dim = 1


def _build_fake_mot():
    mot = MoT(
        {"video": _Expert([1.0, 2.0]), "action": _Expert([1.0, 2.0])},
        mot_checkpoint_mixed_attn=False,
    )

    def build_io(self, expert, block, x, freqs, t_mod):
        scalar = torch.zeros((), dtype=x.dtype, device=x.device)
        return x, x, x, x, scalar, scalar, scalar, scalar, False

    def mixed_attention(self, q_cat, k_cat, v_cat, attention_mask):
        return q_cat

    def apply_post(
        self,
        block,
        residual_x,
        gate_msa,
        shift_mlp,
        scale_mlp,
        gate_mlp,
        use_gradient_checkpointing,
        mixed_slice,
        context_payload,
    ):
        return residual_x + block.delta

    mot._build_expert_attention_io = types.MethodType(build_io, mot)
    mot._mixed_attention = types.MethodType(mixed_attention, mot)
    mot._apply_post_with_optional_checkpoint = types.MethodType(apply_post, mot)
    return mot


def _forward(mot, x, *, step_idx, state=None, matrix=None, enabled=True):
    video_kv = [
        {
            "k": torch.zeros((1, 1, 1)),
            "v": torch.zeros((1, 1, 1)),
        }
        for _ in range(2)
    ]
    return mot.forward_action_with_video_cache(
        action_tokens=x,
        action_freqs=torch.zeros_like(x),
        action_t_mod=torch.zeros_like(x),
        action_context_payload=None,
        video_kv_cache=video_kv,
        attention_mask=torch.ones((2, 2), dtype=torch.bool),
        video_seq_len=1,
        residual_cache_enabled=enabled,
        residual_cache_policy="mddit_static" if enabled else "none",
        residual_cache_step_idx=step_idx,
        residual_cache_state=state,
        residual_cache_static_policy=matrix,
    )


def _forward_budget_rank(mot, x, *, step_idx, state, k=1, full_steps="3-5,8"):
    video_kv = [
        {"k": torch.zeros((1, 1, 1)), "v": torch.zeros((1, 1, 1))}
        for _ in range(2)
    ]
    return mot.forward_action_with_video_cache(
        action_tokens=x,
        action_freqs=torch.zeros_like(x),
        action_t_mod=torch.zeros_like(x),
        action_context_payload=None,
        video_kv_cache=video_kv,
        attention_mask=torch.ones((2, 2), dtype=torch.bool),
        video_seq_len=1,
        residual_cache_enabled=True,
        residual_cache_policy="budget_rank",
        residual_cache_step_idx=step_idx,
        residual_cache_state=state,
        residual_cache_layers="0-1",
        residual_cache_budget_rank_k=k,
        residual_cache_budget_rank_step=7,
        residual_cache_budget_rank_full_steps=full_steps,
    )


class MDDiTStaticExecutorTest(unittest.TestCase):
    def setUp(self):
        self.mot = _build_fake_mot()
        self.x = torch.zeros((1, 1, 1))
        self.all_full = [[2, 2], [2, 2]]

    def test_all_full_matches_original_execution(self):
        baseline = _forward(
            self.mot, self.x, step_idx=0, enabled=False
        )
        state = {}
        static = _forward(
            self.mot,
            self.x,
            step_idx=0,
            state=state,
            matrix=self.all_full,
        )
        torch.testing.assert_close(static, baseline, rtol=0, atol=0)
        self.assertEqual(state["stats"]["num_real_blocks"], 2)
        self.assertEqual(state["stats"]["num_cached_blocks"], 0)
        self.assertEqual(state["stats"]["num_skipped_blocks"], 0)

    def test_single_cache_reuses_previous_residual(self):
        matrix = [[2, 2], [1, 2]]
        state = {}
        first = _forward(
            self.mot, self.x, step_idx=0, state=state, matrix=matrix
        )
        second = _forward(
            self.mot, self.x, step_idx=1, state=state, matrix=matrix
        )
        torch.testing.assert_close(first, torch.tensor([[[3.0]]]))
        torch.testing.assert_close(second, torch.tensor([[[3.0]]]))
        self.assertEqual(state["stats"]["num_cached_blocks"], 1)
        self.assertEqual(state["stats"]["num_real_blocks"], 3)
        self.assertEqual(state["stats"]["steps"][1]["cached_layers"], [0])

    def test_single_skip_omits_block_residual(self):
        matrix = [[2, 2], [0, 2]]
        state = {}
        _forward(self.mot, self.x, step_idx=0, state=state, matrix=matrix)
        second = _forward(
            self.mot, self.x, step_idx=1, state=state, matrix=matrix
        )
        torch.testing.assert_close(second, torch.tensor([[[2.0]]]))
        self.assertEqual(state["stats"]["num_skipped_blocks"], 1)
        self.assertEqual(state["stats"]["steps"][1]["skipped_layers"], [0])

    def test_counterfactual_probe_uses_decision_pre_layer_input(self):
        matrix = [[2, 2], [1, 2]]
        state = {
            "prev_residuals": {0: torch.ones_like(self.x)},
            "prev_residual_delta_rel": {0: 0.25},
            "prev_layer_inputs": {0: torch.zeros_like(self.x)},
            "track_input_layers": {0},
            "capture_probe_layers": {0},
            "probe_features": {},
        }
        out = _forward(
            self.mot,
            torch.ones_like(self.x),
            step_idx=1,
            state=state,
            matrix=matrix,
        )

        torch.testing.assert_close(out, torch.tensor([[[4.0]]]))
        features = state["probe_features"][0]
        self.assertAlmostEqual(features["hidden_delta_rel_current"], 1.0)
        self.assertAlmostEqual(features["hidden_cosine_distance"], 1.0)
        self.assertAlmostEqual(features["cached_residual_rel_hidden"], 1.0)
        self.assertEqual(features["residual_score"], 0.25)
        self.assertEqual(state["stats"]["num_cached_blocks"], 1)

    def test_budget_rank_caches_exact_bottom_k_at_rank_step(self):
        state = {
            "prev_residuals": {0: torch.ones_like(self.x), 1: 2 * torch.ones_like(self.x)},
            "prev_residual_delta_rel": {0: 0.20, 1: 0.05},
        }
        out = _forward_budget_rank(self.mot, self.x, step_idx=6, state=state, k=1)

        torch.testing.assert_close(out, torch.tensor([[[3.0]]]))
        step = state["stats"]["steps"][0]
        self.assertEqual(step["budget_rank_selected_layers"], [1])
        self.assertEqual(step["cached_layers"], [1])
        self.assertEqual(step["real_layers"], [0])
        self.assertEqual(state["stats"]["num_cached_blocks"], 1)

    def test_budget_rank_full_cache_step_uses_all_candidate_layers(self):
        state = {
            "prev_residuals": {0: torch.ones_like(self.x), 1: 2 * torch.ones_like(self.x)},
            "prev_residual_delta_rel": {0: 0.20, 1: 0.05},
        }
        out = _forward_budget_rank(self.mot, self.x, step_idx=2, state=state, k=1)

        torch.testing.assert_close(out, torch.tensor([[[3.0]]]))
        step = state["stats"]["steps"][0]
        self.assertEqual(step["cached_layers"], [0, 1])
        self.assertEqual(step["real_layers"], [])

    def test_budget_rank_missing_score_is_ranked_after_finite_score(self):
        state = {
            "prev_residuals": {0: torch.ones_like(self.x), 1: 2 * torch.ones_like(self.x)},
            "prev_residual_delta_rel": {1: 0.20},
        }
        _forward_budget_rank(self.mot, self.x, step_idx=6, state=state, k=1)

        step = state["stats"]["steps"][0]
        self.assertEqual(step["budget_rank_selected_layers"], [1])
        self.assertIsNone(step["budget_rank_scores"]["0"])


if __name__ == "__main__":
    unittest.main()
