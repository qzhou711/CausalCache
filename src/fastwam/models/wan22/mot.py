from __future__ import annotations

import math
from typing import Any, Dict, Optional

import torch
import torch.nn as nn

from .wan_video_dit import flash_attention, modulate, rope_apply
from fastwam.utils.logging_config import get_logger

logger = get_logger(__name__)


class MoT(nn.Module):
    def __init__(
        self,
        mixtures: Dict[str, nn.Module],
        mot_checkpoint_mixed_attn: bool = True,
    ):
        super().__init__()
        if not mixtures:
            raise ValueError("`mixtures` cannot be empty.")
        if "video" not in mixtures or "action" not in mixtures:
            raise ValueError("`mixtures` must include both 'video' and 'action' experts.")

        self.mixtures = nn.ModuleDict(mixtures)
        self.expert_order = list(self.mixtures.keys())
        self.mot_checkpoint_mixed_attn = mot_checkpoint_mixed_attn
        if mot_checkpoint_mixed_attn:
            logger.info("Using gradient checkpointing for mixture attention. This will save memory but use more computation.")

        first_expert = self.mixtures[self.expert_order[0]]
        self.num_layers = len(first_expert.blocks)
        self.num_heads = first_expert.num_heads
        self.attn_head_dim = first_expert.attn_head_dim

        for name in self.expert_order[1:]:
            expert = self.mixtures[name]
            if len(expert.blocks) != self.num_layers:
                raise ValueError(
                    f"All experts must have same number of layers; got {self.num_layers} and {len(expert.blocks)}"
                )
            if expert.num_heads != self.num_heads:
                raise ValueError(
                    f"All experts must have same num_heads; got {self.num_heads} and {expert.num_heads}"
                )
            if expert.attn_head_dim != self.attn_head_dim:
                raise ValueError(
                    "All experts must have same attn_head_dim; "
                    f"got {self.attn_head_dim} and {expert.attn_head_dim}"
                )
        
        logger.info(f"Initialized MoT with experts: {self.expert_order}, num_layers={self.num_layers}")
        for name in self.expert_order:
            expert = self.mixtures[name]
            logger.info(f"  Expert '{name}': num_params={sum(p.numel() for p in expert.parameters()) / 1e9:.2f} B")

    @staticmethod
    def _split_modulation(block, t_mod: torch.Tensor):
        has_seq = len(t_mod.shape) == 4
        chunk_dim = 2 if has_seq else 1

        base_mod = block.modulation.to(dtype=t_mod.dtype, device=t_mod.device)
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (base_mod + t_mod).chunk(6, dim=chunk_dim)
        if has_seq:
            # means t_mod has separate modulation for each token, otherwise same modulation for all tokens in the block
            shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
                shift_msa.squeeze(2),
                scale_msa.squeeze(2),
                gate_msa.squeeze(2),
                shift_mlp.squeeze(2),
                scale_mlp.squeeze(2),
                gate_mlp.squeeze(2),
            )
        return shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp

    def _mixed_attention(
        self,
        q_cat: torch.Tensor,
        k_cat: torch.Tensor,
        v_cat: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        attn_mask = attention_mask.to(device=q_cat.device) if attention_mask is not None else None

        def _forward(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            return flash_attention(q=q, k=k, v=v, num_heads=self.num_heads, ctx_mask=attn_mask)

        if self.mot_checkpoint_mixed_attn and self.training:
            return torch.utils.checkpoint.checkpoint(
                _forward,
                q_cat,
                k_cat,
                v_cat,
                use_reentrant=False,
            )
        return _forward(q_cat, k_cat, v_cat)

    @staticmethod
    def _parse_index_spec(spec: Any, default: set[int]) -> set[int]:
        if spec is None:
            return set(default)
        if isinstance(spec, str):
            text = spec.strip()
            if not text or text.lower() in {"none", "null", "default"}:
                return set(default)
            values: set[int] = set()
            for part in text.split(","):
                part = part.strip()
                if not part:
                    continue
                if "-" in part:
                    start_s, end_s = part.split("-", 1)
                    start = int(start_s)
                    end = int(end_s)
                    lo, hi = sorted((start, end))
                    values.update(range(lo, hi + 1))
                else:
                    values.add(int(part))
            return values
        return {int(x) for x in spec}

    @staticmethod
    def _apply_expert_post_block(
        block,
        residual_x: torch.Tensor,
        mixed_attn_out: torch.Tensor,
        gate_msa: torch.Tensor,
        shift_mlp: torch.Tensor,
        scale_mlp: torch.Tensor,
        gate_mlp: torch.Tensor,
        context_payload: Optional[dict],
    ) -> torch.Tensor:
        x = block.gate(residual_x, gate_msa, block.self_attn.o(mixed_attn_out))

        if context_payload is not None:
            context = context_payload.get("context")
            if context is not None:
                context_mask = context_payload.get("mask")
                if context_mask is not None and context_mask.dim() == 3:
                    context_mask = context_mask.unsqueeze(1)
                x = x + block.cross_attn(block.norm3(x), context, ctx_mask=context_mask)

        mlp_input = modulate(block.norm2(x), shift_mlp, scale_mlp)
        x = block.gate(x, gate_mlp, block.ffn(mlp_input))
        return x

    def _build_expert_attention_io(
        self,
        expert,
        block,
        x: torch.Tensor,
        freqs: torch.Tensor,
        t_mod: torch.Tensor,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        bool,
    ]:
        """Build per-expert attention tensors and post-block states.

        Args:
            expert: Expert module that owns this `block`; only used to read
                `use_gradient_checkpointing`.
            block: Transformer block for current layer (`expert.blocks[layer_idx]`).
            x: Current expert tokens, shape [B, S, D].
            freqs: RoPE frequencies aligned with token sequence, shape [S, 1, rope_dim].
            t_mod: Time modulation tensor for this expert/layer.

        Returns:
            q: Query after q-proj, RMSNorm, and RoPE, shape [B, S, H*Dh].
            k: Key after k-proj, RMSNorm, and RoPE, shape [B, S, H*Dh].
            v: Value after v-proj, shape [B, S, H*Dh].
            residual_x: Original input `x` for residual path in post block.
            gate_msa: Gating tensor for self-attention residual branch.
            shift_mlp: Shift tensor for MLP modulation.
            scale_mlp: Scale tensor for MLP modulation.
            gate_mlp: Gating tensor for MLP residual branch.
            use_gradient_checkpointing: Whether this expert enables checkpointing.
        """
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self._split_modulation(block, t_mod)
        attn_input = modulate(block.norm1(x), shift_msa, scale_msa)

        q = block.self_attn.norm_q(block.self_attn.q(attn_input))
        k = block.self_attn.norm_k(block.self_attn.k(attn_input))
        v = block.self_attn.v(attn_input)

        q = rope_apply(q, freqs, block.num_heads)
        k = rope_apply(k, freqs, block.num_heads)

        use_gradient_checkpointing = bool(getattr(expert, "use_gradient_checkpointing", False))
        return (
            q,
            k,
            v,
            x,
            gate_msa,
            shift_mlp,
            scale_mlp,
            gate_mlp,
            use_gradient_checkpointing,
        )

    def _apply_post_with_optional_checkpoint(
        self,
        block,
        residual_x: torch.Tensor,
        gate_msa: torch.Tensor,
        shift_mlp: torch.Tensor,
        scale_mlp: torch.Tensor,
        gate_mlp: torch.Tensor,
        use_gradient_checkpointing: bool,
        mixed_slice: torch.Tensor,
        context_payload: Optional[dict],
    ) -> torch.Tensor:
        """Apply post-attention computations, with optional checkpointing.

        Args:
            block: Transformer block for current layer.
            residual_x: Residual input tokens before attention update, shape [B, S, D].
            gate_msa: Gating tensor used after mixed self-attention.
            shift_mlp: Shift tensor for MLP input modulation.
            scale_mlp: Scale tensor for MLP input modulation.
            gate_mlp: Gating tensor used after MLP.
            use_gradient_checkpointing: If True and training, checkpoint this post block.
            mixed_slice: Mixed-attention output for this expert, shape [B, S, H*Dh].
            context_payload: Optional dict for cross-attention.
                - `context`: encoder states [B, L, D]
                - `mask`: attention mask [B, S, L] or [B, 1, S, L]

        Returns:
            Updated expert tokens after self-attn residual, optional cross-attn, and MLP.
        """
        def _post_fn(
            _mixed_slice: torch.Tensor,
            _x: torch.Tensor,
            _gate_msa: torch.Tensor,
            _shift_mlp: torch.Tensor,
            _scale_mlp: torch.Tensor,
            _gate_mlp: torch.Tensor,
            _block=block,
            _context_payload=context_payload,
        ) -> torch.Tensor:
            return self._apply_expert_post_block(
                block=_block,
                residual_x=_x,
                mixed_attn_out=_mixed_slice,
                gate_msa=_gate_msa,
                shift_mlp=_shift_mlp,
                scale_mlp=_scale_mlp,
                gate_mlp=_gate_mlp,
                context_payload=_context_payload,
            )

        if use_gradient_checkpointing and self.training:
            return torch.utils.checkpoint.checkpoint(
                _post_fn,
                mixed_slice,
                residual_x,
                gate_msa,
                shift_mlp,
                scale_mlp,
                gate_mlp,
                use_reentrant=False,
            )
        return _post_fn(
            mixed_slice,
            residual_x,
            gate_msa,
            shift_mlp,
            scale_mlp,
            gate_mlp,
        )

    def prefill_video_cache(
        self,
        video_tokens: torch.Tensor,
        video_freqs: torch.Tensor,
        video_t_mod: torch.Tensor,
        video_context_payload: Optional[dict],
        video_attention_mask: torch.Tensor,
    ) -> list[dict[str, torch.Tensor]]:
        """Prefill video branch once and cache per-layer K/V for action denoising.

        Args:
            video_tokens: Video tokens before layer 0, shape [B, Sv, D].
            video_freqs: Video RoPE frequencies, shape [Sv, 1, rope_dim].
            video_t_mod: Video time modulation tensor.
            video_context_payload: Optional dict for video cross-attention.
                - `context`: encoder states [B, L, D]
                - `mask`: attention mask [B, Sv, L] or [B, 1, Sv, L]
            video_attention_mask: Video self-attention mask, shape [Sv, Sv].

        Returns:
            Layer-wise cache list with length `num_layers`.
            Each entry contains:
                - `k`: video key tensor [B, Sv, H*Dh]
                - `v`: video value tensor [B, Sv, H*Dh]
        """
        if "video" not in self.mixtures:
            raise ValueError("MoT requires `video` expert for `prefill_video_cache`.")
        if video_attention_mask.ndim != 2:
            raise ValueError(
                f"`video_attention_mask` must be 2D [S,S], got shape {tuple(video_attention_mask.shape)}"
            )
        if video_attention_mask.shape[0] != video_attention_mask.shape[1]:
            raise ValueError(
                f"`video_attention_mask` must be square, got shape {tuple(video_attention_mask.shape)}"
            )
        if video_attention_mask.shape[0] != video_tokens.shape[1]:
            raise ValueError(
                "`video_attention_mask` seq length mismatch: "
                f"mask={video_attention_mask.shape[0]} vs tokens={video_tokens.shape[1]}"
            )

        expert = self.mixtures["video"]
        x = video_tokens
        kv_cache: list[dict[str, torch.Tensor]] = []
        for layer_idx in range(self.num_layers):
            block = expert.blocks[layer_idx]
            # Build video Q/K/V from current layer input tokens.
            (
                q,
                k,
                v,
                residual_x,
                gate_msa,
                shift_mlp,
                scale_mlp,
                gate_mlp,
                use_gradient_checkpointing,
            ) = self._build_expert_attention_io(
                expert=expert,
                block=block,
                x=x,
                freqs=video_freqs,
                t_mod=video_t_mod,
            )
            # Video prefill uses only video self-attention mask.
            mixed = self._mixed_attention(
                q_cat=q,
                k_cat=k,
                v_cat=v,
                attention_mask=video_attention_mask,
            )
            # Update video tokens for the next layer and persist current layer K/V.
            x = self._apply_post_with_optional_checkpoint(
                block=block,
                residual_x=residual_x,
                gate_msa=gate_msa,
                shift_mlp=shift_mlp,
                scale_mlp=scale_mlp,
                gate_mlp=gate_mlp,
                use_gradient_checkpointing=use_gradient_checkpointing,
                mixed_slice=mixed,
                context_payload=video_context_payload,
            )
            kv_cache.append({"k": k, "v": v})
        return kv_cache

    def forward_action_with_video_cache(
        self,
        action_tokens: torch.Tensor,
        action_freqs: torch.Tensor,
        action_t_mod: torch.Tensor,
        action_context_payload: Optional[dict],
        video_kv_cache: list[dict[str, torch.Tensor]],
        attention_mask: torch.Tensor,
        video_seq_len: int,
        cross_attn_every_n_layers: int = 1,
        active_layers: Optional[list[int]] = None,
        kv_agg_layers: Optional[dict[int, list[int]]] = None,
        layer_gates: Optional[torch.Tensor] = None,
        residual_cache_enabled: bool = False,
        residual_cache_policy: str = "none",
        residual_cache_step_idx: Optional[int] = None,
        residual_cache_state: Optional[dict[str, Any]] = None,
        residual_cache_max_consecutive: int = 1,
        residual_cache_threshold: float = 0.04,
        residual_cache_layers: Any = "6-23",
        residual_cache_steps: Any = "3-8",
        residual_cache_static_policy: Any = None,
        residual_cache_budget_rank_k: int = 6,
        residual_cache_budget_rank_step: int = 7,
        residual_cache_budget_rank_full_steps: Any = "3-5,8",
    ) -> torch.Tensor:
        """Run action branch with cached video K/V instead of recomputing video tokens.

        Args:
            action_tokens: Action tokens before layer 0, shape [B, Sa, D].
            action_freqs: Action RoPE frequencies, shape [Sa, 1, rope_dim].
            action_t_mod: Action time modulation tensor.
            action_context_payload: Optional dict for action cross-attention.
            video_kv_cache: Layer-wise cached video K/V from `prefill_video_cache`.
            attention_mask: Joint [video+action] mask, shape [Sv+Sa, Sv+Sa].
            video_seq_len: Video token count `Sv` in the joint sequence prefix.
            cross_attn_every_n_layers: Apply cross-attention every N layers.
            active_layers: If set, only run these layer indices (e.g. [0,1,2,3,4,5,24,25,26,27,28,29]).
                None = run all 30 layers (default).
            kv_agg_layers: If set, maps an active layer index to a list of video KV layer
                indices whose K/V should be concatenated for that layer's mixed attention.
                E.g. {5: list(range(5,24))} means action layer 5 attends to video KV from layers 5-23.

        Returns:
            Updated action tokens after all layers, shape [B, Sa, D].
        """
        if "action" not in self.mixtures:
            raise ValueError("MoT requires `action` expert for `forward_action_with_video_cache`.")
        if len(video_kv_cache) != self.num_layers:
            raise ValueError(
                f"`video_kv_cache` must contain {self.num_layers} layers, got {len(video_kv_cache)}."
            )
        if attention_mask.ndim != 2:
            raise ValueError(f"`attention_mask` must be 2D [S,S], got shape {tuple(attention_mask.shape)}")
        if attention_mask.shape[0] != attention_mask.shape[1]:
            raise ValueError(f"`attention_mask` must be square, got shape {tuple(attention_mask.shape)}")

        action_seq_len = int(action_tokens.shape[1])
        total_seq_len = int(video_seq_len) + action_seq_len
        if attention_mask.shape[0] != total_seq_len:
            raise ValueError(
                "`attention_mask` seq length mismatch: "
                f"mask={attention_mask.shape[0]} vs expected_total={total_seq_len}"
            )
        # Use the action query rows from the joint [video+action] mask.
        action_attention_mask = attention_mask[video_seq_len:total_seq_len, :total_seq_len]

        layers_to_run = active_layers if active_layers is not None else list(range(self.num_layers))
        if kv_agg_layers is None:
            kv_agg_layers = {}

        residual_cache_enabled = bool(residual_cache_enabled)
        residual_cache_policy = str(residual_cache_policy).strip().lower()
        residual_cache_max_consecutive = max(0, int(residual_cache_max_consecutive))
        residual_cache_threshold = float(residual_cache_threshold)
        residual_cache_layer_set = self._parse_index_spec(residual_cache_layers, set(range(6, 24)))
        residual_cache_step_set = self._parse_index_spec(residual_cache_steps, set(range(3, 9)))
        residual_cache_budget_rank_k = max(0, int(residual_cache_budget_rank_k))
        residual_cache_budget_rank_step = int(residual_cache_budget_rank_step)
        residual_cache_budget_rank_full_step_set = self._parse_index_spec(
            residual_cache_budget_rank_full_steps, {3, 4, 5, 8}
        )
        if residual_cache_enabled and residual_cache_state is None:
            raise ValueError("`residual_cache_state` is required when residual_cache_enabled=True.")
        if residual_cache_enabled and residual_cache_policy not in {
            "policy_a",
            "fixed_pairs_a",
            "threshold",
            "staggered_refresh",
            "mddit_static",
            "budget_rank",
        }:
            raise ValueError(
                f"unsupported residual_cache_policy={residual_cache_policy!r}; "
                "expected 'policy_a', 'threshold', 'staggered_refresh', 'mddit_static', "
                "or 'budget_rank'"
            )
        step_idx = int(residual_cache_step_idx) if residual_cache_step_idx is not None else -1
        step_num = step_idx + 1
        static_policy_matrix = None
        if residual_cache_enabled and residual_cache_policy == "mddit_static":
            if residual_cache_static_policy is None:
                raise ValueError(
                    "residual_cache_static_policy is required for mddit_static"
                )
            static_policy_matrix = residual_cache_static_policy
            if step_idx < 0 or step_idx >= len(static_policy_matrix):
                raise ValueError(
                    f"mddit_static step index {step_idx} is outside policy with "
                    f"{len(static_policy_matrix)} steps"
                )
            if layers_to_run != list(range(self.num_layers)):
                raise ValueError(
                    "mddit_static cannot be combined with active_layers; "
                    "encode every layer decision in the static policy matrix"
                )
        if residual_cache_enabled:
            assert residual_cache_state is not None
            prev_residuals = residual_cache_state.setdefault("prev_residuals", {})
            prev_residual_delta_rel = residual_cache_state.setdefault("prev_residual_delta_rel", {})
            prev_layer_inputs = residual_cache_state.setdefault("prev_layer_inputs", {})
            track_input_layers = {
                int(layer) for layer in residual_cache_state.get("track_input_layers", set())
            }
            capture_probe_layers = {
                int(layer) for layer in residual_cache_state.get("capture_probe_layers", set())
            }
            probe_features = residual_cache_state.setdefault("probe_features", {})
            capture_residual_trace = bool(
                residual_cache_state.get("capture_residual_trace", False)
            )
            residual_trace_history = residual_cache_state.setdefault(
                "residual_trace_history", {}
            )
            residual_trace = residual_cache_state.setdefault("residual_trace", [])
            cache_streaks = residual_cache_state.setdefault("cache_streaks", {})
            stats = residual_cache_state.setdefault("stats", {
                "enabled": True,
                "policy": residual_cache_policy,
                "max_consecutive": int(residual_cache_max_consecutive),
                "threshold": residual_cache_threshold
                if residual_cache_policy in {"threshold", "staggered_refresh"}
                else None,
                "refresh_period": int(residual_cache_max_consecutive)
                if residual_cache_policy == "staggered_refresh"
                else None,
                "candidate_layers": sorted(int(x) for x in residual_cache_layer_set),
                "candidate_steps": sorted(int(x) for x in residual_cache_step_set),
                "budget_rank_k": residual_cache_budget_rank_k
                if residual_cache_policy == "budget_rank"
                else None,
                "budget_rank_step": residual_cache_budget_rank_step
                if residual_cache_policy == "budget_rank"
                else None,
                "budget_rank_full_steps": sorted(residual_cache_budget_rank_full_step_set)
                if residual_cache_policy == "budget_rank"
                else None,
                "num_real_blocks": 0,
                "num_cached_blocks": 0,
                "num_skipped_blocks": 0,
                "num_fallback_blocks": 0,
                "num_refresh_blocks": 0,
                "static_policy_state_counts": (
                    {
                        "skip": sum(
                            int(state) == 0
                            for row in static_policy_matrix
                            for state in row
                        ),
                        "cache": sum(
                            int(state) == 1
                            for row in static_policy_matrix
                            for state in row
                        ),
                        "full": sum(
                            int(state) == 2
                            for row in static_policy_matrix
                            for state in row
                        ),
                    }
                    if static_policy_matrix is not None
                    else None
                ),
                "steps": [],
            })
            step_stats = {
                "step_idx": int(step_idx),
                "step": int(step_num),
                "real_layers": [],
                "cached_layers": [],
                "skipped_layers": [],
                "fallback_layers": [],
                "refresh_layers": [],
                "requested_cached_layers": [],
                "requested_full_layers": [],
                "policy_states": {},
                "cached_delta_rel_prev": {},
                "fallback_delta_rel_prev": {},
                "budget_rank_scores": {},
                "budget_rank_selected_layers": [],
            }
        else:
            prev_residuals = {}
            prev_residual_delta_rel = {}
            prev_layer_inputs = {}
            track_input_layers = set()
            capture_probe_layers = set()
            probe_features = {}
            capture_residual_trace = False
            residual_trace_history = {}
            residual_trace = []
            cache_streaks = {}
            stats = None
            step_stats = None

        def _policy_a_candidate(_layer_idx: int, _step_num: int) -> bool:
            if _step_num in {3, 4} and _layer_idx in {10, 11, 16, 17, 18}:
                return True
            if _step_num in {3, 4, 5} and _layer_idx == 23:
                return True
            return False

        def _threshold_candidate(_layer_idx: int, _step_num: int) -> bool:
            return _layer_idx in residual_cache_layer_set and _step_num in residual_cache_step_set

        def _residual_cache_candidate(_layer_idx: int, _step_num: int) -> bool:
            if residual_cache_policy in {"policy_a", "fixed_pairs_a"}:
                return _policy_a_candidate(_layer_idx, _step_num)
            if residual_cache_policy in {"threshold", "staggered_refresh"}:
                return _threshold_candidate(_layer_idx, _step_num)
            return False

        def _threshold_allows_cache(_layer_idx: int) -> bool:
            if residual_cache_policy not in {"threshold", "staggered_refresh"}:
                return True
            delta_rel = prev_residual_delta_rel.get(int(_layer_idx))
            return delta_rel is not None and float(delta_rel) <= residual_cache_threshold

        refresh_period = max(1, int(residual_cache_max_consecutive))
        min_cache_layer = min(residual_cache_layer_set) if residual_cache_layer_set else 0
        min_cache_step = min(residual_cache_step_set) if residual_cache_step_set else 1

        def _staggered_refresh_forces_real(_layer_idx: int, _step_num: int) -> bool:
            if residual_cache_policy != "staggered_refresh":
                return False
            layer_group = (int(_layer_idx) - int(min_cache_layer)) % refresh_period
            step_group = (int(_step_num) - int(min_cache_step)) % refresh_period
            return layer_group == step_group

        budget_rank_selected_layers: set[int] = set()
        if residual_cache_enabled and residual_cache_policy == "budget_rank":
            if residual_cache_budget_rank_k > len(residual_cache_layer_set):
                raise ValueError(
                    "residual_cache_budget_rank_k cannot exceed the number of candidate "
                    f"layers ({residual_cache_budget_rank_k} > {len(residual_cache_layer_set)})"
                )
            if step_num == residual_cache_budget_rank_step:
                scored_layers = []
                for candidate_layer in sorted(residual_cache_layer_set):
                    score = prev_residual_delta_rel.get(candidate_layer)
                    # Missing history is unsafe to cache and ranks behind finite scores.
                    rank_score = float(score) if score is not None else float("inf")
                    scored_layers.append((rank_score, candidate_layer))
                    if step_stats is not None:
                        step_stats["budget_rank_scores"][str(candidate_layer)] = (
                            float(score) if score is not None else None
                        )
                scored_layers.sort(key=lambda item: (item[0], item[1]))
                budget_rank_selected_layers = {
                    layer for _, layer in scored_layers[:residual_cache_budget_rank_k]
                }
                if step_stats is not None:
                    step_stats["budget_rank_selected_layers"] = sorted(
                        budget_rank_selected_layers
                    )

        expert = self.mixtures["action"]
        x = action_tokens
        for layer_idx in layers_to_run:
            layer_input = x.detach()
            if int(layer_idx) in capture_probe_layers:
                prev_layer_input = prev_layer_inputs.get(int(layer_idx))
                prev_residual = prev_residuals.get(int(layer_idx))
                if (
                    prev_layer_input is not None
                    and tuple(prev_layer_input.shape) == tuple(layer_input.shape)
                ):
                    current_flat = layer_input.reshape(-1).float()
                    previous_flat = prev_layer_input.to(
                        device=layer_input.device, dtype=layer_input.dtype
                    ).reshape(-1).float()
                    delta_flat = current_flat - previous_flat
                    current_norm = max(
                        float(torch.linalg.vector_norm(current_flat).item()), 1e-12
                    )
                    previous_norm = max(
                        float(torch.linalg.vector_norm(previous_flat).item()), 1e-12
                    )
                    cosine = float(
                        torch.clamp(
                            torch.dot(current_flat, previous_flat)
                            / (current_norm * previous_norm),
                            -1.0,
                            1.0,
                        ).item()
                    )
                    current_mean = layer_input.float().mean(dim=1).reshape(-1)
                    previous_mean = prev_layer_input.to(
                        device=layer_input.device, dtype=layer_input.dtype
                    ).float().mean(dim=1).reshape(-1)
                    mean_norm = max(
                        float(torch.linalg.vector_norm(current_mean).item()), 1e-12
                    )
                    features = {
                        "hidden_delta_rel_current": float(
                            torch.linalg.vector_norm(delta_flat).item() / current_norm
                        ),
                        "hidden_delta_rel_previous": float(
                            torch.linalg.vector_norm(delta_flat).item() / previous_norm
                        ),
                        "hidden_cosine_distance": float(1.0 - cosine),
                        "hidden_mean_delta_rel": float(
                            torch.linalg.vector_norm(current_mean - previous_mean).item()
                            / mean_norm
                        ),
                        "hidden_norm_log_ratio_abs": float(
                            abs(math.log(current_norm / previous_norm))
                        ),
                        "cache_age": int(cache_streaks.get(int(layer_idx), 0)),
                    }
                    if (
                        prev_residual is not None
                        and tuple(prev_residual.shape) == tuple(layer_input.shape)
                    ):
                        residual_norm = float(
                            torch.linalg.vector_norm(
                                prev_residual.to(
                                    device=layer_input.device, dtype=layer_input.dtype
                                ).reshape(-1).float()
                            ).item()
                        )
                        features["cached_residual_rel_hidden"] = residual_norm / current_norm
                    score = prev_residual_delta_rel.get(int(layer_idx))
                    features["residual_score"] = (
                        float(score) if score is not None else None
                    )
                    probe_features[int(layer_idx)] = features

            if residual_cache_enabled and residual_cache_policy == "mddit_static":
                assert static_policy_matrix is not None
                static_state = int(static_policy_matrix[step_idx][int(layer_idx)])
                if step_stats is not None:
                    step_stats["policy_states"][str(int(layer_idx))] = static_state

                if static_state == 0:
                    if stats is not None and step_stats is not None:
                        stats["num_skipped_blocks"] += 1
                        step_stats["skipped_layers"].append(int(layer_idx))
                    continue

                if static_state == 1:
                    prev_residual = prev_residuals.get(int(layer_idx))
                    if step_stats is not None:
                        step_stats["requested_cached_layers"].append(int(layer_idx))
                    if (
                        prev_residual is not None
                        and tuple(prev_residual.shape) == tuple(x.shape)
                    ):
                        x = x + prev_residual.to(device=x.device, dtype=x.dtype)
                        if stats is not None and step_stats is not None:
                            stats["num_cached_blocks"] += 1
                            step_stats["cached_layers"].append(int(layer_idx))
                        continue

                    if stats is not None and step_stats is not None:
                        stats["num_fallback_blocks"] += 1
                        step_stats["fallback_layers"].append(int(layer_idx))
                elif static_state == 2:
                    if step_stats is not None:
                        step_stats["requested_full_layers"].append(int(layer_idx))
                else:
                    raise ValueError(
                        f"invalid mddit_static state={static_state} at "
                        f"step={step_num}, layer={layer_idx}"
                    )

            elif residual_cache_enabled and residual_cache_policy == "budget_rank":
                should_cache = (
                    int(layer_idx) in residual_cache_layer_set
                    and (
                        step_num in residual_cache_budget_rank_full_step_set
                        or (
                            step_num == residual_cache_budget_rank_step
                            and int(layer_idx) in budget_rank_selected_layers
                        )
                    )
                )
                if should_cache:
                    prev_residual = prev_residuals.get(int(layer_idx))
                    if step_stats is not None:
                        step_stats["requested_cached_layers"].append(int(layer_idx))
                    if prev_residual is not None and tuple(prev_residual.shape) == tuple(x.shape):
                        x = x + prev_residual.to(device=x.device, dtype=x.dtype)
                        if stats is not None and step_stats is not None:
                            stats["num_cached_blocks"] += 1
                            step_stats["cached_layers"].append(int(layer_idx))
                        continue
                    if stats is not None and step_stats is not None:
                        stats["num_fallback_blocks"] += 1
                        step_stats["fallback_layers"].append(int(layer_idx))
                elif step_stats is not None:
                    step_stats["requested_full_layers"].append(int(layer_idx))

            elif residual_cache_enabled and _residual_cache_candidate(int(layer_idx), step_num):
                prev_residual = prev_residuals.get(int(layer_idx))
                delta_rel_prev = prev_residual_delta_rel.get(int(layer_idx))
                streak = int(cache_streaks.get(int(layer_idx), 0))
                force_refresh = _staggered_refresh_forces_real(int(layer_idx), step_num)
                if (
                    not force_refresh
                    and prev_residual is not None
                    and tuple(prev_residual.shape) == tuple(x.shape)
                    and (
                        residual_cache_policy == "staggered_refresh"
                        or streak < residual_cache_max_consecutive
                    )
                    and _threshold_allows_cache(int(layer_idx))
                ):
                    x_pre = x
                    residual = prev_residual.to(device=x.device, dtype=x.dtype)
                    if layer_gates is not None:
                        if layer_gates.ndim == 1:
                            g = layer_gates[layer_idx]
                            g_b = g.view(*([1] * x.ndim))
                        else:
                            g = layer_gates[:, layer_idx]
                            g_b = g.view(-1, *([1] * (x.ndim - 1)))
                        x = x_pre + g_b * residual
                    else:
                        x = x_pre + residual
                    cache_streaks[int(layer_idx)] = streak + 1
                    if stats is not None and step_stats is not None:
                        stats["num_cached_blocks"] += 1
                        step_stats["cached_layers"].append(int(layer_idx))
                        if delta_rel_prev is not None:
                            step_stats["cached_delta_rel_prev"][str(int(layer_idx))] = float(delta_rel_prev)
                    continue
                if force_refresh and stats is not None and step_stats is not None:
                    stats["num_refresh_blocks"] += 1
                    step_stats["refresh_layers"].append(int(layer_idx))
                elif stats is not None and step_stats is not None and prev_residual is not None:
                    stats["num_fallback_blocks"] += 1
                    step_stats["fallback_layers"].append(int(layer_idx))
                    if delta_rel_prev is not None:
                        step_stats["fallback_delta_rel_prev"][str(int(layer_idx))] = float(delta_rel_prev)

            block = expert.blocks[layer_idx]
            (
                q_action,
                k_action,
                v_action,
                residual_x,
                gate_msa,
                shift_mlp,
                scale_mlp,
                gate_mlp,
                use_gradient_checkpointing,
            ) = self._build_expert_attention_io(
                expert=expert,
                block=block,
                x=x,
                freqs=action_freqs,
                t_mod=action_t_mod,
            )

            # Build video K/V for this layer: normal or aggregated.
            if layer_idx in kv_agg_layers:
                agg_indices = kv_agg_layers[layer_idx]
                k_video = torch.cat([video_kv_cache[i]["k"] for i in agg_indices], dim=1)
                v_video = torch.cat([video_kv_cache[i]["v"] for i in agg_indices], dim=1)
            else:
                layer_cache = video_kv_cache[layer_idx]
                k_video = layer_cache["k"]
                v_video = layer_cache["v"]

            # Mixed attention: action queries attend to video K/V plus action K/V.
            k_cat = torch.cat([k_video, k_action], dim=1)
            v_cat = torch.cat([v_video, v_action], dim=1)

            # For aggregated layers, use no mask (allow full attention to all tokens).
            if layer_idx in kv_agg_layers:
                attn_mask_for_layer = None
            else:
                attn_mask_for_layer = action_attention_mask

            mixed = self._mixed_attention(
                q_cat=q_action,
                k_cat=k_cat,
                v_cat=v_cat,
                attention_mask=attn_mask_for_layer,
            )
            use_cross_attn = (layer_idx % cross_attn_every_n_layers == 0)
            x_pre = x
            x = self._apply_post_with_optional_checkpoint(
                block=block,
                residual_x=residual_x,
                gate_msa=gate_msa,
                shift_mlp=shift_mlp,
                scale_mlp=scale_mlp,
                gate_mlp=gate_mlp,
                use_gradient_checkpointing=use_gradient_checkpointing,
                mixed_slice=mixed,
                context_payload=action_context_payload if use_cross_attn else None,
            )
            # Optional per-layer gate (e.g. from LayerRouter): mask=0 → skip layer, mask=1 → full
            # This enables differentiable training of layer selection while still computing
            # all layers (for gradient flow). At inference, set active_layers via router top-K
            # to actually skip layers and gain compute savings.
            if layer_gates is not None:
                # layer_gates: [B, num_total_layers] or [num_total_layers]
                if layer_gates.ndim == 1:
                    g = layer_gates[layer_idx]  # scalar
                    g_b = g.view(*([1] * x.ndim))
                else:
                    g = layer_gates[:, layer_idx]  # [B]
                    g_b = g.view(-1, *([1] * (x.ndim - 1)))
                x = x_pre + g_b * (x - x_pre)
            if residual_cache_enabled:
                residual_now = (x - x_pre).detach()
                if capture_residual_trace:
                    current_flat = residual_now.reshape(-1).float()
                    current_norm = max(
                        float(torch.linalg.vector_norm(current_flat).item()), 1e-12
                    )
                    layer_history = residual_trace_history.setdefault(
                        int(layer_idx), []
                    )
                    for source_step, source_residual in layer_history:
                        source_flat = source_residual.to(
                            device=residual_now.device, dtype=residual_now.dtype
                        ).reshape(-1).float()
                        source_norm = max(
                            float(torch.linalg.vector_norm(source_flat).item()), 1e-12
                        )
                        cosine = float(
                            torch.clamp(
                                torch.dot(current_flat, source_flat)
                                / (current_norm * source_norm),
                                -1.0,
                                1.0,
                            ).item()
                        )
                        residual_trace.append({
                            "step": int(step_num),
                            "layer": int(layer_idx),
                            "source_step": int(source_step),
                            "cosine_distance": float(1.0 - cosine),
                            "relative_l2_current": float(
                                torch.linalg.vector_norm(
                                    current_flat - source_flat
                                ).item()
                                / current_norm
                            ),
                        })
                    layer_history.append((int(step_num), residual_now))
                prev_residual = prev_residuals.get(int(layer_idx))
                if prev_residual is not None and tuple(prev_residual.shape) == tuple(residual_now.shape):
                    residual_now_flat = residual_now.reshape(-1).float()
                    prev_residual_flat = prev_residual.to(
                        device=residual_now.device, dtype=residual_now.dtype
                    ).reshape(-1).float()
                    denom = max(float(torch.linalg.vector_norm(residual_now_flat).item()), 1e-12)
                    prev_residual_delta_rel[int(layer_idx)] = float(
                        torch.linalg.vector_norm(residual_now_flat - prev_residual_flat).item() / denom
                    )
                prev_residuals[int(layer_idx)] = residual_now
                if int(layer_idx) in track_input_layers:
                    prev_layer_inputs[int(layer_idx)] = layer_input
                cache_streaks[int(layer_idx)] = 0
                if stats is not None and step_stats is not None:
                    stats["num_real_blocks"] += 1
                    step_stats["real_layers"].append(int(layer_idx))
        if residual_cache_enabled and stats is not None and step_stats is not None:
            stats["steps"].append(step_stats)
        return x

    def forward(
        self,
        embeds_all: Dict[str, torch.Tensor],
        attention_mask: torch.Tensor,
        freqs_all: Dict[str, torch.Tensor],
        context_all: Dict[str, Optional[dict]],
        t_mod_all: Dict[str, torch.Tensor],
    ):
        missing = [k for k in self.expert_order if k not in embeds_all]
        if missing:
            raise ValueError(f"Missing expert tokens for {missing}")
        missing = [k for k in self.expert_order if k not in freqs_all]
        if missing:
            raise ValueError(f"Missing expert freqs for {missing}")
        missing = [k for k in self.expert_order if k not in t_mod_all]
        if missing:
            raise ValueError(f"Missing expert t_mod for {missing}")

        if attention_mask.ndim != 2:
            raise ValueError(f"`attention_mask` must be 2D [S, S], got shape {tuple(attention_mask.shape)}")
        if attention_mask.shape[0] != attention_mask.shape[1]:
            raise ValueError(f"`attention_mask` must be square, got shape {tuple(attention_mask.shape)}")

        tokens_all = {k: v for k, v in embeds_all.items()}

        for layer_idx in range(self.num_layers):
            q_chunks = []
            k_chunks = []
            v_chunks = []
            cached = {}
            seq_lens = []

            for name in self.expert_order:
                expert = self.mixtures[name]
                block = expert.blocks[layer_idx]
                x = tokens_all[name]
                freqs = freqs_all[name]
                t_mod = t_mod_all[name]

                (
                    q,
                    k,
                    v,
                    residual_x,
                    gate_msa,
                    shift_mlp,
                    scale_mlp,
                    gate_mlp,
                    use_gradient_checkpointing,
                ) = self._build_expert_attention_io(
                    expert=expert,
                    block=block,
                    x=x,
                    freqs=freqs,
                    t_mod=t_mod,
                )

                q_chunks.append(q)
                k_chunks.append(k)
                v_chunks.append(v)
                seq_lens.append(x.shape[1])
                cached[name] = {
                    "block": block,
                    "residual_x": residual_x,
                    "gate_msa": gate_msa,
                    "shift_mlp": shift_mlp,
                    "scale_mlp": scale_mlp,
                    "gate_mlp": gate_mlp,
                    "use_gradient_checkpointing": use_gradient_checkpointing,
                }

            # 3. concat all tokens for mixed attention
            q_cat = torch.cat(q_chunks, dim=1)
            k_cat = torch.cat(k_chunks, dim=1)
            v_cat = torch.cat(v_chunks, dim=1)

            total_seq = q_cat.shape[1]
            if attention_mask.shape[0] != total_seq:
                raise ValueError(
                    "Attention mask seq length mismatch: "
                    f"mask={attention_mask.shape[0]} vs tokens={total_seq}"
                )

            mixed = self._mixed_attention(q_cat=q_cat, k_cat=k_cat, v_cat=v_cat, attention_mask=attention_mask)

            start = 0
            for name, seq_len in zip(self.expert_order, seq_lens):
                # 4. split mixed attention output and apply post-attention blocks for each expert
                end = start + seq_len
                mixed_slice = mixed[:, start:end, :]
                cached_expert = cached[name]
                block = cached_expert["block"]
                context_payload = context_all.get(name)

                updated_tokens = self._apply_post_with_optional_checkpoint(
                    block=block,
                    residual_x=cached_expert["residual_x"],
                    gate_msa=cached_expert["gate_msa"],
                    shift_mlp=cached_expert["shift_mlp"],
                    scale_mlp=cached_expert["scale_mlp"],
                    gate_mlp=cached_expert["gate_mlp"],
                    use_gradient_checkpointing=cached_expert["use_gradient_checkpointing"],
                    mixed_slice=mixed_slice,
                    context_payload=context_payload,
                )

                tokens_all[name] = updated_tokens
                start = end

        return tokens_all
