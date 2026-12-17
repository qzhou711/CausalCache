import logging
import os
import sys
import time
import inspect
import atexit
import ctypes
import gc
import json
from collections import deque
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[3]
SRC_ROOT = PROJECT_ROOT / "src"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from fastwam.datasets.lerobot.processors.fastwam_processor import FastWAMProcessor
from fastwam.datasets.lerobot.robot_video_dataset import DEFAULT_PROMPT
from fastwam.datasets.lerobot.utils.normalizer import load_dataset_stats_from_json
from fastwam.models.wan22.helpers.loader import _load_registered_model, _resolve_configs
from fastwam.models.wan22.wan_video_text_encoder import HuggingfaceTokenizer
from experiments.robotwin.criticality_capture import RoboTwinCriticalityCapture
from experiments.robotwin.causal_window_intervention import (
    RoboTwinCausalWindowIntervention,
)
from experiments.robotwin.mddit_calibration import RoboTwinMDDiTCalibrationCapture
from experiments.robotwin.cache_exposure import CacheExposure

logger = logging.getLogger(__name__)


def _release_cpu_staging_memory() -> None:
    """Return checkpoint-loading buffers to the host before other workers start."""
    gc.collect()
    try:
        malloc_trim = ctypes.CDLL(None).malloc_trim
        malloc_trim.argtypes = [ctypes.c_size_t]
        malloc_trim.restype = ctypes.c_int
        malloc_trim(0)
    except (AttributeError, OSError):
        pass


@contextmanager
def _text_encoder_init_guard():
    lock_path = os.environ.get("ROBOTWIN_TEXT_INIT_LOCK", "").strip()
    if not lock_path:
        yield
        return
    import fcntl

    path = Path(lock_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            _release_cpu_staging_memory()
            fcntl.flock(handle, fcntl.LOCK_UN)


@contextmanager
def _action_delta_probe_capture(policy: "WorldActionRobotWinPolicy", output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = output_dir / "action_delta_probe.jsonl"
    summary_path = output_dir / "action_delta_summary.json"

    scheduler = policy.model.infer_action_scheduler
    orig_step = scheduler.step
    records: list[dict[str, Any]] = []

    def _norm(x: torch.Tensor) -> float:
        return float(torch.linalg.vector_norm(x.float()).item())

    def _patched_step(model_output, delta, sample):
        new_sample = orig_step(model_output, delta, sample)
        current = getattr(policy, "_action_delta_current", None)
        if current is None:
            return new_sample

        with torch.no_grad():
            old_cpu = sample.detach().to(device="cpu", dtype=torch.float32)
            new_cpu = new_sample.detach().to(device="cpu", dtype=torch.float32)
            diff = new_cpu - old_cpu
            abs_l2 = _norm(diff)
            old_l2 = _norm(old_cpu)
            rel_l2 = abs_l2 / max(old_l2, 1e-12)
            step_idx = len(current["steps"])
            delta_value = float(delta.detach().float().cpu().reshape(-1)[0].item()) if torch.is_tensor(delta) else float(delta)
            velocity_cpu = diff / (abs(delta_value) + 1e-12)
            current["snapshots"].append(new_cpu)
            current.setdefault("velocities", []).append(velocity_cpu)
            current["steps"].append({
                "step_idx": int(step_idx),
                "scheduler_delta": delta_value,
                "abs_l2": abs_l2,
                "rel_l2": float(rel_l2),
                "velocity_abs_l2": _norm(velocity_cpu),
                "velocity_rel_l2": float(rel_l2) / (abs(delta_value) + 1e-12),
                "max_abs": float(diff.abs().max().item()),
                "mean_abs": float(diff.abs().mean().item()),
                "sample_l2_before": old_l2,
                "sample_l2_after": _norm(new_cpu),
            })
        return new_sample

    scheduler.step = _patched_step
    try:
        yield records
    finally:
        scheduler.step = orig_step
        if records:
            per_step: dict[int, dict[str, Any]] = {}
            for step_idx in sorted({int(step["step_idx"]) for rec in records for step in rec["steps"]}):
                rows = [step for rec in records for step in rec["steps"] if int(step["step_idx"]) == step_idx]
                per_step[step_idx] = {
                    "n": len(rows),
                    "rel_l2_mean": float(np.mean([r["rel_l2"] for r in rows])),
                    "rel_l2_p50": float(np.percentile([r["rel_l2"] for r in rows], 50)),
                    "rel_l2_p90": float(np.percentile([r["rel_l2"] for r in rows], 90)),
                    "final_rel_l2_mean": float(np.mean([r["final_rel_l2"] for r in rows])),
                    "final_rel_l2_p50": float(np.percentile([r["final_rel_l2"] for r in rows], 50)),
                    "final_rel_l2_p90": float(np.percentile([r["final_rel_l2"] for r in rows], 90)),
                }
            payload = {
                "task_name": os.environ.get("ROBOTWIN_TASK_NAME", ""),
                "n_chunks": len(records),
                "num_inference_steps": int(policy.num_inference_steps),
                "per_step": {str(k): v for k, v in per_step.items()},
            }
            summary_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            logger.info("Wrote action delta probe summary to %s", summary_path)


def _finalize_action_delta_record(current: dict[str, Any]) -> dict[str, Any]:
    snapshots = current.pop("snapshots")
    velocities = current.pop("velocities", [])
    final = snapshots[-1] if snapshots else None
    final_norm = float(torch.linalg.vector_norm(final.float()).item()) if final is not None else 0.0
    for idx, (step, snapshot) in enumerate(zip(current["steps"], snapshots)):
        diff_final = snapshot - final
        step["final_abs_l2"] = float(torch.linalg.vector_norm(diff_final.float()).item())
        step["final_rel_l2"] = step["final_abs_l2"] / max(final_norm, 1e-12)
        if idx == 0 or idx >= len(velocities):
            step["velocity_cos_prev"] = None
            step["velocity_delta_rel"] = None
        else:
            v = velocities[idx].reshape(-1).float()
            prev = velocities[idx - 1].reshape(-1).float()
            denom = torch.linalg.vector_norm(v) * torch.linalg.vector_norm(prev)
            if float(denom.item()) <= 1e-12:
                step["velocity_cos_prev"] = None
                step["velocity_delta_rel"] = None
            else:
                step["velocity_cos_prev"] = float(torch.dot(v, prev).item() / denom.item())
                step["velocity_delta_rel"] = float(torch.linalg.vector_norm(v - prev).item() / max(torch.linalg.vector_norm(prev).item(), 1e-12))
    current["num_recorded_steps"] = len(current["steps"])
    return current


def _append_action_delta_record(output_dir: Path, record: dict[str, Any]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "action_delta_probe.jsonl"
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


@contextmanager
def _prefix_projection_capture(policy: "WorldActionRobotWinPolicy", output_dir: Path):
    """Capture an anytime final-action projection from an intermediate flow step.

    For flow-matching inference x_{next} = x + v * (sigma_next - sigma),
    the one-step projection to sigma=0 is x0_hat = x - sigma * v.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = output_dir / "prefix_projection_probe.jsonl"
    scheduler = policy.model.infer_action_scheduler
    orig_step = scheduler.step

    def _velocity_stats(v_cpu: torch.Tensor, prev_cpu: torch.Tensor | None) -> dict[str, Any]:
        flat = v_cpu.reshape(-1).float()
        stats: dict[str, Any] = {
            "velocity_l2": float(torch.linalg.vector_norm(flat).item()),
            "velocity_mean_abs": float(flat.abs().mean().item()),
            "velocity_max_abs": float(flat.abs().max().item()),
        }
        if prev_cpu is None:
            stats["velocity_cos_prev"] = None
            stats["velocity_delta_rel"] = None
        else:
            prev = prev_cpu.reshape(-1).float()
            denom = torch.linalg.vector_norm(flat) * torch.linalg.vector_norm(prev)
            if float(denom.item()) <= 1e-12:
                stats["velocity_cos_prev"] = None
                stats["velocity_delta_rel"] = None
            else:
                stats["velocity_cos_prev"] = float(torch.dot(flat, prev).item() / denom.item())
                stats["velocity_delta_rel"] = float(
                    torch.linalg.vector_norm(flat - prev).item() / max(torch.linalg.vector_norm(prev).item(), 1e-12)
                )
        return stats

    def _patched_step(model_output, delta, sample):
        new_sample = orig_step(model_output, delta, sample)
        current = getattr(policy, "_prefix_projection_current", None)
        if current is None:
            return new_sample

        step_idx = int(current.get("step_idx", 0))
        current["step_idx"] = step_idx + 1
        exit_step = int(policy._prefix_projection_exit_step)
        with torch.no_grad():
            timesteps, _ = scheduler.build_inference_schedule(
                num_inference_steps=int(policy.num_inference_steps),
                device=sample.device,
                dtype=sample.dtype,
                shift_override=policy.sigma_shift,
            )
            sigma = (timesteps[step_idx].to(device=sample.device, dtype=sample.dtype)
                     / float(scheduler.num_train_timesteps))
            sigma_scalar = float((timesteps[step_idx].float() / float(scheduler.num_train_timesteps)).detach().cpu().item())
            delta_scalar = float(delta.detach().float().cpu().reshape(-1)[0].item()) if torch.is_tensor(delta) else float(delta)
            if policy._prefix_projection_save_velocity:
                v_cpu = model_output[0].detach().to(device="cpu", dtype=torch.float32)
                prev_cpu = current.get("_prev_velocity")
                current.setdefault("velocity_steps", []).append({
                    "step_idx": int(step_idx),
                    "step": int(step_idx + 1),
                    "sigma": sigma_scalar,
                    "scheduler_delta": delta_scalar,
                    **_velocity_stats(v_cpu, prev_cpu),
                })
                current["_prev_velocity"] = v_cpu
            if step_idx + 1 != exit_step:
                return new_sample
            while sigma.ndim < sample.ndim:
                sigma = sigma.view(*sigma.shape, 1)
            projected = sample - model_output * sigma
            current["projected_action"] = projected[0].detach().to(device="cpu", dtype=torch.float32)
            current["projection_step_idx"] = step_idx
            current["projection_sigma"] = sigma_scalar
            current["projection_delta"] = delta_scalar
            if policy._prefix_projection_save_velocity_tensor:
                current["projection_velocity"] = model_output[0].detach().to(device="cpu", dtype=torch.float32).tolist()
        return new_sample

    scheduler.step = _patched_step
    try:
        yield
    finally:
        scheduler.step = orig_step


def _append_prefix_projection_record(output_dir: Path, record: dict[str, Any]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "prefix_projection_probe.jsonl"
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def _finalize_prefix_projection_record(current: dict[str, Any], final_action: torch.Tensor) -> dict[str, Any]:
    projected = current.get("projected_action")
    final_cpu = final_action.detach().to(device="cpu", dtype=torch.float32)
    record = {k: v for k, v in current.items() if k not in {"projected_action", "_prev_velocity"}}
    record.pop("step_idx", None)
    record["has_projection"] = projected is not None
    record["final_action_l2"] = float(torch.linalg.vector_norm(final_cpu.float()).item())
    if projected is not None:
        diff = projected - final_cpu
        proj_norm = float(torch.linalg.vector_norm(projected.float()).item())
        final_norm = max(float(torch.linalg.vector_norm(final_cpu.float()).item()), 1e-12)
        record.update({
            "projection_action_l2": proj_norm,
            "projection_final_abs_l2": float(torch.linalg.vector_norm(diff.float()).item()),
            "projection_final_rel_l2": float(torch.linalg.vector_norm(diff.float()).item() / final_norm),
            "projection_final_mean_abs": float(diff.abs().mean().item()),
            "projection_final_max_abs": float(diff.abs().max().item()),
        })
    return record


def _append_projected_action_probe_record(output_dir: Path, record: dict[str, Any]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "projected_action_probe.jsonl"
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def _append_velocity_cache_record(output_dir: Path, record: dict[str, Any]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "velocity_cache_probe.jsonl"
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def _append_muninn_step_probe_record(
    output_dir: Path, record: dict[str, Any]
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "muninn_step_probe.jsonl"
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def _append_residual_cache_record(output_dir: Path, record: dict[str, Any]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "residual_cache_probe.jsonl"
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


@contextmanager
def _projected_action_probe_capture(policy: "WorldActionRobotWinPolicy", output_dir: Path):
    """Record per-step projected final actions without changing policy output."""
    output_dir.mkdir(parents=True, exist_ok=True)
    scheduler = policy.model.infer_action_scheduler
    orig_step = scheduler.step

    def _patched_step(model_output, delta, sample):
        new_sample = orig_step(model_output, delta, sample)
        current = getattr(policy, "_projected_action_probe_current", None)
        if current is None:
            return new_sample

        step_idx = int(current.get("step_idx", 0))
        current["step_idx"] = step_idx + 1
        with torch.no_grad():
            timesteps, _ = scheduler.build_inference_schedule(
                num_inference_steps=int(policy.num_inference_steps),
                device=sample.device,
                dtype=sample.dtype,
                shift_override=policy.sigma_shift,
            )
            sigma = (timesteps[step_idx].to(device=sample.device, dtype=sample.dtype)
                     / float(scheduler.num_train_timesteps))
            sigma_scalar = float((timesteps[step_idx].float() / float(scheduler.num_train_timesteps)).detach().cpu().item())
            delta_scalar = float(delta.detach().float().cpu().reshape(-1)[0].item()) if torch.is_tensor(delta) else float(delta)
            while sigma.ndim < sample.ndim:
                sigma = sigma.view(*sigma.shape, 1)
            x0_hat = sample - model_output * sigma
            x0_cpu = x0_hat[0].detach().to(device="cpu", dtype=torch.float32)
            flat = x0_cpu.reshape(-1).float()
            prev_cpu = current.get("_prev_x0_hat")
            step: dict[str, Any] = {
                "step_idx": int(step_idx),
                "step": int(step_idx + 1),
                "sigma": sigma_scalar,
                "scheduler_delta": delta_scalar,
                "x0_hat_l2": float(torch.linalg.vector_norm(flat).item()),
                "x0_hat_mean_abs": float(flat.abs().mean().item()),
                "x0_hat_max_abs": float(flat.abs().max().item()),
            }
            if prev_cpu is None:
                step["x0_hat_cos_prev"] = None
                step["x0_hat_delta_rel"] = None
            else:
                prev = prev_cpu.reshape(-1).float()
                denom = torch.linalg.vector_norm(flat) * torch.linalg.vector_norm(prev)
                if float(denom.item()) <= 1e-12:
                    step["x0_hat_cos_prev"] = None
                    step["x0_hat_delta_rel"] = None
                else:
                    step["x0_hat_cos_prev"] = float(torch.dot(flat, prev).item() / denom.item())
                    step["x0_hat_delta_rel"] = float(
                        torch.linalg.vector_norm(flat - prev).item() / max(torch.linalg.vector_norm(flat).item(), 1e-12)
                    )
            current.setdefault("x0_hat_steps", []).append(step)
            current.setdefault("_x0_hats", []).append(x0_cpu)
            current["_prev_x0_hat"] = x0_cpu
        return new_sample

    scheduler.step = _patched_step
    try:
        yield
    finally:
        scheduler.step = orig_step


def _finalize_projected_action_probe_record(current: dict[str, Any], final_action: torch.Tensor) -> dict[str, Any]:
    final_cpu = final_action.detach().to(device="cpu", dtype=torch.float32)
    final_norm = max(float(torch.linalg.vector_norm(final_cpu.float()).item()), 1e-12)
    record = {k: v for k, v in current.items() if k not in {"_prev_x0_hat", "_x0_hats"}}
    record.pop("step_idx", None)
    record["final_action_l2"] = float(torch.linalg.vector_norm(final_cpu.float()).item())
    final_dist_steps = []
    for step, x0_hat in zip(record.get("x0_hat_steps", []), current.get("_x0_hats", [])):
        diff = x0_hat - final_cpu
        final_dist_steps.append({
            "step_idx": int(step["step_idx"]),
            "step": int(step["step"]),
            "x0_hat_final_abs_l2": float(torch.linalg.vector_norm(diff.float()).item()),
            "x0_hat_final_rel_l2": float(torch.linalg.vector_norm(diff.float()).item() / final_norm),
            "x0_hat_final_mean_abs": float(diff.abs().mean().item()),
            "x0_hat_final_max_abs": float(diff.abs().max().item()),
        })
    record["x0_hat_final_distance_steps"] = final_dist_steps
    return record


@contextmanager
def _attention_probe_capture(output_dir: Path):
    import torch.nn.functional as F
    from einops import rearrange
    from fastwam.models.wan22.mot import MoT

    state = {
        "Sv": None,
        "layer_ctr": 0,
        "nfe_step": 0,
        "chunk_idx": -1,
        "call_idx": 0,
        "active_layers": None,
    }
    records: list[dict[str, Any]] = []
    _orig_mixed = MoT._mixed_attention
    _orig_fwd = MoT.forward_action_with_video_cache
    _orig_prefill = MoT.prefill_video_cache

    def _patched_mixed(self, q_cat, k_cat, v_cat, attention_mask):
        out = _orig_mixed(self, q_cat, k_cat, v_cat, attention_mask)
        Sv = state["Sv"]
        if Sv is None or k_cat.shape[1] <= Sv:
            return out

        with torch.no_grad():
            nh = self.num_heads
            Q = rearrange(q_cat.float(), "b s (n d) -> b n s d", n=nh)
            K = rearrange(k_cat.float(), "b s (n d) -> b n s d", n=nh)
            scores = Q @ K.transpose(-2, -1) / (Q.shape[-1] ** 0.5)
            if attention_mask is not None:
                am = attention_mask.to(device=Q.device)
                if am.dtype == torch.bool:
                    scores = scores.masked_fill(~am, float("-inf"))
                else:
                    scores = scores + am.float()
            w = F.softmax(scores, dim=-1)
            A_v = w[..., :Sv]
            A_a = w[..., Sv:]
            A_vn = A_v / A_v.sum(-1, keepdim=True).clamp(min=1e-12)
            video_mass = A_v.sum(-1).mean().item()
            action_mass = A_a.sum(-1).mean().item()
            Hv = -(A_vn * (A_vn + 1e-12).log()).sum(-1).mean().item()
            Hv_norm = Hv / float(np.log(Sv)) if Sv > 1 else 0.0
            max_p = A_vn.max(-1).values.mean().item()
            video_dist = A_vn.mean(dim=(0, 1, 2)).cpu().tolist()

        active_layers = state["active_layers"]
        if active_layers is not None and state["layer_ctr"] < len(active_layers):
            abs_layer = active_layers[state["layer_ctr"]]
        else:
            abs_layer = state["layer_ctr"]
        records.append({
            "layer": abs_layer,
            "chunk_idx": state["chunk_idx"],
            "nfe_step": state["nfe_step"],
            "call_idx": state["call_idx"],
            "video_mass": video_mass,
            "action_mass": action_mass,
            "video_entropy": Hv,
            "video_entropy_norm": Hv_norm,
            "max_video_prob": max_p,
            "Sv": Sv,
            "Sa": k_cat.shape[1] - Sv,
            "S_q": q_cat.shape[1],
            "video_dist": video_dist,
        })
        state["layer_ctr"] += 1
        return out

    def _patched_fwd(self, *args, **kwargs):
        if "video_seq_len" in kwargs:
            Sv = int(kwargs["video_seq_len"])
        elif len(args) > 6:
            Sv = int(args[6])
        else:
            Sv = None
        if "active_layers" in kwargs:
            al = kwargs["active_layers"]
        elif len(args) > 8:
            al = args[8]
        else:
            al = None
        state["Sv"] = Sv
        state["active_layers"] = list(al) if al is not None else list(range(self.num_layers))
        state["layer_ctr"] = 0
        state["call_idx"] += 1
        try:
            return _orig_fwd(self, *args, **kwargs)
        finally:
            state["nfe_step"] += 1

    def _patched_prefill(self, *args, **kwargs):
        state["chunk_idx"] += 1
        state["nfe_step"] = 0
        return _orig_prefill(self, *args, **kwargs)

    MoT._mixed_attention = _patched_mixed
    MoT.forward_action_with_video_cache = _patched_fwd
    MoT.prefill_video_cache = _patched_prefill
    try:
        yield records
    finally:
        MoT._mixed_attention = _orig_mixed
        MoT.forward_action_with_video_cache = _orig_fwd
        MoT.prefill_video_cache = _orig_prefill
        output_dir.mkdir(parents=True, exist_ok=True)
        raw_path = output_dir / "robotwin_action_video_attention.raw.json"
        raw_path.write_text(json.dumps(records, indent=2), encoding="utf-8")
        by_layer: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for rec in records:
            by_layer[int(rec["layer"])].append(rec)
        per_layer = []
        for layer in sorted(by_layer):
            rows = by_layer[layer]
            per_layer.append({
                "layer": layer,
                "n_calls": len(rows),
                "video_mass": float(np.mean([r["video_mass"] for r in rows])),
                "action_mass": float(np.mean([r["action_mass"] for r in rows])),
                "video_entropy": float(np.mean([r["video_entropy"] for r in rows])),
                "video_entropy_norm": float(np.mean([r["video_entropy_norm"] for r in rows])),
                "max_video_prob": float(np.mean([r["max_video_prob"] for r in rows])),
                "Sv": rows[0]["Sv"],
                "Sa": rows[0]["Sa"],
            })
        (output_dir / "robotwin_action_video_attention.json").write_text(
            json.dumps(per_layer, indent=2), encoding="utf-8"
        )
        logger.info("Wrote RoboTwin attention probe records to %s", raw_path)


def _is_none_like(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return value.strip().lower() in {"", "none", "null"}
    return False


def _parse_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"1", "true", "yes", "y"}:
            return True
        if lowered in {"0", "false", "no", "n"}:
            return False
    raise ValueError(f"Cannot parse bool value: {value}")


def _parse_optional_int(value: Any) -> Optional[int]:
    if _is_none_like(value):
        return None
    return int(value)


def _parse_optional_float(value: Any) -> Optional[float]:
    if _is_none_like(value):
        return None
    return float(value)


def _resolve_residual_cache_policy_bundle(
    spec: Optional[str], *, task_name: str, eval_phase: str
) -> Optional[str]:
    """Resolve a phase/task policy without changing the static-cache executor."""
    if _is_none_like(spec):
        return None
    raw = str(spec).strip()
    bundle_path = None
    if raw.startswith("{"):
        payload = json.loads(raw)
    else:
        candidate = Path(raw).expanduser()
        if not candidate.is_file():
            return raw
        payload = json.loads(candidate.read_text(encoding="utf-8"))
        bundle_path = candidate.resolve()
    if not isinstance(payload, dict) or payload.get("format") != "mddit_policy_bundle_v1":
        return raw

    phase_policies = payload.get("policies", {}).get(eval_phase)
    if not isinstance(phase_policies, dict):
        raise ValueError(f"Policy bundle has no phase entry for {eval_phase!r}")
    selected = phase_policies.get(task_name, phase_policies.get("__default__"))
    if not isinstance(selected, str) or not selected.strip():
        raise ValueError(
            f"Policy bundle has no policy for phase={eval_phase!r}, task={task_name!r}"
        )
    selected_path = Path(selected).expanduser()
    if not selected_path.is_absolute() and bundle_path is not None:
        selected_path = bundle_path.parent / selected_path
    selected_path = selected_path.resolve()
    if not selected_path.is_file():
        raise FileNotFoundError(
            f"Resolved static policy does not exist for phase={eval_phase}, "
            f"task={task_name}: {selected_path}"
        )
    logger.info(
        "Resolved residual-cache policy bundle: phase=%s task=%s policy=%s",
        eval_phase,
        task_name,
        selected_path,
    )
    return str(selected_path)


def _normalize_mixed_precision(mixed_precision: str) -> str:
    key = str(mixed_precision).strip().lower()
    if key not in {"no", "fp16", "bf16"}:
        raise ValueError(
            f"Unsupported mixed_precision: {mixed_precision}. "
            "Expected one of: ['no', 'fp16', 'bf16']."
        )
    return key


def _mixed_precision_to_model_dtype(mixed_precision: str) -> torch.dtype:
    precision = _normalize_mixed_precision(mixed_precision)
    if precision == "no":
        return torch.float32
    if precision == "fp16":
        return torch.float16
    return torch.bfloat16


def _resolve_sim_cfg_name(sim_cfg_path: Optional[str], sim_cfg_name: Optional[str]) -> str:
    configs_root = (PROJECT_ROOT / "configs").resolve()
    if not _is_none_like(sim_cfg_path):
        cfg_path = Path(str(sim_cfg_path)).expanduser().resolve()
        try:
            relative = cfg_path.relative_to(configs_root)
        except ValueError as exc:
            raise ValueError(
                f"`sim_cfg_path` must be under {configs_root}, got: {cfg_path}"
            ) from exc
        return relative.as_posix()

    if _is_none_like(sim_cfg_name):
        return "sim_robotwin.yaml"
    return str(sim_cfg_name)


def _compose_sim_cfg(
    sim_cfg_path: Optional[str],
    sim_cfg_name: Optional[str],
    sim_task: Optional[str],
) -> DictConfig:
    config_name = _resolve_sim_cfg_name(sim_cfg_path=sim_cfg_path, sim_cfg_name=sim_cfg_name)
    configs_root = (PROJECT_ROOT / "configs").resolve()
    overrides = []
    if not _is_none_like(sim_task):
        overrides.append(f"task={str(sim_task)}")

    if GlobalHydra.instance().is_initialized():
        GlobalHydra.instance().clear()

    with initialize_config_dir(version_base="1.3", config_dir=str(configs_root)):
        cfg = compose(config_name=config_name, overrides=overrides)
    return cfg


def _resolve_dataset_stats_path(dataset_stats_path: Optional[str]) -> Path:
    if _is_none_like(dataset_stats_path):
        raise FileNotFoundError(
            "`dataset_stats_path` is required. "
            "Please pass it from eval entrypoint overrides."
        )
    resolved = Path(str(dataset_stats_path)).expanduser().resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"Dataset stats path not found: {resolved}")
    return resolved


def _resize_rgb(image: np.ndarray, size_wh: tuple[int, int]) -> np.ndarray:
    pil_image = Image.fromarray(image.astype(np.uint8), mode="RGB")
    resized = pil_image.resize(size_wh, resample=Image.BILINEAR)
    return np.asarray(resized, dtype=np.uint8)


class WorldActionRobotWinPolicy:
    def __init__(
        self,
        model_cfg: DictConfig,
        processor_cfg: DictConfig,
        checkpoint_path: str,
        dataset_stats_path: Path,
        device: str,
        model_dtype: torch.dtype,
        action_horizon: int,
        replan_steps: int,
        num_inference_steps: int,
        sigma_shift: Optional[float],
        seed: Optional[int],
        text_cfg_scale: float,
        negative_prompt: str,
        rand_device: str,
        tiled: bool,
        timing_enabled: bool,
        num_video_frames: int,
        load_text_encoder: bool = True,
        text_encoder_device: str = "cpu",
        velocity_cache_enabled: bool = False,
        velocity_cache_cos_threshold: float = 0.995,
        velocity_cache_reuse_criterion: str = "cosine",
        velocity_cache_proj_delta_threshold: float = 0.05,
        velocity_cache_min_real_steps: int = 3,
        velocity_cache_max_consecutive_reuse: int = 1,
        velocity_cache_muninn_calibration_path: Optional[str] = None,
        velocity_cache_muninn_risk_tolerance: float = 0.0,
        velocity_cache_log_enabled: bool = False,
        velocity_cache_output_dir: Optional[str] = None,
        muninn_step_probe_enabled: bool = False,
        muninn_step_probe_log_enabled: bool = False,
        muninn_step_probe_output_dir: Optional[str] = None,
        residual_cache_enabled: bool = False,
        residual_cache_policy: str = "none",
        residual_cache_max_consecutive: int = 1,
        residual_cache_threshold: float = 0.04,
        residual_cache_layers: str = "6-23",
        residual_cache_steps: str = "3-8",
        residual_cache_static_policy: Optional[str] = None,
        residual_cache_budget_rank_k: int = 6,
        residual_cache_budget_rank_step: int = 7,
        residual_cache_budget_rank_full_steps: str = "3-5,8",
        residual_cache_counterfactual_probe_enabled: bool = False,
        residual_cache_counterfactual_probe_step: int = 7,
        residual_cache_counterfactual_probe_layers: str = "6-26",
        residual_cache_log_enabled: bool = False,
        residual_cache_output_dir: Optional[str] = None,
    ) -> None:
        model_cfg_copy = OmegaConf.create(OmegaConf.to_container(model_cfg, resolve=True))
        self._load_text_encoder_on_model = bool(load_text_encoder)
        model_cfg_copy.load_text_encoder = self._load_text_encoder_on_model

        model_init_t0 = time.perf_counter()
        if torch.cuda.is_available() and str(device).startswith("cuda"):
            torch.cuda.reset_peak_memory_stats(device)
        self.model = instantiate(model_cfg_copy, model_dtype=model_dtype, device=device)
        # The released checkpoint is ~12 GiB. mmap keeps concurrent workers from
        # materializing independent anonymous copies while loading it.
        self.model.load_checkpoint(checkpoint_path, mmap=True)
        self.model = self.model.to(device).eval()
        _release_cpu_staging_memory()
        if torch.cuda.is_available() and str(device).startswith("cuda"):
            allocated_gib = torch.cuda.memory_allocated(device) / (1024**3)
            peak_gib = torch.cuda.max_memory_allocated(device) / (1024**3)
            logger.info(
                "FastWAM model ready in %.2f seconds (GPU allocated=%.2f GiB, peak=%.2f GiB).",
                time.perf_counter() - model_init_t0,
                allocated_gib,
                peak_gib,
            )

        self.processor: FastWAMProcessor = instantiate(processor_cfg).eval()
        dataset_stats = load_dataset_stats_from_json(str(dataset_stats_path))
        self.processor.set_normalizer_from_stats(dataset_stats)

        self.action_horizon = int(action_horizon)
        self.replan_steps = int(max(1, min(replan_steps, action_horizon)))
        self.num_inference_steps = int(num_inference_steps)
        self.sigma_shift = sigma_shift
        self.seed = seed
        self.text_cfg_scale = float(text_cfg_scale)
        self.negative_prompt = str(negative_prompt)
        self.rand_device = str(rand_device)
        self.tiled = bool(tiled)
        self.timing_enabled = bool(timing_enabled)
        self._num_video_frames = int(num_video_frames)
        self.velocity_cache_enabled = bool(velocity_cache_enabled)
        self.velocity_cache_cos_threshold = float(velocity_cache_cos_threshold)
        self.velocity_cache_reuse_criterion = str(velocity_cache_reuse_criterion)
        self.velocity_cache_proj_delta_threshold = float(velocity_cache_proj_delta_threshold)
        self.velocity_cache_min_real_steps = int(velocity_cache_min_real_steps)
        self.velocity_cache_max_consecutive_reuse = int(velocity_cache_max_consecutive_reuse)
        self.velocity_cache_muninn_risk_tolerance = float(
            velocity_cache_muninn_risk_tolerance
        )
        self.velocity_cache_muninn_calibration = None
        if velocity_cache_muninn_calibration_path:
            calibration_path = Path(velocity_cache_muninn_calibration_path)
            self.velocity_cache_muninn_calibration = json.loads(
                calibration_path.read_text(encoding="utf-8")
            )
        self.muninn_step_probe_enabled = bool(muninn_step_probe_enabled)
        self.residual_cache_enabled = bool(residual_cache_enabled)
        self.residual_cache_policy = str(residual_cache_policy)
        self.residual_cache_max_consecutive = int(residual_cache_max_consecutive)
        self.residual_cache_threshold = float(residual_cache_threshold)
        self.residual_cache_layers = str(residual_cache_layers)
        self.residual_cache_steps = str(residual_cache_steps)
        self.residual_cache_static_policy = residual_cache_static_policy
        self.residual_cache_budget_rank_k = int(residual_cache_budget_rank_k)
        self.residual_cache_budget_rank_step = int(residual_cache_budget_rank_step)
        self.residual_cache_budget_rank_full_steps = str(residual_cache_budget_rank_full_steps)
        self.residual_cache_counterfactual_probe_enabled = bool(
            residual_cache_counterfactual_probe_enabled
        )
        self.residual_cache_counterfactual_probe_step = int(
            residual_cache_counterfactual_probe_step
        )
        self.residual_cache_counterfactual_probe_layers = str(
            residual_cache_counterfactual_probe_layers
        )
        self._velocity_cache_output_dir = (
            Path(velocity_cache_output_dir) if velocity_cache_log_enabled and velocity_cache_output_dir else None
        )
        if self._velocity_cache_output_dir is not None:
            stale_jsonl = self._velocity_cache_output_dir / "velocity_cache_probe.jsonl"
            if stale_jsonl.exists():
                stale_jsonl.unlink()
            logger.info("Enabled RoboTwin velocity-cache logging: %s", self._velocity_cache_output_dir)
        self._muninn_step_probe_output_dir = (
            Path(muninn_step_probe_output_dir)
            if muninn_step_probe_log_enabled and muninn_step_probe_output_dir
            else None
        )
        if self._muninn_step_probe_output_dir is not None:
            stale_jsonl = self._muninn_step_probe_output_dir / "muninn_step_probe.jsonl"
            if stale_jsonl.exists():
                stale_jsonl.unlink()
            logger.info(
                "Enabled RoboTwin Muninn step-probe logging: %s",
                self._muninn_step_probe_output_dir,
            )
        self._residual_cache_output_dir = (
            Path(residual_cache_output_dir) if residual_cache_log_enabled and residual_cache_output_dir else None
        )
        if self._residual_cache_output_dir is not None:
            stale_jsonl = self._residual_cache_output_dir / "residual_cache_probe.jsonl"
            if stale_jsonl.exists():
                stale_jsonl.unlink()
            logger.info("Enabled RoboTwin residual-cache logging: %s", self._residual_cache_output_dir)
        self._text_encoder_device = str(text_encoder_device)
        self._text_encoder = None
        self._tokenizer = None
        self._context_cache: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        self._text_context_store = None
        self._text_cache_mode = os.environ.get("ROBOTWIN_TEXT_CONTEXT_MODE", "off")
        if self._text_cache_mode not in {"off", "read", "audit"}:
            raise ValueError("invalid ROBOTWIN_TEXT_CONTEXT_MODE")
        self._eval_perf = dict(model_init_s=time.perf_counter() - model_init_t0,
                              text_init_s=0.0, text_encode_s=0.0, text_read_s=0.0,
                              live_encodes=0, disk_reads=0, exact_audits=0)
        if self._text_cache_mode != "off":
            from experiments.robotwin.text_context_cache import TextContextCache, cache_identity
            if self._load_text_encoder_on_model:
                raise ValueError("disk context mode requires load_text_encoder=false")
            self._text_context_store = TextContextCache(
                os.environ["ROBOTWIN_TEXT_CONTEXT_CACHE"],
                cache_identity(model_cfg_copy, model_dtype, self._text_encoder_device))
        if not self._load_text_encoder_on_model and self._text_cache_mode != "read":
            text_init_t0 = time.perf_counter()
            self._init_cpu_text_encoder(model_cfg=model_cfg_copy, model_dtype=model_dtype)
            self._eval_perf["text_init_s"] = time.perf_counter() - text_init_t0
        self._write_eval_perf()

        self.pending_actions: deque[np.ndarray] = deque()
        self._pending_action_metadata: deque[dict[str, Any]] = deque()
        self.episode_count = 0
        self.step_count = 0
        self._criticality_chunk_idx = 0
        self._last_instruction = ""
        self._criticality_capture = RoboTwinCriticalityCapture.from_environment()
        if self._criticality_capture is not None:
            logger.info(
                "Enabled RoboTwin criticality capture: %s",
                self._criticality_capture.config.output_dir,
            )
        self._causal_window = RoboTwinCausalWindowIntervention.from_environment()
        self._cache_exposure = CacheExposure.from_environment()
        if self._cache_exposure is not None and self._causal_window is not None:
            raise ValueError('cache exposure and additive action intervention cannot be combined')
        if self._causal_window is not None:
            logger.info(
                "Enabled RoboTwin causal-window intervention: %s (%d scenarios)",
                self._causal_window.output_path,
                len(self._causal_window.scenarios),
            )
        self._velocity_cache_chunk_idx = 0
        self._muninn_step_probe_chunk_idx = 0
        self._residual_cache_chunk_idx = 0
        self._mddit_calibration_chunk_idx = 0
        self._mddit_calibration_capture = (
            RoboTwinMDDiTCalibrationCapture.from_environment()
        )
        if self._mddit_calibration_capture is not None:
            atexit.register(self._mddit_calibration_capture.finalize_episode)
            logger.info(
                "Enabled RoboTwin MD-DiT calibration capture: %s",
                self._mddit_calibration_capture.bank_dir,
            )
        self._timing_rollout = {"infer_s": 0.0, "sim_s": 0.0}
        probe_dir = os.environ.get("ROBOTWIN_ATTENTION_PROBE_DIR", "").strip()
        self._attention_probe_context = None
        self._attention_probe_records = None
        self._attention_probe_output_dir = Path(probe_dir) if probe_dir else None
        self._attention_probe_obs_frames: list[np.ndarray] = []
        if self._attention_probe_output_dir is not None:
            self._attention_probe_context = _attention_probe_capture(self._attention_probe_output_dir)
            self._attention_probe_records = self._attention_probe_context.__enter__()
            atexit.register(self._close_attention_probe)
            logger.info("Enabled RoboTwin attention probe: %s", self._attention_probe_output_dir)

        delta_probe_dir = os.environ.get("ROBOTWIN_ACTION_DELTA_PROBE_DIR", "").strip()
        self._action_delta_probe_output_dir = Path(delta_probe_dir) if delta_probe_dir else None
        self._action_delta_probe_context = None
        self._action_delta_probe_records = None
        self._action_delta_current = None
        self._action_delta_chunk_idx = 0
        if self._action_delta_probe_output_dir is not None:
            stale_jsonl = self._action_delta_probe_output_dir / "action_delta_probe.jsonl"
            if stale_jsonl.exists():
                stale_jsonl.unlink()
            self._action_delta_probe_context = _action_delta_probe_capture(
                self, self._action_delta_probe_output_dir
            )
            self._action_delta_probe_records = self._action_delta_probe_context.__enter__()
            atexit.register(self._close_action_delta_probe)
            logger.info("Enabled RoboTwin action delta probe: %s", self._action_delta_probe_output_dir)

        projected_probe_dir = os.environ.get("ROBOTWIN_PROJECTED_ACTION_PROBE_DIR", "").strip()
        self._projected_action_probe_output_dir = Path(projected_probe_dir) if projected_probe_dir else None
        self._projected_action_probe_context = None
        self._projected_action_probe_current = None
        self._projected_action_probe_chunk_idx = 0
        if self._projected_action_probe_output_dir is not None:
            stale_jsonl = self._projected_action_probe_output_dir / "projected_action_probe.jsonl"
            if stale_jsonl.exists():
                stale_jsonl.unlink()
            self._projected_action_probe_context = _projected_action_probe_capture(
                self, self._projected_action_probe_output_dir
            )
            self._projected_action_probe_context.__enter__()
            atexit.register(self._close_projected_action_probe)
            logger.info("Enabled RoboTwin projected action probe: %s", self._projected_action_probe_output_dir)

        prefix_exit_raw = os.environ.get("ROBOTWIN_PREFIX_PROJECTION_EXIT_STEP", "").strip()
        self._prefix_projection_exit_step = int(prefix_exit_raw) if prefix_exit_raw else None
        self._prefix_projection_save_velocity = os.environ.get("ROBOTWIN_PREFIX_PROJECTION_SAVE_VELOCITY", "").strip() == "1"
        self._prefix_projection_save_velocity_tensor = os.environ.get("ROBOTWIN_PREFIX_PROJECTION_SAVE_VELOCITY_TENSOR", "").strip() == "1"
        self._prefix_projection_output_dir = None
        self._prefix_projection_context = None
        self._prefix_projection_current = None
        self._prefix_projection_chunk_idx = 0
        if self._prefix_projection_exit_step is not None:
            if self._prefix_projection_exit_step <= 0:
                raise ValueError("ROBOTWIN_PREFIX_PROJECTION_EXIT_STEP must be positive")
            if self._prefix_projection_exit_step > self.num_inference_steps:
                raise ValueError(
                    f"prefix projection exit step {self._prefix_projection_exit_step} exceeds "
                    f"num_inference_steps={self.num_inference_steps}"
                )
            prefix_dir_raw = os.environ.get("ROBOTWIN_PREFIX_PROJECTION_DIR", "").strip()
            self._prefix_projection_output_dir = Path(prefix_dir_raw) if prefix_dir_raw else None
            if self._prefix_projection_output_dir is not None:
                stale_jsonl = self._prefix_projection_output_dir / "prefix_projection_probe.jsonl"
                if stale_jsonl.exists():
                    stale_jsonl.unlink()
            self._prefix_projection_context = _prefix_projection_capture(
                self,
                self._prefix_projection_output_dir or Path("."),
            )
            self._prefix_projection_context.__enter__()
            atexit.register(self._close_prefix_projection)
            logger.info(
                "Enabled RoboTwin prefix projection: exit_step=%s dir=%s",
                self._prefix_projection_exit_step,
                self._prefix_projection_output_dir,
            )

        logger.info(
            "Initialized WorldActionRobotWinPolicy | ckpt=%s | stats=%s | horizon=%d | replan=%d",
            checkpoint_path,
            dataset_stats_path,
            self.action_horizon,
            self.replan_steps,
        )


    def _close_action_delta_probe(self) -> None:
        if self._action_delta_probe_context is None:
            return
        self._action_delta_probe_context.__exit__(None, None, None)
        self._action_delta_probe_context = None
        self._action_delta_probe_records = None
        self._action_delta_current = None


    def _close_projected_action_probe(self) -> None:
        if self._projected_action_probe_context is None:
            return
        self._projected_action_probe_context.__exit__(None, None, None)
        self._projected_action_probe_context = None
        self._projected_action_probe_current = None


    def _close_attention_probe(self) -> None:
        if self._attention_probe_context is None:
            return
        try:
            if self._attention_probe_output_dir is not None and self._attention_probe_obs_frames:
                self._attention_probe_output_dir.mkdir(parents=True, exist_ok=True)
                arr = np.stack(self._attention_probe_obs_frames, axis=0)
                np.save(self._attention_probe_output_dir / "obs_frames.npy", arr)
                logger.info(
                    "Wrote RoboTwin attention probe obs frames to %s shape=%s",
                    self._attention_probe_output_dir / "obs_frames.npy",
                    arr.shape,
                )
        finally:
            self._attention_probe_context.__exit__(None, None, None)
            self._attention_probe_context = None
            self._attention_probe_records = None

    def _close_prefix_projection(self) -> None:
        if self._prefix_projection_context is None:
            return
        self._prefix_projection_context.__exit__(None, None, None)
        self._prefix_projection_context = None
        self._prefix_projection_current = None

    def _init_cpu_text_encoder(self, model_cfg: DictConfig, model_dtype: torch.dtype) -> None:
        model_id = str(model_cfg.get("model_id", "Wan-AI/Wan2.2-TI2V-5B"))
        tokenizer_model_id = str(model_cfg.get("tokenizer_model_id", "Wan-AI/Wan2.1-T2V-1.3B"))
        tokenizer_max_len = int(model_cfg.get("tokenizer_max_len", 128))
        redirect_common_files = bool(model_cfg.get("redirect_common_files", True))
        _, text_config, _, tokenizer_config = _resolve_configs(
            model_id=model_id,
            tokenizer_model_id=tokenizer_model_id,
            redirect_common_files=redirect_common_files,
        )
        text_config.download_if_necessary()
        tokenizer_config.download_if_necessary()
        with _text_encoder_init_guard():
            self._text_encoder = _load_registered_model(
                text_config.path,
                "wan_video_text_encoder",
                torch_dtype=model_dtype,
                device=self._text_encoder_device,
            ).eval()
        self._tokenizer = HuggingfaceTokenizer(
            name=tokenizer_config.path,
            seq_len=tokenizer_max_len,
            clean="whitespace",
        )
        logger.info("Loaded text encoder on %s for cached prompt encoding.", self._text_encoder_device)

    @torch.no_grad()
    def _encode_prompt_context(self, prompt: str) -> tuple[torch.Tensor, torch.Tensor]:
        if self._load_text_encoder_on_model:
            return self.model.encode_prompt(prompt)
        cached = self._context_cache.get(prompt)
        store = getattr(self, "_text_context_store", None)
        mode = getattr(self, "_text_cache_mode", "off")
        if cached is None and store is not None and mode == "read":
            started = time.perf_counter()
            cached = store.load(prompt)
            self._eval_perf["text_read_s"] += time.perf_counter() - started
            self._eval_perf["disk_reads"] += 1
            self._context_cache[prompt] = cached
            self._write_eval_perf()
        if cached is not None:
            context_cpu, mask_cpu = cached
        else:
            if self._text_encoder is None or self._tokenizer is None:
                raise RuntimeError("Text encoder cache path is not initialized.")
            encode_t0 = time.perf_counter()
            ids, mask = self._tokenizer(prompt, return_mask=True, add_special_tokens=True)
            ids = ids.to(self._text_encoder_device)
            mask = mask.to(self._text_encoder_device, dtype=torch.bool)
            prompt_emb = self._text_encoder(ids, mask)
            seq_lens = mask.gt(0).sum(dim=1).long()
            for i, v in enumerate(seq_lens):
                prompt_emb[i, v:] = 0
            mask = torch.ones_like(mask)
            context_cpu = prompt_emb.detach().to(device="cpu", dtype=self.model.torch_dtype)
            mask_cpu = mask.detach().to(device="cpu", dtype=torch.bool)
            self._context_cache[prompt] = (context_cpu, mask_cpu)
            if hasattr(self, "_eval_perf"):
                self._eval_perf["text_encode_s"] += time.perf_counter() - encode_t0
                self._eval_perf["live_encodes"] += 1
            if store is not None and mode == "audit":
                expected_context, expected_mask = store.load(prompt)
                if not torch.equal(context_cpu, expected_context) or not torch.equal(mask_cpu, expected_mask):
                    raise ValueError("live text encoding differs from persisted context")
                self._eval_perf["exact_audits"] += 1
            self._write_eval_perf()
        return (
            context_cpu.to(device=self.model.device, dtype=self.model.torch_dtype, non_blocking=True),
            mask_cpu.to(device=self.model.device, dtype=torch.bool, non_blocking=True),
        )

    def _write_eval_perf(self) -> None:
        output = os.environ.get("ROBOTWIN_EVAL_PERF_DIR", "")
        if not output or not hasattr(self, "_eval_perf"):
            return
        root = Path(output)
        root.mkdir(parents=True, exist_ok=True)
        tmp = root / "text_perf.json.tmp"
        tmp.write_text(json.dumps(dict(self._eval_perf, mode=self._text_cache_mode), indent=2))
        tmp.replace(root / "text_perf.json")

    def _normalize_state(self, state: np.ndarray) -> torch.Tensor:
        state_meta = self.processor.shape_meta["state"]
        if len(state_meta) != 1:
            raise ValueError("Expected exactly one merged state key in shape_meta['state'].")
        state_key = state_meta[0]["key"]

        state_batch = {"state": {state_key: torch.as_tensor(state, dtype=torch.float32).unsqueeze(0)}}
        state_batch = self.processor.action_state_transform(state_batch)
        state_batch = self.processor.normalizer.forward(state_batch)
        return state_batch["state"][state_key]

    def _denormalize_action(self, action: torch.Tensor) -> np.ndarray:
        if action.ndim == 2:
            action = action.unsqueeze(0)
        if action.ndim != 3:
            raise ValueError(f"Expected action tensor [B,T,D], got {tuple(action.shape)}")

        action_meta = self.processor.shape_meta["action"]
        if len(action_meta) != 1:
            raise ValueError("Expected exactly one merged action key in shape_meta['action'].")

        action_key = action_meta[0]["key"]
        normalizer = self.processor.normalizer.normalizers["action"][action_key]
        denorm = normalizer.backward(action.to(dtype=torch.float32, device="cpu"))
        return denorm.numpy()

    def _build_robotwin_image_tensor(self, observation: Dict[str, Any]) -> torch.Tensor:
        obs_data = observation["observation"]
        head = _resize_rgb(obs_data["head_camera"]["rgb"], (320, 256))
        left = _resize_rgb(obs_data["left_camera"]["rgb"], (160, 128))
        right = _resize_rgb(obs_data["right_camera"]["rgb"], (160, 128))
        bottom = np.concatenate([left, right], axis=1)
        image = np.concatenate([head, bottom], axis=0)  # [384, 320, 3]

        if self._attention_probe_output_dir is not None:
            self._attention_probe_obs_frames.append(image.astype(np.float32) / 255.0)

        image_tensor = torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0).to(
            device=self.model.device,
            dtype=self.model.torch_dtype,
        )
        image_tensor = image_tensor * (2.0 / 255.0) - 1.0
        return image_tensor

    def _infer_action_chunk(self, observation: Dict[str, Any], instruction: str) -> np.ndarray:
        image_tensor = self._build_robotwin_image_tensor(observation)
        state_vector = np.asarray(observation["joint_action"]["vector"], dtype=np.float32)
        proprio = self._normalize_state(state_vector)

        prompt = DEFAULT_PROMPT.format(task=instruction)
        context, context_mask = self._encode_prompt_context(prompt)
        infer_kwargs = {
            "prompt": None,
            "context": context,
            "context_mask": context_mask,
            "input_image": image_tensor,
            "action_horizon": self.action_horizon,
            "proprio": proprio,
            "negative_prompt": self.negative_prompt,
            "text_cfg_scale": self.text_cfg_scale,
            "num_inference_steps": self.num_inference_steps,
            "sigma_shift": self.sigma_shift,
            "seed": self.seed,
            "rand_device": self.rand_device,
            "tiled": self.tiled,
        }
        infer_signature = inspect.signature(self.model.infer_action).parameters
        for _name, _value in {
            "velocity_cache_enabled": self.velocity_cache_enabled,
            "velocity_cache_cos_threshold": self.velocity_cache_cos_threshold,
            "velocity_cache_reuse_criterion": self.velocity_cache_reuse_criterion,
            "velocity_cache_proj_delta_threshold": self.velocity_cache_proj_delta_threshold,
            "velocity_cache_min_real_steps": self.velocity_cache_min_real_steps,
            "velocity_cache_max_consecutive_reuse": self.velocity_cache_max_consecutive_reuse,
            "velocity_cache_muninn_calibration": self.velocity_cache_muninn_calibration,
            "velocity_cache_muninn_risk_tolerance": self.velocity_cache_muninn_risk_tolerance,
            "muninn_step_probe_enabled": self.muninn_step_probe_enabled,
            "residual_cache_enabled": self.residual_cache_enabled,
            "residual_cache_policy": self.residual_cache_policy,
            "residual_cache_max_consecutive": self.residual_cache_max_consecutive,
            "residual_cache_threshold": self.residual_cache_threshold,
            "residual_cache_layers": self.residual_cache_layers,
            "residual_cache_steps": self.residual_cache_steps,
            "residual_cache_static_policy": self.residual_cache_static_policy,
            "residual_cache_budget_rank_k": self.residual_cache_budget_rank_k,
            "residual_cache_budget_rank_step": self.residual_cache_budget_rank_step,
            "residual_cache_budget_rank_full_steps": self.residual_cache_budget_rank_full_steps,
            "residual_cache_counterfactual_probe_enabled": self.residual_cache_counterfactual_probe_enabled,
            "residual_cache_counterfactual_probe_step": self.residual_cache_counterfactual_probe_step,
            "residual_cache_counterfactual_probe_layers": self.residual_cache_counterfactual_probe_layers,
        }.items():
            if _name in infer_signature:
                infer_kwargs[_name] = _value
        if "num_video_frames" in infer_signature:
            infer_kwargs["num_video_frames"] = int(self._num_video_frames)
        if self._mddit_calibration_capture is not None or self._cache_exposure is not None:
            noise_shape = (
                1,
                int(self.action_horizon),
                int(self.model.action_expert.action_dim),
            )
            generator = (
                None
                if self.seed is None
                else torch.Generator(device=self.rand_device).manual_seed(self.seed)
            )
            infer_kwargs["initial_action_noise"] = torch.randn(
                noise_shape,
                generator=generator,
                device=self.rand_device,
                dtype=torch.float32,
            )
        if self._cache_exposure is not None:
            self._cache_exposure.before(infer_kwargs, int(self.step_count))
        infer_t0 = time.perf_counter() if self.timing_enabled else 0.0
        if self._action_delta_probe_output_dir is not None:
            self._action_delta_current = {
                "task_name": os.environ.get("ROBOTWIN_TASK_NAME", ""),
                "episode_idx": int(self.episode_count),
                "env_step": int(self.step_count),
                "chunk_idx": int(self._action_delta_chunk_idx),
                "instruction": str(instruction),
                "num_inference_steps": int(self.num_inference_steps),
                "steps": [],
                "snapshots": [],
            }
        if self._projected_action_probe_output_dir is not None:
            self._projected_action_probe_current = {
                "task_name": os.environ.get("ROBOTWIN_TASK_NAME", ""),
                "episode_idx": int(self.episode_count),
                "env_step": int(self.step_count),
                "chunk_idx": int(self._projected_action_probe_chunk_idx),
                "instruction": str(instruction),
                "num_inference_steps": int(self.num_inference_steps),
                "step_idx": 0,
                "x0_hat_steps": [],
            }
        if self._prefix_projection_exit_step is not None:
            self._prefix_projection_current = {
                "task_name": os.environ.get("ROBOTWIN_TASK_NAME", ""),
                "episode_idx": int(self.episode_count),
                "env_step": int(self.step_count),
                "chunk_idx": int(self._prefix_projection_chunk_idx),
                "instruction": str(instruction),
                "num_inference_steps": int(self.num_inference_steps),
                "exit_step": int(self._prefix_projection_exit_step),
                "step_idx": 0,
            }
        try:
            with torch.no_grad():
                pred = self.model.infer_action(**infer_kwargs)
        finally:
            if self._action_delta_probe_output_dir is not None and self._action_delta_current is not None:
                record = _finalize_action_delta_record(self._action_delta_current)
                _append_action_delta_record(self._action_delta_probe_output_dir, record)
                if self._action_delta_probe_records is not None:
                    self._action_delta_probe_records.append(record)
                self._action_delta_current = None
                self._action_delta_chunk_idx += 1
        if self._causal_window is not None:
            self._causal_window.validate_prefix(infer_kwargs, pred, int(self.step_count))
        if self._cache_exposure is not None:
            self._cache_exposure.after(pred)
        if self._mddit_calibration_capture is not None:
            self._mddit_calibration_capture.stage(
                instruction=instruction,
                infer_kwargs=infer_kwargs,
                prediction=pred,
                episode_idx=int(self.episode_count),
                env_step=int(self.step_count),
                chunk_idx=int(self._mddit_calibration_chunk_idx),
            )
            self._mddit_calibration_chunk_idx += 1
        if self._projected_action_probe_output_dir is not None and self._projected_action_probe_current is not None:
            projected_record = _finalize_projected_action_probe_record(
                self._projected_action_probe_current, pred["action"]
            )
            _append_projected_action_probe_record(self._projected_action_probe_output_dir, projected_record)
            self._projected_action_probe_current = None
            self._projected_action_probe_chunk_idx += 1
        if self._prefix_projection_exit_step is not None and self._prefix_projection_current is not None:
            prefix_current = self._prefix_projection_current
            prefix_record = _finalize_prefix_projection_record(prefix_current, pred["action"])
            if self._prefix_projection_output_dir is not None:
                _append_prefix_projection_record(self._prefix_projection_output_dir, prefix_record)
            projected_action = prefix_current.get("projected_action")
            if projected_action is None:
                logger.warning(
                    "Prefix projection requested but no projection was captured: exit_step=%s num_inference_steps=%s",
                    self._prefix_projection_exit_step,
                    self.num_inference_steps,
                )
            else:
                pred = dict(pred)
                pred["action"] = projected_action
            self._prefix_projection_current = None
            self._prefix_projection_chunk_idx += 1
        if self._velocity_cache_output_dir is not None and isinstance(pred, dict):
            stats = pred.get("velocity_cache_stats")
            if stats is not None:
                _append_velocity_cache_record(self._velocity_cache_output_dir, {
                    "task_name": os.environ.get("ROBOTWIN_TASK_NAME", ""),
                    "episode_idx": int(self.episode_count),
                    "env_step": int(self.step_count),
                    "chunk_idx": int(self._velocity_cache_chunk_idx),
                    "instruction": str(instruction),
                    "num_inference_steps": int(self.num_inference_steps),
                    "stats": stats,
                })
                self._velocity_cache_chunk_idx += 1
        if self._muninn_step_probe_output_dir is not None and isinstance(pred, dict):
            stats = pred.get("muninn_step_probe_stats")
            if stats is not None:
                _append_muninn_step_probe_record(
                    self._muninn_step_probe_output_dir,
                    {
                        "task_name": os.environ.get("ROBOTWIN_TASK_NAME", ""),
                        "episode_idx": int(self.episode_count),
                        "env_step": int(self.step_count),
                        "chunk_idx": int(self._muninn_step_probe_chunk_idx),
                        "instruction": str(instruction),
                        "num_inference_steps": int(self.num_inference_steps),
                        "stats": stats,
                    },
                )
                self._muninn_step_probe_chunk_idx += 1
        if self._residual_cache_output_dir is not None and isinstance(pred, dict):
            stats = pred.get("residual_cache_stats")
            if stats is not None:
                _append_residual_cache_record(self._residual_cache_output_dir, {
                    "task_name": os.environ.get("ROBOTWIN_TASK_NAME", ""),
                    "episode_idx": int(self.episode_count),
                    "env_step": int(self.step_count),
                    "chunk_idx": int(self._residual_cache_chunk_idx),
                    "instruction": str(instruction),
                    "num_inference_steps": int(self.num_inference_steps),
                    "stats": stats,
                })
                self._residual_cache_chunk_idx += 1
        if self.timing_enabled:
            self._timing_rollout["infer_s"] += time.perf_counter() - infer_t0

        action_tensor = pred["action"]  # [T, D]
        if self._causal_window is not None:
            action_tensor = self._causal_window.apply_chunk(
                action_tensor,
                episode_idx=max(int(self.episode_count) - 1, 0),
                env_step=int(self.step_count),
                chunk_idx=int(self._criticality_chunk_idx),
                max_executed_actions=int(self.replan_steps),
            )
        action_chunk = self._denormalize_action(action_tensor)[0]  # [T, D]
        return action_chunk

    def _fill_action_queue(self, observation: Dict[str, Any], instruction: str) -> None:
        self._last_instruction = str(instruction)
        action_chunk = self._infer_action_chunk(observation=observation, instruction=instruction)
        n_exec = min(self.replan_steps, action_chunk.shape[0])
        for i in range(n_exec):
            self.pending_actions.append(np.asarray(action_chunk[i], dtype=np.float32))
            self._pending_action_metadata.append(
                {
                    "chunk_idx": int(self._criticality_chunk_idx),
                    "action_idx": int(i),
                    "instruction": str(instruction),
                }
            )
        self._criticality_chunk_idx += 1

    def should_request_observation(self) -> bool:
        return not self.pending_actions

    def step(self, task_env, observation: Optional[Dict[str, Any]]) -> None:
        if not self.pending_actions:
            if observation is None:
                raise ValueError(
                    "Observation is required when action queue is empty "
                    "(replan step for fastwam)."
                )
            instruction = task_env.get_instruction()
            self._fill_action_queue(observation=observation, instruction=instruction)
            if self._criticality_capture is not None and hasattr(self._criticality_capture, "record_chunk"):
                self._criticality_capture.record_chunk(
                    env=task_env, observation=observation,
                    action_chunk=np.asarray(list(self.pending_actions), dtype=np.float32),
                    episode_idx=max(int(self.episode_count) - 1, 0),
                    chunk_idx=int(self._criticality_chunk_idx) - 1, instruction=instruction,
                )

        if not self.pending_actions:
            logger.warning("No action generated; skip current eval step.")
            return

        action = self.pending_actions.popleft()
        action_metadata = self._pending_action_metadata.popleft()
        criticality_before = None
        if self._criticality_capture is not None:
            criticality_before = self._criticality_capture.snapshot(task_env)
        sim_t0 = time.perf_counter() if self.timing_enabled else 0.0
        task_env.take_action(action, action_type="qpos")
        if self._causal_window is not None:
            self._causal_window.record_executed_step(int(self.step_count))
        if self._criticality_capture is not None:
            assert criticality_before is not None
            self._criticality_capture.record_action(
                task_env=task_env,
                action=action,
                # RoboTwin calls reset_model immediately before episode 0, so
                # the policy counter is one ahead of the video filename.
                episode_idx=max(int(self.episode_count) - 1, 0),
                env_step=int(self.step_count),
                chunk_idx=int(action_metadata["chunk_idx"]),
                action_idx=int(action_metadata["action_idx"]),
                instruction=str(action_metadata["instruction"]),
                before=criticality_before,
            )
        if self.timing_enabled:
            self._timing_rollout["sim_s"] += time.perf_counter() - sim_t0
        self.step_count += 1

    def reset_timing_rollout(self) -> None:
        self._timing_rollout["infer_s"] = 0.0
        self._timing_rollout["sim_s"] = 0.0

    def get_timing_rollout(self) -> Dict[str, float]:
        return {
            "infer_s": float(self._timing_rollout["infer_s"]),
            "sim_s": float(self._timing_rollout["sim_s"]),
        }

    def finalize_episode_result(self, task_env: Any, success: bool) -> None:
        perf_dir = os.environ.get("ROBOTWIN_EVAL_PERF_DIR", "")
        if perf_dir:
            with (Path(perf_dir) / "episodes.jsonl").open("a") as handle:
                handle.write(json.dumps(dict(episode=max(self.episode_count - 1, 0),
                    steps=self.step_count, success=bool(success), **self.get_timing_rollout())) + "\n")
        if self._cache_exposure is not None:
            self._cache_exposure.finish(bool(success), int(self.step_count))
        if self._causal_window is not None:
            self._causal_window.finalize_episode(
                success=bool(success),
                task_env=task_env,
                instruction=self._last_instruction,
            )

    def reset(self) -> None:
        if self._criticality_capture is not None:
            self._criticality_capture.finalize_episode()
        if self._mddit_calibration_capture is not None:
            self._mddit_calibration_capture.finalize_episode()
        self.pending_actions.clear()
        self._pending_action_metadata.clear()
        self.episode_count += 1
        self.step_count = 0
        self._criticality_chunk_idx = 0
        self._last_instruction = ""
        if self._causal_window is not None:
            self._causal_window.begin_episode(max(int(self.episode_count) - 1, 0))
        if self._cache_exposure is not None:
            self._cache_exposure.begin(max(int(self.episode_count) - 1, 0))
        self._velocity_cache_chunk_idx = 0
        self._muninn_step_probe_chunk_idx = 0
        self._residual_cache_chunk_idx = 0
        self._mddit_calibration_chunk_idx = 0
        self.reset_timing_rollout()


def encode_obs(observation: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    return observation


def get_model(usr_args: Dict[str, Any]):
    sim_cfg_path = usr_args.get("sim_cfg_path")
    sim_cfg_name = usr_args.get("sim_cfg_name")
    sim_task = usr_args.get("sim_task")
    cfg = _compose_sim_cfg(
        sim_cfg_path=sim_cfg_path,
        sim_cfg_name=sim_cfg_name,
        sim_task=sim_task,
    )

    checkpoint_path = usr_args.get("ckpt_setting")
    if _is_none_like(checkpoint_path):
        raise ValueError("`ckpt_setting` is required and must be a valid checkpoint path.")

    device = str(usr_args.get("device") or cfg.EVALUATION.get("device") or "cuda")
    if device.startswith("cuda") and not torch.cuda.is_available():
        logger.warning("CUDA is unavailable; fallback device to cpu.")
        device = "cpu"

    mixed_precision = str(usr_args.get("mixed_precision") or cfg.get("mixed_precision", "bf16"))
    model_dtype = _mixed_precision_to_model_dtype(mixed_precision)

    dataset_stats_path = _resolve_dataset_stats_path(
        dataset_stats_path=usr_args.get("dataset_stats_path"),
    )

    action_horizon = _parse_optional_int(usr_args.get("action_horizon"))
    if action_horizon is None:
        eval_horizon = _parse_optional_int(cfg.EVALUATION.get("action_horizon"))
        action_horizon = eval_horizon if eval_horizon is not None else int(cfg.data.train.num_frames) - 1
    if action_horizon <= 0:
        raise ValueError(f"`action_horizon` must be positive, got {action_horizon}")

    replan_steps = _parse_optional_int(usr_args.get("replan_steps"))
    if replan_steps is None:
        replan_steps = int(cfg.EVALUATION.get("replan_steps", 8))

    num_inference_steps = _parse_optional_int(usr_args.get("num_inference_steps"))
    if num_inference_steps is None:
        num_inference_steps = int(cfg.EVALUATION.get("num_inference_steps", cfg.eval_num_inference_steps))

    sigma_shift = _parse_optional_float(usr_args.get("sigma_shift"))
    if sigma_shift is None:
        sigma_shift = _parse_optional_float(cfg.EVALUATION.get("sigma_shift"))

    seed = _parse_optional_int(usr_args.get("seed"))
    text_cfg_scale = float(usr_args.get("text_cfg_scale", cfg.EVALUATION.get("text_cfg_scale", 1.0)))
    negative_prompt = str(usr_args.get("negative_prompt", cfg.EVALUATION.get("negative_prompt", "")))
    rand_device = str(usr_args.get("rand_device", cfg.EVALUATION.get("rand_device", "cpu")))
    tiled = _parse_bool(usr_args.get("tiled", cfg.EVALUATION.get("tiled", False)))
    timing_enabled = _parse_bool(
        usr_args.get("timing_enabled", cfg.EVALUATION.get("timing_enabled", False))
    )
    load_text_encoder = _parse_bool(
        usr_args.get("load_text_encoder", cfg.EVALUATION.get("load_text_encoder", True))
    )
    text_encoder_device = str(usr_args.get("text_encoder_device", cfg.EVALUATION.get("text_encoder_device", "cpu")))
    velocity_cache_enabled = _parse_bool(
        usr_args.get("velocity_cache_enabled", cfg.EVALUATION.get("velocity_cache_enabled", False))
    )
    velocity_cache_cos_threshold = float(
        usr_args.get("velocity_cache_cos_threshold", cfg.EVALUATION.get("velocity_cache_cos_threshold", 0.995))
    )
    velocity_cache_reuse_criterion = str(
        usr_args.get("velocity_cache_reuse_criterion", cfg.EVALUATION.get("velocity_cache_reuse_criterion", "cosine"))
    )
    velocity_cache_proj_delta_threshold = float(
        usr_args.get("velocity_cache_proj_delta_threshold", cfg.EVALUATION.get("velocity_cache_proj_delta_threshold", 0.05))
    )
    velocity_cache_min_real_steps = int(
        usr_args.get("velocity_cache_min_real_steps", cfg.EVALUATION.get("velocity_cache_min_real_steps", 3))
    )
    velocity_cache_max_consecutive_reuse = int(
        usr_args.get("velocity_cache_max_consecutive_reuse", cfg.EVALUATION.get("velocity_cache_max_consecutive_reuse", 1))
    )
    velocity_cache_muninn_calibration_path = usr_args.get(
        "velocity_cache_muninn_calibration_path",
        cfg.EVALUATION.get("velocity_cache_muninn_calibration_path", None),
    )
    if velocity_cache_muninn_calibration_path is not None:
        velocity_cache_muninn_calibration_path = str(
            velocity_cache_muninn_calibration_path
        )
    velocity_cache_muninn_risk_tolerance = float(
        usr_args.get(
            "velocity_cache_muninn_risk_tolerance",
            cfg.EVALUATION.get("velocity_cache_muninn_risk_tolerance", 0.0),
        )
    )
    velocity_cache_log_enabled = _parse_bool(
        usr_args.get("velocity_cache_log_enabled", cfg.EVALUATION.get("velocity_cache_log_enabled", False))
    )
    muninn_step_probe_enabled = _parse_bool(
        usr_args.get(
            "muninn_step_probe_enabled",
            cfg.EVALUATION.get("muninn_step_probe_enabled", False),
        )
    )
    muninn_step_probe_log_enabled = _parse_bool(
        usr_args.get(
            "muninn_step_probe_log_enabled",
            cfg.EVALUATION.get("muninn_step_probe_log_enabled", False),
        )
    )
    residual_cache_enabled = _parse_bool(
        usr_args.get("residual_cache_enabled", cfg.EVALUATION.get("residual_cache_enabled", False))
    )
    residual_cache_policy = str(
        usr_args.get("residual_cache_policy", cfg.EVALUATION.get("residual_cache_policy", "none"))
    )
    residual_cache_max_consecutive = int(
        usr_args.get("residual_cache_max_consecutive", cfg.EVALUATION.get("residual_cache_max_consecutive", 1))
    )
    residual_cache_threshold = float(
        usr_args.get("residual_cache_threshold", cfg.EVALUATION.get("residual_cache_threshold", 0.04))
    )
    residual_cache_layers = str(
        usr_args.get("residual_cache_layers", cfg.EVALUATION.get("residual_cache_layers", "6-23"))
    )
    residual_cache_steps = str(
        usr_args.get("residual_cache_steps", cfg.EVALUATION.get("residual_cache_steps", "3-8"))
    )
    residual_cache_static_policy = usr_args.get(
        "residual_cache_static_policy",
        cfg.EVALUATION.get("residual_cache_static_policy", None),
    )
    if residual_cache_static_policy is not None:
        residual_cache_static_policy = str(residual_cache_static_policy)
    residual_cache_budget_rank_k = int(
        usr_args.get("residual_cache_budget_rank_k", cfg.EVALUATION.get("residual_cache_budget_rank_k", 6))
    )
    residual_cache_budget_rank_step = int(
        usr_args.get("residual_cache_budget_rank_step", cfg.EVALUATION.get("residual_cache_budget_rank_step", 7))
    )
    residual_cache_budget_rank_full_steps = str(
        usr_args.get(
            "residual_cache_budget_rank_full_steps",
            cfg.EVALUATION.get("residual_cache_budget_rank_full_steps", "3-5,8"),
        )
    )
    residual_cache_counterfactual_probe_enabled = _parse_bool(
        usr_args.get(
            "residual_cache_counterfactual_probe_enabled",
            cfg.EVALUATION.get("residual_cache_counterfactual_probe_enabled", False),
        )
    )
    residual_cache_counterfactual_probe_step = int(
        usr_args.get("residual_cache_counterfactual_probe_step", 7)
    )
    residual_cache_counterfactual_probe_layers = str(
        usr_args.get("residual_cache_counterfactual_probe_layers", "6-26")
    )
    residual_cache_log_enabled = _parse_bool(
        usr_args.get("residual_cache_log_enabled", cfg.EVALUATION.get("residual_cache_log_enabled", False))
    )
    eval_output_dir = usr_args.get("eval_output_dir")
    task_config_name = str(usr_args.get("task_config", cfg.EVALUATION.get("task_config", "")))
    if task_config_name == "demo_clean":
        eval_phase = "clean"
    elif task_config_name == "demo_randomized":
        eval_phase = "random"
    else:
        eval_phase = task_config_name or "unknown"
    residual_cache_static_policy = _resolve_residual_cache_policy_bundle(
        residual_cache_static_policy,
        task_name=str(usr_args.get("task_name", "")),
        eval_phase=eval_phase,
    )

    velocity_cache_output_dir = None
    if velocity_cache_log_enabled and eval_output_dir:
        velocity_cache_output_dir = str(Path(eval_output_dir) / f"velocity_cache_probe_{eval_phase}")

    muninn_step_probe_output_dir = None
    if muninn_step_probe_log_enabled and eval_output_dir:
        muninn_step_probe_output_dir = str(
            Path(eval_output_dir) / f"muninn_step_probe_{eval_phase}"
        )

    residual_cache_output_dir = None
    if residual_cache_log_enabled and eval_output_dir:
        residual_cache_output_dir = str(Path(eval_output_dir) / f"residual_cache_probe_{eval_phase}")

    policy = WorldActionRobotWinPolicy(
        model_cfg=cfg.model,
        processor_cfg=cfg.data.train.processor,
        checkpoint_path=str(checkpoint_path),
        dataset_stats_path=dataset_stats_path,
        device=device,
        model_dtype=model_dtype,
        action_horizon=action_horizon,
        replan_steps=replan_steps,
        num_inference_steps=num_inference_steps,
        sigma_shift=sigma_shift,
        seed=seed,
        text_cfg_scale=text_cfg_scale,
        negative_prompt=negative_prompt,
        rand_device=rand_device,
        tiled=tiled,
        timing_enabled=timing_enabled,
        num_video_frames=(int(cfg.data.train.num_frames) - 1) // int(cfg.data.train.action_video_freq_ratio) + 1,
        load_text_encoder=load_text_encoder,
        text_encoder_device=text_encoder_device,
        velocity_cache_enabled=velocity_cache_enabled,
        velocity_cache_cos_threshold=velocity_cache_cos_threshold,
        velocity_cache_reuse_criterion=velocity_cache_reuse_criterion,
        velocity_cache_proj_delta_threshold=velocity_cache_proj_delta_threshold,
        velocity_cache_min_real_steps=velocity_cache_min_real_steps,
        velocity_cache_max_consecutive_reuse=velocity_cache_max_consecutive_reuse,
        velocity_cache_muninn_calibration_path=velocity_cache_muninn_calibration_path,
        velocity_cache_muninn_risk_tolerance=velocity_cache_muninn_risk_tolerance,
        velocity_cache_log_enabled=velocity_cache_log_enabled,
        velocity_cache_output_dir=velocity_cache_output_dir,
        muninn_step_probe_enabled=muninn_step_probe_enabled,
        muninn_step_probe_log_enabled=muninn_step_probe_log_enabled,
        muninn_step_probe_output_dir=muninn_step_probe_output_dir,
        residual_cache_enabled=residual_cache_enabled,
        residual_cache_policy=residual_cache_policy,
        residual_cache_max_consecutive=residual_cache_max_consecutive,
        residual_cache_threshold=residual_cache_threshold,
        residual_cache_layers=residual_cache_layers,
        residual_cache_steps=residual_cache_steps,
        residual_cache_static_policy=residual_cache_static_policy,
        residual_cache_budget_rank_k=residual_cache_budget_rank_k,
        residual_cache_budget_rank_step=residual_cache_budget_rank_step,
        residual_cache_budget_rank_full_steps=residual_cache_budget_rank_full_steps,
        residual_cache_counterfactual_probe_enabled=residual_cache_counterfactual_probe_enabled,
        residual_cache_counterfactual_probe_step=residual_cache_counterfactual_probe_step,
        residual_cache_counterfactual_probe_layers=residual_cache_counterfactual_probe_layers,
        residual_cache_log_enabled=residual_cache_log_enabled,
        residual_cache_output_dir=residual_cache_output_dir,
    )
    return policy


def eval(TASK_ENV, model, observation: Optional[Dict[str, Any]]):
    obs = encode_obs(observation)
    model.step(TASK_ENV, obs)


def reset_model(model):
    model.reset()
