"""Replay frozen masks on saved calibration inputs and store signed action deltas.

Each mask reruns the whole ten-step Action-DiT with the observation and noise that Full used,
so every block after an intervention is recomputed (the "suffix" in the paper).

    python -m causalcache.replay ckpt=... +bank=RUN/bank +samples=RUN/samples.json \
        +masks=RUN/masks +out=RUN/replay [+shard=0 +num_shards=4]
"""
from pathlib import Path

import hydra
from hydra.utils import instantiate
import numpy as np
from omegaconf import DictConfig
import torch

from .masks import load_mask, read_json, write_json

ROOT = Path(__file__).resolve().parents[2]
DTYPES = {"no": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}


def infer_kwargs(sample, context):
    cfg = sample["infer_config"]
    return dict(
        prompt=None, context=context["context"], context_mask=context["context_mask"],
        input_image=sample["input_image"], proprio=sample.get("proprio"),
        initial_action_noise=sample["initial_action_noise"],
        action_horizon=int(cfg["action_horizon"]), negative_prompt=str(cfg.get("negative_prompt", "")),
        text_cfg_scale=float(cfg.get("text_cfg_scale", 1.0)),
        num_inference_steps=int(cfg["num_inference_steps"]), sigma_shift=cfg.get("sigma_shift"),
        seed=cfg.get("seed"), rand_device=str(cfg.get("rand_device", "cpu")),
        tiled=bool(cfg.get("tiled", False)),
        cross_attn_every_n_layers=int(cfg.get("cross_attn_every_n_layers", 1)),
        velocity_cache_enabled=False, projected_action_trace_enabled=False)


@torch.no_grad()
def replay_mask(model, path, samples, contexts):
    cached = int((load_mask(path) == 1).sum())
    deltas = []
    for sample in samples:
        out = model.infer_action(
            **infer_kwargs(sample, contexts[sample["context_path"]]), residual_cache_enabled=True,
            residual_cache_policy="mddit_static", residual_cache_static_policy=str(path))
        stats = out["residual_cache_stats"]
        if (stats["num_cached_blocks"], stats["num_skipped_blocks"], stats["num_fallback_blocks"]) != (cached, 0, 0):
            raise RuntimeError(f"executor did not follow the mask {path}")
        delta = out["action"].detach().cpu().float() - sample["target_action"].float()
        if not torch.isfinite(delta).all():
            raise RuntimeError(f"non-finite action for {path}")
        if cached == 0 and delta.abs().max() != 0:
            raise RuntimeError("Full replay is not bitwise identical to the saved Full action; "
                               "use the same GPU type, checkpoint and precision as the rollout")
        deltas.append(delta.reshape(-1).numpy())
    return np.stack(deltas).astype(np.float32)


@hydra.main(version_base="1.3", config_path="../../configs", config_name="sim_robotwin.yaml")
def main(cfg: DictConfig):
    bank, out = Path(cfg.bank), Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)
    names = sorted(m["sample"] for m in read_json(cfg.samples)["samples"])
    if cfg.get("limit"):
        names = names[:int(cfg.limit)]
    shard, num_shards = int(cfg.get("shard", 0)), int(cfg.get("num_shards", 1))
    paths = sorted(Path(cfg.masks).glob("*.json"))
    todo = [p for p in paths[shard::num_shards] if not (out / f"{p.stem}.npy").exists()]
    if not paths:
        raise FileNotFoundError(f"no masks in {cfg.masks}")
    order = out / "samples.json"
    if order.exists() and read_json(order) != names:
        raise ValueError(f"{out} holds a replay of different samples")
    write_json(order, names)
    if not todo:
        return
    samples = [torch.load(bank / n, map_location="cpu", weights_only=False) for n in names]
    contexts = {c: torch.load(bank / c, map_location="cpu", weights_only=False)
                for c in {s["context_path"] for s in samples}}
    device = str(cfg.EVALUATION.get("device") or "cuda")
    model = instantiate(cfg.model, model_dtype=DTYPES[str(cfg.mixed_precision)], device=device)
    model.load_checkpoint(str(cfg.ckpt))
    model = model.to(device).eval()
    for i, path in enumerate(todo, 1):
        deltas = replay_mask(model, path.resolve(), samples, contexts)
        tmp = out / f".{path.stem}.tmp.npy"
        np.save(tmp, deltas)
        tmp.replace(out / f"{path.stem}.npy")
        print(f"[{i}/{len(todo)}] {path.stem}: mean |delta| {np.abs(deltas).mean():.2e}", flush=True)


if __name__ == "__main__":
    main()
