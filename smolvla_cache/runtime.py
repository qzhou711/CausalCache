"""Whole-expert-layer residual reuse, without changing SmolVLA's sampler.

The real-layer path mirrors Hugging Face LeRobot 0.4.3 (Apache-2.0),
smolvlm_with_expert.py at 00b5f65752e1e5882f96c99a34e1d8b6d5d67f11.
DecoderLayer.forward hooks cannot implement this: LeRobot dispatches the
attention and MLP submodules itself. Prefix KV construction is never patched.
"""

from contextlib import contextmanager
import hashlib
import inspect
import json
from pathlib import Path
from types import MethodType

import numpy as np
import torch


AUDITED_SOURCES = {
    "modeling_smolvla.py": "953561190e87c37c41619274aad642e0dfeba17b75566756bca366d79b47cef8",
    "smolvlm_with_expert.py": "ce728a4becd56951db2cb75bfca5e8822a280e7616b1d1f95d4b86ae62ea84a8",
}
SCHEMA = "smolvla_residual_cache_v1"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for part in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(part)
    return h.hexdigest()


def checkpoint_fingerprint(path):
    path = Path(path).resolve()
    names = ["config.json", "model.safetensors", "policy_preprocessor.json",
             "policy_postprocessor.json"]
    names += sorted(p.name for p in path.glob("policy_*processor*.safetensors"))
    return {name: sha256(path / name) for name in names}


def validate_mask(mask, steps, layers):
    value = np.asarray(mask)
    if value.shape != (steps, layers):
        raise ValueError(f"Expected mask {(steps, layers)}, got {value.shape}")
    if not np.isin(value, [0, 1]).all():
        raise ValueError("Mask must contain only 0=compute, 1=reuse")
    if value[0].any():
        raise ValueError("S1 must compute all layers to initialize residuals")
    return value.astype(bool, copy=True)


class ResidualCache:
    def __init__(self, policy):
        self.policy = policy
        self.flow = policy.model
        self.expert = self.flow.vlm_with_expert
        self.steps = int(policy.config.num_steps)
        self.layers = int(self.expert.num_expert_layers)
        self.original_forward = self.expert.forward
        self.original_sample = self.flow.sample_actions
        self.enabled = False
        self.running = False
        self.mask = validate_mask(np.zeros((self.steps, self.layers)), self.steps, self.layers)
        self.last_stats = None
        self.completed_chunks = 0
        self.residuals = []

    def set_mask(self, mask):
        if self.running:
            raise RuntimeError("Cannot change the mask during a denoising chunk")
        self.mask = validate_mask(mask, self.steps, self.layers)
        self.enabled = True

    @contextmanager
    def chunk(self):
        if self.running or self.policy.training or torch.is_grad_enabled():
            raise RuntimeError("Residual cache requires non-reentrant eval/no-grad inference")
        self.running = True
        self.step = 0
        self.count_compute = self.count_cache = 0
        self.residuals = [None] * self.layers
        self.last_stats = None
        try:
            yield
            expected_cache = int(self.mask.sum())
            if (self.step != self.steps or self.count_cache != expected_cache
                    or self.count_compute != self.steps * self.layers - expected_cache):
                raise RuntimeError("Denoising step/block count does not match the frozen mask")
            self.last_stats = {"cached_blocks": self.count_cache,
                               "computed_blocks": self.count_compute, "steps": self.step}
            self.completed_chunks += 1
        finally:
            self.running = False
            self.residuals = []

    def uninstall(self):
        if self.running:
            raise RuntimeError("Cannot uninstall during inference")
        self.expert.forward = self.original_forward
        self.flow.sample_actions = self.original_sample
        del self.policy.causalcache


def _cached_forward(module, controller, **kwargs):
    if not controller.running or kwargs.get("fill_kv_cache"):
        return controller.original_forward(**kwargs)
    inputs = kwargs.get("inputs_embeds")
    if (inputs is None or len(inputs) != 2 or inputs[0] is not None
            or inputs[1] is None or not kwargs.get("use_cache")
            or kwargs.get("past_key_values") is None):
        raise RuntimeError("Unsupported SmolVLA action-expert invocation")
    step = controller.step
    if step >= controller.steps:
        raise RuntimeError("More expert calls than configured denoising steps")
    model_layers = module.get_model_layers([module.get_vlm_model().text_model, module.lm_expert])
    hidden = inputs[1]
    kv = kwargs["past_key_values"]
    for layer_idx, layer in enumerate(model_layers[1]):
        if controller.mask[step, layer_idx]:
            residual = controller.residuals[layer_idx]
            if residual is None or residual.shape != hidden.shape:
                raise RuntimeError("Missing or incompatible residual; refusing silent fallback")
            hidden = hidden + residual
            controller.count_cache += 1
            continue
        before = hidden
        self_attention = ("cross" not in module.attention_mode or
                          (module.self_attn_every_n_layers > 0 and
                           layer_idx % module.self_attn_every_n_layers == 0))
        attention = module.forward_attn_layer if self_attention else module.forward_cross_attn_layer
        outputs, kv = attention(
            model_layers, [None, hidden], layer_idx, kwargs["position_ids"],
            kwargs["attention_mask"], hidden.shape[0], module.vlm.config.text_config.head_dim,
            use_cache=True, fill_kv_cache=False, past_key_values=kv,
        )
        attention_output = outputs[1] if len(outputs) > 1 else outputs[0]
        attention_output = attention_output.to(layer.self_attn.o_proj.weight.dtype)
        out = layer.self_attn.o_proj(attention_output[:, :hidden.shape[1]])
        out += hidden
        after_attention = out.clone()
        out = layer.post_attention_layernorm(out)
        out = layer.mlp(out)
        out += after_attention
        controller.residuals[layer_idx] = out - before
        hidden = out
        controller.count_compute += 1
    controller.step += 1
    return [None, module.lm_expert.norm(hidden)], kv


def install(policy):
    if hasattr(policy, "causalcache"):
        raise RuntimeError("CausalCache already installed")
    expert = policy.model.vlm_with_expert
    for module in (policy, expert):
        source = Path(inspect.getfile(type(module)))
        if AUDITED_SOURCES.get(source.name) != sha256(source):
            raise RuntimeError(f"Unaudited LeRobot source: {source}; revalidate before patching")
    cfg = policy.config
    if (not cfg.use_cache or cfg.rtc_config is not None or cfg.n_obs_steps != 1
            or cfg.adapt_to_pi_aloha or cfg.use_delta_joint_actions_aloha
            or expert.num_expert_layers != expert.num_vlm_layers):
        raise ValueError("Unsupported SmolVLA configuration; refusing approximate adaptation")
    controller = ResidualCache(policy)

    def forward(module, *args, **kwargs):
        if args:
            raise RuntimeError("Only the audited keyword-based forward API is supported")
        return _cached_forward(module, controller, **kwargs)

    def sample(flow, *args, **kwargs):
        if not controller.enabled:
            return controller.original_sample(*args, **kwargs)
        with controller.chunk():
            actions = controller.original_sample(*args, **kwargs)
            if not torch.isfinite(actions).all():
                raise RuntimeError("Nonfinite cached action; refusing execution")
            return actions

    expert.forward = MethodType(forward, expert)
    policy.model.sample_actions = MethodType(sample, policy.model)
    policy.causalcache = controller
    return controller


def apply_manifest(policy, checkpoint, manifest_path):
    manifest = json.loads(Path(manifest_path).read_text())
    if manifest.get("schema") != SCHEMA:
        raise ValueError("Not a SmolVLA residual-cache manifest")
    if manifest.get("checkpoint_fingerprint") != checkpoint_fingerprint(checkpoint):
        raise ValueError("Mask belongs to a different checkpoint or processor")
    controller = install(policy)
    if manifest["num_steps"] != controller.steps or manifest["num_layers"] != controller.layers:
        raise ValueError("Manifest grid differs from the loaded model")
    controller.set_mask(manifest["cache_mask"])
    if int(controller.mask.sum()) != manifest["cached_blocks"]:
        raise ValueError("Manifest budget mismatch")
    return controller
