"""Isolated TeaCache / periodic submodule / low-NFE FastWAM adapters."""
from contextlib import contextmanager
import inspect

import numpy as np
import torch

TEACACHE_COMMIT = "7c10efc4702c6b619f47805f7abe4a7a08085aa0"
TEACACHE_SOURCE = (
    "https://github.com/ali-vilab/TeaCache/blob/" + TEACACHE_COMMIT
    + "/TeaCache4FLUX/teacache_flux.py"
)


def uniform_refresh(interval, steps=10, layers=30):
    if interval < 1 or steps < 1:
        raise ValueError("invalid periodic refresh interval")
    refresh = np.zeros((steps, layers, 3), dtype=bool)
    refresh[::interval] = True
    return refresh


def relative_l1(current, previous):
    a, b = current.float(), previous.float()
    return float(((a - b).abs().mean() / b.abs().mean().clamp_min(1e-12)).item())


class TeaDecision:
    """Official accumulated polynomial-distance rule; no streak/budget override.

    The official rule always refreshes the last step. `protect_last=False` removes only that.
    """

    def __init__(self, coefficients, threshold, steps=10, protect_last=True):
        self.coefficients = np.asarray(coefficients, dtype=float)
        self.threshold, self.steps = float(threshold), steps
        if (self.coefficients.shape != (5,) or not np.isfinite(self.coefficients).all()
                or not np.isfinite(self.threshold) or self.threshold < 0 or steps < 2):
            raise ValueError("invalid TeaCache parameters")
        self.protect_last = bool(protect_last)
        self.accumulated = 0.0
        self.next_step = 0

    def decide(self, step, distance):
        if step != self.next_step:
            raise ValueError("TeaCache step sequence mismatch")
        self.next_step += 1
        mapped = 0.0
        if step == 0 or (self.protect_last and step == self.steps - 1) or self.threshold == 0:
            compute = True
        else:
            if distance is None or not np.isfinite(distance) or distance < 0:
                raise ValueError("invalid TeaCache input distance")
            mapped = float(np.polyval(self.coefficients, distance))
            if not np.isfinite(mapped):
                raise ValueError("nonfinite TeaCache polynomial")
            self.accumulated += mapped
            compute = self.accumulated >= self.threshold
        before_reset = self.accumulated
        if compute:
            self.accumulated = 0.0
        return compute, mapped, before_reset


def trace_schedule(distances, coefficients, threshold):
    decision = TeaDecision(coefficients, threshold, len(distances))
    return [decision.decide(s, float(d))[0] for s, d in enumerate(distances)]


def fit_coefficients(traces, samples):
    if len(traces) != len(samples):
        raise ValueError("trace/sample mismatch")
    totals = {}
    for row in samples:
        e = row["episode_index"]
        totals[e] = totals.get(e, 0) + row["executed_steps"]
    x, y, weights = [], [], []
    for trace, row in zip(traces, samples):
        x.extend(trace["input_rel_l1"][1:])
        y.extend(trace["residual_rel_l1"][1:])
        weights.extend([row["executed_steps"] / totals[row["episode_index"]]] * 9)
    x, y, weights = map(np.asarray, (x, y, weights))
    if not np.isfinite([x, y, weights]).all() or (weights <= 0).any() or len(np.unique(x)) < 5:
        raise ValueError("degenerate TeaCache calibration")
    fitted = np.polynomial.Polynomial.fit(x, y, 4, w=np.sqrt(weights)).convert()
    coefficients = np.pad(fitted.coef, (0, 5 - len(fitted.coef)))[::-1]
    predictions = np.polyval(coefficients, x)
    return dict(coefficients=coefficients.tolist(), degree=4, episodes=len(totals),
                chunks=len(samples), input_range=[float(x.min()), float(x.max())],
                weighted_rmse=float(np.sqrt(np.average((predictions-y)**2, weights=weights))),
                negative_prediction_fraction=float(np.average(predictions < 0, weights=weights)),
                target="adjacent Full transformer-stack residual relative L1",
                weighting="equal episodes; executed-prefix weighted chunks",
                uses_success_labels=False)


def choose_thresholds(traces, samples, coefficients, targets=(3, 4, 5)):
    signals = np.asarray([t["input_rel_l1"] for t in traces])
    totals = {}
    for row in samples:
        e = row["episode_index"]
        totals[e] = totals.get(e, 0) + row["executed_steps"]
    weights = np.asarray([r["executed_steps"] / totals[r["episode_index"]] for r in samples])
    mapped = np.polyval(coefficients, signals[:, 1:-1])
    upper = max(float(np.abs(mapped).sum(1).max()) * 1.01, 1e-6)
    candidates = np.linspace(0, upper, 257)
    # Vectorized teacher-path replay, solely to place three threshold working points.
    cumulative = np.zeros((len(candidates), len(signals)))
    counts = np.full_like(cumulative, 2)
    for s in range(8):
        cumulative += mapped[:, s][None]
        real = cumulative >= candidates[:, None]
        counts += real
        cumulative[real] = 0
    counts[0] = 10
    means = np.average(counts, axis=1, weights=weights)
    out = []
    for target in targets:
        idx = min(range(len(candidates)), key=lambda i: (abs(means[i]-target), candidates[i]))
        out.append(dict(target_real_steps=target, threshold=float(candidates[idx]),
                        full_path_estimated_real_steps=float(means[idx])))
    return out


@contextmanager
def install_baseline(spec, capture=False, mot_class=None):
    """Patch only the evaluation subprocess, never the shared model source."""
    if spec["method"] == "uniform":
        from .bac import install_bac
        with install_bac(uniform_refresh(spec["interval"])) as records:
            yield records
        return
    if mot_class is None:
        from fastwam.models.wan22.mot import MoT
        mot_class = MoT
    original = mot_class.forward_action_with_video_cache
    signature = inspect.signature(original)
    records, state = [], {}
    method, steps = spec["method"], spec.get("nfe", 10)
    if method not in {"teacache", "low_nfe", "full"}:
        raise ValueError("unsupported baseline")

    def forward(self, *args, **kwargs):
        bound = signature.bind(self, *args, **kwargs)
        bound.apply_defaults()
        q = bound.arguments
        s = q["residual_cache_step_idx"]
        cache_state = q["residual_cache_state"]
        if not q["residual_cache_enabled"] or cache_state is None or self.training:
            raise ValueError("baseline requires eval mode and chunk telemetry")
        if q.get("active_layers") is not None or q.get("layer_gates") is not None or q.get("kv_agg_layers"):
            raise ValueError("baseline cannot compose with layer pruning")
        if q.get("cross_attn_every_n_layers", 1) != 1:
            raise ValueError("baseline requires all cross-attention layers")
        if s == 0:
            state.clear()
            state.update(next_step=0, input_distances=[], residual_distances=[], previous_input=None,
                         previous_full_residual=None, cached_residual=None, source=None)
            if method == "teacache":
                state["decision"] = TeaDecision(
                    spec["coefficients"], spec["threshold"], steps, spec.get("terminal_protection", True))
        if s != state.get("next_step") or not 0 <= s < steps:
            raise ValueError("baseline step order mismatch")
        state["next_step"] += 1
        x = q["action_tokens"]
        if self.num_layers != 30 or len(self.mixtures["action"].blocks) != 30:
            raise ValueError("expected 30 action layers")
        distance, probe = None, None
        if method == "teacache" or capture:
            from fastwam.models.wan22.wan_video_dit import modulate
            block = self.mixtures["action"].blocks[0]
            shift, scale, *_ = self._split_modulation(block, q["action_t_mod"])
            probe = modulate(block.norm1(x), shift, scale).detach()
            if state["previous_input"] is not None:
                distance = relative_l1(probe, state["previous_input"])
            state["previous_input"] = probe
        compute, mapped, accumulated = True, 0.0, 0.0
        if method == "teacache":
            compute, mapped, accumulated = state["decision"].decide(s, distance)
        if compute:
            bound.arguments["residual_cache_enabled"] = False
            y = original(*bound.args, **bound.kwargs)
            residual = (y - x).detach()
            if capture:
                previous = state["previous_full_residual"]
                state["residual_distances"].append(0.0 if previous is None else relative_l1(residual, previous))
                state["input_distances"].append(0.0 if distance is None else distance)
                state["previous_full_residual"] = residual
            state["cached_residual"] = residual
            state["source"] = s
        else:
            if state["cached_residual"] is None or state["cached_residual"].shape != x.shape:
                raise ValueError("TeaCache reused an uninitialized/incompatible residual")
            y = x + state["cached_residual"]
        stats = cache_state.setdefault("stats", dict(num_real_blocks=0, num_cached_blocks=0,
            num_skipped_blocks=0, num_fallback_blocks=0, steps=[], baseline_method=method))
        stats["num_real_blocks" if compute else "num_cached_blocks"] += 30
        stats["steps"].append(dict(step_idx=s, real_layers=list(range(30)) if compute else [],
            cached_layers=[] if compute else list(range(30)), source_step=state["source"],
            input_rel_l1=distance, mapped_distance=mapped, accumulated_before_reset=accumulated))
        if capture and s == steps - 1:
            records.append(dict(input_rel_l1=list(state["input_distances"]),
                                residual_rel_l1=list(state["residual_distances"])))
        return y

    mot_class.forward_action_with_video_cache = forward
    try:
        yield records
    finally:
        mot_class.forward_action_with_video_cache = original


def audit_stats(stats, spec):
    n = spec.get("nfe", 10)
    if stats.get("num_fallback_blocks", 0) or stats.get("num_skipped_blocks", 0):
        raise ValueError("unexpected baseline fallback/skip")
    if len(stats.get("steps", [])) != n or stats.get("num_inference_steps", n) != n:
        raise ValueError("baseline NFE mismatch")
    if spec["method"] == "uniform":
        refresh = uniform_refresh(spec["interval"])
        if (not np.array_equal(stats["bac_refresh"], refresh)
                or stats["bac_real_submodules"] != int(refresh.sum())
                or stats["bac_cached_submodules"] != int((~refresh).sum())):
            raise ValueError("periodic submodule schedule mismatch")
        return
    if stats.get("baseline_method") != spec["method"]:
        raise ValueError("baseline adapter did not execute")
    source, real_count = None, 0
    rule = TeaDecision(spec["coefficients"], spec["threshold"], n,
                       spec.get("terminal_protection", True)) if spec["method"] == "teacache" else None
    for s, row in enumerate(stats["steps"]):
        if row["step_idx"] != s:
            raise ValueError("invalid step telemetry")
        compute = row["real_layers"] == list(range(30))
        if (row["real_layers"] != (list(range(30)) if compute else [])
                or row["cached_layers"] != ([] if compute else list(range(30)))):
            raise ValueError("partial-stack reuse in stack baseline")
        if rule is not None:
            expected, mapped, accumulated = rule.decide(s, row["input_rel_l1"])
            if (expected != compute or not np.isclose(mapped, row["mapped_distance"])
                    or not np.isclose(accumulated, row["accumulated_before_reset"])):
                raise ValueError("TeaCache decision differs from official accumulation rule")
        elif not compute:
            raise ValueError("low NFE must recompute every retained step")
        if compute:
            source = s
            real_count += 30
        if source is None or row["source_step"] != source:
            raise ValueError("incorrect cache source age")
    if stats["num_real_blocks"] != real_count or stats["num_cached_blocks"] != 30*n-real_count:
        raise ValueError("baseline work counts mismatch")
