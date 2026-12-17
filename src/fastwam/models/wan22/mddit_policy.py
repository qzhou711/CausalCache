from __future__ import annotations

import json
from pathlib import Path
from typing import Any


MD_DIT_SKIP = 0
MD_DIT_CACHE = 1
MD_DIT_FULL = 2
MD_DIT_STATES = {MD_DIT_SKIP, MD_DIT_CACHE, MD_DIT_FULL}


def _load_policy_payload(spec: Any) -> Any:
    if spec is None:
        raise ValueError("mddit_static requires residual_cache_static_policy")

    if isinstance(spec, (str, Path)):
        raw = str(spec).strip()
        if not raw:
            raise ValueError("mddit_static policy path or JSON cannot be empty")
        if raw[0] in "[{":
            return json.loads(raw)
        path = Path(raw).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"mddit_static policy file not found: {path}")
        return json.loads(path.read_text(encoding="utf-8"))

    return spec


def load_mddit_static_policy(
    spec: Any,
    *,
    num_inference_steps: int,
    num_layers: int,
    require_first_step_full: bool = True,
) -> list[list[int]]:
    """Load and validate a static MD-DiT [step][layer] state matrix."""

    payload = _load_policy_payload(spec)
    if isinstance(payload, dict):
        matrix = payload.get("states", payload.get("policy"))
        if matrix is None:
            raise ValueError("mddit_static policy object requires a 'states' matrix")
        declared_steps = payload.get("num_inference_steps")
        declared_layers = payload.get("num_layers")
        if declared_steps is not None and int(declared_steps) != int(num_inference_steps):
            raise ValueError(
                f"policy declares num_inference_steps={declared_steps}, "
                f"expected {num_inference_steps}"
            )
        if declared_layers is not None and int(declared_layers) != int(num_layers):
            raise ValueError(
                f"policy declares num_layers={declared_layers}, expected {num_layers}"
            )
    else:
        matrix = payload

    try:
        rows = list(matrix)
    except TypeError as exc:
        raise ValueError("mddit_static policy must be a 2D state matrix") from exc

    if len(rows) != int(num_inference_steps):
        raise ValueError(
            f"mddit_static policy has {len(rows)} steps, expected {num_inference_steps}"
        )

    normalized: list[list[int]] = []
    for step_idx, row in enumerate(rows):
        try:
            values = list(row)
        except TypeError as exc:
            raise ValueError(f"policy step {step_idx + 1} is not a layer-state row") from exc
        if len(values) != int(num_layers):
            raise ValueError(
                f"policy step {step_idx + 1} has {len(values)} layers, expected {num_layers}"
            )

        normalized_row: list[int] = []
        for layer_idx, value in enumerate(values):
            if isinstance(value, bool):
                raise ValueError(
                    f"policy state at step={step_idx + 1}, layer={layer_idx} "
                    "must be 0, 1, or 2; booleans are not accepted"
                )
            try:
                state = int(value)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"invalid policy state at step={step_idx + 1}, layer={layer_idx}: {value!r}"
                ) from exc
            if state not in MD_DIT_STATES or state != value:
                raise ValueError(
                    f"invalid policy state at step={step_idx + 1}, layer={layer_idx}: "
                    f"{value!r}; expected 0, 1, or 2"
                )
            normalized_row.append(state)
        normalized.append(normalized_row)

    if require_first_step_full and any(state != MD_DIT_FULL for state in normalized[0]):
        raise ValueError("mddit_static requires every layer at denoising step 1 to be full (state=2)")

    return normalized


def summarize_mddit_static_policy(matrix: list[list[int]]) -> dict[str, Any]:
    counts = {
        "skip": sum(state == MD_DIT_SKIP for row in matrix for state in row),
        "cache": sum(state == MD_DIT_CACHE for row in matrix for state in row),
        "full": sum(state == MD_DIT_FULL for row in matrix for state in row),
    }
    return {
        "num_inference_steps": len(matrix),
        "num_layers": len(matrix[0]) if matrix else 0,
        "state_counts": counts,
        "states": matrix,
    }
