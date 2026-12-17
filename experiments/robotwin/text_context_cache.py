"""Read-only, versioned CPU prompt embeddings for frozen evaluation instructions."""

import hashlib
import json
from pathlib import Path
import uuid

import torch


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def tensor_digest(tensor):
    data = tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(data).hexdigest()


def cache_identity(model_cfg, dtype, encoder_device):
    from fastwam.models.wan22.helpers.loader import _resolve_configs
    from fastwam.models.wan22 import wan_video_text_encoder
    from fastwam.models.wan22.helpers import loader

    model_id = str(model_cfg.get("model_id", "Wan-AI/Wan2.2-TI2V-5B"))
    tokenizer_id = str(model_cfg.get("tokenizer_model_id", "Wan-AI/Wan2.1-T2V-1.3B"))
    _, text, _, tokenizer = _resolve_configs(
        model_id=model_id, tokenizer_model_id=tokenizer_id,
        redirect_common_files=bool(model_cfg.get("redirect_common_files", True)))
    text.download_if_necessary()
    tokenizer.download_if_necessary()
    weight = Path(text.path).resolve()
    stat = weight.stat()
    tokens = Path(tokenizer.path).resolve()
    token_files = [tokens] if tokens.is_file() else sorted(p for p in tokens.rglob("*") if p.is_file())
    return dict(format="robotwin_prompt_context_v1", model_id=model_id, tokenizer_id=tokenizer_id,
        weight=dict(path=str(weight), size=stat.st_size, mtime_ns=stat.st_mtime_ns),
        tokenizer_files={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in token_files},
        max_len=int(model_cfg.get("tokenizer_max_len", 128)), clean="whitespace",
        add_special_tokens=True, dtype=str(dtype), encoder_device=str(encoder_device),
        torch_version=str(torch.__version__), threads=torch.get_num_threads(),
        code={m.__name__: hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest()
              for m in (loader, wan_video_text_encoder)})


class TextContextCache:
    def __init__(self, root, identity, *, create=False):
        self.identity = identity
        self.key = digest(identity)
        self.root = Path(root) / self.key
        manifest = self.root / "identity.json"
        if create:
            self.root.mkdir(parents=True, exist_ok=True)
            if not manifest.exists():
                tmp = manifest.with_suffix(f".{uuid.uuid4().hex}.tmp")
                tmp.write_text(json.dumps(identity, indent=2) + "\n")
                tmp.replace(manifest)
        if not manifest.exists() or json.loads(manifest.read_text()) != identity:
            raise ValueError("missing or incompatible text cache identity")

    def path(self, prompt):
        return self.root / (digest(dict(identity=self.key, prompt=prompt)) + ".pt")

    def validate(self, context, mask):
        if (context.device.type != "cpu" or mask.device.type != "cpu"
                or context.ndim != 3 or context.shape[0] != 1
                or context.shape[1] != self.identity["max_len"]
                or mask.shape != context.shape[:2] or mask.dtype != torch.bool
                or str(context.dtype) != self.identity["dtype"]
                or not bool(torch.isfinite(context).all())):
            raise ValueError("invalid cached prompt tensors")

    def save(self, prompt, context, mask):
        context, mask = context.detach().cpu().contiguous(), mask.detach().cpu().contiguous()
        self.validate(context, mask)
        payload = dict(identity=self.key, prompt=prompt, context=context, mask=mask,
                       context_sha256=tensor_digest(context), mask_sha256=tensor_digest(mask))
        path = self.path(prompt)
        tmp = path.with_suffix(f".{uuid.uuid4().hex}.tmp")
        torch.save(payload, tmp)
        tmp.replace(path)

    def load(self, prompt):
        payload = torch.load(self.path(prompt), map_location="cpu", weights_only=True)
        if payload["identity"] != self.key or payload["prompt"] != prompt:
            raise ValueError("prompt cache key mismatch")
        context, mask = payload["context"], payload["mask"]
        self.validate(context, mask)
        if (tensor_digest(context) != payload["context_sha256"]
                or tensor_digest(mask) != payload["mask_sha256"]):
            raise ValueError("corrupt prompt cache tensor")
        return context, mask
