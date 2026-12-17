import math
from typing import Any, Optional, Sequence, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from fastwam.utils.logging_config import get_logger

from .action_dit import ActionDiT
from .helpers.loader import load_wan22_ti2v_5b_components
from .mddit_policy import load_mddit_static_policy
from .mot import MoT
from .schedulers.scheduler_continuous import WanContinuousFlowMatchScheduler

logger = get_logger(__name__)


_MUNINN_STEPS = tuple(range(2, 11))
_MUNINN_BASE_NAMES = (
    "log_stem_delta",
    "log_stem_cosine",
    "log_stem_mean_delta",
    "stem_norm_log_ratio",
    "log_tmod_delta",
    "log_tmod_cosine",
    "tmod_norm_log_ratio",
    "sigma",
    "delta_sigma_abs",
)
_MUNINN_INTERACTION_BASES = (0, 1, 2, 3)


def _muninn_pair_metrics(
    current: torch.Tensor, previous: torch.Tensor
) -> dict[str, float]:
    current_flat = current.reshape(-1).float()
    previous_flat = previous.reshape(-1).float()
    delta = current_flat - previous_flat
    current_norm = max(
        float(torch.linalg.vector_norm(current_flat).item()), 1e-12
    )
    previous_norm = max(
        float(torch.linalg.vector_norm(previous_flat).item()), 1e-12
    )
    cosine = float(
        torch.dot(current_flat, previous_flat).item()
        / max(current_norm * previous_norm, 1e-12)
    )
    return {
        "delta_rel_current": float(
            torch.linalg.vector_norm(delta).item() / current_norm
        ),
        "delta_rel_previous": float(
            torch.linalg.vector_norm(delta).item() / previous_norm
        ),
        "cosine_distance": float(1.0 - max(-1.0, min(1.0, cosine))),
        "mean_abs_delta_rel": float(
            delta.abs().mean().item()
            / max(float(current_flat.abs().mean().item()), 1e-12)
        ),
        "norm_log_ratio_abs": float(
            abs(math.log(current_norm / previous_norm))
        ),
    }


def _muninn_feature_vector(
    stem: dict[str, float],
    t_mod: dict[str, float],
    step: int,
    sigma: float,
    delta_sigma_abs: float,
) -> tuple[list[float], list[str]]:
    def _log_scaled(value: float, scale: float) -> float:
        return math.log1p(max(float(value), 0.0) * scale)

    base = [
        _log_scaled(stem["delta_rel_current"], 100.0),
        _log_scaled(stem["cosine_distance"], 1000.0),
        _log_scaled(stem["mean_abs_delta_rel"], 100.0),
        float(stem["norm_log_ratio_abs"]),
        _log_scaled(t_mod["delta_rel_current"], 100.0),
        _log_scaled(t_mod["cosine_distance"], 1000.0),
        float(t_mod["norm_log_ratio_abs"]),
        float(sigma),
        float(delta_sigma_abs),
    ]
    one_hot = [float(int(step) == candidate) for candidate in _MUNINN_STEPS]
    interactions = [
        base[index] * indicator
        for index in _MUNINN_INTERACTION_BASES
        for indicator in one_hot
    ]
    names = list(_MUNINN_BASE_NAMES)
    names.extend(f"is_step_{candidate}" for candidate in _MUNINN_STEPS)
    for index in _MUNINN_INTERACTION_BASES:
        names.extend(
            f"{_MUNINN_BASE_NAMES[index]}_x_step_{candidate}"
            for candidate in _MUNINN_STEPS
        )
    return base + one_hot + interactions, names


def _muninn_predict_upper(
    calibration: dict[str, Any], features: list[float], feature_names: list[str]
) -> float:
    expected_names = list(calibration.get("feature_names", []))
    if feature_names != expected_names:
        raise ValueError("Muninn calibration feature basis does not match runtime")
    mean = list(calibration.get("scaler_mean", []))
    scale = list(calibration.get("scaler_scale", []))
    coefficients = list(calibration.get("ridge_coef", []))
    if not (len(features) == len(mean) == len(scale) == len(coefficients)):
        raise ValueError("Muninn calibration vector lengths do not match")
    prediction = float(calibration.get("ridge_intercept", 0.0))
    for value, center, width, coefficient in zip(
        features, mean, scale, coefficients
    ):
        prediction += (
            (float(value) - float(center))
            / max(abs(float(width)), 1e-12)
            * float(coefficient)
        )
    prediction += float(calibration.get("conformal_q_log", 0.0))
    return max(math.exp(prediction) - 1e-10, 0.0)


class FastWAM(torch.nn.Module):
    """MoT world model with video/action experts."""

    def __init__(
        self,
        video_expert,
        action_expert: ActionDiT,
        mot: MoT,
        vae,
        text_encoder=None,
        tokenizer=None,
        text_dim: Optional[int] = None,
        proprio_dim: Optional[int] = None,
        device: str = "cpu",
        torch_dtype: torch.dtype = torch.float32,
        video_train_shift: float = 5.0,
        video_infer_shift: float = 5.0,
        video_num_train_timesteps: int = 1000,
        action_train_shift: float = 5.0,
        action_infer_shift: float = 5.0,
        action_num_train_timesteps: int = 1000,
        loss_lambda_video: float = 1.0,
        loss_lambda_action: float = 1.0,
    ):
        super().__init__()
        self.video_expert = video_expert
        self.action_expert = action_expert
        self.mot = mot
        # Keep trainer compatibility: optimizer and freeze logic use `model.dit`.
        self.dit = self.mot

        self.vae = vae
        self.text_encoder = text_encoder
        self.tokenizer = tokenizer
        if text_dim is None:
            if self.text_encoder is None:
                raise ValueError("`text_dim` is required when `text_encoder` is not loaded.")
            text_dim = int(self.text_encoder.dim)
        self.text_dim = int(text_dim)
        self.proprio_dim = None if proprio_dim is None else int(proprio_dim)
        if self.proprio_dim is not None:
            self.proprio_encoder = nn.Linear(self.proprio_dim, self.text_dim).to(torch_dtype)
        else:
            self.proprio_encoder = None

        self.train_video_scheduler = WanContinuousFlowMatchScheduler(
            num_train_timesteps=video_num_train_timesteps,
            shift=video_train_shift,
        )
        self.infer_video_scheduler = WanContinuousFlowMatchScheduler(
            num_train_timesteps=video_num_train_timesteps,
            shift=video_infer_shift,
        )
        self.train_action_scheduler = WanContinuousFlowMatchScheduler(
            num_train_timesteps=action_num_train_timesteps,
            shift=action_train_shift,
        )
        self.infer_action_scheduler = WanContinuousFlowMatchScheduler(
            num_train_timesteps=action_num_train_timesteps,
            shift=action_infer_shift,
        )
        # Optional aliases for consistency with Wan22Core naming.
        self.train_scheduler = self.train_video_scheduler
        self.infer_scheduler = self.infer_video_scheduler

        self.device = torch.device(device)
        self.torch_dtype = torch_dtype
        self.loss_lambda_video = float(loss_lambda_video)
        self.loss_lambda_action = float(loss_lambda_action)

        self.to(self.device)

    @classmethod
    def from_wan22_pretrained(
        cls,
        device: str = "cuda",
        torch_dtype: torch.dtype = torch.bfloat16,
        model_id: str = "Wan-AI/Wan2.2-TI2V-5B",
        tokenizer_model_id: str = "Wan-AI/Wan2.1-T2V-1.3B",
        tokenizer_max_len: int = 512,
        load_text_encoder: bool = True,
        proprio_dim: Optional[int] = None,
        redirect_common_files: bool = True,
        video_dit_config: dict[str, Any] | None = None,
        action_dit_config: dict[str, Any] | None = None,
        action_dit_pretrained_path: str | None = None,
        skip_dit_load_from_pretrain: bool = False,
        mot_checkpoint_mixed_attn: bool = True,
        video_train_shift: float = 5.0,
        video_infer_shift: float = 5.0,
        video_num_train_timesteps: int = 1000,
        action_train_shift: float = 5.0,
        action_infer_shift: float = 5.0,
        action_num_train_timesteps: int = 1000,
        loss_lambda_video: float = 1.0,
        loss_lambda_action: float = 1.0,
    ):
        if video_dit_config is None:
            raise ValueError("`video_dit_config` is required for FastWAM.from_wan22_pretrained().")
        if "text_dim" not in video_dit_config:
            raise ValueError("`video_dit_config['text_dim']` is required for FastWAM.")

        components = load_wan22_ti2v_5b_components(
            device=device,
            torch_dtype=torch_dtype,
            model_id=model_id,
            tokenizer_model_id=tokenizer_model_id,
            tokenizer_max_len=tokenizer_max_len,
            redirect_common_files=redirect_common_files,
            dit_config=video_dit_config,
            skip_dit_load_from_pretrain=skip_dit_load_from_pretrain,
            load_text_encoder=load_text_encoder,
        )

        video_expert = components.dit
        action_expert = ActionDiT.from_pretrained(
            action_dit_config=action_dit_config,
            action_dit_pretrained_path=action_dit_pretrained_path,
            skip_dit_load_from_pretrain=skip_dit_load_from_pretrain,
            device=device,
            torch_dtype=torch_dtype,
        )
        if int(action_expert.num_heads) != int(video_expert.num_heads):
            raise ValueError("ActionDiT `num_heads` must match video expert for MoT mixed attention.")
        if int(action_expert.attn_head_dim) != int(video_expert.attn_head_dim):
            raise ValueError("ActionDiT `attn_head_dim` must match video expert for MoT mixed attention.")
        if int(len(action_expert.blocks)) != int(len(video_expert.blocks)):
            raise ValueError("ActionDiT `num_layers` must match video expert.")

        mot = MoT(
            mixtures={"video": video_expert, "action": action_expert},
            mot_checkpoint_mixed_attn=mot_checkpoint_mixed_attn,
        )

        model = cls(
            video_expert=video_expert,
            action_expert=action_expert,
            mot=mot,
            vae=components.vae,
            text_encoder=components.text_encoder,
            tokenizer=components.tokenizer,
            text_dim=int(video_dit_config["text_dim"]),
            proprio_dim=proprio_dim,
            device=device,
            torch_dtype=torch_dtype,
            video_train_shift=video_train_shift,
            video_infer_shift=video_infer_shift,
            video_num_train_timesteps=video_num_train_timesteps,
            action_train_shift=action_train_shift,
            action_infer_shift=action_infer_shift,
            action_num_train_timesteps=action_num_train_timesteps,
            loss_lambda_video=loss_lambda_video,
            loss_lambda_action=loss_lambda_action,
        )
        model.model_paths = {
            "video_dit": components.dit_path,
            "vae": components.vae_path,
            "text_encoder": components.text_encoder_path,
            "tokenizer": components.tokenizer_path,
            "action_dit_backbone": (
                "SKIPPED_PRETRAIN" if skip_dit_load_from_pretrain else action_dit_pretrained_path
            ),
        }
        return model

    def to(self, *args, **kwargs):
        super().to(*args, **kwargs)
        self.mot.to(*args, **kwargs)
        if self.text_encoder is not None:
            self.text_encoder.to(*args, **kwargs)
        self.vae.to(*args, **kwargs)
        return self

    @staticmethod
    def _check_resize_height_width(height, width, num_frames):
        if height % 16 != 0:
            height = (height + 15) // 16 * 16
        if width % 16 != 0:
            width = (width + 15) // 16 * 16
        if num_frames % 4 != 1:
            num_frames = (num_frames + 3) // 4 * 4 + 1
        return height, width, num_frames

    @torch.no_grad()
    def encode_prompt(self, prompt: Union[str, Sequence[str]]):
        if self.text_encoder is None or self.tokenizer is None:
            raise ValueError(
                "Prompt encoding requires loaded text encoder/tokenizer. "
                "Set `load_text_encoder=true` or provide precomputed `context/context_mask`."
            )
        ids, mask = self.tokenizer(prompt, return_mask=True, add_special_tokens=True)
        ids = ids.to(self.device)
        mask = mask.to(self.device, dtype=torch.bool)
        prompt_emb = self.text_encoder(ids, mask)
        # FIXME: original implementation's zero padding is visible in cross-attn.
        seq_lens = mask.gt(0).sum(dim=1).long()
        for i, v in enumerate(seq_lens):
            prompt_emb[i, v:] = 0
        mask = torch.ones_like(mask)
        return prompt_emb.to(device=self.device), mask

    def _append_proprio_to_context(
        self,
        context: torch.Tensor,
        context_mask: torch.Tensor,
        proprio: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.proprio_encoder is None or proprio is None:
            return context, context_mask
        if proprio.ndim != 2:
            raise ValueError(f"`proprio` must be 2D [B, D], got shape {tuple(proprio.shape)}")
        if self.proprio_dim is None or proprio.shape[1] != self.proprio_dim:
            raise ValueError(
                f"`proprio` last dim must be {self.proprio_dim}, got {proprio.shape[1]}"
            )
        proprio_token = self.proprio_encoder(
            proprio.to(device=self.device, dtype=context.dtype).unsqueeze(1)
        ).to(dtype=context.dtype) # [B, 1, D]
        proprio_mask = torch.ones((context_mask.shape[0], 1), dtype=torch.bool, device=context_mask.device)
        return (
            torch.cat([context, proprio_token], dim=1),
            torch.cat([context_mask, proprio_mask], dim=1),
        )

    @torch.no_grad()
    def _encode_video_latents(self, video_tensor, tiled=False, tile_size=(30, 52), tile_stride=(15, 26)):
        z = self.vae.encode(
            video_tensor,
            device=self.device,
            tiled=tiled,
            tile_size=tile_size,
            tile_stride=tile_stride,
        )
        return z

    @torch.no_grad()
    def _encode_input_image_latents_tensor(self, input_image: torch.Tensor, tiled=False, tile_size=(30, 52), tile_stride=(15, 26)):
        if input_image.ndim == 3:
            input_image = input_image.unsqueeze(0)
        if input_image.ndim != 4 or input_image.shape[0] != 1 or input_image.shape[1] != 3:
            raise ValueError(
                f"`input_image` must have shape [1,3,H,W] or [3,H,W], got {tuple(input_image.shape)}"
            )
        image = input_image.to(device=self.device)[0].unsqueeze(1)
        z = self.vae.encode([image], device=self.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride)
        if isinstance(z, list):
            z = z[0].unsqueeze(0)
        return z

    def _decode_latents(self, latents, tiled=False, tile_size=(30, 52), tile_stride=(15, 26)):
        video_tensor = self.vae.decode(latents, device=self.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride)
        video_tensor = video_tensor.squeeze(0).detach().float().clamp(-1, 1)
        video_tensor = ((video_tensor + 1.0) * 127.5).to(torch.uint8).cpu()
        frames = []
        for t in range(video_tensor.shape[1]):
            frame = video_tensor[:, t].permute(1, 2, 0).numpy()
            frames.append(Image.fromarray(frame))
        return frames

    def build_inputs(self, sample, tiled: bool = False):
        video = sample["video"]
        if "context" not in sample or "context_mask" not in sample:
            raise ValueError(
                "FastWAM training requires `sample['context']` and `sample['context_mask']`."
            )
        context = sample["context"]
        context_mask = sample["context_mask"]
        proprio = sample.get("proprio", None)
        if video.ndim != 5:
            raise ValueError(f"`sample['video']` must be 5D [B, 3, T, H, W], got shape {tuple(video.shape)}")
        if video.shape[1] != 3:
            raise ValueError(f"`sample['video']` channel dimension must be 3, got shape {tuple(video.shape)}")

        batch_size, _, num_frames, height, width = video.shape
        if height % 16 != 0 or width % 16 != 0:
            raise ValueError(
                f"Video spatial dims must be multiples of 16, got H={height}, W={width}"
            )
        if num_frames % 4 != 1:
            raise ValueError(f"Video T must satisfy T % 4 == 1, got T={num_frames}")
        if num_frames <= 1:
            raise ValueError(f"Video T must be > 1 for action-conditioned training, got T={num_frames}")

        if "action" not in sample:
            raise ValueError("`sample['action']` is required for FastWAM training.")

        action = sample["action"]
        if action.ndim != 3:
            raise ValueError(f"`sample['action']` must be 3D [B, T, a_dim], got shape {tuple(action.shape)}")
        action_horizon = int(action.shape[1])
        if action_horizon % (num_frames - 1) != 0:
            raise ValueError(
                f"`sample['action']` temporal dimension must be divisible by video transitions ({num_frames - 1}), got {action_horizon}"
            )

        action_is_pad = sample.get("action_is_pad", None)
        if action_is_pad is not None:
            if action_is_pad.ndim != 2:
                raise ValueError(
                    f"`sample['action_is_pad']` must be 2D [B, T], got shape {tuple(action_is_pad.shape)}"
                )
            if action_is_pad.shape[0] != batch_size or action_is_pad.shape[1] != action_horizon:
                raise ValueError(
                    "`sample['action_is_pad']` shape mismatch: "
                    f"got {tuple(action_is_pad.shape)} vs expected ({batch_size}, {action_horizon})"
                )

        image_is_pad = sample.get("image_is_pad", None)
        if image_is_pad is not None:
            if image_is_pad.ndim != 2:
                raise ValueError(
                    f"`sample['image_is_pad']` must be 2D [B, T], got shape {tuple(image_is_pad.shape)}"
                )
            if image_is_pad.shape[0] != batch_size or image_is_pad.shape[1] != num_frames:
                raise ValueError(
                    "`sample['image_is_pad']` shape mismatch: "
                    f"got {tuple(image_is_pad.shape)} vs expected ({batch_size}, {num_frames})"
                )
        
        input_video = video.to(device=self.device, dtype=self.torch_dtype, non_blocking=True)
        input_latents = self._encode_video_latents(input_video, tiled=tiled)

        first_frame_latents = None
        fuse_flag = False
        if getattr(self.video_expert, "fuse_vae_embedding_in_latents", False):
            first_frame_latents = input_latents[:, :, 0:1]
            fuse_flag = True

        if context.ndim != 3 or context_mask.ndim != 2:
            raise ValueError(
                f"`context/context_mask` must be [B,L,D]/[B,L], got {tuple(context.shape)} and {tuple(context_mask.shape)}"
            )
        context = context.to(device=self.device, dtype=self.torch_dtype, non_blocking=True)
        context_mask = context_mask.to(device=self.device, dtype=torch.bool, non_blocking=True)
        if self.proprio_encoder is not None:
            if proprio is None:
                raise ValueError("`sample['proprio']` is required when `proprio_dim` is enabled.")
            if proprio.ndim != 3:
                raise ValueError(f"`sample['proprio']` must be 3D [B, T, d], got shape {tuple(proprio.shape)}")
            if proprio.shape[2] != self.proprio_dim:
                raise ValueError(
                    f"`sample['proprio']` last dim must be {self.proprio_dim}, got {proprio.shape[2]}"
                )
            proprio = proprio[:, 0, :] # [B, D]
            context, context_mask = self._append_proprio_to_context(
                context=context,
                context_mask=context_mask,
                proprio=proprio.to(device=self.device, dtype=self.torch_dtype),
            )
        action = action.to(device=self.device, dtype=self.torch_dtype, non_blocking=True)

        if action_is_pad is not None:
            action_is_pad = action_is_pad.to(device=self.device, dtype=torch.bool, non_blocking=True)
        if image_is_pad is not None:
            image_is_pad = image_is_pad.to(device=self.device, dtype=torch.bool, non_blocking=True)

        return {
            "context": context,
            "context_mask": context_mask,
            "input_latents": input_latents,
            "first_frame_latents": first_frame_latents,
            "fuse_vae_embedding_in_latents": fuse_flag,
            "action": action,
            "action_is_pad": action_is_pad,
            "image_is_pad": image_is_pad,
        }

    @torch.no_grad()
    def _build_mot_attention_mask(
        self,
        video_seq_len: int,
        action_seq_len: int,
        video_tokens_per_frame: int,
        device: torch.device,
    ) -> torch.Tensor:
        total_seq_len = video_seq_len + action_seq_len
        mask = torch.zeros((total_seq_len, total_seq_len), dtype=torch.bool, device=device)

        # video -> video
        mask[:video_seq_len, :video_seq_len] = self.video_expert.build_video_to_video_mask(
            video_seq_len=video_seq_len,
            video_tokens_per_frame=video_tokens_per_frame,
            device=device,
        )
        # action -> action
        mask[video_seq_len:, video_seq_len:] = True
        # action -> first-frame video only
        first_frame_tokens = min(video_tokens_per_frame, video_seq_len)
        mask[video_seq_len:, :first_frame_tokens] = True
        return mask

    def _compute_video_loss_per_sample(
        self,
        pred_video: torch.Tensor,
        target_video: torch.Tensor,
        image_is_pad: Optional[torch.Tensor],
        include_initial_video_step: bool,
    ) -> torch.Tensor:
        video_loss_token = F.mse_loss(pred_video.float(), target_video.float(), reduction="none").mean(dim=(1, 3, 4))
        if image_is_pad is None:
            return video_loss_token.mean(dim=1)

        temporal_factor = int(self.vae.temporal_downsample_factor)
        if temporal_factor <= 0:
            raise ValueError(f"`vae.temporal_downsample_factor` must be positive, got {temporal_factor}.")
        if image_is_pad.shape[1] < 1:
            raise ValueError("`image_is_pad` must contain at least one frame.")
        if (image_is_pad.shape[1] - 1) % temporal_factor != 0:
            raise ValueError(
                "Cannot align `image_is_pad` with video latent steps: "
                f"num_frames={image_is_pad.shape[1]}, temporal_downsample_factor={temporal_factor}."
            )

        tail_is_pad = image_is_pad[:, 1:]
        latent_tail_is_pad = tail_is_pad.view(image_is_pad.shape[0], -1, temporal_factor).all(dim=2)
        if include_initial_video_step:
            video_is_pad = torch.cat([image_is_pad[:, :1], latent_tail_is_pad], dim=1)
        else:
            video_is_pad = latent_tail_is_pad

        if video_is_pad.shape[1] != video_loss_token.shape[1]:
            raise ValueError(
                "Video-loss mask shape mismatch: "
                f"mask steps={video_is_pad.shape[1]}, loss steps={video_loss_token.shape[1]}."
            )

        valid = (~video_is_pad).to(device=video_loss_token.device, dtype=video_loss_token.dtype)
        valid_sum = valid.sum(dim=1).clamp(min=1.0)
        return (video_loss_token * valid).sum(dim=1) / valid_sum

    def training_loss(self, sample, tiled: bool = False):
        inputs = self.build_inputs(sample, tiled=tiled)
        input_latents = inputs["input_latents"]
        batch_size = input_latents.shape[0]
        context = inputs["context"]
        context_mask = inputs["context_mask"]
        action = inputs["action"]
        action_is_pad = inputs["action_is_pad"]
        image_is_pad = inputs["image_is_pad"]

        noise_video = torch.randn_like(input_latents)
        timestep_video = self.train_video_scheduler.sample_training_t(
            batch_size=batch_size,
            device=self.device,
            dtype=input_latents.dtype,
        )
        latents = self.train_video_scheduler.add_noise(input_latents, noise_video, timestep_video)
        target_video = self.train_video_scheduler.training_target(input_latents, noise_video, timestep_video)

        if inputs["first_frame_latents"] is not None:
            latents[:, :, 0:1] = inputs["first_frame_latents"]

        noise_action = torch.randn_like(action)
        timestep_action = self.train_action_scheduler.sample_training_t(
            batch_size=batch_size,
            device=self.device,
            dtype=action.dtype,
        )
        noisy_action = self.train_action_scheduler.add_noise(action, noise_action, timestep_action)
        target_action = self.train_action_scheduler.training_target(action, noise_action, timestep_action)

        video_pre = self.video_expert.pre_dit(
            x=latents,
            timestep=timestep_video,
            context=context,
            context_mask=context_mask,
            action=action,
            fuse_vae_embedding_in_latents=inputs["fuse_vae_embedding_in_latents"],
        )

        action_pre = self.action_expert.pre_dit(
            action_tokens=noisy_action,
            timestep=timestep_action,
            context=context,
            context_mask=context_mask,
        )

        video_tokens = video_pre["tokens"]
        action_tokens = action_pre["tokens"]

        attention_mask = self._build_mot_attention_mask(
            video_seq_len=video_tokens.shape[1],
            action_seq_len=action_tokens.shape[1],
            video_tokens_per_frame=int(video_pre["meta"]["tokens_per_frame"]),
            device=video_tokens.device,
        )
        tokens_out = self.mot(
            embeds_all={
                "video": video_tokens,
                "action": action_tokens,
            },
            attention_mask=attention_mask,
            freqs_all={
                "video": video_pre["freqs"],
                "action": action_pre["freqs"],
            },
            context_all={
                "video": {
                    "context": video_pre["context"],
                    "mask": video_pre["context_mask"],
                },
                "action": {
                    "context": action_pre["context"],
                    "mask": action_pre["context_mask"],
                },
            },
            t_mod_all={
                "video": video_pre["t_mod"],
                "action": action_pre["t_mod"],
            },
        )

        pred_video = self.video_expert.post_dit(tokens_out["video"], video_pre)

        pred_action = self.action_expert.post_dit(tokens_out["action"], action_pre)

        include_initial_video_step = inputs["first_frame_latents"] is None
        if inputs["first_frame_latents"] is not None:
            pred_video = pred_video[:, :, 1:]
            target_video = target_video[:, :, 1:]

        loss_video_per_sample = self._compute_video_loss_per_sample(
            pred_video=pred_video,
            target_video=target_video,
            image_is_pad=image_is_pad,
            include_initial_video_step=include_initial_video_step,
        )
        video_weight = self.train_video_scheduler.training_weight(timestep_video).to(
            loss_video_per_sample.device, dtype=loss_video_per_sample.dtype
        )
        loss_video = (loss_video_per_sample * video_weight).mean()

        action_loss_token = F.mse_loss(pred_action.float(), target_action.float(), reduction="none").mean(dim=2) # [B, T]
        if action_is_pad is not None:
            valid = (~action_is_pad).to(device=action_loss_token.device, dtype=action_loss_token.dtype)
            valid_sum = valid.sum(dim=1).clamp(min=1.0)
            action_loss_per_sample = (action_loss_token * valid).sum(dim=1) / valid_sum
        else:
            action_loss_per_sample = action_loss_token.mean(dim=1)

        action_weight = self.train_action_scheduler.training_weight(timestep_action).to(
            action_loss_per_sample.device, dtype=action_loss_per_sample.dtype
        )
        loss_action = (action_loss_per_sample * action_weight).mean()

        loss_total = self.loss_lambda_video * loss_video + self.loss_lambda_action * loss_action
        loss_dict = {
            "loss_video": self.loss_lambda_video * float(loss_video.detach().item()),
            "loss_action": self.loss_lambda_action * float(loss_action.detach().item()),
        }
        return loss_total, loss_dict

    @torch.no_grad()
    def _predict_joint_noise(
        self,
        latents_video: torch.Tensor,
        latents_action: torch.Tensor,
        timestep_video: torch.Tensor,
        timestep_action: torch.Tensor,
        context: torch.Tensor,
        context_mask: torch.Tensor,
        fuse_vae_embedding_in_latents: bool,
        gt_action: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        video_pre = self.video_expert.pre_dit(
            x=latents_video,
            timestep=timestep_video,
            context=context,
            context_mask=context_mask,
            action=gt_action,
            fuse_vae_embedding_in_latents=fuse_vae_embedding_in_latents,
        )
        action_pre = self.action_expert.pre_dit(
            action_tokens=latents_action,
            timestep=timestep_action,
            context=context,
            context_mask=context_mask,
        )

        attention_mask = self._build_mot_attention_mask(
            video_seq_len=video_pre["tokens"].shape[1],
            action_seq_len=action_pre["tokens"].shape[1],
            video_tokens_per_frame=int(video_pre["meta"]["tokens_per_frame"]),
            device=video_pre["tokens"].device,
        )

        tokens_out = self.mot(
            embeds_all={
                "video": video_pre["tokens"],
                "action": action_pre["tokens"],
            },
            attention_mask=attention_mask,
            freqs_all={
                "video": video_pre["freqs"],
                "action": action_pre["freqs"],
            },
            context_all={
                "video": {
                    "context": video_pre["context"],
                    "mask": video_pre["context_mask"],
                },
                "action": {
                    "context": action_pre["context"],
                    "mask": action_pre["context_mask"],
                },
            },
            t_mod_all={
                "video": video_pre["t_mod"],
                "action": action_pre["t_mod"],
            },
        )

        pred_video = self.video_expert.post_dit(tokens_out["video"], video_pre)
        pred_action = self.action_expert.post_dit(tokens_out["action"], action_pre)
        return pred_video, pred_action

    @torch.no_grad()
    def _predict_action_noise(
        self,
        first_frame_latents: torch.Tensor,
        latents_action: torch.Tensor,
        timestep_action: torch.Tensor,
        context: torch.Tensor,
        context_mask: torch.Tensor,
        fuse_vae_embedding_in_latents: bool,
    ) -> torch.Tensor:
        timestep_video = torch.zeros_like(timestep_action, dtype=first_frame_latents.dtype, device=self.device)
        video_pre = self.video_expert.pre_dit(
            x=first_frame_latents,
            timestep=timestep_video,
            context=context,
            context_mask=context_mask,
            action=None,
            fuse_vae_embedding_in_latents=fuse_vae_embedding_in_latents,
        )
        action_pre = self.action_expert.pre_dit(
            action_tokens=latents_action,
            timestep=timestep_action,
            context=context,
            context_mask=context_mask,
        )

        attention_mask = self._build_mot_attention_mask(
            video_seq_len=video_pre["tokens"].shape[1],
            action_seq_len=action_pre["tokens"].shape[1],
            video_tokens_per_frame=int(video_pre["meta"]["tokens_per_frame"]),
            device=video_pre["tokens"].device,
        )
        tokens_out = self.mot(
            embeds_all={
                "video": video_pre["tokens"],
                "action": action_pre["tokens"],
            },
            attention_mask=attention_mask,
            freqs_all={
                "video": video_pre["freqs"],
                "action": action_pre["freqs"],
            },
            context_all={
                "video": {
                    "context": video_pre["context"],
                    "mask": video_pre["context_mask"],
                },
                "action": {
                    "context": action_pre["context"],
                    "mask": action_pre["context_mask"],
                },
            },
            t_mod_all={
                "video": video_pre["t_mod"],
                "action": action_pre["t_mod"],
            },
        )
        pred_action = self.action_expert.post_dit(tokens_out["action"], action_pre)
        return pred_action

    @torch.no_grad()
    def _predict_action_noise_with_cache(
        self,
        latents_action: torch.Tensor,
        timestep_action: torch.Tensor,
        context: torch.Tensor,
        context_mask: torch.Tensor,
        video_kv_cache: list[dict[str, torch.Tensor]],
        attention_mask: torch.Tensor,
        video_seq_len: int,
        cross_attn_every_n_layers: int = 1,
        active_layers: list[int] | None = None,
        kv_agg_layers: dict[int, list[int]] | None = None,
        residual_cache_enabled: bool = False,
        residual_cache_policy: str = "none",
        residual_cache_step_idx: int | None = None,
        residual_cache_state: dict[str, Any] | None = None,
        residual_cache_max_consecutive: int = 1,
        residual_cache_threshold: float = 0.04,
        residual_cache_layers: str = "6-23",
        residual_cache_steps: str = "3-8",
        residual_cache_static_policy: Optional[list[list[int]]] = None,
        residual_cache_budget_rank_k: int = 6,
        residual_cache_budget_rank_step: int = 7,
        residual_cache_budget_rank_full_steps: str = "3-5,8",
        action_pre: dict[str, Any] | None = None,
    ) -> torch.Tensor:
        if action_pre is None:
            action_pre = self.action_expert.pre_dit(
                action_tokens=latents_action,
                timestep=timestep_action,
                context=context,
                context_mask=context_mask,
            )
        action_tokens = self.mot.forward_action_with_video_cache(
            action_tokens=action_pre["tokens"],
            action_freqs=action_pre["freqs"],
            action_t_mod=action_pre["t_mod"],
            action_context_payload={
                "context": action_pre["context"],
                "mask": action_pre["context_mask"],
            },
            video_kv_cache=video_kv_cache,
            attention_mask=attention_mask,
            video_seq_len=video_seq_len,
            cross_attn_every_n_layers=cross_attn_every_n_layers,
            active_layers=active_layers,
            kv_agg_layers=kv_agg_layers,
            residual_cache_enabled=residual_cache_enabled,
            residual_cache_policy=residual_cache_policy,
            residual_cache_step_idx=residual_cache_step_idx,
            residual_cache_state=residual_cache_state,
            residual_cache_max_consecutive=residual_cache_max_consecutive,
            residual_cache_threshold=residual_cache_threshold,
            residual_cache_layers=residual_cache_layers,
            residual_cache_steps=residual_cache_steps,
            residual_cache_static_policy=residual_cache_static_policy,
            residual_cache_budget_rank_k=residual_cache_budget_rank_k,
            residual_cache_budget_rank_step=residual_cache_budget_rank_step,
            residual_cache_budget_rank_full_steps=residual_cache_budget_rank_full_steps,
        )
        return self.action_expert.post_dit(action_tokens, action_pre)

    @torch.no_grad()
    def infer_joint(
        self,
        prompt: Optional[str],
        input_image: torch.Tensor,
        num_video_frames: int,
        action_horizon: int,
        action: Optional[torch.Tensor] = None, # NOTE: this is gt action for conditioning videos, not for action expert
        proprio: Optional[torch.Tensor] = None,
        context: Optional[torch.Tensor] = None,
        context_mask: Optional[torch.Tensor] = None,
        negative_prompt: Optional[str] = None,
        text_cfg_scale: float = 1.0,
        num_inference_steps: int = 20,
        sigma_shift: Optional[float] = None,
        seed: Optional[int] = None,
        rand_device: str = "cpu",
        tiled: bool = False,
        test_action_with_infer_action: bool = True,
    ) -> dict[str, Any]:
        self.eval()
        if test_action_with_infer_action:
            if seed is None:
                raise ValueError("`test_action_with_infer_action=True` requires non-null `seed`.")
            action_only_out = self.infer_action(
                prompt=prompt,
                input_image=input_image.clone(),
                action_horizon=action_horizon,
                context=context.clone() if context is not None else None,
                context_mask=context_mask.clone() if context_mask is not None else None,
                num_inference_steps=num_inference_steps,
                sigma_shift=sigma_shift,
                seed=seed,
                rand_device=rand_device,
                tiled=tiled,
                proprio=proprio.clone() if proprio is not None else None,
            )["action"]
        
        if input_image.ndim == 3:
            input_image = input_image.unsqueeze(0)
        if input_image.ndim != 4 or input_image.shape[0] != 1 or input_image.shape[1] != 3:
            raise ValueError(
                f"`input_image` must have shape [1,3,H,W] or [3,H,W], got {tuple(input_image.shape)}"
            )
        _, _, height, width = input_image.shape
        checked_h, checked_w, checked_t = self._check_resize_height_width(height, width, num_video_frames)
        if (checked_h, checked_w) != (height, width):
            raise ValueError(
                f"`input_image` must be resized before infer, expected multiples of 16 but got HxW=({height},{width})"
            )
        if checked_t != num_video_frames:
            raise ValueError(
                f"`num_video_frames` must satisfy T % 4 == 1, got {num_video_frames}"
            )
        if action is not None:
            if action.ndim == 2:
                action = action.unsqueeze(0)
            if action.ndim != 3 or action.shape[0] != 1 or action.shape[1] != action_horizon:
                # NOTE: This enforces action condition to have the same shape as action horizon to predict, which may be unnecessary
                raise ValueError(
                    f"`action` must have shape [1, T, a_dim] or [T, a_dim], got {tuple(action.shape)} with action_horizon={action_horizon}"
                )
            action = action.to(device=self.device, dtype=self.torch_dtype)
        if proprio is not None:
            if self.proprio_dim is None:
                raise ValueError("`proprio` was provided but `proprio_dim=None` so `proprio_encoder` is disabled.")
            if proprio.ndim == 1:
                proprio = proprio.unsqueeze(0)
            elif proprio.ndim == 2 and proprio.shape[0] == 1:
                pass
            else:
                raise ValueError(f"`proprio` must be [D] or [1,D], got shape {tuple(proprio.shape)}")
            if proprio.shape[1] != self.proprio_dim:
                raise ValueError(f"`proprio` last dim must be {self.proprio_dim}, got {proprio.shape[1]}")
            proprio = proprio.to(device=self.device, dtype=self.torch_dtype)

        latent_t = (num_video_frames - 1) // self.vae.temporal_downsample_factor + 1
        latent_h = height // self.vae.upsampling_factor
        latent_w = width // self.vae.upsampling_factor

        video_generator = None if seed is None else torch.Generator(device=rand_device).manual_seed(seed)
        action_generator = None if seed is None else torch.Generator(device=rand_device).manual_seed(seed)
        latents_video = torch.randn(
            (1, self.vae.model.z_dim, latent_t, latent_h, latent_w),
            generator=video_generator,
            device=rand_device,
            dtype=torch.float32,
        ).to(device=self.device, dtype=self.torch_dtype)
        latents_action = torch.randn(
            (1, action_horizon, self.action_expert.action_dim),
            generator=action_generator,
            device=rand_device,
            dtype=torch.float32,
        ).to(device=self.device, dtype=self.torch_dtype)

        input_image = input_image.to(device=self.device, dtype=self.torch_dtype)
        first_frame_latents = self._encode_input_image_latents_tensor(input_image=input_image, tiled=tiled)
        latents_video[:, :, 0:1] = first_frame_latents.clone()
        fuse_flag = bool(getattr(self.video_expert, "fuse_vae_embedding_in_latents", False))

        use_prompt = prompt is not None
        use_context = context is not None or context_mask is not None
        if use_prompt and use_context:
            raise ValueError("`prompt` and `context/context_mask` are mutually exclusive.")
        if not use_prompt and not use_context:
            raise ValueError("Either `prompt` or both `context/context_mask` must be provided.")

        if use_prompt:
            context, context_mask = self.encode_prompt(prompt)
        else:
            if context is None or context_mask is None:
                raise ValueError("`context` and `context_mask` must be both provided together.")
            if context.ndim == 2:
                context = context.unsqueeze(0)
            if context_mask.ndim == 1:
                context_mask = context_mask.unsqueeze(0)
            if context.ndim != 3 or context_mask.ndim != 2:
                raise ValueError(
                    f"`context/context_mask` must be [B,L,D]/[B,L], got {tuple(context.shape)} and {tuple(context_mask.shape)}"
                )
            context = context.to(device=self.device, dtype=self.torch_dtype, non_blocking=True)
            context_mask = context_mask.to(device=self.device, dtype=torch.bool, non_blocking=True)
        if proprio is not None:
            context, context_mask = self._append_proprio_to_context(
                context=context,
                context_mask=context_mask,
                proprio=proprio,
            )

        infer_timesteps_video, infer_deltas_video = self.infer_video_scheduler.build_inference_schedule(
            num_inference_steps=num_inference_steps,
            device=self.device,
            dtype=latents_video.dtype,
            shift_override=sigma_shift,
        )
        infer_timesteps_action, infer_deltas_action = self.infer_action_scheduler.build_inference_schedule(
            num_inference_steps=num_inference_steps,
            device=self.device,
            dtype=latents_action.dtype,
            shift_override=sigma_shift,
        )
        for step_t_video, step_delta_video, step_t_action, step_delta_action in zip(
            infer_timesteps_video,
            infer_deltas_video,
            infer_timesteps_action,
            infer_deltas_action,
        ):
            timestep_video = step_t_video.unsqueeze(0).to(dtype=latents_video.dtype, device=self.device)
            timestep_action = step_t_action.unsqueeze(0).to(dtype=latents_action.dtype, device=self.device)

            pred_video_posi, pred_action_posi = self._predict_joint_noise(
                latents_video=latents_video,
                latents_action=latents_action,
                timestep_video=timestep_video,
                timestep_action=timestep_action,
                context=context,
                context_mask=context_mask,
                fuse_vae_embedding_in_latents=fuse_flag,
                gt_action=action,
            )
            pred_video = pred_video_posi
            pred_action = pred_action_posi

            latents_video = self.infer_video_scheduler.step(pred_video, step_delta_video, latents_video)
            latents_action = self.infer_action_scheduler.step(pred_action, step_delta_action, latents_action)
            latents_video[:, :, 0:1] = first_frame_latents.clone()

        action_out = latents_action[0].detach().to(device="cpu", dtype=torch.float32)
        if test_action_with_infer_action:
            if not torch.allclose(action_out, action_only_out, atol=1e-2, rtol=1e-2):
                max_abs_diff = (action_out - action_only_out).abs().max().item()
                logger.warning(
                    f"Action from infer_joint and infer_action differ with max abs diff {max_abs_diff:.6f}. "
                )

        return {
            "video": self._decode_latents(latents_video, tiled=tiled),
            "action": action_out,
        }

    @torch.no_grad()
    def infer_action(
        self,
        prompt: Optional[str],
        input_image: torch.Tensor,
        action_horizon: int,
        proprio: Optional[torch.Tensor] = None,
        context: Optional[torch.Tensor] = None,
        context_mask: Optional[torch.Tensor] = None,
        negative_prompt: Optional[str] = None,
        text_cfg_scale: float = 1.0,
        num_inference_steps: int = 20,
        sigma_shift: Optional[float] = None,
        seed: Optional[int] = None,
        initial_action_noise: Optional[torch.Tensor] = None,
        cross_attn_every_n_layers: int = 1,
        active_layers: list[int] | None = None,
        kv_agg_layers: dict[int, list[int]] | None = None,
        velocity_cache_enabled: bool = False,
        velocity_cache_cos_threshold: float = 0.995,
        velocity_cache_reuse_criterion: str = "cosine",
        velocity_cache_proj_delta_threshold: float = 0.05,
        velocity_cache_min_real_steps: int = 3,
        velocity_cache_max_consecutive_reuse: int = 1,
        velocity_cache_muninn_calibration: Optional[dict[str, Any]] = None,
        velocity_cache_muninn_risk_tolerance: float = 0.0,
        residual_cache_enabled: bool = False,
        residual_cache_policy: str = "none",
        residual_cache_max_consecutive: int = 1,
        residual_cache_threshold: float = 0.04,
        residual_cache_layers: str = "6-23",
        residual_cache_steps: str = "3-8",
        residual_cache_static_policy: Any = None,
        residual_cache_budget_rank_k: int = 6,
        residual_cache_budget_rank_step: int = 7,
        residual_cache_budget_rank_full_steps: str = "3-5,8",
        muninn_step_probe_enabled: bool = False,
        residual_cache_counterfactual_probe_enabled: bool = False,
        residual_cache_counterfactual_probe_step: int = 7,
        residual_cache_counterfactual_probe_layers: str = "6-26",
        residual_cache_trace_enabled: bool = False,
        projected_action_trace_enabled: bool = False,
        rand_device: str = "cpu",
        tiled: bool = False,
    ) -> dict[str, Any]:
        self.eval()
        if str(getattr(self.video_expert, "video_attention_mask_mode", "")) != "first_frame_causal":
            raise ValueError(
                "`infer_action` requires `video_attention_mask_mode='first_frame_causal'`."
            )

        if input_image.ndim == 3:
            input_image = input_image.unsqueeze(0)
        if input_image.ndim != 4 or input_image.shape[0] != 1 or input_image.shape[1] != 3:
            raise ValueError(
                f"`input_image` must have shape [1,3,H,W] or [3,H,W], got {tuple(input_image.shape)}"
            )
        _, _, height, width = input_image.shape
        if height % 16 != 0 or width % 16 != 0:
            raise ValueError(
                f"`input_image` must be resized before infer, expected multiples of 16 but got HxW=({height},{width})"
            )
        if proprio is not None:
            if self.proprio_dim is None:
                raise ValueError("`proprio` was provided but `proprio_dim=None` so `proprio_encoder` is disabled.")
            if proprio.ndim == 1:
                proprio = proprio.unsqueeze(0)
            elif proprio.ndim == 2 and proprio.shape[0] == 1:
                pass
            else:
                raise ValueError(f"`proprio` must be [D] or [1,D], got shape {tuple(proprio.shape)}")
            if proprio.shape[1] != self.proprio_dim:
                raise ValueError(f"`proprio` last dim must be {self.proprio_dim}, got {proprio.shape[1]}")
            proprio = proprio.to(device=self.device, dtype=self.torch_dtype)

        action_noise_shape = (1, action_horizon, self.action_expert.action_dim)
        if initial_action_noise is None:
            generator = None if seed is None else torch.Generator(device=rand_device).manual_seed(seed)
            latents_action = torch.randn(
                action_noise_shape,
                generator=generator,
                device=rand_device,
                dtype=torch.float32,
            )
        else:
            if tuple(initial_action_noise.shape) != action_noise_shape:
                raise ValueError(
                    "initial_action_noise must have shape "
                    f"{action_noise_shape}, got {tuple(initial_action_noise.shape)}"
                )
            latents_action = initial_action_noise.detach().clone()
        latents_action = latents_action.to(device=self.device, dtype=self.torch_dtype)

        input_image = input_image.to(device=self.device, dtype=self.torch_dtype)
        first_frame_latents = self._encode_input_image_latents_tensor(input_image=input_image, tiled=tiled)
        fuse_flag = bool(getattr(self.video_expert, "fuse_vae_embedding_in_latents", False))

        use_prompt = prompt is not None
        use_context = context is not None or context_mask is not None
        if use_prompt and use_context:
            raise ValueError("`prompt` and `context/context_mask` are mutually exclusive.")
        if not use_prompt and not use_context:
            raise ValueError("Either `prompt` or both `context/context_mask` must be provided.")

        if use_prompt:
            context, context_mask = self.encode_prompt(prompt)
        else:
            if context is None or context_mask is None:
                raise ValueError("`context` and `context_mask` must be both provided together.")
            if context.ndim == 2:
                context = context.unsqueeze(0)
            if context_mask.ndim == 1:
                context_mask = context_mask.unsqueeze(0)
            if context.ndim != 3 or context_mask.ndim != 2:
                raise ValueError(
                    f"`context/context_mask` must be [B,L,D]/[B,L], got {tuple(context.shape)} and {tuple(context_mask.shape)}"
                )
            context = context.to(device=self.device, dtype=self.torch_dtype, non_blocking=True)
            context_mask = context_mask.to(device=self.device, dtype=torch.bool, non_blocking=True)
        if proprio is not None:
            context, context_mask = self._append_proprio_to_context(
                context=context,
                context_mask=context_mask,
                proprio=proprio,
            )

        timestep_video = torch.zeros(
            (first_frame_latents.shape[0],),
            dtype=first_frame_latents.dtype,
            device=self.device,
        )
        video_pre = self.video_expert.pre_dit(
            x=first_frame_latents,
            timestep=timestep_video,
            context=context,
            context_mask=context_mask,
            action=None,
            fuse_vae_embedding_in_latents=fuse_flag,
        )
        video_seq_len = int(video_pre["tokens"].shape[1])
        attention_mask = self._build_mot_attention_mask(
            video_seq_len=video_seq_len,
            action_seq_len=latents_action.shape[1],
            video_tokens_per_frame=int(video_pre["meta"]["tokens_per_frame"]),
            device=video_pre["tokens"].device,
        )
        video_kv_cache = self.mot.prefill_video_cache(
            video_tokens=video_pre["tokens"],
            video_freqs=video_pre["freqs"],
            video_t_mod=video_pre["t_mod"],
            video_context_payload={
                "context": video_pre["context"],
                "mask": video_pre["context_mask"],
            },
            video_attention_mask=attention_mask[:video_seq_len, :video_seq_len],
        )

        infer_timesteps_action, infer_deltas_action = self.infer_action_scheduler.build_inference_schedule(
            num_inference_steps=num_inference_steps,
            device=self.device,
            dtype=latents_action.dtype,
            shift_override=sigma_shift,
        )
        velocity_cache_enabled = bool(velocity_cache_enabled)
        velocity_cache_cos_threshold = float(velocity_cache_cos_threshold)
        velocity_cache_reuse_criterion = str(velocity_cache_reuse_criterion).strip().lower()
        if velocity_cache_reuse_criterion not in {"cosine", "proj_dist", "muninn_risk"}:
            raise ValueError(
                f"unsupported velocity_cache_reuse_criterion={velocity_cache_reuse_criterion!r}; "
                "expected 'cosine', 'proj_dist', or 'muninn_risk'"
            )
        velocity_cache_proj_delta_threshold = float(velocity_cache_proj_delta_threshold)
        velocity_cache_min_real_steps = max(0, int(velocity_cache_min_real_steps))
        velocity_cache_max_consecutive_reuse = max(0, int(velocity_cache_max_consecutive_reuse))
        velocity_cache_muninn_risk_tolerance = max(
            0.0, float(velocity_cache_muninn_risk_tolerance)
        )
        muninn_online_cache = (
            velocity_cache_enabled
            and velocity_cache_reuse_criterion == "muninn_risk"
        )
        if muninn_online_cache and not isinstance(
            velocity_cache_muninn_calibration, dict
        ):
            raise ValueError(
                "velocity_cache_muninn_calibration must be a calibration dict "
                "when reuse_criterion='muninn_risk'"
            )
        residual_cache_enabled = bool(residual_cache_enabled)
        residual_cache_policy = str(residual_cache_policy).strip().lower()
        residual_cache_max_consecutive = max(0, int(residual_cache_max_consecutive))
        residual_cache_threshold = float(residual_cache_threshold)
        residual_cache_layers = str(residual_cache_layers)
        residual_cache_steps = str(residual_cache_steps)
        residual_cache_budget_rank_k = max(0, int(residual_cache_budget_rank_k))
        residual_cache_budget_rank_step = int(residual_cache_budget_rank_step)
        residual_cache_budget_rank_full_steps = str(residual_cache_budget_rank_full_steps)
        residual_cache_counterfactual_probe_enabled = bool(
            residual_cache_counterfactual_probe_enabled
        )
        residual_cache_trace_enabled = bool(residual_cache_trace_enabled)
        muninn_step_probe_enabled = bool(muninn_step_probe_enabled)
        if muninn_step_probe_enabled and velocity_cache_enabled:
            raise ValueError(
                "Muninn step probe requires velocity_cache_enabled=False so labels come "
                "from an uncensored full-teacher trajectory."
            )
        if muninn_step_probe_enabled and residual_cache_enabled:
            raise ValueError(
                "Muninn step probe requires residual_cache_enabled=False so labels come "
                "from an uncensored full-teacher trajectory."
            )
        residual_cache_counterfactual_probe_step = int(
            residual_cache_counterfactual_probe_step
        )
        residual_cache_counterfactual_probe_layer_set = self.mot._parse_index_spec(
            residual_cache_counterfactual_probe_layers, set(range(6, 27))
        )
        if residual_cache_counterfactual_probe_enabled and not residual_cache_enabled:
            raise ValueError(
                "residual-cache counterfactual probe requires residual_cache_enabled=True"
            )
        if residual_cache_counterfactual_probe_enabled and active_layers is not None:
            raise ValueError(
                "residual-cache counterfactual probe cannot be combined with active_layers"
            )
        if residual_cache_trace_enabled and not residual_cache_enabled:
            raise ValueError(
                "residual-cache trace requires residual_cache_enabled=True"
            )
        residual_cache_static_policy_matrix = None
        if residual_cache_enabled and residual_cache_policy == "mddit_static":
            residual_cache_static_policy_matrix = load_mddit_static_policy(
                residual_cache_static_policy,
                num_inference_steps=int(num_inference_steps),
                num_layers=int(self.mot.num_layers),
                require_first_step_full=True,
            )
        residual_cache_state: dict[str, Any] = {}
        if residual_cache_trace_enabled:
            residual_cache_state["capture_residual_trace"] = True
        if residual_cache_counterfactual_probe_enabled:
            residual_cache_state["track_input_layers"] = set(
                residual_cache_counterfactual_probe_layer_set
            )
        prev_velocity: Optional[torch.Tensor] = None
        prev_prev_velocity: Optional[torch.Tensor] = None
        prev_x0_hat: Optional[torch.Tensor] = None
        x0_hat_delta_rel_prev: Optional[float] = None
        num_real_forwards = 0
        num_reused_forwards = 0
        consecutive_reuse = 0
        muninn_cumulative_risk = 0.0
        velocity_cache_steps: list[dict[str, Any]] = []
        projected_action_trace: list[torch.Tensor] = []
        projected_action_trace_sigmas: list[float] = []
        muninn_step_probe: list[dict[str, Any]] = []
        muninn_prev_stem_tokens: Optional[torch.Tensor] = None
        muninn_prev_t_mod: Optional[torch.Tensor] = None
        muninn_prev_velocity: Optional[torch.Tensor] = None
        residual_cache_counterfactual_probe: list[dict[str, Any]] = []

        for step_idx, (step_t_action, step_delta_action) in enumerate(zip(infer_timesteps_action, infer_deltas_action)):
            timestep_action = step_t_action.unsqueeze(0).to(dtype=latents_action.dtype, device=self.device)

            muninn_action_pre = None
            if muninn_step_probe_enabled or muninn_online_cache:
                muninn_action_pre = self.action_expert.pre_dit(
                    action_tokens=latents_action,
                    timestep=timestep_action,
                    context=context,
                    context_mask=context_mask,
                )

            counterfactual_predictions: dict[int, torch.Tensor] = {}
            counterfactual_scores: dict[int, float | None] = {}
            counterfactual_features: dict[int, dict[str, Any]] = {}
            if (
                residual_cache_counterfactual_probe_enabled
                and step_idx + 1 == residual_cache_counterfactual_probe_step
            ):
                prev_residuals = residual_cache_state.get("prev_residuals", {})
                prev_scores = residual_cache_state.get("prev_residual_delta_rel", {})
                for candidate_layer in sorted(residual_cache_counterfactual_probe_layer_set):
                    prev_residual = prev_residuals.get(int(candidate_layer))
                    if prev_residual is None:
                        continue
                    branch_state: dict[str, Any] = {
                        "prev_residuals": dict(prev_residuals),
                        "prev_residual_delta_rel": dict(prev_scores),
                        "prev_layer_inputs": dict(
                            residual_cache_state.get("prev_layer_inputs", {})
                        ),
                        "track_input_layers": set(
                            residual_cache_counterfactual_probe_layer_set
                        ),
                        "capture_probe_layers": {int(candidate_layer)},
                        "probe_features": {},
                        "cache_streaks": dict(residual_cache_state.get("cache_streaks", {})),
                    }
                    branch_matrix = [
                        [2 for _ in range(self.mot.num_layers)]
                        for _ in range(int(num_inference_steps))
                    ]
                    branch_matrix[step_idx][int(candidate_layer)] = 1
                    candidate_prediction = self._predict_action_noise_with_cache(
                        latents_action=latents_action,
                        timestep_action=timestep_action,
                        context=context,
                        context_mask=context_mask,
                        video_kv_cache=video_kv_cache,
                        attention_mask=attention_mask,
                        video_seq_len=video_seq_len,
                        cross_attn_every_n_layers=cross_attn_every_n_layers,
                        active_layers=None,
                        kv_agg_layers=kv_agg_layers,
                        residual_cache_enabled=True,
                        residual_cache_policy="mddit_static",
                        residual_cache_step_idx=step_idx,
                        residual_cache_state=branch_state,
                        residual_cache_static_policy=branch_matrix,
                    )
                    counterfactual_predictions[int(candidate_layer)] = candidate_prediction.detach()
                    features = branch_state.get("probe_features", {}).get(
                        int(candidate_layer), {}
                    )
                    counterfactual_features[int(candidate_layer)] = dict(features)
                    score = prev_scores.get(int(candidate_layer))
                    counterfactual_scores[int(candidate_layer)] = (
                        float(score) if score is not None else None
                    )

            cos_prev = None
            muninn_predicted_upper = None
            can_reuse = False
            force_real = (
                step_idx < velocity_cache_min_real_steps
                or consecutive_reuse >= velocity_cache_max_consecutive_reuse
            )
            if velocity_cache_enabled and prev_velocity is not None and not force_real:
                if velocity_cache_reuse_criterion == "cosine" and prev_prev_velocity is not None:
                    prev_flat = prev_velocity.reshape(-1).float()
                    prev_prev_flat = prev_prev_velocity.reshape(-1).float()
                    denom = torch.linalg.vector_norm(prev_flat) * torch.linalg.vector_norm(prev_prev_flat)
                    if float(denom.item()) > 1e-12:
                        cos_value = torch.dot(prev_flat, prev_prev_flat) / denom
                        cos_prev = float(torch.clamp(cos_value, -1.0, 1.0).detach().cpu().item())
                        can_reuse = cos_prev >= velocity_cache_cos_threshold
                elif velocity_cache_reuse_criterion == "proj_dist" and x0_hat_delta_rel_prev is not None:
                    can_reuse = x0_hat_delta_rel_prev <= velocity_cache_proj_delta_threshold
                elif (
                    velocity_cache_reuse_criterion == "muninn_risk"
                    and muninn_action_pre is not None
                    and muninn_prev_stem_tokens is not None
                    and muninn_prev_t_mod is not None
                ):
                    stem_metrics = _muninn_pair_metrics(
                        muninn_action_pre["tokens"].detach(),
                        muninn_prev_stem_tokens,
                    )
                    t_mod_metrics = _muninn_pair_metrics(
                        muninn_action_pre["t_mod"].detach(),
                        muninn_prev_t_mod,
                    )
                    sigma_scalar = float(
                        step_t_action.detach().float().cpu().item()
                        / float(self.infer_action_scheduler.num_train_timesteps)
                    )
                    delta_sigma_abs = abs(
                        float(step_delta_action.detach().float().cpu().item())
                    )
                    feature_values, feature_names = _muninn_feature_vector(
                        stem=stem_metrics,
                        t_mod=t_mod_metrics,
                        step=int(step_idx + 1),
                        sigma=sigma_scalar,
                        delta_sigma_abs=delta_sigma_abs,
                    )
                    assert isinstance(velocity_cache_muninn_calibration, dict)
                    muninn_predicted_upper = _muninn_predict_upper(
                        velocity_cache_muninn_calibration,
                        feature_values,
                        feature_names,
                    )
                    can_reuse = (
                        muninn_cumulative_risk + muninn_predicted_upper
                        <= velocity_cache_muninn_risk_tolerance
                    )

            if can_reuse:
                pred_action_posi = prev_velocity
                num_reused_forwards += 1
                consecutive_reuse += 1
                cache_mode = "reuse"
                if (
                    velocity_cache_reuse_criterion == "muninn_risk"
                    and muninn_predicted_upper is not None
                ):
                    muninn_cumulative_risk += muninn_predicted_upper
            else:
                pred_action_posi = self._predict_action_noise_with_cache(
                    latents_action=latents_action,
                    timestep_action=timestep_action,
                    context=context,
                    context_mask=context_mask,
                    video_kv_cache=video_kv_cache,
                    attention_mask=attention_mask,
                    video_seq_len=video_seq_len,
                    cross_attn_every_n_layers=cross_attn_every_n_layers,
                    active_layers=active_layers,
                    kv_agg_layers=kv_agg_layers,
                    residual_cache_enabled=residual_cache_enabled,
                    residual_cache_policy=residual_cache_policy,
                    residual_cache_step_idx=step_idx,
                    residual_cache_state=residual_cache_state,
                    residual_cache_max_consecutive=residual_cache_max_consecutive,
                    residual_cache_threshold=residual_cache_threshold,
                    residual_cache_layers=residual_cache_layers,
                    residual_cache_steps=residual_cache_steps,
                    residual_cache_static_policy=residual_cache_static_policy_matrix,
                    residual_cache_budget_rank_k=residual_cache_budget_rank_k,
                    residual_cache_budget_rank_step=residual_cache_budget_rank_step,
                    residual_cache_budget_rank_full_steps=residual_cache_budget_rank_full_steps,
                    action_pre=muninn_action_pre,
                )
                num_real_forwards += 1
                consecutive_reuse = 0
                cache_mode = "real"
                if velocity_cache_enabled and velocity_cache_reuse_criterion == "proj_dist":
                    sigma = step_t_action.to(device=latents_action.device, dtype=latents_action.dtype) / float(
                        self.infer_action_scheduler.num_train_timesteps
                    )
                    while sigma.ndim < latents_action.ndim:
                        sigma = sigma.view(*sigma.shape, 1)
                    x0_hat = (latents_action - pred_action_posi * sigma).detach()
                    if prev_x0_hat is not None:
                        flat = x0_hat.reshape(-1).float()
                        prev_flat = prev_x0_hat.reshape(-1).float()
                        denom = max(float(torch.linalg.vector_norm(flat).item()), 1e-12)
                        x0_hat_delta_rel_prev = float(torch.linalg.vector_norm(flat - prev_flat).item() / denom)
                    prev_x0_hat = x0_hat
            pred_action = pred_action_posi

            if muninn_step_probe_enabled:
                assert muninn_action_pre is not None
                stem_tokens = muninn_action_pre["tokens"].detach()
                t_mod = muninn_action_pre["t_mod"].detach()
                sigma_scalar = float(
                    step_t_action.detach().float().cpu().item()
                    / float(self.infer_action_scheduler.num_train_timesteps)
                )
                delta_sigma_abs = abs(
                    float(step_delta_action.detach().float().cpu().item())
                )
                probe_record: dict[str, Any] = {
                    "step_idx": int(step_idx),
                    "step": int(step_idx + 1),
                    "sigma": sigma_scalar,
                    "delta_sigma_abs": delta_sigma_abs,
                    "candidate_available": bool(muninn_prev_velocity is not None),
                    "stem_norm": float(
                        torch.linalg.vector_norm(stem_tokens.float()).item()
                    ),
                    "t_mod_norm": float(
                        torch.linalg.vector_norm(t_mod.float()).item()
                    ),
                    "velocity_norm": float(
                        torch.linalg.vector_norm(pred_action.detach().float()).item()
                    ),
                }
                if (
                    muninn_prev_stem_tokens is not None
                    and muninn_prev_t_mod is not None
                    and muninn_prev_velocity is not None
                ):
                    stem_metrics = _muninn_pair_metrics(
                        stem_tokens, muninn_prev_stem_tokens
                    )
                    t_mod_metrics = _muninn_pair_metrics(
                        t_mod, muninn_prev_t_mod
                    )
                    velocity_metrics = _muninn_pair_metrics(
                        pred_action.detach(), muninn_prev_velocity
                    )
                    velocity_delta = (
                        pred_action.detach().float() - muninn_prev_velocity.float()
                    )
                    injection_abs = delta_sigma_abs * float(
                        torch.linalg.vector_norm(
                            velocity_delta.reshape(-1)
                        ).item()
                    )
                    sigma_tensor = torch.as_tensor(
                        sigma_scalar,
                        device=latents_action.device,
                        dtype=latents_action.dtype,
                    )
                    x0_teacher = (
                        latents_action - pred_action.detach() * sigma_tensor
                    )
                    x0_reuse = (
                        latents_action - muninn_prev_velocity * sigma_tensor
                    )
                    x0_denom = max(
                        float(
                            torch.linalg.vector_norm(
                                x0_teacher.float()
                            ).item()
                        ),
                        1e-12,
                    )
                    x0_delta = float(
                        torch.linalg.vector_norm(
                            (x0_reuse - x0_teacher).float()
                        ).item()
                    )
                    next_teacher = self.infer_action_scheduler.step(
                        pred_action.detach(), step_delta_action, latents_action
                    )
                    next_denom = max(
                        float(
                            torch.linalg.vector_norm(
                                next_teacher.float()
                            ).item()
                        ),
                        1e-12,
                    )
                    probe_record.update({
                        "stem": stem_metrics,
                        "t_mod": t_mod_metrics,
                        "velocity": velocity_metrics,
                        "scheduler_injection_abs_l2": injection_abs,
                        "scheduler_injection_rel_next": float(
                            injection_abs / next_denom
                        ),
                        "projected_action_delta_abs_l2": x0_delta,
                        "projected_action_delta_rel": float(
                            x0_delta / x0_denom
                        ),
                    })
                muninn_step_probe.append(probe_record)
                muninn_prev_stem_tokens = stem_tokens
                muninn_prev_t_mod = t_mod
                muninn_prev_velocity = pred_action.detach()

            if counterfactual_predictions:
                sigma_probe = step_t_action.to(
                    device=latents_action.device, dtype=latents_action.dtype
                ) / float(self.infer_action_scheduler.num_train_timesteps)
                while sigma_probe.ndim < latents_action.ndim:
                    sigma_probe = sigma_probe.view(*sigma_probe.shape, 1)
                baseline_velocity = pred_action.detach()
                baseline_x0 = (latents_action - baseline_velocity * sigma_probe).detach()
                velocity_denom = max(
                    float(torch.linalg.vector_norm(baseline_velocity.reshape(-1).float()).item()),
                    1e-12,
                )
                x0_denom = max(
                    float(torch.linalg.vector_norm(baseline_x0.reshape(-1).float()).item()),
                    1e-12,
                )
                layer_records = []
                for candidate_layer, candidate_velocity in sorted(counterfactual_predictions.items()):
                    candidate_x0 = latents_action - candidate_velocity * sigma_probe
                    velocity_delta = float(
                        torch.linalg.vector_norm(
                            (candidate_velocity - baseline_velocity).reshape(-1).float()
                        ).item()
                        / velocity_denom
                    )
                    projected_action_delta = float(
                        torch.linalg.vector_norm(
                            (candidate_x0 - baseline_x0).reshape(-1).float()
                        ).item()
                        / x0_denom
                    )
                    layer_records.append({
                        "layer": int(candidate_layer),
                        "residual_score": counterfactual_scores[candidate_layer],
                        "cheap_probe": counterfactual_features.get(candidate_layer, {}),
                        "velocity_delta_rel": velocity_delta,
                        "projected_action_delta_rel": projected_action_delta,
                    })
                residual_cache_counterfactual_probe.append({
                    "step_idx": int(step_idx),
                    "step": int(step_idx + 1),
                    "layers": layer_records,
                })

            if projected_action_trace_enabled:
                sigma = step_t_action.to(
                    device=latents_action.device, dtype=latents_action.dtype
                ) / float(self.infer_action_scheduler.num_train_timesteps)
                while sigma.ndim < latents_action.ndim:
                    sigma = sigma.view(*sigma.shape, 1)
                x0_hat_trace = latents_action - pred_action * sigma
                projected_action_trace.append(
                    x0_hat_trace[0].detach().to(device="cpu", dtype=torch.float32)
                )
                projected_action_trace_sigmas.append(float(sigma.reshape(-1)[0].item()))

            latents_action = self.infer_action_scheduler.step(pred_action, step_delta_action, latents_action)

            if velocity_cache_enabled:
                velocity_cache_steps.append({
                    "step_idx": int(step_idx),
                    "step": int(step_idx + 1),
                    "mode": cache_mode,
                    "reuse_criterion": velocity_cache_reuse_criterion,
                    "force_real": bool(force_real),
                    "cos_prev": cos_prev,
                    "x0_hat_delta_rel_prev": x0_hat_delta_rel_prev,
                    "proj_delta_threshold": velocity_cache_proj_delta_threshold if velocity_cache_reuse_criterion == "proj_dist" else None,
                    "muninn_predicted_upper": muninn_predicted_upper,
                    "muninn_cumulative_risk": float(muninn_cumulative_risk),
                    "muninn_risk_tolerance": velocity_cache_muninn_risk_tolerance if velocity_cache_reuse_criterion == "muninn_risk" else None,
                    "real_forwards_so_far": int(num_real_forwards),
                    "reused_forwards_so_far": int(num_reused_forwards),
                })
            if velocity_cache_reuse_criterion == "cosine" or cache_mode == "real":
                prev_prev_velocity = prev_velocity
                prev_velocity = pred_action.detach()
            if muninn_online_cache:
                assert muninn_action_pre is not None
                muninn_prev_stem_tokens = muninn_action_pre["tokens"].detach()
                muninn_prev_t_mod = muninn_action_pre["t_mod"].detach()

        output = {
            "action": latents_action[0].detach().to(device="cpu", dtype=torch.float32),
        }
        if projected_action_trace_enabled:
            output["projected_action_trace"] = torch.stack(projected_action_trace, dim=0)
            output["projected_action_trace_sigmas"] = projected_action_trace_sigmas
        if muninn_step_probe_enabled:
            output["muninn_step_probe_stats"] = {
                "enabled": True,
                "schema_version": 1,
                "full_teacher": True,
                "num_inference_steps": int(num_inference_steps),
                "num_candidates": max(0, len(muninn_step_probe) - 1),
                "steps": muninn_step_probe,
            }
        if velocity_cache_enabled:
            output["velocity_cache_stats"] = {
                "enabled": True,
                "num_inference_steps": int(num_inference_steps),
                "cos_threshold": velocity_cache_cos_threshold,
                "reuse_criterion": velocity_cache_reuse_criterion,
                "proj_delta_threshold": velocity_cache_proj_delta_threshold if velocity_cache_reuse_criterion == "proj_dist" else None,
                "muninn_risk_tolerance": velocity_cache_muninn_risk_tolerance if velocity_cache_reuse_criterion == "muninn_risk" else None,
                "muninn_cumulative_risk": float(muninn_cumulative_risk) if velocity_cache_reuse_criterion == "muninn_risk" else None,
                "min_real_steps": int(velocity_cache_min_real_steps),
                "max_consecutive_reuse": int(velocity_cache_max_consecutive_reuse),
                "num_real_forwards": int(num_real_forwards),
                "num_reused_forwards": int(num_reused_forwards),
                "reuse_rate": float(num_reused_forwards / max(int(num_inference_steps), 1)),
                "steps": velocity_cache_steps,
            }
        if residual_cache_enabled:
            stats = dict(residual_cache_state.get("stats", {}))
            total_blocks = int(num_inference_steps) * len(active_layers if active_layers is not None else list(range(self.mot.num_layers)))
            num_cached = int(stats.get("num_cached_blocks", 0))
            num_skipped = int(stats.get("num_skipped_blocks", 0))
            stats.update({
                "enabled": True,
                "num_inference_steps": int(num_inference_steps),
                "num_total_blocks": int(total_blocks),
                "cache_rate": float(num_cached / max(total_blocks, 1)),
                "skip_rate": float(num_skipped / max(total_blocks, 1)),
                "block_reduction_rate": float(
                    (num_cached + num_skipped) / max(total_blocks, 1)
                ),
            })
            if residual_cache_counterfactual_probe_enabled:
                stats["counterfactual_probe"] = residual_cache_counterfactual_probe
            output["residual_cache_stats"] = stats
            if residual_cache_trace_enabled:
                output["residual_cache_trace"] = list(
                    residual_cache_state.get("residual_trace", [])
                )
        return output

    @torch.no_grad()
    def infer(
        self,
        prompt: Optional[str],
        input_image: torch.Tensor,
        num_frames: int,
        action: Optional[torch.Tensor] = None,
        action_horizon: Optional[int] = None,
        proprio: Optional[torch.Tensor] = None,
        context: Optional[torch.Tensor] = None,
        context_mask: Optional[torch.Tensor] = None,
        negative_prompt: Optional[str] = None,
        text_cfg_scale: float = 5.0,
        action_cfg_scale: float = 1.0,
        num_inference_steps: int = 20,
        sigma_shift: Optional[float] = None,
        seed: Optional[int] = None,
        rand_device: str = "cpu",
        tiled: bool = False,
    ):
        return self.infer_joint(
            prompt=prompt,
            input_image=input_image,
            num_video_frames=num_frames,
            action_horizon=action_horizon,
            action=action,
            proprio=proprio,
            context=context,
            context_mask=context_mask,
            negative_prompt=negative_prompt,
            text_cfg_scale=text_cfg_scale,
            num_inference_steps=num_inference_steps,
            sigma_shift=sigma_shift,
            seed=seed,
            rand_device=rand_device,
            tiled=tiled,
        )

    def save_checkpoint(self, path, optimizer=None, step=None):
        payload = {
            "mot": self.mot.state_dict(),
            "step": step,
            "torch_dtype": str(self.torch_dtype),
        }
        if self.proprio_encoder is not None:
            payload["proprio_encoder"] = self.proprio_encoder.state_dict()
        if optimizer is not None:
            payload["optimizer"] = optimizer.state_dict()
        torch.save(payload, path)

    def load_checkpoint(self, path, optimizer=None, mmap=False):
        payload = torch.load(path, map_location="cpu", mmap=bool(mmap))
        if "mot" in payload:
            missing, unexpected = self.mot.load_state_dict(payload["mot"], strict=False)
            log_fn = logger.warning if missing or unexpected else logger.info
            log_fn(
                "Loaded MoT checkpoint: %d keys (strict=False; missing=%d, unexpected=%d, mmap=%s).",
                len(payload["mot"]),
                len(missing),
                len(unexpected),
                bool(mmap),
            )
            if missing:
                logger.warning("Missing MoT checkpoint keys (first 20): %s", list(missing)[:20])
            if unexpected:
                logger.warning("Unexpected MoT checkpoint keys (first 20): %s", list(unexpected)[:20])
        elif "dit" in payload:
            logger.warning("Loading legacy `dit` checkpoint into video expert only.")
            self.video_expert.load_state_dict(payload["dit"], strict=False)
        elif "model_state_dict" in payload:
            # Action-only overlay format (BA_only_learnable_strideON, etc.):
            #   model_state_dict.mot.mixtures.action.*    ← fine-tuned action expert
            #   model_state_dict.proprio_encoder.{weight,bias}
            # No video weights here — caller must pre-load base ckpt for video.
            sd = payload["model_state_dict"]
            mot_sd = {k[len("mot."):]: v for k, v in sd.items() if k.startswith("mot.")}
            if mot_sd:
                missing, unexpected = self.mot.load_state_dict(mot_sd, strict=False)
                logger.warning(
                    "Loaded action-only overlay (model_state_dict format): %d mot keys "
                    "(strict=False; missing=%d, unexpected=%d). "
                    "Video weights must come from base ckpt loaded earlier.",
                    len(mot_sd), len(missing), len(unexpected),
                )
            if self.proprio_encoder is not None:
                proprio_sd = {
                    k[len("proprio_encoder."):]: v
                    for k, v in sd.items() if k.startswith("proprio_encoder.")
                }
                if proprio_sd:
                    self.proprio_encoder.load_state_dict(proprio_sd, strict=True)
            if optimizer is not None and "optimizer" in payload:
                optimizer.load_state_dict(payload["optimizer"])
            return payload
        else:
            raise ValueError(f"Checkpoint missing `mot` / `dit` / `model_state_dict` keys: {path}")
        if self.proprio_encoder is not None:
            if "proprio_encoder" in payload:
                self.proprio_encoder.load_state_dict(payload["proprio_encoder"], strict=True)
            else:
                logger.warning("Checkpoint has no `proprio_encoder` weights; keeping current `proprio_encoder` params.")
        elif "proprio_encoder" in payload:
            logger.warning("Checkpoint contains `proprio_encoder` weights but current model has `proprio_dim=None`; ignoring.")

        if optimizer is not None and "optimizer" in payload:
            optimizer.load_state_dict(payload["optimizer"])
        return payload

    def forward(self, *args, **kwargs):
        return self.training_loss(*args, **kwargs)
