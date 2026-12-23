"""Module 2: Built-In Distilled Causal 50 Hz Pitch / Voicing CNN.

Captures frame-level Khoekhoegowab lexical tone and post-voiced-click depressor pitch drops
(`gc`, `gq`, `gx`) with zero external runtime Praat/DSP dependencies and full survival on
noisy 8 kHz telephony.

Exact Frame Alignment & Streaming Equivalence:
- Early strided valid-conv frontend: `kernel=[24, 8, 11], stride=[8, 4, 10]`
  -> composite stride = `8 * 4 * 10 = 320` (20 ms / 50 Hz)
  -> composite RF     = `1 + 23 + 8*7 + 32*10 = 400` samples!
  Produces the EXACT same `T_enc = floor((T - 400) / 320) + 1` as OmniASR for EVERY `T >= 400`,
  sharing the exact same 80-sample (`5 ms`) raw audio tail in streaming mode!
- Followed by two strictly causal 50 Hz temporal blocks (`k=3` + `k=4` -> `-100..0 ms` left context)
  with explicit ring-buffer caches `(B, C, 2)` and `(B, C, 3)`.
- Predicts speaker-relative `(rel_log_f0, delta_f0, voicing_logit)` via an auxiliary head while
  injecting the penultimate latent features through a zero-initialized residual pitch gate
  with 30-50% branch dropout during training.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from clickformer.model.click_cnn import OMNIASR_RF, OMNIASR_STRIDE

PITCH_CONV_KERNELS: tuple[int, int, int] = (24, 8, 11)
PITCH_CONV_STRIDES: tuple[int, int, int] = (8, 4, 10)
PITCH_AUDIO_OVERLAP: int = OMNIASR_RF - OMNIASR_STRIDE  # 80 samples (5 ms)


def pitch_frame_center_timestamps(num_frames: int, sample_rate: int = 16000) -> torch.Tensor:
    """Exact valid-conv frame center timestamps (in seconds): t_k = (200 + 320*k) / 16000."""
    k = torch.arange(num_frames, dtype=torch.float64)
    return (OMNIASR_RF / 2.0 + OMNIASR_STRIDE * k) / float(sample_rate)


def normalize_speaker_relative_f0(
    f0_hz: torch.Tensor,
    voicing_mask: torch.Tensor,
    *,
    eps: float = 1e-5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute per-utterance speaker-relative `(rel_log_f0, delta_f0)` over voiced frames.

    Args:
        f0_hz: `(T,)` or `(B, T)` fundamental frequency in Hz (0 for unvoiced).
        voicing_mask: Boolean/float mask `(T,)` or `(B, T)` where 1 indicates voiced frames.

    Returns:
        `(rel_log_f0, delta_f0)` with zeros on unvoiced frames.
    """
    squeeze_batch = f0_hz.dim() == 1
    if squeeze_batch:
        f0_hz = f0_hz.unsqueeze(0)
        voicing_mask = voicing_mask.unsqueeze(0)

    voiced = (voicing_mask > 0.5) & (f0_hz > 0.0)
    log_f0 = torch.where(voiced, torch.log(torch.clamp(f0_hz, min=1.0)), torch.zeros_like(f0_hz))

    voiced_f = voiced.to(log_f0.dtype)
    count = voiced_f.sum(dim=-1, keepdim=True).clamp(min=1.0)
    mean = (log_f0 * voiced_f).sum(dim=-1, keepdim=True) / count
    var = (((log_f0 - mean) ** 2) * voiced_f).sum(dim=-1, keepdim=True) / count
    std = torch.sqrt(var + eps).clamp(min=0.05)

    rel_log_f0 = torch.where(voiced, (log_f0 - mean) / std, torch.zeros_like(log_f0))

    # First-order causal frame difference (zeroed if either current or previous frame is unvoiced)
    prev_rel = F.pad(rel_log_f0[:, :-1], (1, 0))
    prev_voiced = F.pad(voiced[:, :-1], (1, 0), value=False)
    delta_f0 = torch.where(voiced & prev_voiced, rel_log_f0 - prev_rel, torch.zeros_like(rel_log_f0))

    if squeeze_batch:
        return rel_log_f0.squeeze(0), delta_f0.squeeze(0)
    return rel_log_f0, delta_f0


@dataclass
class PitchCNNCache:
    """Explicit causal ring-buffer state for Module 2 streaming."""

    c1_cache: torch.Tensor  # (B, C, 2) for k=3 causal conv
    c2_cache: torch.Tensor  # (B, C, 3) for k=4 causal conv


class _CausalConvBlock(nn.Module):
    def __init__(self, channels: int, kernel_size: int) -> None:
        super().__init__()
        self.pad_len = kernel_size - 1
        self.conv = nn.Conv1d(channels, channels, kernel_size=kernel_size, padding=0)
        self.norm = nn.LayerNorm(channels)

    def forward(
        self, x: torch.Tensor, cache: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        padded = F.pad(x, (self.pad_len, 0)) if cache is None else torch.cat([cache, x], dim=-1)
        next_cache = padded[:, :, -self.pad_len :]
        out = self.conv(padded)
        out = F.silu(self.norm(out.transpose(1, 2)).transpose(1, 2))
        return x + out, next_cache


class CausalPitchVoicingCNN(nn.Module):
    """Module 2: Early-downsampled causal 50 Hz Pitch/Voicing CNN with distillation & branch dropout."""

    def __init__(
        self,
        hidden_size: int = 1024,
        channels: int = 96,
        branch_dropout: float = 0.4,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.channels = channels
        self.branch_dropout = branch_dropout

        # Early strided valid-conv downsampling: 16 kHz -> 2 kHz -> 500 Hz -> 50 Hz
        # Exact composite RF=400, stride=320 matching OmniASR identically!
        c1, c2 = max(channels // 2, 32), channels
        self.down1 = nn.Conv1d(1, c1, kernel_size=PITCH_CONV_KERNELS[0], stride=PITCH_CONV_STRIDES[0])
        self.norm1 = nn.LayerNorm(c1)
        self.down2 = nn.Conv1d(c1, c2, kernel_size=PITCH_CONV_KERNELS[1], stride=PITCH_CONV_STRIDES[1])
        self.norm2 = nn.LayerNorm(c2)
        self.down3 = nn.Conv1d(c2, channels, kernel_size=PITCH_CONV_KERNELS[2], stride=PITCH_CONV_STRIDES[2])
        self.norm3 = nn.LayerNorm(channels)

        # Strictly causal 50 Hz context blocks: (k=3 -> 2 frames) + (k=4 -> 3 frames) = -100..0 ms
        self.ctx1 = _CausalConvBlock(channels, kernel_size=3)
        self.ctx2 = _CausalConvBlock(channels, kernel_size=4)

        # Auxiliary offline distillation head predicting (rel_log_f0, delta_f0, voicing_logit)
        self.distill_head = nn.Linear(channels, 3)

        # Penultimate latent residual projection + zero-init scalar gate
        self.proj = nn.Linear(channels, hidden_size)
        nn.init.kaiming_uniform_(self.proj.weight, a=0.0)
        nn.init.zeros_(self.proj.bias)
        self.pitch_gate = nn.Parameter(torch.zeros(1))

    def init_cache(
        self, batch_size: int, device: torch.device, dtype: torch.dtype = torch.float32
    ) -> PitchCNNCache:
        return PitchCNNCache(
            c1_cache=torch.zeros(batch_size, self.channels, 2, device=device, dtype=dtype),
            c2_cache=torch.zeros(batch_size, self.channels, 3, device=device, dtype=dtype),
        )

    def extract_features(
        self,
        waveform_window: torch.Tensor,
        *,
        cache: PitchCNNCache | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, PitchCNNCache]:
        """Extract 50 Hz pitch latents & `(rel_log_f0, delta_f0, voicing_logit)` predictions.

        Args:
            waveform_window: `(B, 1, T)` where in streaming mode the caller prepends the shared
                80-sample raw audio tail (exact same `5200`-sample window fed to OmniASR's CNN!).
            cache: Optional `PitchCNNCache` for causal 50 Hz conv blocks.

        Returns:
            `(latent, pitch_preds, next_cache)`:
                - `latent`: `(B, T_enc, channels)`
                - `pitch_preds`: `(B, T_enc, 3)` = `[rel_log_f0, delta_f0, voicing_logit]`
        """
        if waveform_window.dim() == 2:
            waveform_window = waveform_window.unsqueeze(1)

        x = self.down1(waveform_window)
        x = F.silu(self.norm1(x.transpose(1, 2)).transpose(1, 2))
        x = self.down2(x)
        x = F.silu(self.norm2(x.transpose(1, 2)).transpose(1, 2))
        x = self.down3(x)
        x = F.silu(self.norm3(x.transpose(1, 2)).transpose(1, 2))

        x, next_c1 = self.ctx1(x, cache=None if cache is None else cache.c1_cache)
        x, next_c2 = self.ctx2(x, cache=None if cache is None else cache.c2_cache)

        latent = x.transpose(1, 2)  # (B, T_enc, C)
        pitch_preds = self.distill_head(latent)  # (B, T_enc, 3)
        return latent, pitch_preds, PitchCNNCache(c1_cache=next_c1, c2_cache=next_c2)

    def forward(
        self,
        hidden_states: torch.Tensor,
        waveform_window: torch.Tensor,
        *,
        cache: PitchCNNCache | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, PitchCNNCache]:
        """Inject pitch latents via zero-init residual gate with branch dropout during training."""
        latent, pitch_preds, next_cache = self.extract_features(waveform_window, cache=cache)

        delta = self.pitch_gate * torch.tanh(self.proj(latent))
        if self.training and self.branch_dropout > 0.0:
            # Per-utterance branch dropout keeps the encoder resilient when pitch is degraded/unvoiced
            keep_prob = 1.0 - self.branch_dropout
            keep_mask = (
                torch.rand(delta.shape[0], 1, 1, device=delta.device, dtype=delta.dtype) < keep_prob
            ).to(delta.dtype) / keep_prob
            delta = delta * keep_mask

        return hidden_states + delta, pitch_preds, next_cache


def compute_pitch_distillation_loss(
    pitch_preds: torch.Tensor,
    target_rel_log_f0: torch.Tensor,
    target_delta_f0: torch.Tensor,
    target_voicing: torch.Tensor,
    frame_mask: torch.Tensor | None = None,
    *,
    huber_delta: float = 1.0,
) -> torch.Tensor:
    """Compute masked Huber (rel_log_f0 + delta_f0 on voiced frames) + BCE (voicing) loss.

    Args:
        pitch_preds: `(B, T, 3)` predicted `[rel_log_f0, delta_f0, voicing_logit]`.
        target_rel_log_f0: `(B, T)` speaker-relative normalized log-F0 targets.
        target_delta_f0: `(B, T)` causal delta log-F0 targets.
        target_voicing: `(B, T)` binary voicing targets in `{0.0, 1.0}`.
        frame_mask: Optional `(B, T)` boolean/float mask for valid (non-padded) frames.
    """
    pred_f0 = pitch_preds[..., 0]
    pred_df0 = pitch_preds[..., 1]
    pred_v_logit = pitch_preds[..., 2]

    valid = (
        torch.ones_like(target_voicing, dtype=torch.bool)
        if frame_mask is None
        else frame_mask.bool()
    )
    voiced_valid = valid & (target_voicing > 0.5)

    # Voicing BCE over all valid frames
    bce_per_frame = F.binary_cross_entropy_with_logits(
        pred_v_logit, target_voicing.to(pred_v_logit.dtype), reduction="none"
    )
    valid_f = valid.to(pred_v_logit.dtype)
    voicing_loss = (bce_per_frame * valid_f).sum() / valid_f.sum().clamp(min=1.0)

    # Masked Huber loss on voiced frames only
    f0_huber = F.huber_loss(pred_f0, target_rel_log_f0.to(pred_f0.dtype), reduction="none", delta=huber_delta)
    df0_huber = F.huber_loss(pred_df0, target_delta_f0.to(pred_df0.dtype), reduction="none", delta=huber_delta)
    voiced_f = voiced_valid.to(pred_f0.dtype)
    voiced_denom = voiced_f.sum().clamp(min=1.0)
    f0_loss = ((f0_huber + 0.5 * df0_huber) * voiced_f).sum() / voiced_denom

    return f0_loss + voicing_loss
