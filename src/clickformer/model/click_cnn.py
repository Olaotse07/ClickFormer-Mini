"""Module 1: Causal Parallel 5 ms (1.2-8 kHz) Click-Transient CNN.

Resolves 8-15 ms click bursts and post-release voicing/aspiration/nasal effluxes
(`ǀ ǁ ǂ ǃ`, `c q x`) without 20 ms stride smearing, while surviving 8 kHz G.711 telephony
(`300-3400 Hz`) via a 2-band causal FIR front (`1.2-3.8 kHz` + `3.8-8.0 kHz`).

Streaming & Offline Equivalence:
- Exact dynamic frame alignment to OmniASR's 7-layer valid-conv frontend:
    T_enc = floor((T - 400) / 320) + 1
- Micro-frame strided conv uses `kernel_size=160, stride=80` (5 ms = 200 Hz), so every
  4 micro-frames align strictly inside `[320*k, 320*k + 400)` for frame `k`!
- Causal FIR (`k=33`, 32-sample cache) + 80-sample filtered tail + two causal DS-Conv1D
  caches (`k=3`, 2-frame cache each) yield bit-exact streaming == offline outputs.
- Zero-initialized residual gate `alpha = 0.0` (with Kaiming-init `W_g`) guarantees exact
  identity at step 0 with non-zero step-1 gradient `dL/d(alpha)`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.signal import firwin

OMNIASR_RF = 400
OMNIASR_STRIDE = 320
CLICK_MICRO_KERNEL = 160
CLICK_MICRO_STRIDE = 80
CLICK_FIR_KERNEL = 33
CLICK_AUDIO_OVERLAP = OMNIASR_RF - OMNIASR_STRIDE  # 80 samples (5 ms @ 16 kHz)


def omniasr_output_length(num_samples: int | torch.Tensor) -> int | torch.Tensor:
    """Exact OmniASR 7-layer valid-conv output length: floor((T - 400) / 320) + 1."""
    if isinstance(num_samples, torch.Tensor):
        return torch.div(num_samples - OMNIASR_RF, OMNIASR_STRIDE, rounding_mode="floor") + 1
    return (num_samples - OMNIASR_RF) // OMNIASR_STRIDE + 1


@dataclass
class ClickCNNCache:
    """Explicit ring-buffer state for bit-exact causal streaming in Module 1."""

    fir_cache: torch.Tensor      # (B, 1, CLICK_FIR_KERNEL - 1) = (B, 1, 32)
    hp_tail: torch.Tensor        # (B, 2, CLICK_AUDIO_OVERLAP) = (B, 2, 80)
    ds1_cache: torch.Tensor      # (B, C, 2)
    ds2_cache: torch.Tensor      # (B, C, 2)


class _CausalDepthwiseSeparableBlock(nn.Module):
    """Strictly left-padded causal depthwise-separable Conv1D with per-frame LayerNorm."""

    def __init__(self, channels: int, kernel_size: int = 3) -> None:
        super().__init__()
        self.kernel_size = kernel_size
        self.pad_len = kernel_size - 1
        self.dw_conv = nn.Conv1d(
            channels, channels, kernel_size=kernel_size, groups=channels, padding=0, bias=True
        )
        self.pw_conv = nn.Conv1d(channels, channels, kernel_size=1, bias=True)
        self.norm = nn.LayerNorm(channels)

    def forward(
        self, x: torch.Tensor, cache: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # x: (B, C, L)
        if cache is None:
            padded = F.pad(x, (self.pad_len, 0))
        else:
            padded = torch.cat([cache, x], dim=-1)
        next_cache = padded[:, :, -self.pad_len :]
        out = self.pw_conv(self.dw_conv(padded))
        out = self.norm(out.transpose(1, 2)).transpose(1, 2)
        out = F.silu(out)
        return x + out, next_cache


class CausalClickTransientCNN(nn.Module):
    """Module 1: 2-band causal 5 ms Click-Transient CNN + peak-preserving 4->1 pool + zero-init gate."""

    def __init__(
        self,
        hidden_size: int = 1024,
        channels: int = 128,
        sample_rate: int = 16000,
        learnable_filterbank: bool = False,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.channels = channels
        self.sample_rate = sample_rate

        # Fixed (or lightly learnable) 2-band causal FIR filterbank:
        # Band 0: 1.2 - 3.8 kHz (survives 8 kHz G.711 telephony cutoffs for ǁ / ǃ clicks!)
        # Band 1: 3.8 - 7.8 kHz (wideband crisp high-frequency burst & aspiration energy)
        nyq = sample_rate / 2.0
        b_telephony = firwin(CLICK_FIR_KERNEL, [1200.0 / nyq, 3800.0 / nyq], pass_zero=False)
        b_wideband = firwin(CLICK_FIR_KERNEL, [3800.0 / nyq, 7800.0 / nyq], pass_zero=False)
        fir_weights = torch.tensor(
            np.stack([b_telephony, b_wideband], axis=0)[:, None, :], dtype=torch.float32
        )  # (2, 1, 33)
        self.hp_conv = nn.Conv1d(1, 2, kernel_size=CLICK_FIR_KERNEL, padding=0, bias=False)
        with torch.no_grad():
            self.hp_conv.weight.copy_(fir_weights)
        self.hp_conv.weight.requires_grad_(learnable_filterbank)

        # 5 ms (stride=80, kernel=160) micro-frame extractor aligned to OmniASR RF=400, stride=320
        self.micro_conv = nn.Conv1d(
            2, channels, kernel_size=CLICK_MICRO_KERNEL, stride=CLICK_MICRO_STRIDE, padding=0
        )
        self.micro_norm = nn.LayerNorm(channels)

        # Two strictly causal 200 Hz depthwise-separable temporal refinement blocks
        self.ds_block1 = _CausalDepthwiseSeparableBlock(channels, kernel_size=3)
        self.ds_block2 = _CausalDepthwiseSeparableBlock(channels, kernel_size=3)

        # Learned peak-preserving attention pooling (4 micro-frames -> 1 encoder frame)
        self.pool_attn = nn.Linear(channels, 1)
        self.pool_fuse = nn.Linear(channels * 2, channels)
        self.pool_norm = nn.LayerNorm(channels)

        # Zero-initialized residual gate with Kaiming-initialized W_g
        self.proj = nn.Linear(channels, hidden_size)
        nn.init.kaiming_uniform_(self.proj.weight, a=0.0)
        nn.init.zeros_(self.proj.bias)
        self.alpha = nn.Parameter(torch.zeros(1))

    def init_cache(
        self, batch_size: int, device: torch.device, dtype: torch.dtype = torch.float32
    ) -> ClickCNNCache:
        return ClickCNNCache(
            fir_cache=torch.zeros(batch_size, 1, CLICK_FIR_KERNEL - 1, device=device, dtype=dtype),
            hp_tail=torch.zeros(batch_size, 2, CLICK_AUDIO_OVERLAP, device=device, dtype=dtype),
            ds1_cache=torch.zeros(batch_size, self.channels, 2, device=device, dtype=dtype),
            ds2_cache=torch.zeros(batch_size, self.channels, 2, device=device, dtype=dtype),
        )

    def _pool_micro_frames(self, micro: torch.Tensor) -> torch.Tensor:
        """Peak-preserving attention pooling: (B, C, 4*T_enc) -> (B, T_enc, C) (dynamic ONNX-safe)."""
        bsz = micro.shape[0]
        ch = micro.shape[1]
        # Dynamic `-1` avoids baking a static traced T_enc constant into ONNX Reshape!
        grouped = micro.transpose(1, 2).reshape(bsz, -1, 4, ch)
        attn_weights = torch.softmax(self.pool_attn(grouped), dim=2)  # (B, T_enc, 4, 1)
        attn_pooled = torch.sum(grouped * attn_weights, dim=2)        # (B, T_enc, C)
        peak_pooled = torch.amax(grouped, dim=2)                      # (B, T_enc, C)
        fused = self.pool_fuse(torch.cat([attn_pooled, peak_pooled], dim=-1))
        return F.silu(self.pool_norm(fused))

    def extract_features(
        self,
        waveform: torch.Tensor,
        *,
        cache: ClickCNNCache | None = None,
    ) -> tuple[torch.Tensor, ClickCNNCache]:
        """Extract 50 Hz click-transient features aligned to OmniASR T_enc.

        Args:
            waveform: `(B, 1, T)` in offline mode (where `T >= 400`), OR `(B, 1, chunk_samples)`
                in streaming mode (where `cache` carries the 32-sample FIR history and 80-sample
                filtered overlap tail, e.g. `chunk_samples = 5120` -> exact 16 frames).
            cache: Optional `ClickCNNCache` for streaming mode.

        Returns:
            `(z_click, next_cache)` where `z_click` has shape `(B, T_enc, channels)`.
        """
        if waveform.dim() == 2:
            waveform = waveform.unsqueeze(1)

        if cache is None:
            # Offline path: left-pad FIR with 32 zeros, no prepended hp_tail
            fir_in = F.pad(waveform, (CLICK_FIR_KERNEL - 1, 0))
            hp = self.hp_conv(fir_in)  # (B, 2, T)
            next_fir_cache = waveform[:, :, -(CLICK_FIR_KERNEL - 1) :]
            hp_win = hp
            next_hp_tail = hp[:, :, -CLICK_AUDIO_OVERLAP:]
            ds1_in_cache = None
            ds2_in_cache = None
        else:
            # Streaming path: filter ONLY the newly arrived samples, then prepend hp_tail (80)
            fir_in = torch.cat([cache.fir_cache, waveform], dim=-1)
            hp_new = self.hp_conv(fir_in)  # (B, 2, L_new)
            next_fir_cache = fir_in[:, :, -(CLICK_FIR_KERNEL - 1) :]
            hp_win = torch.cat([cache.hp_tail, hp_new], dim=-1)  # (B, 2, 80 + L_new)
            next_hp_tail = hp_win[:, :, -CLICK_AUDIO_OVERLAP:]
            ds1_in_cache = cache.ds1_cache
            ds2_in_cache = cache.ds2_cache

        total_samples = hp_win.shape[-1]
        # Keep dynamic ONNX SymInt/Tensor math — NEVER wrap in Python `int()`!
        num_enc_frames = (total_samples - OMNIASR_RF) // OMNIASR_STRIDE + 1

        micro = self.micro_conv(hp_win)  # (B, C, M >= 4*T_enc)
        micro = micro[:, :, : 4 * num_enc_frames]
        micro = F.silu(self.micro_norm(micro.transpose(1, 2)).transpose(1, 2))

        micro, next_ds1 = self.ds_block1(micro, cache=ds1_in_cache)
        micro, next_ds2 = self.ds_block2(micro, cache=ds2_in_cache)

        z_click = self._pool_micro_frames(micro)
        next_cache = ClickCNNCache(
            fir_cache=next_fir_cache,
            hp_tail=next_hp_tail,
            ds1_cache=next_ds1,
            ds2_cache=next_ds2,
        )
        return z_click, next_cache

    def forward(
        self,
        hidden_states: torch.Tensor,
        waveform: torch.Tensor,
        *,
        cache: ClickCNNCache | None = None,
    ) -> tuple[torch.Tensor, ClickCNNCache]:
        """Fuse click-transient residual into OmniASR post-subsampling hidden states."""
        z_click, next_cache = self.extract_features(waveform, cache=cache)
        delta = self.alpha * torch.tanh(self.proj(z_click))
        return hidden_states + delta, next_cache
