"""ClickFormer-Mini: Dual-Mode (Cache-Aware Live Streaming + Full-Context Offline) SA-Native ASR.

Pure PyTorch implementation of the OmniASR-300M backbone grafted with all 4 Southern Africa-native
modules and 2024-2026 streaming SSL upgrades (runs identically on Intel macOS torch 2.2.2 and
Linux CUDA torch 2.6+ without `transformers` version friction!):

- Causal EMA waveform normalization clamped at `sigma_floor` (bit-exact streaming == offline).
- OmniASR 7-layer valid-conv CNN with native per-frame channel-only `LayerNorm` (80-sample raw
  tail gives bit-exact 16-frame streaming chunks with zero per-layer CNN caches).
- Module 1: Causal 5 ms 2-band (1.2-8 kHz) Click-Transient CNN fused BEFORE SpecAugment.
- Module 2: Causal 50 Hz Distilled Pitch/Voicing CNN fused BEFORE SpecAugment.
- Weight-aligned causal `k=65` Positional Conv (`W_pretrained[:, :, :65]`, 64-frame ring buffer).
- 24-layer Pre-LN Transformer with dynamic chunk-causal masks (`[320, 560, 1120 ms, full]`),
  Attention Sinks (`4-8` pinned frames + `128`-frame sliding left KV cache, XLSR-Transducer 2025),
  and `layerdrop = 0.1` tightly coupled to Module 3 Soft-MoE skip guards.
- Module 3: Fused 2-MatMul 50 Hz Low-Rank Soft-MoE on top layers (`16..23`) + live 50 Hz regime
  telemetry output.
- Module 4: Protected 2,048 Click-Atomic SA Vocab + Auxiliary CTC + Factored Additive TDT +
  In-Place Mode-Consistency Regularization (`MCR-TDT`).
"""

from __future__ import annotations

import random
from collections.abc import Mapping
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from clickformer.model.click_cnn import (
    OMNIASR_RF,
    OMNIASR_STRIDE,
    CausalClickTransientCNN,
    ClickCNNCache,
    omniasr_output_length,
)
from clickformer.model.pitch_branch import CausalPitchVoicingCNN, PitchCNNCache
from clickformer.model.soft_moe import FusedLowRankSoftMoE
from clickformer.model.switch_core import apply_latent_cutmix
from clickformer.model.tdt_head import DEFAULT_TDT_DURATIONS, HybridCTCTDTHead
from clickformer.tokenizer.build_sa_vocab import BLANK_ID

AUDIO_TAIL_SAMPLES = OMNIASR_RF - OMNIASR_STRIDE  # 80 samples (5 ms @ 16 kHz)
EMA_BLOCK_SAMPLES = OMNIASR_STRIDE                # 320 samples (20 ms @ 16 kHz)


@dataclass
class ClickFormerConfig:
    """Architecture configuration (defaults match live `hf-audio/omniasr-ctc-300m-v2`)."""

    # Base OmniASR-300M backbone params
    conv_dim: tuple[int, ...] = (512, 512, 512, 512, 512, 512, 512)
    conv_kernel: tuple[int, ...] = (10, 3, 3, 3, 3, 2, 2)
    conv_stride: tuple[int, ...] = (5, 2, 2, 2, 2, 2, 2)
    conv_bias: bool = True
    hidden_size: int = 1024
    num_hidden_layers: int = 24
    num_attention_heads: int = 16
    intermediate_size: int = 4096
    hidden_dropout: float = 0.1
    attention_dropout: float = 0.0
    activation_dropout: float = 0.1
    layer_norm_eps: float = 1e-5
    layerdrop: float = 0.1

    # Dual-mode streaming upgrades
    causal_pos_conv_kernel: int = 65
    num_conv_pos_embedding_groups: int = 16
    attention_sink_frames: int = 4
    left_context_frames: int = 128
    ema_alpha: float = 0.05
    ema_sigma_floor: float = 0.015

    # Module 1: Causal 5 ms Click-Transient CNN
    click_cnn_channels: int = 128
    # Module 2: Causal 50 Hz Pitch / Voicing CNN
    pitch_cnn_channels: int = 96
    pitch_branch_dropout: float = 0.4
    # Module 3: 50 Hz Fused Soft-MoE
    soft_moe_layers: tuple[int, ...] = (16, 17, 18, 19, 20, 21, 22, 23)
    soft_moe_num_experts: int = 4
    soft_moe_rank: int = 32
    soft_moe_tau: float = 1.0
    # SWITCH-CORE: 13-lang 50 Hz Frame-LAL + CAMEL Joiner bias + CS-Predictor Reset/Attenuation
    num_languages: int = 13
    use_camel_lang_bias: bool = True
    predictor_reset_prob: float = 0.15
    predictor_scale_min: float = 0.35
    # Zero-param Shared Intermediate CTC (`InterCTC`, PhoneticXEUS 2026) at mid Transformer layer
    # Training-only regularizer (reuses `ctc_head` weights -> 0 extra params, stripped from ONNX!)
    inter_ctc_layer: int | None = 12
    # Module 4: 2,048 SA Vocab + Hybrid CTC-TDT
    vocab_size: int = 2048
    tdt_predictor_embed_dim: int = 384
    tdt_predictor_hidden_dim: int = 384
    tdt_predictor_layers: int = 2
    tdt_joiner_dim: int = 512
    tdt_durations: tuple[int, ...] = DEFAULT_TDT_DURATIONS
    blank_id: int = BLANK_ID

    # Explicit SpecAugment (applied AFTER Modules 1 & 2 fuse!)
    mask_time_prob: float = 0.05
    mask_time_length: int = 10
    mask_feature_prob: float = 0.05
    mask_feature_length: int = 32
    gradient_checkpointing: bool = False

    @classmethod
    def tiny_for_tests(cls, vocab_size: int = 128) -> ClickFormerConfig:
        """Fast lightweight config preserving every exact conv stride/RF & streaming invariant."""
        return cls(
            conv_dim=(32, 32, 32, 32, 32, 32, 32),
            hidden_size=64,
            num_hidden_layers=4,
            num_attention_heads=4,
            intermediate_size=128,
            hidden_dropout=0.0,
            attention_dropout=0.0,
            activation_dropout=0.0,
            layerdrop=0.0,
            causal_pos_conv_kernel=17,
            num_conv_pos_embedding_groups=4,
            attention_sink_frames=4,
            left_context_frames=16,
            click_cnn_channels=32,
            pitch_cnn_channels=32,
            pitch_branch_dropout=0.0,
            soft_moe_layers=(2, 3),
            soft_moe_num_experts=4,
            soft_moe_rank=8,
            num_languages=13,
            use_camel_lang_bias=True,
            predictor_reset_prob=0.0,
            predictor_scale_min=1.0,
            inter_ctc_layer=2,
            vocab_size=vocab_size,
            tdt_predictor_embed_dim=32,
            tdt_predictor_hidden_dim=32,
            tdt_predictor_layers=2,
            tdt_joiner_dim=48,
            mask_time_prob=0.0,
            mask_feature_prob=0.0,
        )


class CausalEMANormalizer(nn.Module):
    """Causal 20 ms-block EMA waveform normalizer with noise-floor clamping.

    Vectorized via lower-triangular exponential decay matrix so offline and streaming
    (320 ms chunk-by-chunk) produce bit-identical normalized waveforms with zero silence blowup.
    """

    def __init__(
        self,
        alpha: float = 0.05,
        sigma_floor: float = 0.015,
        block_samples: int = EMA_BLOCK_SAMPLES,
        eps: float = 1e-5,
    ) -> None:
        super().__init__()
        self.alpha = float(alpha)
        self.beta = 1.0 - self.alpha
        self.sigma_floor = float(sigma_floor)
        self.block_samples = int(block_samples)
        self.eps = float(eps)

    def init_state(
        self, batch_size: int, device: torch.device, dtype: torch.dtype = torch.float32
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ema_mean = torch.zeros(batch_size, 1, device=device, dtype=dtype)
        ema_sq = torch.zeros(batch_size, 1, device=device, dtype=dtype)
        ema_step = torch.zeros(batch_size, 1, device=device, dtype=dtype)
        return ema_mean, ema_sq, ema_step

    def forward(
        self,
        waveform: torch.Tensor,
        state: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """Normalize `(B, 1, T)` waveform causally in `block_samples`-sized blocks."""
        if waveform.dim() == 2:
            waveform = waveform.unsqueeze(1)
        bsz, _, total_len = waveform.shape
        device, dtype = waveform.device, waveform.dtype

        if state is None:
            ema_mean, ema_sq, ema_step = self.init_state(bsz, device, dtype)
        else:
            ema_mean, ema_sq, ema_step = state

        bsize = self.block_samples
        # Pad right dynamically to a multiple of `bsize` so arbitrary-length offline ONNX inputs
        # work with zero Python branches (pad_right == 0 for all multiples of 320 like 5120/16000!).
        pad_right = (bsize - (total_len % bsize)) % bsize
        padded = F.pad(waveform, (0, pad_right))
        n_blocks = padded.shape[-1] // bsize

        blocks = padded[:, 0, :].reshape(bsz, n_blocks, bsize)  # (B, K, 320)
        blk_mean = blocks.mean(dim=-1)          # (B, K)
        blk_sq = (blocks * blocks).mean(dim=-1) # (B, K)

        # Lower-triangular Toeplitz decay matrix M[i, j] = alpha * beta^(i - j) for i >= j
        idx = torch.arange(n_blocks, device=device, dtype=dtype)
        diff = idx.unsqueeze(1) - idx.unsqueeze(0)  # (K, K)
        tril = diff >= 0
        decay_mat = torch.where(
            tril,
            self.alpha * (self.beta ** diff.clamp(min=0.0)),
            torch.zeros_like(diff),
        )  # (K, K)
        init_pow = (self.beta ** (idx + 1.0)).unsqueeze(0)  # (1, K)

        m_seq = ema_mean * init_pow + torch.matmul(blk_mean, decay_mat.transpose(0, 1))
        s_seq = ema_sq * init_pow + torch.matmul(blk_sq, decay_mat.transpose(0, 1))

        steps = ema_step + idx.unsqueeze(0) + 1.0  # (B, K)
        bias_corr = (1.0 - (self.beta ** steps)).clamp(min=1e-6)
        mean_hat = m_seq / bias_corr
        sq_hat = s_seq / bias_corr
        var_hat = (sq_hat - mean_hat * mean_hat).clamp(min=0.0)
        std_hat = torch.sqrt(var_hat + self.eps).clamp(min=self.sigma_floor)

        norm_blocks = (blocks - mean_hat.unsqueeze(-1)) / std_hat.unsqueeze(-1)
        out = norm_blocks.reshape(bsz, 1, -1)[:, :, :total_len]

        ema_mean = m_seq[:, -1:]
        ema_sq = s_seq[:, -1:]
        ema_step = steps[:, -1:]
        return out, (ema_mean, ema_sq, ema_step)


class OmniASRLayerNormConvLayer(nn.Module):
    """Exact replica of `transformers` `OmniASRLayerNormConvLayer` (per-frame channel LayerNorm)."""

    def __init__(self, in_dim: int, out_dim: int, kernel_size: int, stride: int, bias: bool) -> None:
        super().__init__()
        self.conv = nn.Conv1d(in_dim, out_dim, kernel_size=kernel_size, stride=stride, bias=bias)
        self.layer_norm = nn.LayerNorm(out_dim, elementwise_affine=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        x = self.layer_norm(x.transpose(-2, -1)).transpose(-2, -1)
        return F.gelu(x)


class OmniASRSubsamplingConv1D(nn.Module):
    """Exact replica of `OmniASREncoderSubsamplingConv1D` (RF=400, stride=320, streaming-safe)."""

    def __init__(self, config: ClickFormerConfig) -> None:
        super().__init__()
        layers = []
        for i, (out_d, k, s) in enumerate(
            zip(config.conv_dim, config.conv_kernel, config.conv_stride, strict=True)
        ):
            in_d = 1 if i == 0 else config.conv_dim[i - 1]
            layers.append(OmniASRLayerNormConvLayer(in_d, out_d, k, s, config.conv_bias))
        self.conv_layers = nn.ModuleList(layers)
        self.layer_norm = nn.LayerNorm(config.conv_dim[-1], eps=config.layer_norm_eps)
        self.projection = nn.Linear(config.conv_dim[-1], config.hidden_size)

    def forward(self, input_values: torch.Tensor) -> torch.Tensor:
        x = input_values
        for layer in self.conv_layers:
            x = layer(x)
        x = x.transpose(1, 2)
        return self.projection(self.layer_norm(x))


class CausalPositionalConvEmbedding(nn.Module):
    """Weight-aligned causal Positional Conv (`k = 65` from pretrained `W[:, :, 0:65]`)."""

    def __init__(self, hidden_size: int, kernel_size: int = 65, groups: int = 16) -> None:
        super().__init__()
        self.kernel_size = kernel_size
        self.pad_len = kernel_size - 1
        self.conv = nn.Conv1d(
            hidden_size, hidden_size, kernel_size=kernel_size, padding=0, groups=groups, bias=True
        )

    def load_from_bidirectional_weights(
        self, weight_bidir: torch.Tensor, bias_bidir: torch.Tensor | None = None
    ) -> None:
        """Truncate pretrained symmetric `k=128` weights to causal `0:65` without shifting center tap `t`."""
        with torch.no_grad():
            if weight_bidir.shape[-1] < self.kernel_size:
                raise ValueError(
                    f"Source pos_conv kernel {weight_bidir.shape[-1]} < target {self.kernel_size}"
                )
            self.conv.weight.copy_(weight_bidir[:, :, : self.kernel_size].to(self.conv.weight.dtype))
            if bias_bidir is not None and self.conv.bias is not None:
                self.conv.bias.copy_(bias_bidir.to(self.conv.bias.dtype))

    def forward(
        self, hidden_states: torch.Tensor, cache: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # hidden_states: (B, T, D)
        x = hidden_states.transpose(1, 2)
        padded = F.pad(x, (self.pad_len, 0)) if cache is None else torch.cat([cache, x], dim=-1)
        next_cache = padded[:, :, -self.pad_len :]
        pos = F.gelu(self.conv(padded)).transpose(1, 2)
        return hidden_states + pos, next_cache


def build_chunk_causal_attention_mask(
    seq_len: int,
    chunk_size: int | None,
    *,
    sink_frames: int = 4,
    left_context_frames: int = 128,
    padding_mask: torch.Tensor | None = None,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Build additive attention mask `(B or 1, 1, T, T)` for dual-mode training/eval.

    When `chunk_size is None`: full bidirectional offline attention (respecting `padding_mask`).
    When `chunk_size > 0`: each frame `q` in chunk `c = q // chunk_size` attends to:
      - current chunk `[c*C, (c+1)*C)`
      - bounded sliding left window `[max(0, c*C - L), c*C)`
      - permanent Attention Sinks `[0, min(S, c*C))`
    Matches the stateful streaming KV-cache update rule bit-for-bit!
    """
    dev = device or (padding_mask.device if padding_mask is not None else torch.device("cpu"))
    if chunk_size is None:
        allow = torch.ones((seq_len, seq_len), dtype=torch.bool, device=dev)
    else:
        q_idx = torch.arange(seq_len, device=dev).unsqueeze(1)  # (T, 1)
        k_idx = torch.arange(seq_len, device=dev).unsqueeze(0)  # (1, T)
        chunk_start = (q_idx // chunk_size) * chunk_size
        chunk_end = chunk_start + chunk_size

        in_chunk = (k_idx >= chunk_start) & (k_idx < chunk_end)
        in_left = (k_idx >= (chunk_start - left_context_frames)) & (k_idx < chunk_start)
        in_sinks = (k_idx < sink_frames) & (k_idx < chunk_start)
        allow = in_chunk | in_left | in_sinks

    allow_4d = allow.unsqueeze(0).unsqueeze(0)  # (1, 1, T, T)
    if padding_mask is not None:
        key_valid = padding_mask.bool().unsqueeze(1).unsqueeze(2)  # (B, 1, 1, T)
        allow_4d = allow_4d & key_valid

    neg = torch.finfo(dtype).min if dtype.is_floating_point else -1e9
    return torch.where(allow_4d, torch.zeros((), device=dev, dtype=dtype), torch.tensor(neg, device=dev, dtype=dtype))


class DualModeAttention(nn.Module):
    """Multi-head self-attention supporting both offline masks and fixed-shape Attention-Sink KV cache."""

    def __init__(self, config: ClickFormerConfig) -> None:
        super().__init__()
        self.embed_dim = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = self.embed_dim // self.num_heads
        self.scaling = self.head_dim ** -0.5
        self.dropout = config.attention_dropout
        self.sink_frames = config.attention_sink_frames
        self.left_context_frames = config.left_context_frames

        self.q_proj = nn.Linear(self.embed_dim, self.embed_dim, bias=True)
        self.k_proj = nn.Linear(self.embed_dim, self.embed_dim, bias=True)
        self.v_proj = nn.Linear(self.embed_dim, self.embed_dim, bias=True)
        self.out_proj = nn.Linear(self.embed_dim, self.embed_dim, bias=True)

    def forward(
        self,
        hidden_states: torch.Tensor,
        *,
        attention_mask: torch.Tensor | None = None,
        k_cache: torch.Tensor | None = None,
        v_cache: torch.Tensor | None = None,
        cache_mask: torch.Tensor | None = None,
        is_first_chunk: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        bsz, seq_len, _ = hidden_states.shape
        q = self.q_proj(hidden_states).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k_new = self.k_proj(hidden_states).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v_new = self.v_proj(hidden_states).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        if k_cache is None or v_cache is None or cache_mask is None:
            # Offline or chunk-causal training pass
            attn_weights = torch.matmul(q, k_new.transpose(2, 3)) * self.scaling
            if attention_mask is not None:
                attn_weights = attn_weights + attention_mask
            attn_probs = F.softmax(attn_weights, dim=-1)
            attn_probs = F.dropout(attn_probs, p=self.dropout, training=self.training)
            out = torch.matmul(attn_probs, v_new).transpose(1, 2).contiguous().view(bsz, seq_len, self.embed_dim)
            return self.out_proj(out), None, None, None

        # Streaming pass with fixed-shape Attention Sinks (`S`) + sliding left window (`L`)!
        s_len = self.sink_frames
        l_len = self.left_context_frames
        k_all = torch.cat([k_cache, k_new], dim=2)  # (B, H, S + L + C, d_h)
        v_all = torch.cat([v_cache, v_new], dim=2)

        new_mask = torch.ones((bsz, seq_len), device=hidden_states.device, dtype=cache_mask.dtype)
        full_mask = torch.cat([cache_mask, new_mask], dim=1)  # (B, S + L + C)
        neg = torch.finfo(hidden_states.dtype).min
        add_mask = torch.where(
            full_mask > 0.5,
            torch.zeros((), device=hidden_states.device, dtype=hidden_states.dtype),
            torch.tensor(neg, device=hidden_states.device, dtype=hidden_states.dtype),
        ).unsqueeze(1).unsqueeze(2)  # (B, 1, 1, S + L + C)

        attn_weights = torch.matmul(q, k_all.transpose(2, 3)) * self.scaling + add_mask
        attn_probs = F.softmax(attn_weights, dim=-1)
        out = torch.matmul(attn_probs, v_all).transpose(1, 2).contiguous().view(bsz, seq_len, self.embed_dim)

        # Zero-branch ONNX-friendly Attention-Sink + Sliding-Left KV cache update:
        # On chunk 0 (`is_first_chunk == True`), pin frames `0..S-1` into slots `0..S-1` and mask
        # their copies inside the sliding region so zero keys are ever double-counted!
        first_flag = (
            (cache_mask[:, :1].sum() < 0.5) if is_first_chunk is None else is_first_chunk.bool()
        )
        first_4d = first_flag.view(1, 1, 1, 1)
        first_2d = first_flag.view(1, 1)

        sinks_k = torch.where(first_4d, k_new[:, :, :s_len, :], k_cache[:, :, :s_len, :])
        sinks_v = torch.where(first_4d, v_new[:, :, :s_len, :], v_cache[:, :, :s_len, :])
        sinks_m = torch.ones((bsz, s_len), device=hidden_states.device, dtype=cache_mask.dtype)

        # Sliding window update
        slide_k = torch.cat([k_cache[:, :, s_len:, :], k_new], dim=2)[:, :, -l_len:, :]
        slide_v = torch.cat([v_cache[:, :, s_len:, :], v_new], dim=2)[:, :, -l_len:, :]

        chunk_pos = torch.arange(seq_len, device=hidden_states.device).unsqueeze(0)
        new_slide_m = torch.where(
            first_2d & (chunk_pos < s_len),
            torch.zeros((bsz, seq_len), device=hidden_states.device, dtype=cache_mask.dtype),
            new_mask,
        )
        slide_m = torch.cat([cache_mask[:, s_len:], new_slide_m], dim=1)[:, -l_len:]

        next_k_cache = torch.cat([sinks_k, slide_k], dim=2)
        next_v_cache = torch.cat([sinks_v, slide_v], dim=2)
        next_cache_mask = torch.cat([sinks_m, slide_m], dim=1)
        return self.out_proj(out), next_k_cache, next_v_cache, next_cache_mask


class OmniASRFeedForward(nn.Module):
    def __init__(self, config: ClickFormerConfig) -> None:
        super().__init__()
        self.intermediate_dense = nn.Linear(config.hidden_size, config.intermediate_size)
        self.intermediate_dropout = nn.Dropout(config.activation_dropout)
        self.output_dense = nn.Linear(config.intermediate_size, config.hidden_size)
        self.output_dropout = nn.Dropout(config.hidden_dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.intermediate_dropout(F.gelu(self.intermediate_dense(x)))
        return self.output_dropout(self.output_dense(x))


class ClickFormerEncoderLayer(nn.Module):
    """Pre-LN OmniASR encoder layer with optional tightly-coupled Module 3 Soft-MoE."""

    def __init__(self, config: ClickFormerConfig, *, has_soft_moe: bool = False) -> None:
        super().__init__()
        self.layer_norm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.attention = DualModeAttention(config)
        self.dropout = nn.Dropout(config.hidden_dropout)
        self.final_layer_norm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.feed_forward = OmniASRFeedForward(config)
        self.soft_moe = (
            FusedLowRankSoftMoE(
                hidden_size=config.hidden_size,
                num_experts=config.soft_moe_num_experts,
                rank=config.soft_moe_rank,
                tau=config.soft_moe_tau,
            )
            if has_soft_moe
            else None
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        *,
        attention_mask: torch.Tensor | None = None,
        k_cache: torch.Tensor | None = None,
        v_cache: torch.Tensor | None = None,
        cache_mask: torch.Tensor | None = None,
        is_first_chunk: torch.Tensor | None = None,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
    ]:
        residual = hidden_states
        normed = self.layer_norm(hidden_states)
        attn_out, next_k, next_v, next_m = self.attention(
            normed,
            attention_mask=attention_mask,
            k_cache=k_cache,
            v_cache=v_cache,
            cache_mask=cache_mask,
            is_first_chunk=is_first_chunk,
        )
        hidden_states = residual + self.dropout(attn_out)

        ffn_residual = hidden_states
        ffn_out = self.feed_forward(self.final_layer_norm(hidden_states))
        hidden_states = ffn_residual + self.dropout(ffn_out)

        gates = None
        router_logits = None
        if self.soft_moe is not None:
            hidden_states, gates, router_logits = self.soft_moe(hidden_states)

        return hidden_states, next_k, next_v, next_m, gates, router_logits


@dataclass
class StreamingEncoderState:
    """Complete explicit state for stateful 320 ms live streaming ONNX/PyTorch execution."""

    audio_tail: torch.Tensor         # (B, 1, 80) normalized raw audio overlap tail
    ema_mean: torch.Tensor           # (B, 1)
    ema_sq: torch.Tensor             # (B, 1)
    ema_step: torch.Tensor           # (B, 1)
    click_cache: ClickCNNCache
    pitch_cache: PitchCNNCache
    pos_conv_cache: torch.Tensor     # (B, D, causal_pos_conv_kernel - 1)
    k_caches: torch.Tensor           # (num_layers, B, H, S + L, d_h)
    v_caches: torch.Tensor           # (num_layers, B, H, S + L, d_h)
    cache_mask: torch.Tensor         # (B, S + L)
    is_first_chunk: torch.Tensor     # () bool scalar


class ClickFormerMini(nn.Module):
    """Full dual-mode (streaming + offline) ClickFormer-Mini architecture with all 4 SA modules."""

    def __init__(self, config: ClickFormerConfig) -> None:
        super().__init__()
        self.config = config
        self.ema_norm = CausalEMANormalizer(
            alpha=config.ema_alpha,
            sigma_floor=config.ema_sigma_floor,
        )
        self.subsampling = OmniASRSubsamplingConv1D(config)
        self.click_cnn = CausalClickTransientCNN(
            hidden_size=config.hidden_size,
            channels=config.click_cnn_channels,
        )
        self.pitch_cnn = CausalPitchVoicingCNN(
            hidden_size=config.hidden_size,
            channels=config.pitch_cnn_channels,
            branch_dropout=config.pitch_branch_dropout,
        )
        self.encode_positions = CausalPositionalConvEmbedding(
            hidden_size=config.hidden_size,
            kernel_size=config.causal_pos_conv_kernel,
            groups=config.num_conv_pos_embedding_groups,
        )
        moe_set = set(config.soft_moe_layers)
        self.layers = nn.ModuleList(
            [
                ClickFormerEncoderLayer(config, has_soft_moe=(i in moe_set))
                for i in range(config.num_hidden_layers)
            ]
        )
        self.layer_norm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.final_dropout = nn.Dropout(config.hidden_dropout)

        # SWITCH-CORE: Lightweight 13-language 50 Hz Frame-LAL head (1024 -> 13 = 0.013M params)
        self.lang_head = nn.Linear(config.hidden_size, config.num_languages)

        # Module 4: Auxiliary 2,048 CTC head + Lightweight Morpheme TDT Predictor & Factored Joiner
        self.heads = HybridCTCTDTHead(
            encoder_dim=config.hidden_size,
            vocab_size=config.vocab_size,
            predictor_embed_dim=config.tdt_predictor_embed_dim,
            predictor_hidden_dim=config.tdt_predictor_hidden_dim,
            predictor_layers=config.tdt_predictor_layers,
            joiner_dim=config.tdt_joiner_dim,
            durations=config.tdt_durations,
            blank_id=config.blank_id,
            num_regimes=config.soft_moe_num_experts,
        )

    def _apply_spec_augment(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Apply simple time & feature masking AFTER Modules 1 & 2 fuse (prevents shortcut leaks)."""
        if not self.training:
            return hidden_states
        bsz, seq_len, dim = hidden_states.shape
        out = hidden_states

        if self.config.mask_time_prob > 0.0 and seq_len > self.config.mask_time_length:
            out = out.clone()
            num_masks = max(1, int(self.config.mask_time_prob * seq_len / self.config.mask_time_length))
            for b in range(bsz):
                for _ in range(num_masks):
                    start = int(torch.randint(0, seq_len - self.config.mask_time_length + 1, ()).item())
                    out[b, start : start + self.config.mask_time_length, :] = 0.0

        if self.config.mask_feature_prob > 0.0 and dim > self.config.mask_feature_length:
            if out is hidden_states:
                out = out.clone()
            num_f = max(1, int(self.config.mask_feature_prob * dim / self.config.mask_feature_length))
            for b in range(bsz):
                for _ in range(num_f):
                    start = int(torch.randint(0, dim - self.config.mask_feature_length + 1, ()).item())
                    out[b, :, start : start + self.config.mask_feature_length] = 0.0
        return out

    def init_streaming_state(
        self,
        batch_size: int = 1,
        *,
        device: torch.device | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> StreamingEncoderState:
        dev = device or next(self.parameters()).device
        ema_m, ema_s, ema_step = self.ema_norm.init_state(batch_size, dev, dtype)
        cache_len = self.config.attention_sink_frames + self.config.left_context_frames
        head_dim = self.config.hidden_size // self.config.num_attention_heads
        return StreamingEncoderState(
            audio_tail=torch.zeros(batch_size, 1, AUDIO_TAIL_SAMPLES, device=dev, dtype=dtype),
            ema_mean=ema_m,
            ema_sq=ema_s,
            ema_step=ema_step,
            click_cache=self.click_cnn.init_cache(batch_size, dev, dtype),
            pitch_cache=self.pitch_cnn.init_cache(batch_size, dev, dtype),
            pos_conv_cache=torch.zeros(
                batch_size, self.config.hidden_size, self.config.causal_pos_conv_kernel - 1, device=dev, dtype=dtype
            ),
            k_caches=torch.zeros(
                self.config.num_hidden_layers,
                batch_size,
                self.config.num_attention_heads,
                cache_len,
                head_dim,
                device=dev,
                dtype=dtype,
            ),
            v_caches=torch.zeros(
                self.config.num_hidden_layers,
                batch_size,
                self.config.num_attention_heads,
                cache_len,
                head_dim,
                device=dev,
                dtype=dtype,
            ),
            cache_mask=torch.zeros(batch_size, cache_len, device=dev, dtype=dtype),
            is_first_chunk=torch.tensor(True, device=dev, dtype=torch.bool),
        )

    def extract_acoustic_features(
        self,
        waveform: torch.Tensor,
        *,
        input_lengths: torch.Tensor | None = None,
        normalize_waveform: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Stage A: Causal EMA norm + OmniASR 7-layer CNN + Modules 1 & 2 (pre-Transformer 50 Hz)."""
        if waveform.dim() == 2:
            waveform = waveform.unsqueeze(1)

        if normalize_waveform:
            norm_wav, _ = self.ema_norm(waveform)
        else:
            norm_wav = waveform

        hidden = self.subsampling(norm_wav)  # (B, T_enc, D)
        seq_len = hidden.shape[1]

        # Fuse Modules 1 & 2 right after subsampling projection and BEFORE SpecAugment!
        hidden, _ = self.click_cnn(hidden, norm_wav)
        hidden, pitch_preds, _ = self.pitch_cnn(hidden, norm_wav)

        output_mask: torch.Tensor | None = None
        output_lengths: torch.Tensor | None = None
        if input_lengths is not None:
            output_lengths = omniasr_output_length(input_lengths).clamp(min=1, max=seq_len)
            output_mask = (
                torch.arange(seq_len, device=hidden.device).unsqueeze(0) < output_lengths.unsqueeze(1)
            )
            hidden = hidden.masked_fill(~output_mask.unsqueeze(-1), 0.0)
        return hidden, pitch_preds, output_lengths, output_mask

    def encode_from_features(
        self,
        hidden: torch.Tensor,
        *,
        output_lengths: torch.Tensor | None = None,
        output_mask: torch.Tensor | None = None,
        chunk_size_frames: int | None = None,
    ) -> dict[str, object]:
        """Stage B: SpecAugment + Causal PosConv + 24 Transformer/Soft-MoE layers + Frame-LAL + Heads."""
        seq_len = hidden.shape[1]
        if output_mask is None and output_lengths is not None:
            output_mask = (
                torch.arange(seq_len, device=hidden.device).unsqueeze(0) < output_lengths.unsqueeze(1)
            )
        if output_mask is not None:
            hidden = hidden.masked_fill(~output_mask.unsqueeze(-1), 0.0)

        hidden = self._apply_spec_augment(hidden)
        hidden, _ = self.encode_positions(hidden)

        attn_mask = (
            None
            if (chunk_size_frames is None and output_mask is None)
            else build_chunk_causal_attention_mask(
                seq_len=seq_len,
                chunk_size=chunk_size_frames,
                sink_frames=self.config.attention_sink_frames,
                left_context_frames=self.config.left_context_frames,
                padding_mask=output_mask,
                device=hidden.device,
                dtype=hidden.dtype,
            )
        )

        moe_gates_list: list[torch.Tensor] = []
        moe_logits_list: list[torch.Tensor] = []
        inter_ctc_hidden: torch.Tensor | None = None
        inter_idx = (
            min(self.config.inter_ctc_layer, len(self.layers)) - 1
            if (self.training and self.config.inter_ctc_layer is not None and self.config.inter_ctc_layer > 0)
            else -1
        )
        for layer_idx, layer in enumerate(self.layers):
            # LayerDrop skip guard explicitly tied to BOTH Transformer layer AND its Soft-MoE block!
            if self.training and self.config.layerdrop > 0.0:
                if float(torch.rand(()).item()) < self.config.layerdrop:
                    if layer_idx == inter_idx:
                        inter_ctc_hidden = hidden
                    continue
            if self.training and self.config.gradient_checkpointing and hidden.requires_grad:
                def _layer_fn(h_in: torch.Tensor, _layer: ClickFormerEncoderLayer = layer) -> tuple[torch.Tensor, ...]:
                    h_out, _, _, _, g, rl = _layer(h_in, attention_mask=attn_mask)
                    if g is None or rl is None:
                        return (h_out,)
                    return (h_out, g, rl)

                layer_res = grad_checkpoint(_layer_fn, hidden, use_reentrant=False)
                hidden = layer_res[0]
                if len(layer_res) == 3:
                    moe_gates_list.append(layer_res[1])
                    moe_logits_list.append(layer_res[2])
            else:
                hidden, _, _, _, gates, r_logits = layer(hidden, attention_mask=attn_mask)
                if gates is not None and r_logits is not None:
                    moe_gates_list.append(gates)
                    moe_logits_list.append(r_logits)

            if layer_idx == inter_idx:
                inter_ctc_hidden = hidden

        inter_ctc_logits = (
            self.heads.ctc_logits(self.final_dropout(self.layer_norm(inter_ctc_hidden)))
            if inter_ctc_hidden is not None
            else None
        )

        hidden = self.final_dropout(self.layer_norm(hidden))
        regime_probs = (
            torch.stack(moe_gates_list, dim=0).mean(dim=0)
            if moe_gates_list
            else torch.full(
                (hidden.shape[0], seq_len, self.config.soft_moe_num_experts),
                1.0 / self.config.soft_moe_num_experts,
                device=hidden.device,
                dtype=hidden.dtype,
            )
        )
        lang_logits = self.lang_head(hidden)
        lang_probs = F.softmax(lang_logits, dim=-1)
        camel_reg = regime_probs if self.config.use_camel_lang_bias else None

        return {
            "encoder_out": hidden,
            "enc_proj": self.heads.joiner.project_encoder(hidden, regime_probs=camel_reg),
            "ctc_logits": self.heads.ctc_logits(hidden),
            "inter_ctc_logits": inter_ctc_logits,
            "moe_gates": moe_gates_list,
            "moe_router_logits": moe_logits_list,
            "regime_probs": regime_probs,
            "lang_logits": lang_logits,
            "lang_probs": lang_probs,
            "output_mask": output_mask,
            "output_lengths": output_lengths,
        }

    def encode(
        self,
        waveform: torch.Tensor,
        *,
        input_lengths: torch.Tensor | None = None,
        chunk_size_frames: int | None = None,
        normalize_waveform: bool = True,
    ) -> dict[str, object]:
        """Full-utterance offline or chunk-causal training/eval encoder forward pass."""
        pre_hidden, pitch_preds, output_lengths, output_mask = self.extract_acoustic_features(
            waveform,
            input_lengths=input_lengths,
            normalize_waveform=normalize_waveform,
        )
        out = self.encode_from_features(
            pre_hidden,
            output_lengths=output_lengths,
            output_mask=output_mask,
            chunk_size_frames=chunk_size_frames,
        )
        out["pre_transformer_hidden"] = pre_hidden
        out["pitch_preds"] = pitch_preds
        return out

    def forward(
        self,
        waveform: torch.Tensor,
        *,
        input_lengths: torch.Tensor | None = None,
        chunk_size_frames: int | None = None,
        targets: torch.Tensor | None = None,
        target_lengths: torch.Tensor | None = None,
        regime_ids: torch.Tensor | None = None,
        lang_ids: torch.Tensor | None = None,
        latent_cutmix_prob: float = 0.0,
        latent_cutmix_max_frames: int = 750,
        latent_cutmix_rng: random.Random | None = None,
        return_tdt_loss: bool = False,
        tdt_fastemit_lambda: float = 0.0,
        tdt_chunk_t: int = 32,
        normalize_waveform: bool = True,
    ) -> dict[str, object]:
        """DDP-safe training forward executing Stage A -> optional Latent-CutMix -> Stage B -> TDT."""
        pre_hidden, pitch_preds, output_lengths, output_mask = self.extract_acoustic_features(
            waveform,
            input_lengths=input_lengths,
            normalize_waveform=normalize_waveform,
        )
        bsz, seq_len, _ = pre_hidden.shape
        eff_out_lens = (
            output_lengths
            if output_lengths is not None
            else torch.full((bsz,), seq_len, dtype=torch.long, device=pre_hidden.device)
        )
        eff_out_mask = (
            output_mask
            if output_mask is not None
            else torch.ones((bsz, seq_len), dtype=torch.bool, device=pre_hidden.device)
        )

        eff_targets = targets
        eff_target_lengths = target_lengths
        frame_regime_ids: torch.Tensor | None = regime_ids
        frame_lang_ids: torch.Tensor | None = lang_ids
        switch_token_positions: list[list[int]] | None = None
        num_latent_spliced = 0

        if (
            self.training
            and latent_cutmix_prob > 0.0
            and targets is not None
            and target_lengths is not None
            and regime_ids is not None
            and lang_ids is not None
        ):
            cm = apply_latent_cutmix(
                pre_hidden,
                eff_out_lens,
                targets,
                target_lengths,
                regime_ids,
                lang_ids,
                cutmix_prob=latent_cutmix_prob,
                max_frames=latent_cutmix_max_frames,
                rng=latent_cutmix_rng,
            )
            stage_b_in = cm.hidden
            eff_out_lens = cm.output_lengths
            eff_out_mask = cm.output_mask
            eff_targets = cm.targets
            eff_target_lengths = cm.target_lengths
            frame_regime_ids = cm.frame_regime_ids
            frame_lang_ids = cm.frame_lang_ids
            switch_token_positions = cm.switch_token_positions
            num_latent_spliced = cm.num_spliced
        else:
            stage_b_in = pre_hidden

        out = self.encode_from_features(
            stage_b_in,
            output_lengths=eff_out_lens,
            output_mask=eff_out_mask,
            chunk_size_frames=chunk_size_frames,
        )
        out["pre_transformer_hidden"] = stage_b_in
        out["pitch_preds"] = pitch_preds
        out["pitch_output_mask"] = output_mask
        out["effective_targets"] = eff_targets
        out["effective_target_lengths"] = eff_target_lengths
        out["frame_regime_ids"] = frame_regime_ids
        out["frame_lang_ids"] = frame_lang_ids
        out["num_latent_spliced"] = num_latent_spliced

        if eff_targets is not None:
            if return_tdt_loss and eff_target_lengths is not None:
                out["tdt_loss"] = self.heads.tdt_loss_chunked(
                    out["enc_proj"],  # type: ignore[arg-type]
                    eff_targets,
                    eff_out_lens,
                    eff_target_lengths,
                    switch_token_positions=switch_token_positions,
                    predictor_reset_prob=self.config.predictor_reset_prob if self.training else 0.0,
                    predictor_scale_min=self.config.predictor_scale_min if self.training else 1.0,
                    fastemit_lambda=tdt_fastemit_lambda,
                    chunk_t=tdt_chunk_t,
                )
            else:
                camel_reg = out["regime_probs"] if self.config.use_camel_lang_bias else None
                tok_logits, dur_logits = self.heads.tdt_logits(
                    out["encoder_out"],  # type: ignore[arg-type]
                    eff_targets,
                    regime_probs=camel_reg,  # type: ignore[arg-type]
                    switch_token_positions=switch_token_positions,
                    predictor_reset_prob=self.config.predictor_reset_prob if self.training else 0.0,
                    predictor_scale_min=self.config.predictor_scale_min if self.training else 1.0,
                )
                out["tdt_token_logits"] = tok_logits
                out["tdt_duration_logits"] = dur_logits
        return out

    def encode_stream_chunk(
        self,
        chunk_waveform: torch.Tensor,
        state: StreamingEncoderState,
        *,
        normalize_waveform: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, StreamingEncoderState]:
        """Stateful streaming step for one chunk (e.g. 5,120 samples = 320 ms -> exact 16 frames).

        Returns:
            `(enc_proj, regime_probs, lang_probs, ctc_logits, next_state)`
        """
        if chunk_waveform.dim() == 2:
            chunk_waveform = chunk_waveform.unsqueeze(1)

        if normalize_waveform:
            norm_new, (next_ema_m, next_ema_s, next_ema_step) = self.ema_norm(
                chunk_waveform, (state.ema_mean, state.ema_sq, state.ema_step)
            )
        else:
            norm_new = chunk_waveform
            next_ema_m, next_ema_s, next_ema_step = state.ema_mean, state.ema_sq, state.ema_step

        # Prepend 80-sample normalized audio tail -> exact 5,200 samples -> exact 16 frames!
        wav_win = torch.cat([state.audio_tail, norm_new], dim=-1)
        next_audio_tail = norm_new[:, :, -AUDIO_TAIL_SAMPLES:]

        hidden = self.subsampling(wav_win)
        hidden, next_click_cache = self.click_cnn(hidden, norm_new, cache=state.click_cache)
        hidden, _, next_pitch_cache = self.pitch_cnn(hidden, wav_win, cache=state.pitch_cache)
        hidden, next_pos_cache = self.encode_positions(hidden, cache=state.pos_conv_cache)

        next_k_list: list[torch.Tensor] = []
        next_v_list: list[torch.Tensor] = []
        next_cache_mask = state.cache_mask
        moe_gates_list: list[torch.Tensor] = []

        for i, layer in enumerate(self.layers):
            hidden, nk, nv, nm, gates, _ = layer(
                hidden,
                k_cache=state.k_caches[i],
                v_cache=state.v_caches[i],
                cache_mask=state.cache_mask,
                is_first_chunk=state.is_first_chunk,
            )
            assert nk is not None and nv is not None and nm is not None
            next_k_list.append(nk)
            next_v_list.append(nv)
            next_cache_mask = nm
            if gates is not None:
                moe_gates_list.append(gates)

        hidden = self.layer_norm(hidden)
        regime_probs = (
            torch.stack(moe_gates_list, dim=0).mean(dim=0)
            if moe_gates_list
            else torch.full(
                (hidden.shape[0], hidden.shape[1], self.config.soft_moe_num_experts),
                1.0 / self.config.soft_moe_num_experts,
                device=hidden.device,
                dtype=hidden.dtype,
            )
        )
        lang_probs = F.softmax(self.lang_head(hidden), dim=-1)
        camel_reg = regime_probs if self.config.use_camel_lang_bias else None
        enc_proj = self.heads.joiner.project_encoder(hidden, regime_probs=camel_reg)
        ctc_logits = self.heads.ctc_logits(hidden)

        next_state = StreamingEncoderState(
            audio_tail=next_audio_tail,
            ema_mean=next_ema_m,
            ema_sq=next_ema_s,
            ema_step=next_ema_step,
            click_cache=next_click_cache,
            pitch_cache=next_pitch_cache,
            pos_conv_cache=next_pos_cache,
            k_caches=torch.stack(next_k_list, dim=0),
            v_caches=torch.stack(next_v_list, dim=0),
            cache_mask=next_cache_mask,
            is_first_chunk=torch.tensor(False, device=hidden.device, dtype=torch.bool),
        )
        return enc_proj, regime_probs, lang_probs, ctc_logits, next_state

    def load_omniasr_state_dict(
        self,
        pretrained_state_dict: Mapping[str, torch.Tensor],
    ) -> dict[str, int]:
        """Load pretrained `hf-audio/omniasr-ctc-300m-v2` weights with causal `0:65` pos_conv truncation."""
        remapped: dict[str, torch.Tensor] = {}
        pos_w: torch.Tensor | None = None
        pos_b: torch.Tensor | None = None

        for raw_key, tensor in pretrained_state_dict.items():
            key = raw_key
            for prefix in ("model.audio_tower.", "audio_tower.", "model."):
                if key.startswith(prefix):
                    key = key[len(prefix) :]
                    break
            if key == "encode_positions.conv.weight":
                pos_w = tensor
                continue
            if key == "encode_positions.conv.bias":
                pos_b = tensor
                continue
            if key.startswith(("lm_head.", "ctc_head.")):
                continue
            remapped[key] = tensor

        missing, unexpected = self.load_state_dict(remapped, strict=False)
        if pos_w is not None:
            self.encode_positions.load_from_bidirectional_weights(pos_w, pos_b)

        return {
            "loaded_backbone_tensors": len(remapped) + (1 if pos_w is not None else 0) + (1 if pos_b is not None else 0),
            "missing_new_module_tensors": len(missing),
            "unexpected_tensors": len(unexpected),
        }

    def get_optimizer_param_groups(
        self,
        *,
        lr_backbone: float = 4e-5,
        lr_new_modules: float = 3.5e-4,
        weight_decay: float = 0.01,
        freeze_cnn_frontend: bool = True,
        cnn_lr_mult: float = 0.1,
    ) -> list[dict[str, object]]:
        """Build differential LR param groups with `weight_decay = 0.0` on gates/biases/LayerNorms."""
        new_prefixes = ("click_cnn.", "pitch_cnn.", "lang_head.", "heads.")
        no_decay_keywords = ("bias", "layer_norm", "norm", "alpha", "pitch_gate")

        groups: dict[tuple[float, float], list[nn.Parameter]] = {}
        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            if freeze_cnn_frontend and name.startswith("subsampling.conv_layers."):
                param.requires_grad_(False)
                continue

            is_new = name.startswith(new_prefixes) or ".soft_moe." in name
            if is_new:
                lr = lr_new_modules
            elif name.startswith("subsampling.conv_layers."):
                lr = lr_backbone * cnn_lr_mult
            else:
                lr = lr_backbone

            is_no_decay = param.ndim <= 1 or any(kw in name for kw in no_decay_keywords)
            wd = 0.0 if is_no_decay else weight_decay
            groups.setdefault((lr, wd), []).append(param)

        return [
            {"params": params, "lr": lr, "weight_decay": wd}
            for (lr, wd), params in groups.items()
            if params
        ]
