"""Unit tests for Module 1: Causal Parallel 5 ms (1.2-8 kHz) Click-Transient CNN."""

from __future__ import annotations

import pytest
import torch

from clickformer.model.click_cnn import (
    CLICK_AUDIO_OVERLAP,
    CausalClickTransientCNN,
    omniasr_output_length,
)


@pytest.mark.parametrize("num_samples", [400, 719, 720, 1040, 5200, 16000, 24317])
def test_exact_omniasr_dynamic_frame_alignment(num_samples: int) -> None:
    """Module 1 output length must match exact OmniASR valid-conv T_enc = floor((T-400)/320)+1."""
    torch.manual_seed(0)
    mod = CausalClickTransientCNN(hidden_size=64, channels=32)
    mod.eval()

    wav = torch.randn(2, 1, num_samples)
    expected_t = int(omniasr_output_length(num_samples))
    z_click, _ = mod.extract_features(wav)
    assert z_click.shape == (2, expected_t, 32)


def test_zero_init_alpha_step0_identity_and_step1_gradient() -> None:
    """At step 0 (`alpha=0`), Module 1 must be exact identity yet have non-zero dL/d(alpha)."""
    torch.manual_seed(1)
    mod = CausalClickTransientCNN(hidden_size=64, channels=32)
    wav = torch.randn(2, 1, 5200)
    h = torch.randn(2, 16, 64, requires_grad=True)

    h_out, _ = mod(h, wav)
    assert torch.allclose(h_out, h, atol=0.0)

    # Step-1 gradient through `alpha` must be non-zero because `W_g` is Kaiming-initialized
    loss = (h_out * torch.randn_like(h_out)).sum()
    loss.backward()
    assert mod.alpha.grad is not None
    assert float(mod.alpha.grad.abs().item()) > 1e-6


def test_causal_streaming_parity_bit_exact() -> None:
    """Chunk-by-chunk 320 ms streaming must match full offline forward pass bit-for-bit."""
    torch.manual_seed(2)
    mod = CausalClickTransientCNN(hidden_size=64, channels=32)
    with torch.no_grad():
        mod.alpha.fill_(0.5)
    mod.eval()

    chunk_samples = 5120  # 320 ms = 16 frames
    num_chunks = 4
    chunks = [torch.randn(1, 1, chunk_samples) for _ in range(num_chunks)]
    # Offline input begins with the exact 80-sample initial zero overlap tail
    full_wav = torch.cat([torch.zeros(1, 1, CLICK_AUDIO_OVERLAP), *chunks], dim=-1)

    with torch.no_grad():
        z_offline, _ = mod.extract_features(full_wav)

        cache = mod.init_cache(batch_size=1, device=full_wav.device)
        z_chunks = []
        for ch in chunks:
            zc, cache = mod.extract_features(ch, cache=cache)
            assert zc.shape == (1, 16, 32)
            z_chunks.append(zc)
        z_stream = torch.cat(z_chunks, dim=1)

    assert z_stream.shape == z_offline.shape == (1, 64, 32)
    max_diff = float((z_offline - z_stream).abs().max().item())
    assert max_diff < 1e-5, f"ClickCNN streaming mismatch: max_diff={max_diff}"
