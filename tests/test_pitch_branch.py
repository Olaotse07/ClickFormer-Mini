"""Unit tests for Module 2: Built-In Distilled Causal 50 Hz Pitch / Voicing CNN."""

from __future__ import annotations

import pytest
import torch

from clickformer.model.click_cnn import omniasr_output_length
from clickformer.model.pitch_branch import (
    PITCH_AUDIO_OVERLAP,
    CausalPitchVoicingCNN,
    compute_pitch_distillation_loss,
    normalize_speaker_relative_f0,
    pitch_frame_center_timestamps,
)


@pytest.mark.parametrize("num_samples", [400, 719, 720, 1040, 5200, 16000, 24317])
def test_pitch_exact_omniasr_frame_alignment(num_samples: int) -> None:
    """`k=[24,8,11], s=[8,4,10]` must produce exact `floor((T-400)/320)+1` frames for every T."""
    mod = CausalPitchVoicingCNN(hidden_size=64, channels=32)
    mod.eval()
    wav = torch.randn(2, 1, num_samples)
    latent, preds, _ = mod.extract_features(wav)
    expected_t = int(omniasr_output_length(num_samples))
    assert latent.shape == (2, expected_t, 32)
    assert preds.shape == (2, expected_t, 3)


def test_frame_center_timestamps_and_speaker_relative_f0() -> None:
    """Verify exact (200+320k)/16000 timestamps and speaker-pitch invariance of rel_log_f0."""
    ts = pitch_frame_center_timestamps(3, sample_rate=16000)
    assert torch.allclose(ts, torch.tensor([200.0 / 16000, 520.0 / 16000, 840.0 / 16000], dtype=torch.float64))

    # Doubling fundamental frequency (male 110 Hz vs female 220 Hz contour) must yield identical rel_log_f0!
    voicing = torch.tensor([0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0])
    male_f0 = torch.tensor([0.0, 100.0, 120.0, 90.0, 110.0, 0.0, 130.0, 105.0])
    female_f0 = male_f0 * 2.0

    rel_m, d_m = normalize_speaker_relative_f0(male_f0, voicing)
    rel_f, d_f = normalize_speaker_relative_f0(female_f0, voicing)
    assert torch.allclose(rel_m, rel_f, atol=1e-5)
    assert torch.allclose(d_m, d_f, atol=1e-5)
    assert float(rel_m[0].item()) == 0.0
    assert float(d_m[1].item()) == 0.0  # previous frame unvoiced -> delta=0


def test_pitch_zero_init_gate_dropout_and_loss() -> None:
    """Verify zero-init step-0 identity, branch dropout, and finite masked Huber+BCE loss."""
    torch.manual_seed(3)
    mod = CausalPitchVoicingCNN(hidden_size=64, channels=32, branch_dropout=0.5)
    wav = torch.randn(4, 1, 5200)
    h = torch.randn(4, 16, 64, requires_grad=True)

    # At step 0, pitch_gate == 0 -> exact identity
    h_out, preds, _ = mod(h, wav)
    assert torch.allclose(h_out, h, atol=0.0)

    target_f0 = torch.randn(4, 16)
    target_df0 = torch.randn(4, 16)
    target_v = (torch.rand(4, 16) > 0.3).float()
    mask = torch.ones(4, 16, dtype=torch.bool)
    mask[0, 12:] = False

    loss_f0 = compute_pitch_distillation_loss(preds, target_f0, target_df0, target_v, frame_mask=mask)
    assert torch.isfinite(loss_f0) and float(loss_f0.item()) > 0.0
    (loss_f0 + (h_out * torch.randn_like(h_out)).sum()).backward()
    assert mod.pitch_gate.grad is not None


def test_pitch_causal_streaming_parity() -> None:
    """Streaming with shared 80-sample raw audio tail + causal caches matches offline bit-for-bit."""
    torch.manual_seed(4)
    mod = CausalPitchVoicingCNN(hidden_size=64, channels=32, branch_dropout=0.0)
    mod.eval()

    chunk_samples = 5120
    chunks = [torch.randn(1, 1, chunk_samples) for _ in range(4)]
    full_wav = torch.cat([torch.zeros(1, 1, PITCH_AUDIO_OVERLAP), *chunks], dim=-1)

    with torch.no_grad():
        lat_off, pred_off, _ = mod.extract_features(full_wav)

        tail = torch.zeros(1, 1, PITCH_AUDIO_OVERLAP)
        cache = mod.init_cache(batch_size=1, device=full_wav.device)
        lats, preds = [], []
        for ch in chunks:
            win = torch.cat([tail, ch], dim=-1)
            tail = ch[:, :, -PITCH_AUDIO_OVERLAP:]
            lc, pc, cache = mod.extract_features(win, cache=cache)
            lats.append(lc)
            preds.append(pc)
        lat_st = torch.cat(lats, dim=1)
        pred_st = torch.cat(preds, dim=1)

    assert float((lat_off - lat_st).abs().max().item()) < 1e-5
    assert float((pred_off - pred_st).abs().max().item()) < 1e-5
