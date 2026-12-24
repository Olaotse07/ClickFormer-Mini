"""Unit & integration tests for the 5 final zero-cost frontier production upgrades:
1. `FastEmit` streaming emission-delay gradient control inside `tdt_loss_batched`.
2. Zero-parameter Shared Intermediate CTC (`InterCTC`) at mid Transformer layer (training-only).
3. CPU-backed Polyak `ModelWeightEMA` (`latest_ema.pt` save & disconnect-safe resume).
4. SA mobile packet-loss burst dropout & WhatsApp low-bitrate codec (length- & F0-preserving).
5. Per-token calibrated `confidence` scores + `min_emit_confidence` anti-hallucination guard.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from clickformer import lang_to_id, lang_to_regime_id
from clickformer.data.augment import (
    ClickFormerAudioAugmenter,
    ClickFormerAugmentConfig,
    apply_packet_loss_dropout,
    apply_whatsapp_mobile_codec,
)
from clickformer.export.tdt_ort import _token_confidence_np
from clickformer.model.clickformer_mini import ClickFormerConfig, ClickFormerMini
from clickformer.model.tdt_head import greedy_tdt_decode, tdt_loss_batched
from clickformer.train.trainer import (
    ClickFormerTrainer,
    LossWeights,
    ModelWeightEMA,
    compute_clickformer_step_loss,
)


def test_fastemit_preserves_exact_forward_loss_and_boosts_emit_gradients() -> None:
    """FastEmit straight-through must keep exact forward NLL while scaling non-blank grads."""
    torch.manual_seed(201)
    bsz, t_len, u_len, vocab = 2, 10, 4, 16
    tok_base = torch.randn(bsz, t_len, u_len + 1, vocab, dtype=torch.float64, requires_grad=True)
    dur_base = torch.randn(bsz, t_len, u_len + 1, 5, dtype=torch.float64, requires_grad=True)
    tok_fe = tok_base.detach().clone().requires_grad_(True)
    dur_fe = dur_base.detach().clone().requires_grad_(True)

    targets = torch.tensor([[3, 5, 7, 9], [2, 4, 6, 8]], dtype=torch.long)
    in_lens = torch.tensor([10, 9], dtype=torch.long)
    tgt_lens = torch.tensor([4, 3], dtype=torch.long)

    l_base = tdt_loss_batched(tok_base, dur_base, targets, in_lens, tgt_lens, fastemit_lambda=0.0)
    l_fe = tdt_loss_batched(tok_fe, dur_fe, targets, in_lens, tgt_lens, fastemit_lambda=0.25)

    # Exact forward value equality
    assert torch.allclose(l_base, l_fe, atol=1e-12)

    l_base.backward()
    l_fe.backward()
    assert tok_base.grad is not None and tok_fe.grad is not None
    # Non-blank target gradients must be strictly stronger under FastEmit!
    g_base_t0 = float(tok_base.grad[0, 0, 0, targets[0, 0]].abs().item())
    g_fe_t0 = float(tok_fe.grad[0, 0, 0, targets[0, 0]].abs().item())
    assert g_fe_t0 > g_base_t0


def test_shared_inter_ctc_training_only_and_zero_extra_params() -> None:
    """InterCTC must fire in training with 0 extra params and stay completely off in eval/ONNX."""
    torch.manual_seed(202)
    cfg_on = ClickFormerConfig.tiny_for_tests(vocab_size=64)
    cfg_on.inter_ctc_layer = 2
    cfg_off = ClickFormerConfig.tiny_for_tests(vocab_size=64)
    cfg_off.inter_ctc_layer = None

    m_on = ClickFormerMini(cfg_on)
    m_off = ClickFormerMini(cfg_off)
    assert sum(p.numel() for p in m_on.parameters()) == sum(p.numel() for p in m_off.parameters())

    wav = torch.randn(2, 6400)
    in_lens = torch.tensor([6400, 5760], dtype=torch.long)
    targets = torch.tensor([[5, 6, 7], [8, 9, 0]], dtype=torch.long)
    tgt_lens = torch.tensor([3, 2], dtype=torch.long)
    batch = {
        "waveforms": wav,
        "input_lengths": in_lens,
        "targets": targets,
        "target_lengths": tgt_lens,
        "f0_targets": torch.zeros(2, 24, 3),
        "has_f0_mask": torch.tensor([False, False]),
        "regime_ids": torch.tensor([lang_to_regime_id("zul"), lang_to_regime_id("eng")]),
        "lang_ids": torch.tensor([lang_to_id("zul"), lang_to_id("eng")]),
    }

    m_on.train()
    loss, metrics = compute_clickformer_step_loss(
        m_on,
        batch,
        weights=LossWeights(w_tdt=1.0, w_ctc=0.3, w_inter_ctc=0.15, w_f0=0.0, fastemit_lambda=0.004),
        chunk_size_frames=16,
    )
    assert torch.isfinite(loss)
    assert metrics["loss_inter_ctc"] > 0.0
    loss.backward()

    # In eval mode (used by ONNX export!), InterCTC is skipped completely
    m_on.eval()
    with torch.no_grad():
        ev_out = m_on.encode(wav, input_lengths=in_lens)
    assert ev_out["inter_ctc_logits"] is None


def test_cpu_backed_model_weight_ema_save_and_resume(tmp_path: Path) -> None:
    """Verify CPU-backed Polyak EMA updates, emits `latest_ema.pt`, and survives resume."""
    torch.manual_seed(203)
    cfg = ClickFormerConfig.tiny_for_tests(vocab_size=64)
    model = ClickFormerMini(cfg)
    ema = ModelWeightEMA(model, decay=0.9, warmup_steps=0, update_every=1)

    with torch.no_grad():
        for p in model.parameters():
            p.add_(1.0)
    assert ema.update(model, step=1)
    assert ema.num_updates == 1
    sd_ema = ema.build_ema_state_dict(model)
    # Shadow moved 10% toward live weights (so strictly between original and updated!)
    key = "lang_head.weight"
    diff_live = float((model.state_dict()[key].cpu() - sd_ema[key]).abs().mean().item())
    assert diff_live > 0.5

    # End-to-end trainer EMA checkpoint + resume check
    train_cfg: dict[str, object] = {
        "training": {
            "max_steps": 3,
            "warmup_steps": 1,
            "lr_backbone": 1e-4,
            "lr_new_modules": 1e-3,
            "ema": {"enabled": True, "decay": 0.99, "warmup_steps": 0, "update_every": 1},
        },
        "loss": {"w_tdt": 1.0, "w_ctc": 0.3, "w_inter_ctc": 0.15, "fastemit_lambda": 0.004},
    }
    dummy_batch = {
        "ids": ["a", "b"],
        "waveforms": torch.randn(2, 5440),
        "input_lengths": torch.tensor([5440, 5440], dtype=torch.long),
        "targets": torch.tensor([[5, 6], [7, 8]], dtype=torch.long),
        "target_lengths": torch.tensor([2, 2], dtype=torch.long),
        "f0_targets": torch.zeros(2, 20, 3),
        "has_f0_mask": torch.tensor([False, False]),
        "regime_ids": torch.tensor([0, 3], dtype=torch.long),
        "lang_ids": torch.tensor([0, 12], dtype=torch.long),
        "sample_weights": torch.ones(2),
        "langs": ["zul", "eng"],
        "texts": ["ab", "cd"],
    }
    loader = DataLoader([dummy_batch, dummy_batch, dummy_batch], batch_size=None)
    ckpt_dir = tmp_path / "ema_run"
    trainer = ClickFormerTrainer(model, train_cfg, output_dir=ckpt_dir, save_every_steps=2)
    trainer.train_audio_steps(loader, max_steps_override=2)
    assert (ckpt_dir / "latest.pt").exists()
    assert (ckpt_dir / "latest_ema.pt").exists()

    # Resume into fresh trainer and verify EMA `num_updates` is preserved
    model2 = ClickFormerMini(cfg)
    trainer2 = ClickFormerTrainer(model2, train_cfg, output_dir=ckpt_dir)
    step = trainer2.resume_from_checkpoint(ckpt_dir / "latest.pt")
    assert step == 2
    assert trainer2.ema is not None and trainer2.ema.num_updates == 2


def test_sa_mobile_packet_loss_and_whatsapp_codec_preserve_length() -> None:
    """Verify packet-loss dropout and WhatsApp mobile codec keep exact sample count & bounds."""
    rng = np.random.default_rng(204)
    wav = (np.sin(2.0 * np.pi * 220.0 * np.arange(32000) / 16000.0) * 0.4).astype(np.float32)

    pl = apply_packet_loss_dropout(wav, sample_rate=16000, min_bursts=2, max_bursts=3, rng=rng)
    assert pl.shape == wav.shape and pl.dtype == np.float32
    assert float(np.max(np.abs(pl))) <= 1.0
    assert float(np.mean(pl * pl)) < float(np.mean(wav * wav))  # dropout actually attenuated energy

    wa = apply_whatsapp_mobile_codec(wav, sample_rate=16000, rng=rng)
    assert wa.shape == wav.shape and wa.dtype == np.float32
    assert float(np.max(np.abs(wa))) <= 1.0

    aug = ClickFormerAudioAugmenter(
        ClickFormerAugmentConfig(mobile_codec_prob=1.0, packet_loss_prob=1.0, musan_rir_prob=0.0),
        seed=204,
    )
    out = aug(wav, is_telephony=False)
    assert out.shape == wav.shape


def test_calibrated_token_confidence_and_min_emit_guard() -> None:
    """Verify per-token confidence calculation and `min_emit_confidence` hallucination guard."""
    logits = np.array([-5.0, 2.0, -5.0, -5.0], dtype=np.float32)
    c1 = _token_confidence_np(logits, 1)
    assert 0.99 < c1 <= 1.0

    torch.manual_seed(205)
    cfg = ClickFormerConfig.tiny_for_tests(vocab_size=32)
    model = ClickFormerMini(cfg)
    model.eval()
    enc_proj = torch.randn(1, 16, cfg.tdt_joiner_dim)

    evs_free, _ = greedy_tdt_decode(enc_proj, model.heads.predictor, model.heads.joiner, min_emit_confidence=0.0)
    for ev in evs_free:
        assert 0.0 < ev.confidence <= 1.0

    # Impossible threshold (0.999999) on untrained uniform logits must suppress all non-blank tokens!
    evs_strict, _ = greedy_tdt_decode(
        enc_proj, model.heads.predictor, model.heads.joiner, min_emit_confidence=0.999999
    )
    assert len(evs_strict) == 0
