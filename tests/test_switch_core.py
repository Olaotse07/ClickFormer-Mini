"""Comprehensive unit & integration tests for all 5 pillars of SWITCH-CORE.

Verifies:
1. Pillar 1: On-the-fly `Latent-CutMix` (cross-regime + intra-regime `eng <-> afr`, `A1 -> B -> A2`,
   boundary feature-stat alignment, exact `2D` `50 Hz` frame-level regime & `Frame-LAL` targets with
   `±2`-frame `-100` seam cushions, exact `switch_token_positions`, and full training backward pass).
2. Pillar 2: `13-lang` `Frame-LAL` loss (`1D` & `2D`) + `CAMEL` zero-init router-to-joiner bias.
3. Pillar 3: `CS-Predictor Reset` at exact `u_switch` (zero Language-A leakage!) + causal `ST-ILMD`
   streaming/offline soft-reset triggering on cross- and intra-regime switches (`eng -> afr`,
   `zul -> eng`) with bit-exact chunk-by-chunk parity.
4. Pillar 4: SA Matrix-Language-Frame (MLF) intra-word & 156-pair CS text synthesis + Bayesian
   Diagonal-Fisher (`EWC`) Step 3 Predictor adaptation.
5. Pillar 5: Switch-aware evaluation metrics (`SETER`, `SP-WER`, directional switch matrix, and
   `50 Hz` `Frame-LAL` switch detection latency in milliseconds).
"""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch

from clickformer import (
    LANG_IGNORE_INDEX,
    LANG_TO_ID,
    REGIME_IGNORE_INDEX,
    lang_to_id,
    lang_to_regime_id,
)
from clickformer.data.cs_synthesis import generate_sa_mlf_cs_text_corpus
from clickformer.data.splits import ManifestRecord
from clickformer.eval.metrics import (
    build_tagged_word_refs_from_segments,
    compute_switch_aware_metrics,
    compute_switch_detection_latency_ms,
    evaluate_predictions,
    format_eval_markdown,
)
from clickformer.model.clickformer_mini import ClickFormerConfig, ClickFormerMini
from clickformer.model.soft_moe import compute_frame_lal_loss, compute_regime_supervision_loss
from clickformer.model.switch_core import (
    SwitchTriggeredILMDampener,
    apply_latent_cutmix,
    estimate_predictor_diagonal_fisher,
)
from clickformer.model.tdt_head import TDTDecodeState, TDTPredictor, greedy_tdt_decode
from clickformer.train.trainer import (
    ClickFormerTrainer,
    LossWeights,
    compute_anchored_predictor_text_loss,
    compute_clickformer_step_loss,
)


def test_pillar1_latent_cutmix_exact_frame_targets_and_full_backward() -> None:
    """Verify Latent-CutMix generates exact 50 Hz 2D targets, seam cushions, & finite grads."""
    torch.manual_seed(101)
    bsz, t_frames, dim = 4, 24, 64
    hidden = torch.randn(bsz, t_frames, dim)
    # Give different channel stats to test boundary alignment
    hidden[1] = hidden[1] * 4.0 + 3.0
    out_lens = torch.tensor([16, 18, 14, 15], dtype=torch.long)
    targets = torch.tensor(
        [
            [5, 6, 7, 0, 0],
            [11, 12, 13, 14, 0],
            [21, 22, 0, 0, 0],
            [31, 32, 33, 0, 0],
        ],
        dtype=torch.long,
    )
    tgt_lens = torch.tensor([3, 4, 2, 3], dtype=torch.long)
    langs = ["zul", "eng", "afr", "zul"]
    regime_ids = torch.tensor([lang_to_regime_id(lg) for lg in langs], dtype=torch.long)
    lang_ids = torch.tensor([lang_to_id(lg) for lg in langs], dtype=torch.long)

    cm = apply_latent_cutmix(
        hidden,
        out_lens,
        targets,
        tgt_lens,
        regime_ids,
        lang_ids,
        cutmix_prob=1.0,
        triple_prob=0.5,
        max_frames=100,
        seam_ignore_radius=2,
        rng=random.Random(7),
    )
    assert cm.num_spliced == bsz
    assert cm.frame_regime_ids.shape == cm.hidden.shape[:2]
    assert cm.frame_lang_ids.shape == cm.hidden.shape[:2]

    # Every spliced item must have: extended length, >=1 switch token pos, and -100 seam cushion!
    for b in range(bsz):
        assert int(cm.output_lengths[b].item()) > int(out_lens[b].item())
        assert len(cm.switch_token_positions[b]) >= 1
        assert int(cm.target_lengths[b].item()) > int(tgt_lens[b].item())
        valid_r = cm.frame_regime_ids[b, : int(cm.output_lengths[b].item())]
        valid_l = cm.frame_lang_ids[b, : int(cm.output_lengths[b].item())]
        assert (valid_r == REGIME_IGNORE_INDEX).any(), "Missing -100 regime transition cushion!"
        assert (valid_l == LANG_IGNORE_INDEX).any(), "Missing -100 Frame-LAL transition cushion!"
        distinct_l = set(valid_l[valid_l >= 0].tolist())
        assert len(distinct_l) == 2, f"Expected 2 languages in spliced item, got {distinct_l}"

    # Verify full ClickFormerMini forward + backward with Latent-CutMix, Frame-LAL, CAMEL, & MCR-TDT!
    cfg = ClickFormerConfig.tiny_for_tests(vocab_size=64)
    cfg.predictor_reset_prob = 0.25
    cfg.predictor_scale_min = 0.35
    model = ClickFormerMini(cfg)
    model.train()

    batch = {
        "waveforms": torch.randn(4, 6400),
        "input_lengths": torch.tensor([6400, 6400, 5760, 6080], dtype=torch.long),
        "targets": targets,
        "target_lengths": tgt_lens,
        "f0_targets": torch.randn(4, 24, 3),
        "has_f0_mask": torch.tensor([True, True, True, True]),
        "regime_ids": regime_ids,
        "lang_ids": lang_ids,
    }
    weights = LossWeights(
        w_tdt=1.0,
        w_ctc=0.3,
        w_f0=0.15,
        lambda_reg=0.05,
        lambda_bal=0.01,
        lambda_mcr=0.25,
        lambda_lal=0.05,
        latent_cutmix_prob=1.0,
        latent_cutmix_max_frames=120,
    )
    loss, metrics = compute_clickformer_step_loss(
        model,
        batch,
        weights=weights,
        chunk_size_frames=16,
        latent_cutmix_rng=random.Random(11),
    )
    assert torch.isfinite(loss)
    assert metrics["latent_spliced"] == 4.0
    assert metrics["loss_lal"] > 0.0
    assert metrics["loss_mcr"] >= 0.0
    loss.backward()

    # Gradients must reach Frame-LAL head AND CAMEL router-to-joiner bias!
    assert model.lang_head.weight.grad is not None and float(model.lang_head.weight.grad.abs().sum()) > 0.0
    assert (
        model.heads.joiner.lang_bias_proj.weight.grad is not None
        and float(model.heads.joiner.lang_bias_proj.weight.grad.abs().sum()) > 0.0
    )


def test_pillar2_2d_regime_and_frame_lal_losses_and_camel_identity() -> None:
    """Verify 2D frame-level regime/Frame-LAL losses and step-0 CAMEL zero-init identity."""
    torch.manual_seed(102)
    r_logits = torch.randn(2, 10, 4)
    l_logits = torch.randn(2, 10, 13)
    mask = torch.ones(2, 10, dtype=torch.bool)
    mask[1, 8:] = False

    reg_2d = torch.tensor(
        [
            [0, 0, 0, 0, -100, -100, 3, 3, 3, 3],
            [1, 1, 1, -100, 2, 2, 2, 2, 2, 2],
        ],
        dtype=torch.long,
    )
    lang_2d = torch.tensor(
        [
            [0, 0, 0, 0, -100, -100, 12, 12, 12, 12],
            [5, 5, 5, -100, 10, 10, 10, 10, 10, 10],
        ],
        dtype=torch.long,
    )
    loss_r = compute_regime_supervision_loss(r_logits, reg_2d, frame_mask=mask)
    loss_l = compute_frame_lal_loss(l_logits, lang_2d, frame_mask=mask)
    assert torch.isfinite(loss_r) and float(loss_r.item()) > 0.0
    assert torch.isfinite(loss_l) and float(loss_l.item()) > 0.0

    # Step-0 CAMEL bias must be exact identity
    cfg = ClickFormerConfig.tiny_for_tests(vocab_size=64)
    model = ClickFormerMini(cfg)
    enc = torch.randn(1, 8, cfg.hidden_size)
    reg_p = torch.softmax(torch.randn(1, 8, 4), dim=-1)
    assert torch.allclose(
        model.heads.joiner.project_encoder(enc, regime_probs=None),
        model.heads.joiner.project_encoder(enc, regime_probs=reg_p),
        atol=0.0,
    )


def test_pillar3_cs_predictor_reset_and_causal_st_ilmd_switch_trigger() -> None:
    """Verify Predictor reset removes Language-A inertia and ST-ILMD triggers cleanly on switches."""
    torch.manual_seed(103)
    pred = TDTPredictor(vocab_size=64, embed_dim=32, hidden_dim=32, num_layers=2, dropout=0.0)
    pred.train()

    # Sequence [SOS, A1, A2, B1, B2] with switch at u_cut = 3 (predicting B1 at pos 3!)
    seq = torch.tensor([[0, 7, 8, 25, 26]], dtype=torch.long)
    out_reset, _ = pred(seq, switch_token_positions=[[3]])

    # Post-switch slice [3:] must EXACTLY match a fresh LSTM run on [SOS, B2] from zero state!
    fresh_b, _ = pred(torch.tensor([[0, 26]], dtype=torch.long))
    assert torch.allclose(out_reset[:, 3:, :], fresh_b, atol=1e-6)

    # Now verify SwitchTriggeredILMDampener triggers ONCE on intra-regime eng -> afr switch
    ilmd = SwitchTriggeredILMDampener(
        num_langs=13, ema_alpha=0.25, switch_threshold=0.45, decay_gamma=0.70, min_warmup_frames=6, cooldown_frames=8
    )
    eng_p = np.full(13, 0.005, dtype=np.float32)
    eng_p[LANG_TO_ID["eng"]] = 0.94
    afr_p = np.full(13, 0.005, dtype=np.float32)
    afr_p[LANG_TO_ID["afr"]] = 0.94

    # 10 frames steady English -> zero triggers
    for f in range(10):
        trig, _ = ilmd.step_frame(eng_p, abs_frame=f)
        assert not trig

    # Frame 10 flips to Afrikaans -> triggers immediately once, then cooldown suppresses jitter
    trig_10, div_10 = ilmd.step_frame(afr_p, abs_frame=10)
    assert trig_10 and div_10 >= 0.45
    assert len(ilmd.switch_events) == 1
    assert ilmd.switch_events[0]["from_lang"] == "eng"
    assert ilmd.switch_events[0]["to_lang"] == "afr"

    for f in range(11, 20):
        trig, _ = ilmd.step_frame(afr_p, abs_frame=f)
        assert not trig

    # Verify bit-exact parity of greedy_tdt_decode with active ST-ILMD switch across chunk boundary!
    cfg = ClickFormerConfig.tiny_for_tests(vocab_size=64)
    model = ClickFormerMini(cfg)
    model.eval()
    enc_proj = torch.randn(1, 32, cfg.tdt_joiner_dim)
    lang_seq = np.stack([eng_p] * 14 + [afr_p] * 18, axis=0)[None, :, :]
    lang_t = torch.from_numpy(lang_seq)

    ilmd_full = SwitchTriggeredILMDampener(num_langs=13)
    ev_full, _ = greedy_tdt_decode(
        enc_proj, model.heads.predictor, model.heads.joiner, lang_probs_chunk=lang_t, st_ilmd=ilmd_full
    )
    assert len(ilmd_full.switch_events) == 1

    ilmd_chunk = SwitchTriggeredILMDampener(num_langs=13)
    st: TDTDecodeState | None = None
    ev_chunk = []
    for start in (0, 16):
        evs, st = greedy_tdt_decode(
            enc_proj[:, start : start + 16, :],
            model.heads.predictor,
            model.heads.joiner,
            state=st,
            lang_probs_chunk=lang_t[:, start : start + 16, :],
            st_ilmd=ilmd_chunk,
        )
        ev_chunk.extend(evs)

    assert [(e.token_id, e.start_frame, e.end_frame) for e in ev_full] == [
        (e.token_id, e.start_frame, e.end_frame) for e in ev_chunk
    ]
    assert ilmd_full.switch_events == ilmd_chunk.switch_events


def test_pillar4_mlf_cs_text_synthesis_and_diagonal_fisher_step3(tmp_path: Path) -> None:
    """Verify SA MLF intra-word CS text synthesis + Bayesian Diagonal-Fisher Step 3 anchoring."""
    sample_texts = {
        "zul": "ngiyabonga kakhulu ngokufika ekhaya namhlanje",
        "xho": "ndiyabulela kakhulu ngokundinceda namhlanje",
        "sot": "ke leboha haholo ka thuso ya hao kajeno",
        "tsn": "ke itumelela go go bona mo toropong gompieno",
        "afr": "baie dankie vir jou hulp met die rekening vandag",
        "eng": "please confirm my bank account balance and delivery status",
        "naq": "ǃgâi tsēs ǀgôan di ǁnâugu",
    }
    records = [
        ManifestRecord(
            id=f"r_{lang}_{i}",
            audio_path=f"/tmp/{lang}_{i}.wav",
            text=txt,
            raw_text=txt,
            lang=lang,
            speaker_id=f"spk:{lang}:{i}",
            dataset="nchlt",
            split="train",
            duration_sec=3.0,
        )
        for lang, txt in sample_texts.items()
        for i in range(3)
    ]

    out_txt = tmp_path / "cs_text_adapt.txt"
    stats = generate_sa_mlf_cs_text_corpus(records, out_txt, num_lines=200, seed=42)
    assert stats["total_lines"] == 200
    assert stats["mlf_hybrids"] == 80
    assert stats["any_pair_clauses"] == 80
    assert stats["monolingual_replay"] == 40
    lines = out_txt.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 200
    # Verify real SA intra-word MLF patterns were generated (e.g. ngi-/uku-/i-/ke tlo/ge-)
    joined = "\n".join(lines)
    assert any(m in joined for m in ("ngi-", "uku-", "i-", "ke tlo ", "mo ", "confirm", "check"))

    # Verify Diagonal Fisher estimation + Step 3 Bayesian Fisher-anchored Predictor adaptation!
    torch.manual_seed(104)
    cfg = ClickFormerConfig.tiny_for_tests(vocab_size=64)
    model = ClickFormerMini(cfg)
    mono_seqs = [[5, 6, 7, 8], [10, 11, 12, 13], [20, 21, 22]]
    cs_seqs = [[5, 6, 30, 31], [10, 40, 41, 12], [20, 50, 51]]

    fisher = estimate_predictor_diagonal_fisher(
        model, mono_seqs, blank_id=0, vocab_size=64, max_sequences=32, batch_size=2
    )
    assert len(fisher) > 0
    for tensor in fisher.values():
        assert torch.isfinite(tensor).all()
        assert float(tensor.min().item()) >= 0.0

    # Anchor loss with Fisher weights must strictly exceed uniform L2 when moving high-Fisher params
    anchor_params = {n: p.detach().clone() for n, p in model.heads.predictor.named_parameters()}
    with torch.no_grad():
        for p in model.heads.predictor.parameters():
            p.add_(0.05)
    tgt = torch.tensor([[5, 6, 30, 31]], dtype=torch.long)
    lens = torch.tensor([4], dtype=torch.long)
    _, m_iso = compute_anchored_predictor_text_loss(model, tgt, lens, anchor_params, l2_anchor_lambda=0.05)
    _, m_fsh = compute_anchored_predictor_text_loss(
        model, tgt, lens, anchor_params, l2_anchor_lambda=0.05, fisher_weights=fisher, fisher_beta=2.0
    )
    assert m_fsh["loss_l2_anchor"] > m_iso["loss_l2_anchor"]

    # End-to-end Step 3 trainer run with Fisher anchoring enabled
    step3_cfg: dict[str, object] = {
        "train_predictor_only": True,
        "anchor": {"l2_anchor_lambda": 0.05, "use_fisher_anchor": True, "fisher_beta": 2.0},
        "training": {"max_steps": 4, "warmup_steps": 1, "lr": 1e-3},
    }
    trainer = ClickFormerTrainer(model, step3_cfg, output_dir=tmp_path / "ckpt_step3")
    hist = trainer.train_predictor_text_adapt(
        cs_seqs, monolingual_anchor_sequences=mono_seqs, batch_size=2, max_steps_override=3
    )
    assert len(hist) == 3
    assert all(h["used_fisher"] == 1.0 for h in hist)
    assert (tmp_path / "ckpt_step3" / "text_adapted.pt").exists()


def test_pillar5_switch_aware_metrics_and_detection_latency() -> None:
    """Verify SETER, SP-WER, directional switch matrix, latency ms, & Markdown rendering."""
    # Utterance 1: zul -> eng (misses switch-entry word "please", gets rest right)
    # Utterance 2: eng -> afr (gets switch-entry word "asseblief" right!)
    seg1 = build_tagged_word_refs_from_segments([("zul", "ngiyabonga kakhulu"), ("eng", "please confirm my account")])
    seg2 = build_tagged_word_refs_from_segments([("eng", "good morning"), ("afr", "asseblief help my")])

    hyps = [
        "ngiyabonga kakhulu police confirm my account",  # 1 substitution right at zul->eng entry!
        "good morning asseblief help my",                # 0 errors at eng->afr!
    ]
    sa = compute_switch_aware_metrics([seg1, seg2], hyps, window_radius=2)
    assert sa["num_switches"] == 2
    assert sa["seter"] == 0.5  # 1 of 2 switch-entry words wrong
    assert float(sa["sp_wer"]) > 0.0
    dmat: dict[str, dict[str, object]] = sa["directional_matrix"]  # type: ignore[assignment]
    assert dmat["bantu_to_germanic"]["seter"] == 1.0
    assert dmat["eng_to_afr"]["seter"] == 0.0

    # Verify Frame-LAL switch detection latency (true switch at frame 20; model flips at frame 23 -> 60 ms!)
    probs = np.zeros((40, 13), dtype=np.float32)
    probs[:23, LANG_TO_ID["zul"]] = 0.9
    probs[23:, LANG_TO_ID["eng"]] = 0.9
    lat = compute_switch_detection_latency_ms(probs.tolist(), switch_frame=20, target_lang="eng")
    assert lat["detected"] is True
    assert lat["detected_within_chunk"] is True
    assert lat["latency_ms"] == 60.0

    # Verify evaluate_predictions + format_eval_markdown integration
    report = evaluate_predictions(
        ["ngiyabonga kakhulu please confirm my account", "good morning asseblief help my"],
        hyps,
        ["zul", "eng"],
        tagged_word_refs=[seg1, seg2],
    )
    assert "switch_aware" in report
    md = format_eval_markdown(report)
    assert "SETER" in md and "SP-WER" in md
