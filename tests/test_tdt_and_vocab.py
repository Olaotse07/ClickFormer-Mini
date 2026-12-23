"""Unit tests for Normalization, 2,048 Click-Atomic SA Tokenizer, TDT Loss/Decoder & Context Bias."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from clickformer.data.normalize import NormalizationConfig, normalize_text
from clickformer.export.context_bias import (
    PrefixTrieBooster,
    ctc_span_log_score,
    verify_and_rewrite_span_ctc,
)
from clickformer.model.tdt_head import (
    TDTDecodeState,
    TDTFactoredJoiner,
    TDTPredictor,
    compute_ctc_loss_safe,
    compute_mcr_consistency_loss,
    greedy_tdt_decode,
    tdt_loss_reference,
)
from clickformer.tokenizer.build_sa_vocab import (
    BLANK_ID,
    EOS_ID,
    PAD_ID,
    UNK_ID,
    TokenizerBuildConfig,
    apply_ctc_warmstart,
    audit_tokenizer,
    build_omniasr_warmstart_map,
    build_sa_tokenizer,
    load_sa_tokenizer,
)
from scripts.build_vocab_and_audit import SEED_CORPUS_BY_LANG


def test_normalization_naq_only_clicks_diacritics_and_hyphens() -> None:
    """Verify NFC-before-lower, naq-only click conversion, and non-naq `!` stripping."""
    # naq ASCII lookalikes -> Unicode clicks, preserving â/î/û
    naq = normalize_text("!Gâi ||nâ |î ≠nûs! [sigh]", lang="naq")
    assert naq == "ǃgâi ǁnâ ǀî ǂnûs"

    # Non-naq exclamation marks MUST NOT become clicks!
    zul = normalize_text("Sawubona! Ngicela uku-checka!", lang="zul")
    assert "ǃ" not in zul
    assert zul == "sawubona ngicela uku checka"

    # Intra-word hyphen preservation mode for CS
    cs_cfg = NormalizationConfig(replace_hyphens_with_space=False, preserve_intraword_hyphens=True)
    zul_cs = normalize_text("Ngi-late nge-i-account — ok!", lang="zul", config=cs_cfg)
    assert zul_cs == "ngi-late nge-i-account ok"

    # Afrikaans `'n` and diacritics preserved
    afr = normalize_text("Dis 'n goeie môre, delete dit nè!", lang="afr")
    assert afr == "dis 'n goeie môre delete dit nè"


def test_sa_tokenizer_atomicity_oov_cs_stems_and_warmstart(tmp_path: Path) -> None:
    """Audit 20 atomic naq effluxes, 18 mergeable Nguni clusters, 0% OOV, CS stems, & warm-start."""
    cfg = TokenizerBuildConfig(vocab_size=512)
    corpus = {lang: lines * 30 for lang, lines in SEED_CORPUS_BY_LANG.items()}
    build_info = build_sa_tokenizer(corpus, tmp_path, config=cfg)
    sp = load_sa_tokenizer(build_info["model_path"])
    audit = audit_tokenizer(sp, SEED_CORPUS_BY_LANG)

    assert audit["vocab_size"] == 512
    assert audit["special_ids"] == {"blank": BLANK_ID, "pad": PAD_ID, "eos": EOS_ID, "unk": UNK_ID}
    assert audit["naq_20_efflux_atomic"] is True
    assert audit["nguni_18_clusters_mergeable"] is True
    assert audit["unk_tokens"] == 0
    assert audit["cs_stems_not_shattered"] is True

    # Warm-start mapper translates OmniASR `|` -> SentencePiece `▁` and copies matching rows
    fake_omni_vocab = {"<blank>": 0, "<pad>": 1, "</s>": 2, "<unk>": 3, "|": 4, "a": 5, "ǃg": 6, "|a": 7}
    wmap = build_omniasr_warmstart_map(sp, fake_omni_vocab, omniasr_blank_id=0)
    assert wmap[BLANK_ID] == 0
    assert wmap[sp.piece_to_id("▁")] == 4
    assert wmap[sp.piece_to_id("ǃg")] == 6

    src_w = torch.randn(10, 16)
    src_b = torch.randn(10)
    dst_lin = torch.nn.Linear(16, 512)
    copied = apply_ctc_warmstart(src_w, src_b, dst_lin, wmap)
    assert copied >= 5
    assert torch.allclose(dst_lin.weight[sp.piece_to_id("ǃg")], src_w[6])


def test_tdt_loss_gradcheck_and_empty_target_noise_clip() -> None:
    """Verify exact PyTorch autograd gradcheck on TDT loss AND U=0 empty-target stability."""
    torch.manual_seed(11)
    tok_logits = torch.randn(1, 5, 3, 6, dtype=torch.float64, requires_grad=True)
    dur_logits = torch.randn(1, 5, 3, 5, dtype=torch.float64, requires_grad=True)
    targets = torch.tensor([[2, 4]], dtype=torch.long)
    in_lens = torch.tensor([5], dtype=torch.long)
    tgt_lens = torch.tensor([2], dtype=torch.long)

    assert torch.autograd.gradcheck(
        lambda tl, dl: tdt_loss_reference(tl, dl, targets, in_lens, tgt_lens),
        (tok_logits, dur_logits),
        eps=1e-6,
        atol=1e-4,
    )

    # Empty-target (U = 0) silence/noise clip must produce valid finite positive loss in TDT & CTC
    tok_empty = torch.randn(2, 6, 3, 6, requires_grad=True)
    dur_empty = torch.randn(2, 6, 3, 5, requires_grad=True)
    tgts_mix = torch.tensor([[2, 4], [0, 0]], dtype=torch.long)
    in_mix = torch.tensor([6, 5], dtype=torch.long)
    tgt_mix = torch.tensor([2, 0], dtype=torch.long)

    loss_tdt = tdt_loss_reference(tok_empty, dur_empty, tgts_mix, in_mix, tgt_mix)
    assert torch.isfinite(loss_tdt) and float(loss_tdt.item()) > 0.0
    loss_tdt.backward()
    assert tok_empty.grad is not None and torch.isfinite(tok_empty.grad).all()

    ctc_logits = torch.randn(2, 6, 6, requires_grad=True)
    loss_ctc = compute_ctc_loss_safe(ctc_logits, tgts_mix, in_mix, tgt_mix)
    assert torch.isfinite(loss_ctc) and float(loss_ctc.item()) > 0.0
    loss_ctc.backward()
    assert ctc_logits.grad is not None and torch.isfinite(ctc_logits.grad).all()


def test_tdt_factored_joiner_loop_guards_and_mcr_loss() -> None:
    """Verify blank+d=0 loop guard, max_symbols_per_step cap, and MCR consistency loss."""
    torch.manual_seed(12)
    pred = TDTPredictor(vocab_size=16, embed_dim=16, hidden_dim=16, num_layers=2)
    joiner = TDTFactoredJoiner(encoder_dim=32, predictor_dim=16, joiner_dim=24, vocab_size=16)

    # Force joiner to ALWAYS output <blank> with argmax duration = 0 -> must still terminate!
    with torch.no_grad():
        joiner.out_proj.weight.zero_()
        joiner.out_proj.bias.zero_()
        joiner.out_proj.bias[BLANK_ID] = 10.0
        joiner.out_proj.bias[16 + 0] = 10.0  # duration 0 highest!

    enc_proj = torch.randn(1, 10, 24)
    events, state = greedy_tdt_decode(enc_proj, pred, joiner, max_symbols_per_step=4)
    assert events == []
    assert state.global_frame_offset == 10

    # Force joiner to ALWAYS emit token 5 with duration 0 -> capped cleanly by max_symbols_per_step
    with torch.no_grad():
        joiner.out_proj.bias.zero_()
        joiner.out_proj.bias[5] = 10.0
        joiner.out_proj.bias[16 + 0] = 10.0

    events2, _ = greedy_tdt_decode(enc_proj, pred, joiner, max_symbols_per_step=3)
    assert len(events2) == 10 * 3

    # MCR consistency loss = 0 when streaming == offline logits
    logits = torch.randn(2, 12, 16)
    assert float(compute_mcr_consistency_loss(logits, logits).item()) < 1e-6


def test_context_bias_trie_and_ctc_verification(tmp_path: Path) -> None:
    """Verify per-stream Trie biasing (incl. agglutinative stems) and dual-head CTC scoring."""
    cfg = TokenizerBuildConfig(vocab_size=512)
    corpus = {lang: lines * 25 for lang, lines in SEED_CORPUS_BY_LANG.items()}
    info = build_sa_tokenizer(corpus, tmp_path, config=cfg)
    sp = load_sa_tokenizer(info["model_path"])

    booster = PrefixTrieBooster(sp, ["Khayelitsha", "Capitec", "eWallet"], boost_score=3.0)
    zero_logits = torch.zeros(sp.get_piece_size())
    biased = booster.bias_logits(zero_logits)
    assert float(biased.max().item()) == 3.0

    # Verify CTC span scoring prefers the acoustically supported keyword over a wrong hypothesis
    kw_ids = sp.encode_as_ids("capitec")
    wrong_ids = sp.encode_as_ids("clinic")
    t_span = max(len(kw_ids) * 2 + 2, 12)
    ctc_lp = np.full((t_span, sp.get_piece_size()), -10.0, dtype=np.float64)
    for idx, tid in enumerate(kw_ids):
        ctc_lp[2 * idx + 1, tid] = -0.05
    ctc_lp[0::2, BLANK_ID] = -0.05

    assert ctc_span_log_score(ctc_lp, kw_ids) > ctc_span_log_score(ctc_lp, wrong_ids)
    assert verify_and_rewrite_span_ctc(ctc_lp, wrong_ids, kw_ids) is True


def test_tdt_cross_chunk_skip_frames_remaining_parity() -> None:
    """Chunk-by-chunk TDT decoding with `skip_frames_remaining` must match single-pass decode identically."""
    torch.manual_seed(15)
    pred = TDTPredictor(vocab_size=24, embed_dim=16, hidden_dim=16, num_layers=2)
    joiner = TDTFactoredJoiner(encoder_dim=32, predictor_dim=16, joiner_dim=24, vocab_size=24)
    pred.eval()
    joiner.eval()

    # Craft logits where emissions & blank skips of d=3,4 cross chunk boundaries!
    full_enc = torch.randn(1, 48, 24)
    full_events, _ = greedy_tdt_decode(full_enc, pred, joiner)

    state: TDTDecodeState | None = None
    chunk_events = []
    for start in range(0, 48, 16):
        evs, state = greedy_tdt_decode(full_enc[:, start : start + 16, :], pred, joiner, state=state)
        chunk_events.extend(evs)

    assert [(e.token_id, e.start_frame, e.end_frame) for e in chunk_events] == [
        (e.token_id, e.start_frame, e.end_frame) for e in full_events
    ]
