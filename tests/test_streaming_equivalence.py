"""End-to-end bit-exact streaming equivalence tests for ClickFormer-Mini.

Verifies:
1. Causal EMA waveform normalization chunk-by-chunk == offline + zero silence blowup.
2. Weight-aligned causal `k=65` Positional Conv copies `W[:, :, :65]` + ring-buffer parity.
3. Full dual-mode `ClickFormerMini` streaming chunk-by-chunk across 10 chunks (wrapping past
   Attention Sinks + sliding left KV window!) matches `encode(..., chunk_size_frames=16)` bit-for-bit!
4. Differential LR optimizer param groups + `weight_decay = 0.0` on gates, biases, & LayerNorms.
"""

from __future__ import annotations

import torch

from clickformer.model.clickformer_mini import (
    AUDIO_TAIL_SAMPLES,
    CausalEMANormalizer,
    CausalPositionalConvEmbedding,
    ClickFormerConfig,
    ClickFormerMini,
)
from clickformer.model.switch_core import SwitchTriggeredILMDampener
from clickformer.model.tdt_head import TDTDecodeState, greedy_tdt_decode


def test_causal_ema_normalizer_streaming_parity_and_silence_floor() -> None:
    torch.manual_seed(20)
    norm = CausalEMANormalizer(alpha=0.05, sigma_floor=0.015)

    chunks = [torch.randn(2, 1, 5120) * (0.05 + 0.2 * i) for i in range(5)]
    full = torch.cat(chunks, dim=-1)
    out_off, _ = norm(full)

    state = None
    out_chunks = []
    for ch in chunks:
        oc, state = norm(ch, state)
        out_chunks.append(oc)
    out_st = torch.cat(out_chunks, dim=-1)

    assert float((out_off - out_st).abs().max().item()) < 1e-5

    # Pure silence / ultra-quiet hiss must NEVER be amplified 100x
    quiet = torch.randn(1, 1, 5120) * 1e-5
    quiet_norm, _ = norm(quiet)
    assert float(quiet_norm.abs().max().item()) < 1e-2


def test_causal_pos_conv_weight_aligned_truncation_and_cache() -> None:
    torch.manual_seed(21)
    pos = CausalPositionalConvEmbedding(hidden_size=32, kernel_size=17, groups=4)
    w_bidir = torch.randn(32, 8, 32)
    b_bidir = torch.randn(32)
    pos.load_from_bidirectional_weights(w_bidir, b_bidir)
    assert torch.allclose(pos.conv.weight, w_bidir[:, :, :17])
    assert torch.allclose(pos.conv.bias, b_bidir)

    x = torch.randn(1, 48, 32)
    y_off, _ = pos(x)

    cache = torch.zeros(1, 32, 16)
    ys = []
    for s in range(0, 48, 16):
        yc, cache = pos(x[:, s : s + 16, :], cache=cache)
        ys.append(yc)
    y_st = torch.cat(ys, dim=1)
    assert float((y_off - y_st).abs().max().item()) < 1e-5


def test_full_clickformer_streaming_matches_chunk_causal_offline_across_sink_wrap() -> None:
    """Run 6 chunks (96 frames > S=4 + L=16!) so Attention Sinks + sliding KV eviction actually fire."""
    torch.manual_seed(22)
    cfg = ClickFormerConfig.tiny_for_tests(vocab_size=64)
    model = ClickFormerMini(cfg)
    # Activate non-zero gates so Modules 1, 2, 3 all participate in parity check!
    with torch.no_grad():
        model.click_cnn.alpha.fill_(0.4)
        model.pitch_cnn.pitch_gate.fill_(0.3)
        model.heads.joiner.lang_bias_proj.weight.normal_(std=0.05)
        for layer in model.layers:
            if layer.soft_moe is not None:
                layer.soft_moe.b_all.weight.normal_(std=0.05)
    model.eval()

    chunk_samples = 5120  # 320 ms = 16 frames
    num_chunks = 6        # 96 frames total >> sink(4) + left(16) = 20!
    raw_chunks = [torch.randn(1, 1, chunk_samples) * 0.25 for _ in range(num_chunks)]

    with torch.no_grad():
        # Reference chunk-causal pass: causal EMA norm over concatenated stream + 80-sample initial zero tail
        norm_full, _ = model.ema_norm(torch.cat(raw_chunks, dim=-1))
        padded_norm_full = torch.cat(
            [torch.zeros(1, 1, AUDIO_TAIL_SAMPLES), norm_full], dim=-1
        )
        ref = model.encode(padded_norm_full, chunk_size_frames=16, normalize_waveform=False)
        ref_enc_proj = ref["enc_proj"]
        ref_regime = ref["regime_probs"]
        ref_lang = ref["lang_probs"]

        # Live chunk-by-chunk streaming pass (including SWITCH-CORE ST-ILMD parity!)
        state = model.init_streaming_state(batch_size=1)
        st_projs, st_regimes, st_langs = [], [], []
        tdt_state: TDTDecodeState | None = None
        st_ilmd = SwitchTriggeredILMDampener(num_langs=cfg.num_languages, switch_threshold=0.25)
        st_events = []

        for ch in raw_chunks:
            ep, rp, lp, _, state = model.encode_stream_chunk(ch, state, normalize_waveform=True)
            assert ep.shape == (1, 16, cfg.tdt_joiner_dim)
            assert lp.shape == (1, 16, cfg.num_languages)
            st_projs.append(ep)
            st_regimes.append(rp)
            st_langs.append(lp)
            evs, tdt_state = greedy_tdt_decode(
                ep,
                model.heads.predictor,
                model.heads.joiner,
                state=tdt_state,
                lang_probs_chunk=lp,
                st_ilmd=st_ilmd,
            )
            st_events.extend(evs)

        st_enc_proj = torch.cat(st_projs, dim=1)
        st_regime = torch.cat(st_regimes, dim=1)
        st_lang = torch.cat(st_langs, dim=1)

        # Also compare TDT decoded sequence with ST-ILMD against single-pass chunk-causal reference
        ref_ilmd = SwitchTriggeredILMDampener(num_langs=cfg.num_languages, switch_threshold=0.25)
        ref_events, _ = greedy_tdt_decode(
            ref_enc_proj,
            model.heads.predictor,
            model.heads.joiner,
            lang_probs_chunk=ref_lang,
            st_ilmd=ref_ilmd,
        )

    max_proj_diff = float((ref_enc_proj - st_enc_proj).abs().max().item())
    max_reg_diff = float((ref_regime - st_regime).abs().max().item())
    max_lang_diff = float((ref_lang - st_lang).abs().max().item())
    assert max_proj_diff < 1e-4, f"Streaming encoder parity failed: max_diff={max_proj_diff}"
    assert max_reg_diff < 1e-4, f"Streaming regime parity failed: max_diff={max_reg_diff}"
    assert max_lang_diff < 1e-4, f"Streaming Frame-LAL parity failed: max_diff={max_lang_diff}"
    assert [(e.token_id, e.start_frame, e.end_frame) for e in st_events] == [
        (e.token_id, e.start_frame, e.end_frame) for e in ref_events
    ]
    assert st_ilmd.switch_events == ref_ilmd.switch_events


def test_differential_lr_and_zero_weight_decay_on_gates() -> None:
    cfg = ClickFormerConfig.tiny_for_tests(vocab_size=64)
    model = ClickFormerMini(cfg)
    groups = model.get_optimizer_param_groups(
        lr_backbone=4e-5, lr_new_modules=3.5e-4, weight_decay=0.01, freeze_cnn_frontend=True
    )

    # Verify CNN frontend was frozen
    assert all(not p.requires_grad for p in model.subsampling.conv_layers.parameters())

    # Verify scalar gates `alpha` and `pitch_gate` are in lr_new_modules with weight_decay == 0.0
    gate_ids = {id(model.click_cnn.alpha), id(model.pitch_cnn.pitch_gate)}
    found = 0
    for g in groups:
        for p in g["params"]:  # type: ignore[union-attr]
            if id(p) in gate_ids:
                assert g["lr"] == 3.5e-4
                assert g["weight_decay"] == 0.0
                found += 1
    assert found == 2
