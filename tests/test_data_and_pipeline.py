"""End-to-end tests for Phase 1-3 data, training (Steps 1/2/3 + MCR-TDT), eval, and CPU bench."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch
from torch.utils.data import DataLoader

from clickformer import REGIME_IGNORE_INDEX
from clickformer.data.augment import (
    ClickFormerAudioAugmenter,
    ClickFormerAugmentConfig,
    TelephonyAugmentConfig,
    apply_rir_convolution,
    apply_telephony_degradation,
    generate_synthetic_rir,
    synthesize_empty_noise_clip,
)
from clickformer.data.cs_synthesis import (
    build_any_pair_cs_manifest,
    build_synthetic_cs_manifest,
    crossfade_stitch_waveforms,
    mine_organic_code_switching,
)
from clickformer.data.f0_extract import (
    extract_f0_for_manifest,
    extract_f0_frame_aligned,
    load_f0_cache,
    save_f0_cache,
)
from clickformer.data.pseudo_label import (
    ConsensusCandidate,
    ctc_viterbi_align_tokens,
    filter_consensus_pseudo_labels,
    segment_long_audio_file_vad,
    split_overlapping_30s_chunk_by_alignment,
)
from clickformer.data.splits import (
    ManifestRecord,
    SpeakerLeakageError,
    assign_speaker_disjoint_splits,
    canonicalize_speaker_id,
    concatenate_same_speaker_utterances,
    verify_zero_speaker_leakage,
)
from clickformer.eval.evaluate import evaluate_pytorch_model
from clickformer.eval.metrics import evaluate_predictions, format_eval_markdown
from clickformer.export.bench_cpu import (
    benchmark_offline_bundle_cpu,
    benchmark_streaming_bundle_cpu,
    format_benchmark_markdown,
)
from clickformer.export.to_onnx import export_clickformer_onnx
from clickformer.model.click_cnn import omniasr_output_length
from clickformer.model.clickformer_mini import ClickFormerConfig, ClickFormerMini
from clickformer.tokenizer.build_sa_vocab import (
    TokenizerBuildConfig,
    build_sa_tokenizer,
    load_sa_tokenizer,
)
from clickformer.train.trainer import (
    ClickFormerDataset,
    ClickFormerTrainer,
    LengthBucketedBatchSampler,
    collate_clickformer_batch,
)
from scripts.build_vocab_and_audit import SEED_CORPUS_BY_LANG
from scripts.prepare_all_data import prepare_manifests


def _write_tone_wav(path: Path, *, duration_sec: float = 1.2, freq_hz: float = 180.0, sr: int = 16000) -> str:
    t = np.arange(int(duration_sec * sr), dtype=np.float32) / float(sr)
    wav = (0.3 * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), wav, sr)
    return str(path)


def test_speaker_canonicalization_disjoint_splits_and_concat(tmp_path: Path) -> None:
    # NCHLT Aux1/Aux2 and Basis scripted/conversation must collapse to identical namespaces
    assert canonicalize_speaker_id("nchlt_aux1", "aux1_007", lang="zul") == "nchlt:zul:007"
    assert canonicalize_speaker_id("nchlt", "007", lang="zu") == "nchlt:zul:007"
    assert canonicalize_speaker_id("basis_conversation", "conv_spk42") == "basis:spk42"
    assert canonicalize_speaker_id("basis_scripted", "scripted_spk42") == "basis:spk42"

    # Regime ID checks: monolingual vs CS / empty noise
    cs_rec = ManifestRecord("c1", "a.wav", "ngi late", "ngi late", "zul", "s1", "swivuriso", "train", 2.0, is_code_switched=True)
    mono_rec = ManifestRecord("m1", "a.wav", "sawubona", "sawubona", "zul", "s1", "swivuriso", "train", 2.0)
    assert cs_rec.regime_id == REGIME_IGNORE_INDEX
    assert mono_rec.regime_id == 0

    # Speaker-disjoint splitting across 10 Afrikaans speakers + leakage assertion
    recs: list[ManifestRecord] = []
    for spk_i in range(10):
        for utt_i in range(3):
            wp = _write_tone_wav(tmp_path / f"afr_{spk_i}_{utt_i}.wav", duration_sec=1.5)
            recs.append(
                ManifestRecord(
                    id=f"afr_{spk_i}_{utt_i}",
                    audio_path=wp,
                    text=f"goeie more vriend nommer {utt_i}",
                    raw_text=f"Goeie môre vriend nommer {utt_i}",
                    lang="afr",
                    speaker_id=f"nchlt:afr:spk{spk_i}",
                    dataset="nchlt",
                    split="train",
                    duration_sec=1.5,
                )
            )

    train_r, dev_r, test_r = assign_speaker_disjoint_splits(recs, seed=7)
    assert len(train_r) > 0 and len(dev_r) > 0 and len(test_r) > 0
    verify_zero_speaker_leakage(train_r, dev_r, test_r)

    with pytest.raises(SpeakerLeakageError):
        verify_zero_speaker_leakage(train_r, dev_r, [train_r[0]])

    # Same-speaker concatenation merges 3x 1.5s clips per speaker into <= 12 s WAVs without speaker mixing
    stitched = concatenate_same_speaker_utterances(train_r, tmp_path / "concat_out", target_max_sec=10.0)
    assert len(stitched) > 0
    train_spks = {r.speaker_id for r in train_r}
    for s_rec in stitched:
        assert s_rec.speaker_id in train_spks
        assert 3.0 <= s_rec.duration_sec <= 10.5
        assert Path(s_rec.audio_path).exists()


def test_augment_preserves_length_and_empty_noise_pops() -> None:
    rng = np.random.default_rng(0)
    wav = rng.standard_normal(16320).astype(np.float32) * 0.2

    tel = apply_telephony_degradation(wav, config=TelephonyAugmentConfig(prob=1.0), rng=rng)
    assert tel.shape == wav.shape and tel.dtype == np.float32

    rir = generate_synthetic_rir(rng, sample_rate=16000, rt60_sec=0.25)
    rev = apply_rir_convolution(wav, rir)
    assert rev.shape == wav.shape and np.isfinite(rev).all()

    aug = ClickFormerAudioAugmenter(
        ClickFormerAugmentConfig(
            telephony=TelephonyAugmentConfig(prob=1.0),
            musan_rir_prob=1.0,
            rir_prob=1.0,
        ),
        seed=1,
    )
    out = aug(wav, is_telephony=False)
    assert out.shape == wav.shape and np.max(np.abs(out)) <= 1.0

    noise_clip = synthesize_empty_noise_clip(24000, rng=rng, include_transient_pops=True)
    assert noise_clip.shape == (24000,) and np.max(np.abs(noise_clip)) <= 1.0


def test_f0_frame_aligned_extraction_and_cache(tmp_path: Path) -> None:
    # 0.6 s voiced 180 Hz tone followed by 0.4 s silence
    sr = 16000
    t = np.arange(int(0.6 * sr), dtype=np.float32) / float(sr)
    voiced = 0.4 * np.sin(2.0 * np.pi * 180.0 * t).astype(np.float32)
    sil = np.zeros(int(0.4 * sr), dtype=np.float32)
    wav = np.concatenate([voiced, sil], axis=0)

    feats = extract_f0_frame_aligned(wav, sample_rate=sr, backend="autocorr")
    expected_t = int(omniasr_output_length(wav.shape[0]))
    assert feats.shape == (expected_t, 3)
    assert feats.dtype == np.float16
    # Majority of first half should be voiced; trailing silence should be unvoiced
    assert float(feats[:20, 2].mean()) > 0.7
    assert float(feats[-12:, 2].mean()) < 0.2

    cache_path = save_f0_cache(feats, tmp_path / "f0.npy")
    loaded = load_f0_cache(cache_path)
    assert loaded.shape == (expected_t, 3) and loaded.dtype == np.float32


def test_organic_cs_mining_and_crossfade_synthesis(tmp_path: Path) -> None:
    w_zu = _write_tone_wav(tmp_path / "zu.wav", duration_sec=1.5, freq_hz=170.0)
    w_en = _write_tone_wav(tmp_path / "en.wav", duration_sec=1.2, freq_hz=210.0)

    recs = [
        ManifestRecord("cs1", w_zu, "ngicela uku-checka i-account yami tomorrow", "raw", "zul", "s1", "swivuriso", "train", 1.5),
        ManifestRecord("mo1", w_zu, "ngicela amanzi apholile namhlanje", "raw", "zul", "s2", "swivuriso", "train", 1.5),
        ManifestRecord("en1", w_en, "please check my account tomorrow", "raw", "eng", "s3", "nchlt", "train", 1.2),
    ]
    flagged, hits = mine_organic_code_switching(recs)
    assert len(hits) == 1 and hits[0]["id"] == "cs1"
    assert flagged[0].is_code_switched is True and flagged[0].regime_id == REGIME_IGNORE_INDEX
    assert flagged[1].is_code_switched is False and flagged[1].regime_id == 0

    stitched = crossfade_stitch_waveforms(np.ones(8000, dtype=np.float32) * 0.2, np.ones(8000, dtype=np.float32) * 0.4)
    assert stitched.shape[0] < 16000 and np.isfinite(stitched).all()

    synth = build_synthetic_cs_manifest([flagged[1]], [flagged[2]], tmp_path / "cs_wavs", num_samples=2)
    assert len(synth) == 2
    assert all(r.is_code_switched and r.regime_id == REGIME_IGNORE_INDEX for r in synth)

    # Verify ANY-PAIR switching covers Nguni<->Sotho, Bantu<->{eng,afr}, afr<->eng, naq<->any & A->B->A!
    w_clip = _write_tone_wav(tmp_path / "short.wav", duration_sec=1.2, freq_hz=190.0)
    multi_train = [
        ManifestRecord(f"r_{lg}", w_clip, f"hello {lg}", f"hello {lg}", lg, f"spk_{lg}", "unit", "train", 1.2)
        for lg in ("zul", "xho", "sot", "tsn", "ven", "tso", "afr", "eng", "naq")
    ]
    any_cs = build_any_pair_cs_manifest(
        multi_train, tmp_path / "cs_any", num_samples=60, max_duration_sec=10.0, triple_switch_prob=0.35, seed=123
    )
    assert len(any_cs) == 60
    assert all(r.is_code_switched and r.regime_id == REGIME_IGNORE_INDEX for r in any_cs)
    sub_splits = [r.sub_split for r in any_cs]
    # Confirm all 4 switching categories + 3-segment A->B->A switches actually occurred!
    assert any(s.startswith(("afr_eng", "eng_afr")) for s in sub_splits)
    assert any(
        (s.split("_")[0] in {"zul", "xho"} and s.split("_")[1] in {"sot", "tsn", "ven", "tso"})
        or (s.split("_")[0] in {"sot", "tsn", "ven", "tso"} and s.split("_")[1] in {"zul", "xho"})
        for s in sub_splits
    )
    assert any(
        (s.split("_")[0] in {"zul", "xho", "sot", "tsn", "ven", "tso"} and s.split("_")[1] in {"eng", "afr"})
        or (s.split("_")[0] in {"eng", "afr"} and s.split("_")[1] in {"zul", "xho", "sot", "tsn", "ven", "tso"})
        for s in sub_splits
    )
    assert any("naq" in s.split("_") for s in sub_splits)
    assert any(len(s.split("_")) == 3 for s in sub_splits)


def test_vad_long_track_consensus_filter_and_ctc_30s_splitter(tmp_path: Path) -> None:
    # 1. Synthetic 48 kHz recording with two speech bursts separated by silence
    sr_48 = 48000
    t_sp = np.arange(int(2.0 * sr_48), dtype=np.float32) / float(sr_48)
    burst = (0.35 * np.sin(2.0 * np.pi * 220.0 * t_sp)).astype(np.float32)
    sil = np.zeros(int(1.2 * sr_48), dtype=np.float32)
    long_wav = np.concatenate([sil, burst, sil, burst, sil], axis=0)
    long_path = tmp_path / "conv_48k.wav"
    sf.write(str(long_path), long_wav, sr_48)

    turns = segment_long_audio_file_vad(
        long_path,
        tmp_path / "turns",
        track_id="trk1",
        speaker_id="basis:spk9",
        lang="xho",
        read_window_sec=5.0,
        min_turn_sec=0.8,
        max_turn_sec=5.0,
    )
    assert len(turns) == 2
    assert all(0.8 <= t.duration_sec <= 5.05 for t in turns)

    # 2. 2-model consensus filter with stricter naq guard
    cands = [
        ConsensusCandidate("ok_zu", turns[0].audio_path, "zul", "basis:s1", "basis_conv", 2.0, "ngicela amanzi", "ngicela amanzi", 0.9, 0.88),
        ConsensusCandidate("bad_zu", turns[0].audio_path, "zul", "basis:s1", "basis_conv", 2.0, "ngicela amanzi", "sawubona mngani", 0.9, 0.9),
        ConsensusCandidate("ok_naq", turns[1].audio_path, "naq", "basis:s2", "basis_conv", 2.0, "ǃgâi tsēs", "ǃgâi tsēs", 0.92, 0.90),
        ConsensusCandidate("lowconf_naq", turns[1].audio_path, "naq", "basis:s2", "basis_conv", 2.0, "ǃgâi tsēs", "ǃgâi tsēs", 0.70, 0.70),
    ]
    accepted, stats = filter_consensus_pseudo_labels(cands)
    assert stats["accepted"] == 2
    by_id = {r.id: r for r in accepted}
    assert "ok_zu" in by_id and "ok_naq" in by_id
    assert by_id["ok_naq"].weight == 0.50 and by_id["ok_naq"].is_pseudo_labeled is True

    # 3. CTC Viterbi alignment + 30s overlapping chunk boundary trimming
    t_len, vocab = 30, 8
    log_probs = np.full((t_len, vocab), -5.0, dtype=np.float32)
    log_probs[:, 0] = -0.05  # blank default
    for t_i, tok in [(4, 2), (5, 2), (12, 3), (20, 4), (21, 4)]:
        log_probs[t_i, :] = -5.0
        log_probs[t_i, tok] = -0.05
    spans = ctc_viterbi_align_tokens(log_probs, [2, 3, 4], blank_id=0)
    assert len(spans) == 3
    assert spans[0][1] <= 5 and spans[1][1] == 12 and spans[2][1] >= 20

    # Split 30s synthetic audio using word spans (trimming 1.5s overlapping borders!)
    wav_30s = np.zeros(30 * 16000, dtype=np.float32)
    words = [f"woord{i}" for i in range(15)]
    word_spans = [(i * 100, i * 100 + 80) for i in range(15)]  # 2.0 s per word @ 50 Hz
    segs = split_overlapping_30s_chunk_by_alignment(
        wav_30s, words, word_spans, trim_edge_sec=1.5, max_segment_sec=14.0
    )
    assert len(segs) >= 2
    assert all(seg[0].shape[0] <= int(14.5 * 16000) for seg in segs)
    # First overlapping edge word `woord0` (midpoint 0.8s < 1.5s) must be trimmed!
    assert "woord0" not in " ".join(s[1] for s in segs)


def test_trainer_steps_1_2_3_eval_and_cpu_bench_end_to_end(tmp_path: Path) -> None:
    torch.manual_seed(42)
    # Build tiny protected SA tokenizer
    tok_dir = tmp_path / "tok"
    corpus = {lang: lines * 25 for lang, lines in SEED_CORPUS_BY_LANG.items()}
    build_info = build_sa_tokenizer(corpus, tok_dir, config=TokenizerBuildConfig(vocab_size=512))
    tok_path = Path(str(build_info["model_path"]))
    sp = load_sa_tokenizer(tok_path)
    vocab_size = sp.get_piece_size()

    # Build small multi-language WAV manifest (including 1 empty-noise clip!)
    raw_recs: list[ManifestRecord] = []
    samples = [
        ("u1", "zul", "ngicela amanzi", "s1", False),
        ("u2", "naq", "ǃgâi tsēs", "s2", False),
        ("u3", "afr", "goeie more", "s3", False),
        ("u4", "eng", "check account", "s4", False),
        ("u5", "zul", "", "noise", True),
    ]
    for rid, lang, txt, spk, is_empty in samples:
        wp = _write_tone_wav(tmp_path / "wavs" / f"{rid}.wav", duration_sec=0.5)
        raw_recs.append(
            ManifestRecord(
                id=rid,
                audio_path=wp,
                text=txt,
                raw_text=txt,
                lang=lang,
                speaker_id=f"test:{spk}",
                dataset="unit",
                split="train",
                duration_sec=0.5,
                is_empty_noise=is_empty,
            )
        )

    recs_with_f0 = extract_f0_for_manifest(raw_recs, tmp_path / "f0", backend="autocorr", num_workers=1)
    ds = ClickFormerDataset(recs_with_f0, tok_path)
    sampler = LengthBucketedBatchSampler(recs_with_f0, max_batch_seconds=4.0, max_audio_sec=5.0, lang_sampling_alpha=0.5)
    loader = DataLoader(ds, batch_sampler=sampler, collate_fn=collate_clickformer_batch)

    # --- Step 1: Frozen-backbone & frozen Modules 1-3 head warmup ---
    model = ClickFormerMini(ClickFormerConfig.tiny_for_tests(vocab_size=vocab_size))
    step1_cfg: dict[str, object] = {
        "freeze_backbone": True,
        "freeze_modules_1_to_3": True,
        "loss": {"w_tdt": 1.0, "w_ctc": 0.3, "w_f0": 0.0, "lambda_reg": 0.0, "lambda_bal": 0.0, "lambda_mcr": 0.0},
        "training": {"max_steps": 2, "lr_heads": 5e-4, "warmup_steps": 1, "chunk_sampling": {"full": 1.0}},
    }
    t1 = ClickFormerTrainer(model, step1_cfg, output_dir=tmp_path / "ckpt_s1", device=torch.device("cpu"))
    h1 = t1.train_audio_steps(loader, max_steps_override=2)
    assert len(h1) == 2 and all(np.isfinite(m["loss_total"]) for m in h1)
    assert float(model.click_cnn.alpha.item()) == 0.0
    assert float(model.pitch_cnn.pitch_gate.item()) == 0.0

    # --- Step 2: Dual-mode joint training WITH In-Place MCR-TDT + F0 + Soft-MoE CE ---
    for p in model.parameters():
        p.requires_grad_(True)
    step2_cfg: dict[str, object] = {
        "freeze_backbone": False,
        "freeze_cnn_frontend": True,
        "freeze_modules_1_to_3": False,
        "loss": {"w_tdt": 1.0, "w_ctc": 0.3, "w_f0": 0.15, "lambda_reg": 0.05, "lambda_bal": 0.01, "lambda_mcr": 0.25},
        "training": {
            "max_steps": 2,
            "lr_backbone": 1e-4,
            "lr_new_modules": 5e-4,
            "warmup_steps": 1,
            "chunk_sampling": {"320ms": 1.0},  # Force streaming chunk -> exercises In-Place MCR-TDT!
        },
    }
    t2 = ClickFormerTrainer(model, step2_cfg, output_dir=tmp_path / "ckpt_s2", device=torch.device("cpu"))
    h2 = t2.train_audio_steps(loader, max_steps_override=2)
    assert len(h2) == 2
    assert all("loss_mcr" in m and np.isfinite(m["loss_mcr"]) for m in h2)
    telem = t2.collect_diagnostic_telemetry(loader, max_batches=2)
    assert "router" in telem and (tmp_path / "ckpt_s2" / "telemetry_step_2.json").exists()

    # --- Step 3: L2-anchored text-only Predictor adaptation ---
    enc_w_before = model.layers[0].attention.q_proj.weight.detach().clone()
    joiner_w_before = model.heads.joiner.out_proj.weight.detach().clone()
    step3_cfg: dict[str, object] = {
        "train_predictor_only": True,
        "anchor": {"l2_anchor_lambda": 0.05},
        "training": {"max_steps": 2, "lr": 1e-3, "warmup_steps": 0},
    }
    t3 = ClickFormerTrainer(model, step3_cfg, output_dir=tmp_path / "ckpt_s3", device=torch.device("cpu"))
    seqs = [sp.encode_as_ids(s) for s in ["ngicela account", "please check amanzi"]]
    h3 = t3.train_predictor_text_adapt(seqs, batch_size=2, max_steps_override=2)
    assert len(h3) == 2 and all(np.isfinite(m["loss_text_lm"]) for m in h3)
    assert torch.equal(model.layers[0].attention.q_proj.weight.detach(), enc_w_before)
    assert torch.equal(model.heads.joiner.out_proj.weight.detach(), joiner_w_before)

    # --- Evaluation (TDT + built-in CTC ablation + extended metrics) ---
    rep_tdt, _ = evaluate_pytorch_model(model, recs_with_f0[:3], tok_path, mode="320ms", head="tdt")
    rep_ctc, _ = evaluate_pytorch_model(model, recs_with_f0[:3], tok_path, mode="full", head="ctc")
    assert "overall" in rep_tdt and "speed" in rep_tdt and "overall" in rep_ctc

    rich_report = evaluate_predictions(
        references=["ngicela uku checka account e khayelitsha", "ǃgâi tsēs", ""],
        hypotheses=["ngicela uku checka account e khayelitsha", "ǃgâi tsēs", ""],
        langs=["zul", "naq", "zul"],
        tagged_references=["ngicela uku checka [[EN]]account[[/EN]] e khayelitsha", "ǃgâi tsēs", ""],
        cmis=[20.0, 0.0, 0.0],
        entities=["khayelitsha", "account"],
        total_audio_sec=10.0,
        total_compute_sec=1.0,
    )
    assert rich_report["empty_noise"]["false_positive_rate"] == 0.0
    assert rich_report["code_switching"]["switch_span_recall"] == 1.0
    assert rich_report["entity_recall"]["recall"] == 1.0
    assert rich_report["speed"]["rtfx"] == 10.0
    md = format_eval_markdown(rich_report)
    assert "RTFx" in md and "Empty-Noise" in md

    # --- Export tiny ONNX & run CPU offline + 320 ms streaming benchmarker ---
    onnx_dir = tmp_path / "onnx"
    paths = export_clickformer_onnx(model.eval(), onnx_dir, quantize_int8=True)
    off_b = benchmark_offline_bundle_cpu(
        str(paths["encoder_offline_int8"]),
        str(paths["predictor_fp32"]),
        str(paths["joiner_fp32"]),
        tok_path,
        durations_sec=(1.0,),
        num_warmup=1,
        num_runs=2,
        num_threads=1,
    )
    str_b = benchmark_streaming_bundle_cpu(
        str(paths["encoder_stream_int8"]),
        str(paths["predictor_fp32"]),
        str(paths["joiner_fp32"]),
        tok_path,
        num_warmup_chunks=1,
        num_chunks=3,
        num_threads=1,
    )
    assert off_b["benchmarks"]["1s"]["p50_ms"] > 0
    assert str_b["e2e_p50_latency_ms"] > 320.0
    assert "Live Streaming Mode" in format_benchmark_markdown(off_b, str_b)


def test_prepare_all_data_drops_forbidden_and_builds_manifests(tmp_path: Path) -> None:
    recs: list[ManifestRecord] = []
    for i in range(6):
        wp = _write_tone_wav(tmp_path / "raw" / f"afr_{i}.wav", duration_sec=1.2)
        recs.append(
            ManifestRecord(f"afr_{i}", wp, "goeie more vriend", "Goeie môre vriend!", "afr", f"spk{i}", "nchlt", "train", 1.2)
        )
    # Inject a forbidden CC-BY-SA / NC training record to confirm hard exclusion
    wp_bad = _write_tone_wav(tmp_path / "raw" / "bad.wav", duration_sec=1.2)
    recs.append(ManifestRecord("bad1", wp_bad, "hallo", "hallo", "afr", "badspk", "openslr-32", "train", 1.2))

    summary = prepare_manifests(
        recs,
        tmp_path / "prepared",
        concat_short_langs=("afr",),
        extract_f0=True,
        f0_backend="autocorr",
        num_workers=1,
    )
    assert summary["dropped_forbidden_license"] == 1
    assert (tmp_path / "prepared" / "train.jsonl").exists()
    assert (tmp_path / "prepared" / "dev.jsonl").exists()
    assert (tmp_path / "prepared" / "test.jsonl").exists()
    assert (tmp_path / "prepared" / "data_summary.json").exists()
