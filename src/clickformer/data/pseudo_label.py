"""Long-track VAD segmentation, 2-model consensus pseudo-labeling, and CTC forced-alignment splitting.

Covers two critical Phase-1 data-hygiene problems discovered during live HF dataset inspection:
1. `basis-ai/basis-click-speech` `conversation` split (`181.08h`, 1,489 tracks of `1–112 min` at
   48 kHz): `segment_long_audio_file_vad` streams each track in bounded `60 s` windows via
   `soundfile.SoundFile` (never OOMing on 112-minute WAVs!), splits into clean `<= 15 s` turns,
   and `filter_consensus_pseudo_labels` enforces 2-model agreement (`click-asr-omni-300m v1.1` vs.
   `omniasr-ctc-300m-v2`) with stricter margins & downweighting on `naq` (`v1.1` ~17% WER).
2. `andreoosthuizen/afrikaans-30s` (`CC-BY-4.0`, 5,603 fixed 30s overlapping chunks with 3s
   overlaps and zero word timestamps): `ctc_viterbi_align_tokens` +
   `split_overlapping_30s_chunk_by_alignment` aligns the transcript against CTC log-posteriors,
   trims the overlapping edges cleanly, and cuts at silence/word boundaries into `<= 15 s` segments.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import jiwer
import numpy as np
import soundfile as sf

from clickformer import canonicalize_lang
from clickformer.data.augment import resample_audio
from clickformer.data.normalize import NormalizationConfig, is_valid_utterance, normalize_text
from clickformer.data.splits import ManifestRecord


@dataclass
class VADTurn:
    """One speech turn segmented from a long conversational track."""

    turn_id: str
    audio_path: str
    start_sec: float
    end_sec: float
    duration_sec: float
    speaker_id: str
    lang: str


def _detect_speech_spans_rms(
    wav_16k: np.ndarray,
    *,
    sample_rate: int = 16000,
    frame_ms: int = 20,
    min_speech_sec: float = 0.6,
    min_silence_sec: float = 0.35,
    max_turn_sec: float = 15.0,
    hangover_frames: int = 8,
    abs_rms_floor: float = 0.01,
) -> list[tuple[int, int]]:
    """Adaptive RMS energy VAD returning `(start_sample, end_sample)` spans capped at `max_turn_sec`."""
    frame_len = int(sample_rate * frame_ms / 1000)
    n = wav_16k.shape[0]
    n_frames = n // frame_len
    if n_frames == 0:
        return []

    frames = wav_16k[: n_frames * frame_len].reshape(n_frames, frame_len)
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    noise_floor = float(np.percentile(rms, 20))
    peak_level = float(np.percentile(rms, 95))
    thresh = max(abs_rms_floor, noise_floor + 0.15 * max(peak_level - noise_floor, 0.0))

    active = rms >= thresh
    min_sil_frames = max(1, int(round(min_silence_sec * 1000.0 / frame_ms)))
    min_sp_frames = max(1, int(round(min_speech_sec * 1000.0 / frame_ms)))
    max_turn_frames = max(min_sp_frames, int(round(max_turn_sec * 1000.0 / frame_ms)))

    # Smooth active mask with brief silence bridging
    spans: list[tuple[int, int]] = []
    in_speech = False
    start_f = 0
    sil_count = 0

    for idx in range(n_frames):
        if active[idx]:
            if not in_speech:
                in_speech = True
                start_f = max(0, idx - 2)
            sil_count = 0
        elif in_speech:
            sil_count += 1
            if sil_count >= min_sil_frames:
                end_f = min(n_frames, idx - sil_count + hangover_frames)
                if end_f - start_f >= min_sp_frames:
                    spans.append((start_f, end_f))
                in_speech = False
                sil_count = 0

    if in_speech:
        end_f = n_frames
        if end_f - start_f >= min_sp_frames:
            spans.append((start_f, end_f))

    # Split any long span > max_turn_frames at its lowest-RMS internal frame
    capped_samples: list[tuple[int, int]] = []
    for s_f, e_f in spans:
        cur = s_f
        while e_f - cur > max_turn_frames:
            search_lo = cur + max(min_sp_frames, max_turn_frames // 3)
            search_hi = cur + max_turn_frames
            cut = search_lo + int(np.argmin(rms[search_lo:search_hi]))
            if cut - cur >= min_sp_frames:
                capped_samples.append((cur * frame_len, min(n, cut * frame_len)))
            cur = cut
        if e_f - cur >= min_sp_frames:
            capped_samples.append((cur * frame_len, min(n, e_f * frame_len)))

    return capped_samples


def segment_long_audio_file_vad(
    audio_path: str | Path,
    output_dir: str | Path,
    *,
    track_id: str,
    speaker_id: str,
    lang: str,
    target_sr: int = 16000,
    read_window_sec: float = 60.0,
    min_turn_sec: float = 1.0,
    max_turn_sec: float = 15.0,
) -> list[VADTurn]:
    """Stream-read a long (1-112 min) audio track in bounded windows and emit <=15 s 16 kHz turns."""
    src_path = Path(audio_path)
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    iso = canonicalize_lang(lang)

    turns: list[VADTurn] = []
    turn_idx = 0

    with sf.SoundFile(str(src_path), mode="r") as sf_in:
        orig_sr = int(sf_in.samplerate)
        block_frames = max(orig_sr, int(read_window_sec * orig_sr))
        block_offset_sec = 0.0

        while True:
            raw_block = sf_in.read(frames=block_frames, dtype="float32", always_2d=False)
            if raw_block is None or len(raw_block) == 0:
                break
            if raw_block.ndim > 1:
                raw_block = raw_block.mean(axis=1)

            wav_16k = (
                resample_audio(raw_block, orig_sr, target_sr)
                if orig_sr != target_sr
                else raw_block
            )
            spans = _detect_speech_spans_rms(
                wav_16k,
                sample_rate=target_sr,
                min_speech_sec=min_turn_sec,
                max_turn_sec=max_turn_sec,
            )

            for s_idx, e_idx in spans:
                seg = wav_16k[s_idx:e_idx]
                dur = float(seg.shape[0]) / float(target_sr)
                if dur < min_turn_sec or dur > max_turn_sec + 0.05:
                    continue
                turn_id = f"{track_id}_t{turn_idx:05d}"
                out_wav = out_root / f"{turn_id}.wav"
                sf.write(str(out_wav), seg, target_sr)
                turns.append(
                    VADTurn(
                        turn_id=turn_id,
                        audio_path=str(out_wav),
                        start_sec=round(block_offset_sec + s_idx / float(target_sr), 3),
                        end_sec=round(block_offset_sec + e_idx / float(target_sr), 3),
                        duration_sec=round(dur, 4),
                        speaker_id=speaker_id,
                        lang=iso,
                    )
                )
                turn_idx += 1

            block_offset_sec += float(len(raw_block)) / float(orig_sr)

    return turns


@dataclass
class ConsensusCandidate:
    """Two-teacher pseudo-label candidate (Model A = v1.1, Model B = OmniASR-v2)."""

    id: str
    audio_path: str
    lang: str
    speaker_id: str
    dataset: str
    duration_sec: float
    text_model_a: str
    text_model_b: str
    confidence_a: float = 1.0
    confidence_b: float = 1.0
    is_telephony: bool = False


def filter_consensus_pseudo_labels(
    candidates: Sequence[ConsensusCandidate],
    *,
    max_cer_disagreement: float = 0.08,
    max_wer_disagreement: float = 0.20,
    naq_max_cer_disagreement: float = 0.04,
    min_confidence: float = 0.65,
    naq_min_confidence: float = 0.80,
    naq_sample_weight: float = 0.50,
    default_sample_weight: float = 0.85,
    norm_config: NormalizationConfig | None = None,
) -> tuple[list[ManifestRecord], dict[str, int]]:
    """Retain ONLY high-agreement pseudo-labeled turns with strict `naq` confirmation-bias guards."""
    cfg = norm_config or NormalizationConfig()
    accepted: list[ManifestRecord] = []
    stats = {
        "total": len(candidates),
        "accepted": 0,
        "rejected_invalid_utterance": 0,
        "rejected_low_confidence": 0,
        "rejected_disagreement": 0,
    }

    for cand in candidates:
        iso = canonicalize_lang(cand.lang)
        norm_a = normalize_text(cand.text_model_a, lang=iso, config=cfg)
        norm_b = normalize_text(cand.text_model_b, lang=iso, config=cfg)

        ok_a, _ = is_valid_utterance(cand.duration_sec, norm_a, max_duration_sec=16.0)
        ok_b, _ = is_valid_utterance(cand.duration_sec, norm_b, max_duration_sec=16.0)
        if not (ok_a and ok_b):
            stats["rejected_invalid_utterance"] += 1
            continue

        req_conf = naq_min_confidence if iso == "naq" else min_confidence
        if min(cand.confidence_a, cand.confidence_b) < req_conf:
            stats["rejected_low_confidence"] += 1
            continue

        cer_diff = float(jiwer.cer(norm_a, norm_b))
        wer_diff = float(jiwer.wer(norm_a, norm_b))
        cer_limit = naq_max_cer_disagreement if iso == "naq" else max_cer_disagreement

        if cer_diff > cer_limit or wer_diff > max_wer_disagreement:
            stats["rejected_disagreement"] += 1
            continue

        # Prefer Model A (`click-asr-omni-300m v1.1`) canonical SA orthography when both agree
        accepted.append(
            ManifestRecord(
                id=cand.id,
                audio_path=cand.audio_path,
                text=norm_a,
                raw_text=cand.text_model_a,
                lang=iso,
                speaker_id=cand.speaker_id,
                dataset=cand.dataset,
                split="train",
                duration_sec=cand.duration_sec,
                sample_rate=16000,
                is_telephony=cand.is_telephony,
                sub_split="consensus_pseudo",
                is_pseudo_labeled=True,
                weight=naq_sample_weight if iso == "naq" else default_sample_weight,
            )
        )
        stats["accepted"] += 1

    return accepted, stats


def ctc_viterbi_align_tokens(
    ctc_log_probs: np.ndarray,
    token_ids: Sequence[int],
    *,
    blank_id: int = 0,
) -> list[tuple[int, int, int]]:
    """Exact Viterbi CTC forced alignment returning `[(token_id, start_frame, end_frame), ...]`.

    Args:
        ctc_log_probs: `(T, V)` log-probabilities from an acoustic CTC model (e.g. OmniASR / v1.1).
        token_ids: Sequence of `U` target token IDs (must satisfy `T >= U`).
    """
    t_len = int(ctc_log_probs.shape[0])
    u_len = len(token_ids)
    if t_len == 0 or u_len == 0:
        return []

    # Extended CTC state sequence: [b, y_0, b, y_1, ..., y_{U-1}, b]
    ext = [blank_id]
    for tid in token_ids:
        ext.append(int(tid))
        ext.append(blank_id)
    s_len = len(ext)
    neg_inf = -1e30

    dp = np.full((t_len, s_len), neg_inf, dtype=np.float64)
    bp = np.zeros((t_len, s_len), dtype=np.int32)

    dp[0, 0] = float(ctc_log_probs[0, blank_id])
    if s_len > 1:
        dp[0, 1] = float(ctc_log_probs[0, ext[1]])

    for t in range(1, t_len):
        for s in range(s_len):
            best_prev = s
            best_val = dp[t - 1, s]
            if s >= 1 and dp[t - 1, s - 1] > best_val:
                best_val = dp[t - 1, s - 1]
                best_prev = s - 1
            if s >= 2 and ext[s] != blank_id and ext[s] != ext[s - 2]:
                if dp[t - 1, s - 2] > best_val:
                    best_val = dp[t - 1, s - 2]
                    best_prev = s - 2
            dp[t, s] = best_val + float(ctc_log_probs[t, ext[s]])
            bp[t, s] = best_prev

    end_s = s_len - 1
    if s_len >= 2 and dp[t_len - 1, s_len - 2] > dp[t_len - 1, s_len - 1]:
        end_s = s_len - 2

    path = [0] * t_len
    cur = end_s
    for t in range(t_len - 1, -1, -1):
        path[t] = cur
        cur = int(bp[t, cur])

    # Extract start/end frame span for each non-blank token state `2*u + 1`
    spans: list[tuple[int, int, int]] = []
    for u in range(u_len):
        state_idx = 2 * u + 1
        frames = [t for t, s in enumerate(path) if s == state_idx]
        if frames:
            spans.append((int(token_ids[u]), frames[0], frames[-1] + 1))
        else:
            prev_end = spans[-1][2] if spans else 0
            spans.append((int(token_ids[u]), prev_end, min(t_len, prev_end + 1)))
    return spans


def split_overlapping_30s_chunk_by_alignment(
    waveform_1d: np.ndarray,
    words: Sequence[str],
    word_frame_spans: Sequence[tuple[int, int]],
    *,
    sample_rate: int = 16000,
    frame_shift_sec: float = 0.02,
    trim_edge_sec: float = 1.5,
    max_segment_sec: float = 14.5,
    min_segment_sec: float = 1.5,
) -> list[tuple[np.ndarray, str, float, float]]:
    """Split a fixed 30s overlapping chunk (e.g. `afrikaans-30s`) cleanly using aligned word spans.

    Trims `trim_edge_sec` from overlapping borders (3s overlap -> 1.5s trimmed on each interior
    boundary prevents duplicate words!) and splits strictly at word boundaries into `<= 14.5 s`
    utterances.

    Returns:
        List of `(segment_waveform, segment_text, start_sec, end_sec)`.
    """
    if len(words) != len(word_frame_spans) or not words:
        return []

    total_sec = float(waveform_1d.shape[0]) / float(sample_rate)
    # Keep words whose midpoint lies inside `[trim_edge_sec, total_sec - trim_edge_sec]`
    # (if clip is shorter than 3*trim_edge_sec, skip trimming)
    lo_t = trim_edge_sec if total_sec > 3.5 * trim_edge_sec else 0.0
    hi_t = (total_sec - trim_edge_sec) if total_sec > 3.5 * trim_edge_sec else total_sec

    kept: list[tuple[str, float, float]] = []
    for w, (sf_idx, ef_idx) in zip(words, word_frame_spans, strict=True):
        s_sec = max(0.0, sf_idx * frame_shift_sec)
        e_sec = min(total_sec, max(s_sec + frame_shift_sec, ef_idx * frame_shift_sec))
        mid = 0.5 * (s_sec + e_sec)
        if lo_t <= mid <= hi_t:
            kept.append((w, s_sec, e_sec))

    if not kept:
        return []

    segments: list[tuple[np.ndarray, str, float, float]] = []
    cur_words: list[str] = []
    seg_start = kept[0][1]
    seg_end = kept[0][2]

    def _emit() -> None:
        if not cur_words:
            return
        # Add 80 ms context padding safely within clip bounds
        s_pad = max(0.0, seg_start - 0.08)
        e_pad = min(total_sec, seg_end + 0.08)
        dur = e_pad - s_pad
        if dur < min_segment_sec:
            return
        s_samp = int(round(s_pad * sample_rate))
        e_samp = int(round(e_pad * sample_rate))
        segments.append((waveform_1d[s_samp:e_samp].copy(), " ".join(cur_words), round(s_pad, 3), round(e_pad, 3)))

    for w, s_sec, e_sec in kept:
        if cur_words and (e_sec - seg_start > max_segment_sec):
            _emit()
            cur_words = [w]
            seg_start = s_sec
            seg_end = e_sec
        else:
            cur_words.append(w)
            seg_end = e_sec

    _emit()
    return segments
