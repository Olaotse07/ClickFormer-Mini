"""Phase 1 GPU Driver for `basis_conversation` 2-Model Consensus & `afrikaans-30s` CTC Forced Alignment.

Runs on a single Colab L4 / T4 / RTX 4090 GPU before Phase 2 training:
1. `--task basis-consensus`:
   Reads `data/raw/basis_conversation_unlabeled_turns.jsonl`, transcribes each <=15 s turn with
   two teacher CTC checkpoints (`--model-a`, default `Olaotse07/click-asr-omni-300m`; `--model-b`,
   default `hf-audio/omniasr-ctc-300m-v2`), computes per-utterance frame-peak confidence, and
   filters strictly through `filter_consensus_pseudo_labels` (strict `naq` margin + `0.50` weight).
2. `--task align-afr30s`:
   Reads raw 30 s overlapping chunks from `data/raw/afrikaans_30s_*.jsonl`, computes CTC log-probs
   via `--model-a`, aligns words with `ctc_viterbi_align_tokens`, trims 1.5 s overlapping edges,
   and writes clean `<= 14.5 s` utterances via `split_overlapping_30s_chunk_by_alignment`.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from tqdm import tqdm

from clickformer.data.augment import resample_audio
from clickformer.data.pseudo_label import (
    ConsensusCandidate,
    ctc_viterbi_align_tokens,
    filter_consensus_pseudo_labels,
    split_overlapping_30s_chunk_by_alignment,
)
from clickformer.data.splits import ManifestRecord, read_manifest, write_manifest

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

TARGET_SR = 16000


def _load_audio_16k(path: str) -> np.ndarray:
    arr, sr = sf.read(path, dtype="float32")
    if arr.ndim > 1:
        arr = arr.mean(axis=1)
    if sr != TARGET_SR:
        arr = resample_audio(arr, sr, TARGET_SR)
    return np.ascontiguousarray(arr, dtype=np.float32)


def _load_hf_ctc_model(model_id: str, device: torch.device):
    """Load an AutoModelForCTC + AutoProcessor pair (OmniASR / Wav2Vec2-style) onto `device`."""
    from transformers import AutoModelForCTC, AutoProcessor

    logger.info("Loading CTC teacher %s onto %s...", model_id, device)
    processor = AutoProcessor.from_pretrained(model_id)
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    model = AutoModelForCTC.from_pretrained(model_id, torch_dtype=dtype).to(device)
    model.eval()
    return model, processor


@torch.no_grad()
def _infer_ctc_text_and_conf(
    model,
    processor,
    wav_16k: np.ndarray,
    device: torch.device,
) -> tuple[str, float, np.ndarray]:
    """Run single-utterance CTC forward returning `(decoded_text, mean_peak_conf, log_probs_np)`."""
    inputs = processor(wav_16k, sampling_rate=TARGET_SR, return_tensors="pt")
    input_values = inputs["input_values"].to(device=device, dtype=model.dtype)
    with torch.autocast(
        device_type=device.type,
        dtype=torch.bfloat16,
        enabled=(device.type == "cuda" and model.dtype == torch.bfloat16),
    ):
        logits = model(input_values).logits[0].float()  # (T, V)
    log_probs = F.log_softmax(logits, dim=-1)
    probs = log_probs.exp()
    peak_probs, pred_ids = probs.max(dim=-1)
    mean_conf = float(peak_probs.mean().item())
    text = processor.batch_decode(pred_ids.unsqueeze(0))[0]
    return text, mean_conf, log_probs.cpu().numpy()


@torch.no_grad()
def _infer_ctc_batch_text_and_conf(
    model,
    processor,
    wavs_16k: list[np.ndarray],
    device: torch.device,
) -> list[tuple[str, float]]:
    """Run batched CTC inference returning `(decoded_text, mean_peak_conf)` per utterance."""
    if not wavs_16k:
        return []
    inputs = processor(
        wavs_16k,
        sampling_rate=TARGET_SR,
        return_tensors="pt",
        padding=True,
    )
    input_values = inputs["input_values"].to(device=device, dtype=model.dtype)
    attn_mask = inputs.get("attention_mask")
    if attn_mask is not None:
        attn_mask = attn_mask.to(device=device)

    with torch.autocast(
        device_type=device.type,
        dtype=torch.bfloat16,
        enabled=(device.type == "cuda" and model.dtype == torch.bfloat16),
    ):
        logits = (
            model(input_values, attention_mask=attn_mask).logits.float()
            if attn_mask is not None
            else model(input_values).logits.float()
        )

    raw_lens = torch.tensor([w.shape[0] for w in wavs_16k], dtype=torch.long, device=device)
    if hasattr(model, "_get_feat_extract_output_lengths"):
        out_lens = model._get_feat_extract_output_lengths(raw_lens).clamp(min=1, max=logits.shape[1]).tolist()
    else:
        out_lens = [max(1, min(logits.shape[1], int(round(w.shape[0] / 320.0)))) for w in wavs_16k]

    probs = F.softmax(logits, dim=-1)
    peak_probs, pred_ids = probs.max(dim=-1)  # (B, T)

    results: list[tuple[str, float]] = []
    for i, t_len in enumerate(out_lens):
        mean_conf = float(peak_probs[i, :t_len].mean().item())
        text = processor.batch_decode(pred_ids[i : i + 1, :t_len])[0]
        results.append((text, mean_conf))
    return results


def run_basis_consensus(
    turns_jsonl: Path,
    output_manifest: Path,
    *,
    model_a_id: str,
    model_b_id: str,
    device: torch.device,
    batch_size: int = 32,
    shard_index: int = 0,
    num_shards: int = 1,
    limit: int | None = None,
) -> dict[str, int]:
    """Transcribe unlabeled Basis conversation turns with 2 teachers & keep consensus turns."""
    rows: list[dict[str, object]] = []
    with turns_jsonl.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    if limit is not None:
        rows = rows[:limit]
    if num_shards > 1:
        rows = rows[shard_index::num_shards]

    if not rows:
        write_manifest([], output_manifest)
        return {"total": 0, "accepted": 0}

    # Sort by duration so padded batches minimize wasted compute!
    rows.sort(key=lambda r: float(r.get("duration_sec", 0.0)))

    model_a, proc_a = _load_hf_ctc_model(model_a_id, device)
    model_b, proc_b = _load_hf_ctc_model(model_b_id, device)

    candidates: list[ConsensusCandidate] = []
    bs = max(1, int(batch_size))
    for start in tqdm(range(0, len(rows), bs), desc=f"Basis 2-teacher consensus (s{shard_index}/{num_shards})"):
        chunk = rows[start : start + bs]
        valid_rows: list[dict[str, object]] = []
        wavs: list[np.ndarray] = []
        for row in chunk:
            wav_path = str(row["audio_path"])
            if not Path(wav_path).exists():
                continue
            try:
                wavs.append(_load_audio_16k(wav_path))
                valid_rows.append(row)
            except Exception:
                continue
        if not wavs:
            continue
        res_a = _infer_ctc_batch_text_and_conf(model_a, proc_a, wavs, device)
        res_b = _infer_ctc_batch_text_and_conf(model_b, proc_b, wavs, device)
        for row, (text_a, conf_a), (text_b, conf_b) in zip(valid_rows, res_a, res_b, strict=True):
            candidates.append(
                ConsensusCandidate(
                    id=str(row["id"]),
                    audio_path=str(row["audio_path"]),
                    lang=str(row["lang"]),
                    speaker_id=str(row["speaker_id"]),
                    dataset="basis_conversation",
                    duration_sec=float(row["duration_sec"]),
                    text_model_a=text_a,
                    text_model_b=text_b,
                    confidence_a=conf_a,
                    confidence_b=conf_b,
                )
            )

    accepted, stats = filter_consensus_pseudo_labels(candidates)
    write_manifest(accepted, output_manifest)
    stats_path = output_manifest.with_suffix(".stats.json")
    stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    logger.info("Consensus finished: %s -> %s", stats, output_manifest)
    return stats


def _words_to_frame_spans(
    text: str,
    tokenizer,
    log_probs: np.ndarray,
    *,
    blank_id: int = 0,
) -> tuple[list[str], list[tuple[int, int]]]:
    """Align words to frame spans using exact CTC Viterbi forced alignment."""
    words = text.split()
    if not words:
        return [], []

    tok_ids: list[int] = []
    word_tok_ranges: list[tuple[int, int]] = []
    for w in words:
        ids = tokenizer.encode(w, add_special_tokens=False)
        if not ids:
            continue
        start_i = len(tok_ids)
        tok_ids.extend(ids)
        word_tok_ranges.append((start_i, len(tok_ids)))

    if not tok_ids or len(tok_ids) > log_probs.shape[0]:
        return [], []

    tok_spans = ctc_viterbi_align_tokens(log_probs, tok_ids, blank_id=blank_id)
    valid_words: list[str] = []
    word_spans: list[tuple[int, int]] = []
    for w, (si, ei) in zip(words, word_tok_ranges, strict=False):
        f_start = tok_spans[si][1]
        f_end = tok_spans[ei - 1][2]
        valid_words.append(w)
        word_spans.append((f_start, f_end))
    return valid_words, word_spans


def run_align_afrikaans_30s(
    input_manifest: Path,
    audio_out_dir: Path,
    output_manifest: Path,
    *,
    model_id: str,
    device: torch.device,
    trim_edge_sec: float = 1.5,
    max_segment_sec: float = 14.5,
    lang_override: str | None = None,
    dataset_override: str | None = None,
    limit: int | None = None,
) -> int:
    """Force-align long (>15s) chunks (`afrikaans-30s`, `afrivoice_nde`, etc.) into <=14.5s segments."""
    recs = read_manifest(input_manifest)
    if limit is not None:
        recs = recs[:limit]

    model, processor = _load_hf_ctc_model(model_id, device)
    tokenizer = getattr(processor, "tokenizer", processor)
    blank_id = int(getattr(tokenizer, "pad_token_id", 0) or 0)

    audio_out_dir.mkdir(parents=True, exist_ok=True)
    aligned_recs: list[ManifestRecord] = []

    for rec in tqdm(recs, desc=f"Aligning {input_manifest.name}"):
        if not Path(rec.audio_path).exists():
            continue
        wav = _load_audio_16k(rec.audio_path)
        if trim_edge_sec == 0.0 and float(wav.shape[0]) / float(TARGET_SR) <= max_segment_sec:
            aligned_recs.append(rec)
            continue
        _, _, log_probs = _infer_ctc_text_and_conf(model, processor, wav, device)
        words, word_spans = _words_to_frame_spans(rec.text, tokenizer, log_probs, blank_id=blank_id)
        if not words:
            continue

        segs = split_overlapping_30s_chunk_by_alignment(
            wav,
            words,
            word_spans,
            sample_rate=TARGET_SR,
            trim_edge_sec=trim_edge_sec,
            max_segment_sec=max_segment_sec,
        )
        for s_i, (seg_wav, seg_text, _, _) in enumerate(segs):
            dur = float(seg_wav.shape[0]) / float(TARGET_SR)
            rec_id = f"{rec.id}_a{s_i:02d}"
            out_wav = audio_out_dir / f"{rec_id}.wav"
            sf.write(str(out_wav), seg_wav, TARGET_SR, subtype="PCM_16")
            aligned_recs.append(
                ManifestRecord(
                    id=rec_id,
                    audio_path=str(out_wav),
                    text=seg_text,
                    raw_text=seg_text,
                    lang=lang_override or rec.lang,
                    speaker_id=rec.speaker_id,
                    dataset=dataset_override or rec.dataset,
                    split=rec.split,
                    duration_sec=round(dur, 4),
                    sample_rate=TARGET_SR,
                    sub_split=f"{rec.split}_ctc_aligned",
                )
            )

    write_manifest(aligned_recs, output_manifest)
    logger.info("Aligned %d -> %d <=%.1fs segments in %s", len(recs), len(aligned_recs), max_segment_sec, output_manifest)
    return len(aligned_recs)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase 1 GPU consensus & CTC forced-alignment driver.")
    parser.add_argument("--task", choices=["basis-consensus", "align-afr30s", "align-long"], required=True)
    parser.add_argument("--input", type=Path, required=True, help="Input JSONL (turns or raw long-audio manifest).")
    parser.add_argument("--output-manifest", type=Path, required=True)
    parser.add_argument("--audio-out-dir", type=Path, default=Path("data/audio/afrikaans_30s_aligned"))
    parser.add_argument("--model-a", default="Olaotse07/click-asr-omni-300m")
    parser.add_argument("--model-b", default="hf-audio/omniasr-ctc-300m-v2")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--trim-edge-sec", type=float, default=None)
    parser.add_argument("--max-segment-sec", type=float, default=14.5)
    parser.add_argument("--limit", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.task == "basis-consensus":
        run_basis_consensus(
            args.input,
            args.output_manifest,
            model_a_id=args.model_a,
            model_b_id=args.model_b,
            device=device,
            batch_size=args.batch_size,
            shard_index=args.shard_index,
            num_shards=args.num_shards,
            limit=args.limit,
        )
    else:
        trim = args.trim_edge_sec if args.trim_edge_sec is not None else (1.5 if args.task == "align-afr30s" else 0.0)
        run_align_afrikaans_30s(
            args.input,
            args.audio_out_dir,
            args.output_manifest,
            model_id=args.model_a,
            device=device,
            trim_edge_sec=trim,
            max_segment_sec=args.max_segment_sec,
            limit=args.limit,
        )


if __name__ == "__main__":
    main()
