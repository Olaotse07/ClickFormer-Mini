"""Unified evaluation runner for ClickFormer-Mini (PyTorch offline/streaming + aux-CTC ablation + ONNX).

Supports:
- `--backend pytorch`: Evaluates a checkpoint in offline (`full`) or chunk-causal streaming
  (`320ms`, `560ms`, `1120ms`) with either `--head tdt` (primary) OR `--head ctc` (zero-cost
  built-in CTC vs TDT ablation from the exact same checkpoint!).
- `--backend onnx-offline`: Evaluates exported CPU ONNX offline bundle (`encoder_offline.int8.onnx`
  + `predictor.onnx` + `joiner.onnx`) with optional `--hotwords-file` context biasing.
- `--backend onnx-stream`: Evaluates exported CPU ONNX streaming bundle (`encoder_stream.int8.onnx`
  + `predictor.onnx` + `joiner.onnx`) chunk-by-chunk (`320 ms`) with per-stream hotwords.
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import sentencepiece as spm
import soundfile as sf
import torch
from tqdm import tqdm

from clickformer.data.augment import resample_audio
from clickformer.data.splits import ManifestRecord, read_manifest
from clickformer.eval.metrics import evaluate_predictions, format_eval_markdown
from clickformer.export.context_bias import PrefixTrieBooster
from clickformer.export.tdt_ort import ClickFormerOfflineORT
from clickformer.export.tdt_stream_ort import ClickFormerStreamingORT
from clickformer.model.click_cnn import OMNIASR_RF
from clickformer.model.clickformer_mini import ClickFormerConfig, ClickFormerMini
from clickformer.model.switch_core import SwitchTriggeredILMDampener
from clickformer.model.tdt_head import greedy_tdt_decode
from clickformer.train.trainer import CHUNK_KEY_TO_FRAMES


def ctc_greedy_decode_ids(ctc_logits: torch.Tensor, *, blank_id: int = 0) -> list[int]:
    """Collapse frame-level argmax CTC logits `(T, V)` into deduplicated non-blank token IDs."""
    ids = torch.argmax(ctc_logits, dim=-1).tolist()
    out: list[int] = []
    prev = blank_id
    for tid in ids:
        if tid != blank_id and tid != prev:
            out.append(int(tid))
        prev = int(tid)
    return out


def _load_wav_16k(path: str, target_sr: int = 16000) -> np.ndarray:
    audio, sr = sf.read(path, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != target_sr:
        audio = resample_audio(audio, sr, target_sr)
    if audio.shape[0] < OMNIASR_RF:
        audio = np.pad(audio, (0, OMNIASR_RF - audio.shape[0]))
    return np.ascontiguousarray(audio, dtype=np.float32)


@torch.no_grad()
def evaluate_pytorch_model(
    model: ClickFormerMini,
    records: Sequence[ManifestRecord],
    tokenizer_model_path: str | Path,
    *,
    mode: str = "full",
    head: str = "tdt",
    hotwords: Sequence[str] | None = None,
    boost_score: float = 2.0,
    device: torch.device | None = None,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    """Evaluate a PyTorch `ClickFormerMini` checkpoint on a manifest (offline or streaming, TDT or CTC)."""
    dev = device or next(model.parameters()).device
    model.eval()
    sp = spm.SentencePieceProcessor(model_file=str(tokenizer_model_path))
    chunk_frames = CHUNK_KEY_TO_FRAMES.get(mode.lower(), None)

    refs: list[str] = []
    hyps: list[str] = []
    langs: list[str] = []
    tels: list[bool] = []
    predictions: list[dict[str, object]] = []
    total_audio_sec = 0.0
    total_compute_sec = 0.0

    use_bf16 = dev.type == "cuda" and torch.cuda.is_bf16_supported()
    for rec in tqdm(records, desc=f"Eval PT {mode}/{head}"):
        wav = _load_wav_16k(rec.audio_path)
        total_audio_sec += float(wav.shape[0]) / 16000.0
        wav_t = torch.from_numpy(wav).unsqueeze(0).to(dev)

        t0 = time.perf_counter()
        with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=use_bf16):
            enc_out = model.encode(wav_t, chunk_size_frames=chunk_frames)

        if head == "ctc":
            ctc_logits: torch.Tensor = enc_out["ctc_logits"].float()  # type: ignore[assignment]
            tok_ids = ctc_greedy_decode_ids(ctc_logits[0], blank_id=model.config.blank_id)
            hyp_text = sp.decode(tok_ids)
        elif head == "tdt":
            enc_proj: torch.Tensor = enc_out["enc_proj"].float()  # type: ignore[assignment]
            lang_probs_raw = enc_out.get("lang_probs")
            lang_probs: torch.Tensor | None = (
                lang_probs_raw.float() if isinstance(lang_probs_raw, torch.Tensor) else None
            )
            booster = PrefixTrieBooster(sp, hotwords, boost_score=boost_score) if hotwords else None
            st_ilmd = (
                SwitchTriggeredILMDampener(num_langs=int(lang_probs.shape[-1]))
                if lang_probs is not None
                else None
            )
            events, _ = greedy_tdt_decode(
                enc_proj,
                model.heads.predictor,
                model.heads.joiner,
                lang_probs_chunk=lang_probs,
                st_ilmd=st_ilmd,
                logit_bias_fn=None if booster is None else booster.bias_logits,
                on_token_emit=None if booster is None else booster.advance,
            )
            hyp_text = sp.decode([ev.token_id for ev in events])
        else:
            raise ValueError(f"Unsupported head {head!r}. Expected 'tdt' or 'ctc'.")

        total_compute_sec += time.perf_counter() - t0
        refs.append(rec.text)
        hyps.append(hyp_text)
        langs.append(rec.lang)
        tels.append(rec.is_telephony)
        predictions.append({"id": rec.id, "lang": rec.lang, "ref": rec.text, "hyp": hyp_text})

    report = evaluate_predictions(
        refs,
        hyps,
        langs,
        is_telephony=tels,
        entities=hotwords,
        total_audio_sec=total_audio_sec,
        total_compute_sec=total_compute_sec,
    )
    return report, predictions


def evaluate_onnx_offline(
    runner: ClickFormerOfflineORT,
    records: Sequence[ManifestRecord],
    *,
    hotwords: Sequence[str] | None = None,
    boost_score: float = 2.0,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    """Evaluate exported CPU ONNX offline TDT bundle on a manifest."""
    refs: list[str] = []
    hyps: list[str] = []
    langs: list[str] = []
    tels: list[bool] = []
    predictions: list[dict[str, object]] = []
    total_audio_sec = 0.0
    total_compute_sec = 0.0

    for rec in records:
        wav = _load_wav_16k(rec.audio_path)
        total_audio_sec += float(wav.shape[0]) / 16000.0
        t0 = time.perf_counter()
        out = runner.transcribe(wav, hotwords=hotwords, boost_score=boost_score)
        total_compute_sec += time.perf_counter() - t0
        hyp_text = str(out["text"])
        refs.append(rec.text)
        hyps.append(hyp_text)
        langs.append(rec.lang)
        tels.append(rec.is_telephony)
        predictions.append({"id": rec.id, "lang": rec.lang, "ref": rec.text, "hyp": hyp_text})

    report = evaluate_predictions(
        refs,
        hyps,
        langs,
        is_telephony=tels,
        entities=hotwords,
        total_audio_sec=total_audio_sec,
        total_compute_sec=total_compute_sec,
    )
    return report, predictions


def evaluate_onnx_streaming(
    runner: ClickFormerStreamingORT,
    records: Sequence[ManifestRecord],
    *,
    hotwords: Sequence[str] | None = None,
    boost_score: float = 2.0,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    """Evaluate exported CPU ONNX 320 ms streaming TDT bundle chunk-by-chunk on a manifest."""
    refs: list[str] = []
    hyps: list[str] = []
    langs: list[str] = []
    tels: list[bool] = []
    predictions: list[dict[str, object]] = []
    total_audio_sec = 0.0
    total_compute_sec = 0.0
    chunk_len = runner.chunk_samples

    for rec in records:
        wav = _load_wav_16k(rec.audio_path)
        total_audio_sec += float(wav.shape[0]) / 16000.0
        session = runner.new_session(hotwords=hotwords, boost_score=boost_score)
        full_text = ""

        t0 = time.perf_counter()
        for pos in range(0, wav.shape[0], chunk_len):
            res = session.push_chunk(wav[pos : pos + chunk_len])
            full_text = str(res["full_text"])
        total_compute_sec += time.perf_counter() - t0

        refs.append(rec.text)
        hyps.append(full_text)
        langs.append(rec.lang)
        tels.append(rec.is_telephony)
        predictions.append({"id": rec.id, "lang": rec.lang, "ref": rec.text, "hyp": full_text})

    report = evaluate_predictions(
        refs,
        hyps,
        langs,
        is_telephony=tels,
        entities=hotwords,
        total_audio_sec=total_audio_sec,
        total_compute_sec=total_compute_sec,
    )
    return report, predictions


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate ClickFormer-Mini (PyTorch or CPU ONNX).")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--backend", choices=["pytorch", "onnx-offline", "onnx-stream"], required=True)
    parser.add_argument("--checkpoint", type=Path, default=None, help="PyTorch .pt checkpoint.")
    parser.add_argument("--onnx-dir", type=Path, default=None, help="Directory with exported ONNX files.")
    parser.add_argument("--mode", default="full", help="PyTorch mode: full | 320ms | 560ms | 1120ms")
    parser.add_argument("--head", choices=["tdt", "ctc"], default="tdt")
    parser.add_argument("--hotwords-file", type=Path, default=None)
    parser.add_argument("--boost-score", type=float, default=2.0)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--disable-prepacking", action="store_true")
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--output-preds", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    records = read_manifest(args.manifest)
    hotwords = (
        [
            line.strip()
            for line in args.hotwords_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if args.hotwords_file and args.hotwords_file.exists()
        else None
    )

    if args.backend == "pytorch":
        if args.checkpoint is None:
            raise ValueError("--checkpoint is required for --backend pytorch")
        ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        mcfg = ClickFormerConfig(**ckpt["model_config"]) if "model_config" in ckpt else ClickFormerConfig()
        model = ClickFormerMini(mcfg)
        model.load_state_dict(ckpt.get("model_state_dict", ckpt), strict=False)
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(dev)
        report, preds = evaluate_pytorch_model(
            model, records, args.tokenizer, mode=args.mode, head=args.head, hotwords=hotwords, boost_score=args.boost_score, device=dev
        )
        title = f"ClickFormer-Mini PyTorch ({args.mode}, head={args.head})"
    elif args.backend == "onnx-offline":
        if args.onnx_dir is None:
            raise ValueError("--onnx-dir is required for --backend onnx-offline")
        runner = ClickFormerOfflineORT(
            args.onnx_dir / "encoder_offline.int8.onnx",
            args.onnx_dir / "predictor.onnx",
            args.onnx_dir / "joiner.onnx",
            args.tokenizer,
            num_threads=args.threads,
            disable_prepacking=args.disable_prepacking,
        )
        report, preds = evaluate_onnx_offline(runner, records, hotwords=hotwords, boost_score=args.boost_score)
        title = "ClickFormer-Mini CPU ONNX Offline (INT8 MatMul / FP32 Conv)"
    else:
        if args.onnx_dir is None:
            raise ValueError("--onnx-dir is required for --backend onnx-stream")
        runner_s = ClickFormerStreamingORT(
            args.onnx_dir / "encoder_stream.int8.onnx",
            args.onnx_dir / "predictor.onnx",
            args.onnx_dir / "joiner.onnx",
            args.tokenizer,
            num_threads=args.threads,
            disable_prepacking=args.disable_prepacking,
        )
        report, preds = evaluate_onnx_streaming(runner_s, records, hotwords=hotwords, boost_score=args.boost_score)
        title = "ClickFormer-Mini CPU ONNX 320 ms Streaming"

    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if args.output_preds:
        args.output_preds.parent.mkdir(parents=True, exist_ok=True)
        with args.output_preds.open("w", encoding="utf-8") as fh:
            for p in preds:
                fh.write(json.dumps(p, ensure_ascii=False) + "\n")

    print(format_eval_markdown(report, title=title))


if __name__ == "__main__":
    main()
