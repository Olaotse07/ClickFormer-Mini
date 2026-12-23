"""Zero-dependency ONNX Runtime offline greedy TDT decoder + long-call energy VAD chunker.

Designed for plain CPU production deployment (`pip install onnxruntime sentencepiece numpy`):
- Supports `disable_prepacking=1` on ARM64 to prevent ORT 1.28.x KleidiAI ~3x RAM inflation (#4557).
- Enforces `d >= 1` on `<blank>` and `max_symbols_per_step` to guarantee zero infinite loops.
- Optional per-stream `PrefixTrieBooster` hotword biasing with zero retraining.
- Built-in pause/energy VAD chunking (`~10-15 s` segments) prevents O(T^2) attention RAM blowups
  on multi-minute phone calls and WhatsApp voice notes.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import onnxruntime as ort
import sentencepiece as spm

from clickformer.export.context_bias import PrefixTrieBooster


def make_cpu_session(
    onnx_path: str | Path,
    *,
    num_threads: int = 4,
    disable_prepacking: bool = False,
) -> ort.InferenceSession:
    """Create a tuned CPU ONNX Runtime session (supports ARM64 `disable_prepacking` guard)."""
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = num_threads
    opts.inter_op_num_threads = 1
    if disable_prepacking:
        opts.add_session_config_entry("session.disable_prepacking", "1")
    return ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])


def split_long_audio_vad(
    waveform_1d: np.ndarray,
    *,
    sample_rate: int = 16000,
    max_segment_sec: float = 14.0,
    min_segment_sec: float = 4.0,
    window_ms: int = 40,
) -> list[np.ndarray]:
    """Split multi-minute recordings into <=14 s segments at lowest-energy pause points."""
    max_len = int(max_segment_sec * sample_rate)
    min_len = int(min_segment_sec * sample_rate)
    n = waveform_1d.shape[0]
    if n <= max_len:
        return [waveform_1d]

    win = int(sample_rate * window_ms / 1000)
    segments: list[np.ndarray] = []
    pos = 0
    while pos < n:
        if n - pos <= max_len:
            segments.append(waveform_1d[pos:])
            break
        search_start = pos + min_len
        search_end = min(n, pos + max_len)
        best_cut = search_end
        best_energy = float("inf")
        for c in range(search_start, search_end - win, win):
            e = float(np.mean(waveform_1d[c : c + win] ** 2))
            if e < best_energy:
                best_energy = e
                best_cut = c + win // 2
        segments.append(waveform_1d[pos:best_cut])
        pos = best_cut
    return segments


class ClickFormerOfflineORT:
    """Zero-dependency CPU ONNX Runtime offline TDT transcriber."""

    def __init__(
        self,
        encoder_path: str | Path,
        predictor_path: str | Path,
        joiner_path: str | Path,
        tokenizer_model_path: str | Path,
        *,
        durations: Sequence[int] = (0, 1, 2, 3, 4),
        blank_id: int = 0,
        num_threads: int = 4,
        disable_prepacking: bool = False,
    ) -> None:
        self.encoder = make_cpu_session(
            encoder_path, num_threads=num_threads, disable_prepacking=disable_prepacking
        )
        self.predictor = make_cpu_session(predictor_path, num_threads=1)
        self.joiner = make_cpu_session(joiner_path, num_threads=1)
        self.sp = spm.SentencePieceProcessor(model_file=str(tokenizer_model_path))
        self.durations = tuple(int(d) for d in durations)
        self.blank_id = int(blank_id)

        # Read LSTM state shape directly from predictor.onnx input signature
        h_meta = self.predictor.get_inputs()[1]
        self.num_layers = int(h_meta.shape[0])
        self.hidden_dim = int(h_meta.shape[2])

    def decode_enc_proj(
        self,
        enc_proj: np.ndarray,
        *,
        max_symbols_per_step: int = 8,
        hotwords: Sequence[str] | None = None,
        boost_score: float = 2.0,
    ) -> list[dict[str, object]]:
        """Greedy TDT decode over `(1, T, J)` projected encoder frames."""
        t_len = int(enc_proj.shape[1])
        h = np.zeros((self.num_layers, 1, self.hidden_dim), dtype=np.float32)
        c = np.zeros((self.num_layers, 1, self.hidden_dim), dtype=np.float32)
        last_tok = self.blank_id
        booster = PrefixTrieBooster(self.sp, hotwords, boost_score=boost_score) if hotwords else None

        g_out, next_h, next_c = self.predictor.run(
            None, {"token_id": np.array([[last_tok]], dtype=np.int64), "h": h, "c": c}
        )
        g_vec = g_out[:, 0, :]

        events: list[dict[str, object]] = []
        t = 0
        sym_on_frame = 0
        while t < t_len:
            tok_logits, dur_logits = self.joiner.run(
                None, {"enc_proj_t": enc_proj[:, t, :], "pred_out_u": g_vec}
            )
            tok_1d = tok_logits[0]
            dur_1d = dur_logits[0]
            if booster is not None:
                tok_1d = booster.bias_logits_np(tok_1d)
            pred_tok = int(np.argmax(tok_1d))

            if pred_tok == self.blank_id:
                dur_masked = dur_1d.copy()
                for idx, d_val in enumerate(self.durations):
                    if d_val <= 0:
                        dur_masked[idx] = -1e30
                pred_dur = self.durations[int(np.argmax(dur_masked))]
                t += max(1, pred_dur)
                sym_on_frame = 0
            else:
                pred_dur = self.durations[int(np.argmax(dur_1d))]
                events.append(
                    {
                        "token_id": pred_tok,
                        "start_ms": t * 20.0,
                        "end_ms": (t + max(1, pred_dur)) * 20.0,
                    }
                )
                h, c = next_h, next_c
                last_tok = pred_tok
                if booster is not None:
                    booster.advance(pred_tok)
                g_out, next_h, next_c = self.predictor.run(
                    None, {"token_id": np.array([[last_tok]], dtype=np.int64), "h": h, "c": c}
                )
                g_vec = g_out[:, 0, :]
                if pred_dur > 0:
                    t += pred_dur
                    sym_on_frame = 0
                else:
                    sym_on_frame += 1
                    if sym_on_frame >= max_symbols_per_step:
                        t += 1
                        sym_on_frame = 0
        return events

    def transcribe(
        self,
        waveform_1d: np.ndarray,
        *,
        hotwords: Sequence[str] | None = None,
        boost_score: float = 2.0,
        max_segment_sec: float = 14.0,
    ) -> dict[str, object]:
        """Transcribe arbitrary-length 16 kHz mono float32 audio (auto-chunked for long calls)."""
        wav = np.asarray(waveform_1d, dtype=np.float32).reshape(-1)
        segments = split_long_audio_vad(wav, max_segment_sec=max_segment_sec)
        all_texts: list[str] = []
        all_events: list[dict[str, object]] = []
        offset_ms = 0.0

        for seg in segments:
            if seg.shape[0] < 400:
                offset_ms += seg.shape[0] / 16.0
                continue
            enc_proj, regime_probs = self.encoder.run(None, {"waveform": seg[None, None, :]})
            events = self.decode_enc_proj(enc_proj, hotwords=hotwords, boost_score=boost_score)
            for ev in events:
                ev["start_ms"] = float(ev["start_ms"]) + offset_ms
                ev["end_ms"] = float(ev["end_ms"]) + offset_ms
            all_events.extend(events)
            text = self.sp.decode([int(ev["token_id"]) for ev in events])
            if text:
                all_texts.append(text)
            offset_ms += seg.shape[0] / 16.0

        return {
            "text": " ".join(all_texts).strip(),
            "events": all_events,
            "num_segments": len(segments),
        }
