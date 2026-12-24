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

from clickformer import TARGET_LANG_LIST
from clickformer.export.context_bias import PrefixTrieBooster
from clickformer.model.switch_core import SwitchTriggeredILMDampener


def _token_confidence_np(logits_1d: np.ndarray, token_id: int) -> float:
    """Compute numerically stable softmax confidence probability for `token_id` (~2 us on CPU)."""
    shifted = logits_1d.astype(np.float64) - float(np.max(logits_1d))
    exps = np.exp(shifted)
    return float(exps[token_id] / max(float(np.sum(exps)), 1e-12))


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
        lang_probs: np.ndarray | None = None,
        enable_st_ilmd: bool = True,
        st_ilmd_threshold: float = 0.45,
        st_ilmd_gamma: float = 0.70,
        max_symbols_per_step: int = 8,
        min_emit_confidence: float = 0.0,
        hotwords: Sequence[str] | None = None,
        boost_score: float = 2.0,
    ) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
        """Greedy TDT decode over `(1, T, J)` projected encoder frames with SWITCH-CORE `ST-ILMD`."""
        t_len = int(enc_proj.shape[1])
        h = np.zeros((self.num_layers, 1, self.hidden_dim), dtype=np.float32)
        c = np.zeros((self.num_layers, 1, self.hidden_dim), dtype=np.float32)
        last_tok = self.blank_id
        booster = PrefixTrieBooster(self.sp, hotwords, boost_score=boost_score) if hotwords else None
        ilmd = (
            SwitchTriggeredILMDampener(
                num_langs=int(lang_probs.shape[-1]),
                switch_threshold=st_ilmd_threshold,
                decay_gamma=st_ilmd_gamma,
            )
            if (enable_st_ilmd and lang_probs is not None and st_ilmd_gamma > 0.0)
            else None
        )
        lp_2d = lang_probs[0] if (lang_probs is not None and lang_probs.ndim == 3) else lang_probs
        scanned_until = 0

        def _scan_ilmd_up_to(limit_exclusive: int) -> bool:
            nonlocal scanned_until, h, c, last_tok
            if ilmd is None or lp_2d is None:
                return False
            triggered_any = False
            end_idx = min(t_len, limit_exclusive)
            while scanned_until < end_idx:
                trig, _ = ilmd.step_frame(lp_2d[scanned_until], abs_frame=scanned_until)
                if trig:
                    triggered_any = True
                    retain = ilmd.retain_factor
                    h = h * retain
                    c = c * retain
                    if ilmd.decay_gamma >= 0.5:
                        last_tok = self.blank_id
                scanned_until += 1
            return triggered_any

        _scan_ilmd_up_to(1)
        g_out, next_h, next_c = self.predictor.run(
            None, {"token_id": np.array([[last_tok]], dtype=np.int64), "h": h, "c": c}
        )
        g_vec = g_out[:, 0, :]

        events: list[dict[str, object]] = []
        t = 0
        sym_on_frame = 0
        while t < t_len:
            if _scan_ilmd_up_to(t + 1):
                g_out, next_h, next_c = self.predictor.run(
                    None, {"token_id": np.array([[last_tok]], dtype=np.int64), "h": h, "c": c}
                )
                g_vec = g_out[:, 0, :]

            tok_logits, dur_logits = self.joiner.run(
                None, {"enc_proj_t": enc_proj[:, t, :], "pred_out_u": g_vec}
            )
            tok_1d = tok_logits[0]
            dur_1d = dur_logits[0]
            if booster is not None:
                tok_1d = booster.bias_logits_np(tok_1d)
            pred_tok = int(np.argmax(tok_1d))
            tok_conf = _token_confidence_np(tok_1d, pred_tok)

            if pred_tok == self.blank_id or (min_emit_confidence > 0.0 and tok_conf < min_emit_confidence):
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
                        "confidence": round(tok_conf, 4),
                    }
                )
                h, c = next_h, next_c
                last_tok = pred_tok
                if booster is not None:
                    booster.advance(pred_tok)
                if pred_dur > 0:
                    t += pred_dur
                    sym_on_frame = 0
                    if t < t_len:
                        _scan_ilmd_up_to(t + 1)
                else:
                    sym_on_frame += 1
                    if sym_on_frame >= max_symbols_per_step:
                        t += 1
                        sym_on_frame = 0
                        if t < t_len:
                            _scan_ilmd_up_to(t + 1)
                if t < t_len:
                    g_out, next_h, next_c = self.predictor.run(
                        None, {"token_id": np.array([[last_tok]], dtype=np.int64), "h": h, "c": c}
                    )
                    g_vec = g_out[:, 0, :]

        _scan_ilmd_up_to(t_len)
        return events, ([] if ilmd is None else ilmd.switch_events)

    def transcribe(
        self,
        waveform_1d: np.ndarray,
        *,
        hotwords: Sequence[str] | None = None,
        boost_score: float = 2.0,
        enable_st_ilmd: bool = True,
        st_ilmd_threshold: float = 0.45,
        st_ilmd_gamma: float = 0.70,
        min_emit_confidence: float = 0.0,
        max_segment_sec: float = 14.0,
    ) -> dict[str, object]:
        """Transcribe arbitrary-length 16 kHz mono float32 audio (auto-chunked for long calls)."""
        wav = np.asarray(waveform_1d, dtype=np.float32).reshape(-1)
        segments = split_long_audio_vad(wav, max_segment_sec=max_segment_sec)
        all_texts: list[str] = []
        all_events: list[dict[str, object]] = []
        all_switches: list[dict[str, object]] = []
        lang_prob_accum: list[np.ndarray] = []
        offset_ms = 0.0

        for seg in segments:
            if seg.shape[0] < 400:
                offset_ms += seg.shape[0] / 16.0
                continue
            enc_outs = self.encoder.run(None, {"waveform": seg[None, None, :]})
            enc_proj = enc_outs[0]
            lang_probs = enc_outs[2] if len(enc_outs) >= 3 else None
            if lang_probs is not None:
                lang_prob_accum.append(lang_probs[0])
            events, switches = self.decode_enc_proj(
                enc_proj,
                lang_probs=lang_probs,
                enable_st_ilmd=enable_st_ilmd,
                st_ilmd_threshold=st_ilmd_threshold,
                st_ilmd_gamma=st_ilmd_gamma,
                min_emit_confidence=min_emit_confidence,
                hotwords=hotwords,
                boost_score=boost_score,
            )
            for ev in events:
                ev["start_ms"] = float(ev["start_ms"]) + offset_ms
                ev["end_ms"] = float(ev["end_ms"]) + offset_ms
            for sw in switches:
                sw["time_ms"] = round(float(sw["time_ms"]) + offset_ms, 1)
            all_events.extend(events)
            all_switches.extend(switches)
            text = self.sp.decode([int(ev["token_id"]) for ev in events])
            if text:
                all_texts.append(text)
            offset_ms += seg.shape[0] / 16.0

        detected_lang: str | None = None
        if lang_prob_accum:
            mean_lp = np.concatenate(lang_prob_accum, axis=0).mean(axis=0)
            top_idx = int(np.argmax(mean_lp))
            if top_idx < len(TARGET_LANG_LIST):
                detected_lang = TARGET_LANG_LIST[top_idx]

        mean_conf = (
            round(float(np.mean([float(ev.get("confidence", 1.0)) for ev in all_events])), 4)
            if all_events
            else 1.0
        )
        return {
            "text": " ".join(all_texts).strip(),
            "events": all_events,
            "mean_confidence": mean_conf,
            "switch_events": all_switches,
            "detected_lang": detected_lang,
            "num_segments": len(segments),
        }
