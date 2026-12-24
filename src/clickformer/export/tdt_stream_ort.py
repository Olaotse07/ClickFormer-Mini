"""Stateful 320 ms Live Streaming ONNX Runtime TDT Runner (Pipecat / LiveKit ready).

Accepts 320 ms (`5,120`-sample) 16 kHz mono float32 audio chunks and emits:
  `{"text", "token_ids", "events": [(token, start_ms, end_ms)], "active_regime_probs"}`
every 320 ms while carrying all encoder ring buffers, Attention-Sink + 128-frame KV caches,
causal EMA stats, TDT `skip_frames_remaining`, Predictor LSTM `(h, c)`, and optional per-stream
`PrefixTrieBooster` hotword state across chunk boundaries.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import sentencepiece as spm

from clickformer import REGIME_NAMES, TARGET_LANG_LIST
from clickformer.export.context_bias import PrefixTrieBooster
from clickformer.export.tdt_ort import _token_confidence_np, make_cpu_session
from clickformer.export.to_onnx import STREAM_STATE_NAMES
from clickformer.model.switch_core import SwitchTriggeredILMDampener


class ClickFormerStreamingSession:
    """Per-caller stateful live streaming session (independent hotwords, caches, & ST-ILMD)."""

    def __init__(
        self,
        runner: ClickFormerStreamingORT,
        *,
        hotwords: Sequence[str] | None = None,
        boost_score: float = 2.0,
        enable_st_ilmd: bool = True,
        st_ilmd_threshold: float = 0.45,
        st_ilmd_gamma: float = 0.70,
        min_emit_confidence: float = 0.0,
    ) -> None:
        self.runner = runner
        self.min_emit_confidence = float(min_emit_confidence)
        self.booster = (
            PrefixTrieBooster(runner.sp, hotwords, boost_score=boost_score) if hotwords else None
        )
        self.ilmd = (
            SwitchTriggeredILMDampener(
                num_langs=len(TARGET_LANG_LIST),
                switch_threshold=st_ilmd_threshold,
                decay_gamma=st_ilmd_gamma,
            )
            if (enable_st_ilmd and st_ilmd_gamma > 0.0)
            else None
        )
        self.reset()

    def reset(self) -> None:
        """Reset all encoder caches, TDT LSTM states, duration carry-over, ST-ILMD, and Trie state."""
        self.enc_state: dict[str, np.ndarray] = {}
        for inp in self.runner.encoder.get_inputs()[1:]:
            shape = [int(d) if isinstance(d, int) else 1 for d in inp.shape]
            if inp.name == "is_first_chunk":
                self.enc_state[inp.name] = np.array(True, dtype=np.bool_)
            else:
                self.enc_state[inp.name] = np.zeros(shape, dtype=np.float32)

        self.h = np.zeros((self.runner.num_layers, 1, self.runner.hidden_dim), dtype=np.float32)
        self.c = np.zeros((self.runner.num_layers, 1, self.runner.hidden_dim), dtype=np.float32)
        self.last_token = self.runner.blank_id
        self.skip_frames_remaining = 0
        self.global_frame_offset = 0
        self.emitted_token_ids: list[int] = []
        if self.booster is not None:
            self.booster.reset()
        if self.ilmd is not None:
            self.ilmd.reset()

    def push_chunk(
        self,
        chunk_1d: np.ndarray,
        *,
        max_symbols_per_step: int = 8,
    ) -> dict[str, object]:
        """Process one streaming chunk (e.g., 5,120 samples = 320 ms) and return incremental output."""
        wav = np.asarray(chunk_1d, dtype=np.float32).reshape(-1)
        expected = self.runner.chunk_samples
        if wav.shape[0] < expected:
            wav = np.pad(wav, (0, expected - wav.shape[0]))
        elif wav.shape[0] > expected:
            wav = wav[:expected]

        feed = {"chunk_waveform": wav[None, None, :], **self.enc_state}
        outs = self.runner.encoder.run(None, feed)
        enc_proj = outs[0]      # (1, T_chunk, J)
        regime_probs = outs[1]  # (1, T_chunk, 4)

        has_lang_probs = len(outs) == 3 + len(STREAM_STATE_NAMES)
        lang_probs = outs[2] if has_lang_probs else None  # (1, T_chunk, 13)
        state_offset = 3 if has_lang_probs else 2

        for idx, name in enumerate(STREAM_STATE_NAMES):
            self.enc_state[name] = outs[state_offset + idx]

        # Run stateful greedy TDT over this chunk with causal SWITCH-CORE ST-ILMD!
        t_chunk = int(enc_proj.shape[1])
        lp_2d = lang_probs[0] if lang_probs is not None else None
        scanned_until = 0
        prev_switch_count = len(self.ilmd.switch_events) if self.ilmd is not None else 0

        def _scan_ilmd_up_to(limit_exclusive: int) -> bool:
            nonlocal scanned_until
            if self.ilmd is None or lp_2d is None:
                return False
            triggered_any = False
            end_idx = min(t_chunk, limit_exclusive)
            while scanned_until < end_idx:
                trig, _ = self.ilmd.step_frame(
                    lp_2d[scanned_until], abs_frame=self.global_frame_offset + scanned_until
                )
                if trig:
                    triggered_any = True
                    retain = self.ilmd.retain_factor
                    self.h = self.h * retain
                    self.c = self.c * retain
                    if self.ilmd.decay_gamma >= 0.5:
                        self.last_token = self.runner.blank_id
                scanned_until += 1
            return triggered_any

        t = self.skip_frames_remaining
        if t < t_chunk:
            _scan_ilmd_up_to(t + 1)
        else:
            _scan_ilmd_up_to(t_chunk)

        g_out, next_h, next_c = self.runner.predictor.run(
            None,
            {"token_id": np.array([[self.last_token]], dtype=np.int64), "h": self.h, "c": self.c},
        )
        g_vec = g_out[:, 0, :]

        chunk_events: list[dict[str, object]] = []
        chunk_token_ids: list[int] = []
        sym_on_frame = 0

        while t < t_chunk:
            if _scan_ilmd_up_to(t + 1):
                g_out, next_h, next_c = self.runner.predictor.run(
                    None,
                    {
                        "token_id": np.array([[self.last_token]], dtype=np.int64),
                        "h": self.h,
                        "c": self.c,
                    },
                )
                g_vec = g_out[:, 0, :]

            tok_logits, dur_logits = self.runner.joiner.run(
                None, {"enc_proj_t": enc_proj[:, t, :], "pred_out_u": g_vec}
            )
            tok_1d = tok_logits[0]
            dur_1d = dur_logits[0]
            if self.booster is not None:
                tok_1d = self.booster.bias_logits_np(tok_1d)
            pred_tok = int(np.argmax(tok_1d))
            tok_conf = _token_confidence_np(tok_1d, pred_tok)

            if pred_tok == self.runner.blank_id or (
                self.min_emit_confidence > 0.0 and tok_conf < self.min_emit_confidence
            ):
                dur_masked = dur_1d.copy()
                for idx, d_val in enumerate(self.runner.durations):
                    if d_val <= 0:
                        dur_masked[idx] = -1e30
                pred_dur = self.runner.durations[int(np.argmax(dur_masked))]
                t += max(1, pred_dur)
                sym_on_frame = 0
            else:
                pred_dur = self.runner.durations[int(np.argmax(dur_1d))]
                abs_start = self.global_frame_offset + t
                abs_end = abs_start + max(1, pred_dur)
                chunk_token_ids.append(pred_tok)
                self.emitted_token_ids.append(pred_tok)
                chunk_events.append(
                    {
                        "token_id": pred_tok,
                        "piece": self.runner.sp.id_to_piece(pred_tok),
                        "start_ms": abs_start * 20.0,
                        "end_ms": abs_end * 20.0,
                        "confidence": round(tok_conf, 4),
                    }
                )
                self.h, self.c = next_h, next_c
                self.last_token = pred_tok
                if self.booster is not None:
                    self.booster.advance(pred_tok)

                if pred_dur > 0:
                    t += pred_dur
                    sym_on_frame = 0
                    if t < t_chunk:
                        _scan_ilmd_up_to(t + 1)
                else:
                    sym_on_frame += 1
                    if sym_on_frame >= max_symbols_per_step:
                        t += 1
                        sym_on_frame = 0
                        if t < t_chunk:
                            _scan_ilmd_up_to(t + 1)

                if t < t_chunk:
                    g_out, next_h, next_c = self.runner.predictor.run(
                        None,
                        {
                            "token_id": np.array([[self.last_token]], dtype=np.int64),
                            "h": self.h,
                            "c": self.c,
                        },
                    )
                    g_vec = g_out[:, 0, :]

        _scan_ilmd_up_to(t_chunk)
        self.skip_frames_remaining = max(0, t - t_chunk)
        self.global_frame_offset += t_chunk

        mean_regime = regime_probs[0].mean(axis=0)
        regime_dict = {
            REGIME_NAMES[i]: round(float(mean_regime[i]), 4)
            for i in range(min(len(REGIME_NAMES), mean_regime.shape[0]))
        }
        detected_lang: str | None = None
        lang_dict: dict[str, float] = {}
        if lp_2d is not None:
            mean_lang = lp_2d.mean(axis=0)
            lang_dict = {
                TARGET_LANG_LIST[i]: round(float(mean_lang[i]), 4)
                for i in range(min(len(TARGET_LANG_LIST), mean_lang.shape[0]))
            }
            top_idx = int(np.argmax(mean_lang))
            if top_idx < len(TARGET_LANG_LIST):
                detected_lang = TARGET_LANG_LIST[top_idx]

        chunk_switches = (
            self.ilmd.switch_events[prev_switch_count:] if self.ilmd is not None else []
        )
        mean_conf = (
            round(float(np.mean([float(ev["confidence"]) for ev in chunk_events])), 4)
            if chunk_events
            else 1.0
        )
        return {
            "delta_token_ids": chunk_token_ids,
            "full_text": self.runner.sp.decode(self.emitted_token_ids),
            "events": chunk_events,
            "mean_confidence": mean_conf,
            "active_regime_probs": regime_dict,
            "active_lang_probs": lang_dict,
            "detected_lang": detected_lang,
            "switch_events": chunk_switches,
            "skip_frames_remaining": self.skip_frames_remaining,
        }


class ClickFormerStreamingORT:
    """Shared ONNX Runtime sessions spawning isolated per-caller `ClickFormerStreamingSession`s."""

    def __init__(
        self,
        encoder_stream_path: str | Path,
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
            encoder_stream_path, num_threads=num_threads, disable_prepacking=disable_prepacking
        )
        self.predictor = make_cpu_session(predictor_path, num_threads=1)
        self.joiner = make_cpu_session(joiner_path, num_threads=1)
        self.sp = spm.SentencePieceProcessor(model_file=str(tokenizer_model_path))
        self.durations = tuple(int(d) for d in durations)
        self.blank_id = int(blank_id)

        chunk_meta = self.encoder.get_inputs()[0]
        self.chunk_samples = int(chunk_meta.shape[2])
        h_meta = self.predictor.get_inputs()[1]
        self.num_layers = int(h_meta.shape[0])
        self.hidden_dim = int(h_meta.shape[2])

    def new_session(
        self,
        *,
        hotwords: Sequence[str] | None = None,
        boost_score: float = 2.0,
        enable_st_ilmd: bool = True,
        st_ilmd_threshold: float = 0.45,
        st_ilmd_gamma: float = 0.70,
        min_emit_confidence: float = 0.0,
    ) -> ClickFormerStreamingSession:
        """Create an isolated live stream (Pipecat STTService / LiveKit STT plugin per call)."""
        return ClickFormerStreamingSession(
            self,
            hotwords=hotwords,
            boost_score=boost_score,
            enable_st_ilmd=enable_st_ilmd,
            st_ilmd_threshold=st_ilmd_threshold,
            st_ilmd_gamma=st_ilmd_gamma,
            min_emit_confidence=min_emit_confidence,
        )
