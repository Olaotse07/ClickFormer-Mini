"""Triple ONNX Export for ClickFormer-Mini (1 Checkpoint -> Live Streaming, Offline & sherpa-onnx CTC).

Implements all verified ONNX engineering guardrails from README Section 4:
1. Quantize ONLY Transformer `MatMul` ops to INT8 (`op_types_to_quantize=["MatMul"]`), keeping
   ALL encoder `Conv1d` layers strictly in FP32 — directly preventing `sherpa-onnx #4509` silent
   speech truncation AND preserving fragile 5 ms click-burst & F0 pitch sensitivities!
2. Fold Joiner `W_e` (`1024 -> 512`) inside `encoder_stream.int8.onnx` and `encoder_offline.int8.onnx`
   and strip the 2.1M auxiliary CTC head from the TDT encoder exports.
3. Keep `predictor.onnx` and `joiner.onnx` strictly in FP32 (avoiding x86_64 FP16 cast overhead
   and INT8 duration-skip truncation bugs).
4. Optional external data (`.weights`) export for clean `mmap` + `session.disable_prepacking=1`
   on ARM64 (`sherpa-onnx #4557`).
5. Bonus 1-file auxiliary INT8 CTC ONNX compatible with `sherpa-onnx`.
"""

from __future__ import annotations

import inspect
import json
from pathlib import Path

import onnx
import torch
import torch.nn as nn
from onnxruntime.quantization import QuantType, quantize_dynamic

from clickformer.model.click_cnn import ClickCNNCache
from clickformer.model.clickformer_mini import ClickFormerMini, StreamingEncoderState
from clickformer.model.pitch_branch import PitchCNNCache


class _OfflineTDTEncoderWrapper(nn.Module):
    """Exports stateless offline encoder emitting `(enc_proj, regime_probs, lang_probs)`."""

    def __init__(self, model: ClickFormerMini) -> None:
        super().__init__()
        self.model = model

    def forward(self, waveform: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        out = self.model.encode(waveform, chunk_size_frames=None, normalize_waveform=True)
        return out["enc_proj"], out["regime_probs"], out["lang_probs"]  # type: ignore[return-value]


class _StreamingTDTEncoderWrapper(nn.Module):
    """Exports stateful 320 ms streaming encoder with flat ONNX tensor state I/O."""

    def __init__(self, model: ClickFormerMini) -> None:
        super().__init__()
        self.model = model

    def forward(
        self,
        chunk_waveform: torch.Tensor,
        audio_tail: torch.Tensor,
        ema_mean: torch.Tensor,
        ema_sq: torch.Tensor,
        ema_step: torch.Tensor,
        click_fir_cache: torch.Tensor,
        click_hp_tail: torch.Tensor,
        click_ds1_cache: torch.Tensor,
        click_ds2_cache: torch.Tensor,
        pitch_c1_cache: torch.Tensor,
        pitch_c2_cache: torch.Tensor,
        pos_conv_cache: torch.Tensor,
        k_caches: torch.Tensor,
        v_caches: torch.Tensor,
        cache_mask: torch.Tensor,
        is_first_chunk: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        state = StreamingEncoderState(
            audio_tail=audio_tail,
            ema_mean=ema_mean,
            ema_sq=ema_sq,
            ema_step=ema_step,
            click_cache=ClickCNNCache(
                fir_cache=click_fir_cache,
                hp_tail=click_hp_tail,
                ds1_cache=click_ds1_cache,
                ds2_cache=click_ds2_cache,
            ),
            pitch_cache=PitchCNNCache(c1_cache=pitch_c1_cache, c2_cache=pitch_c2_cache),
            pos_conv_cache=pos_conv_cache,
            k_caches=k_caches,
            v_caches=v_caches,
            cache_mask=cache_mask,
            is_first_chunk=is_first_chunk,
        )
        enc_proj, regime_probs, lang_probs, _, nxt = self.model.encode_stream_chunk(
            chunk_waveform, state, normalize_waveform=True
        )
        return (
            enc_proj,
            regime_probs,
            lang_probs,
            nxt.audio_tail,
            nxt.ema_mean,
            nxt.ema_sq,
            nxt.ema_step,
            nxt.click_cache.fir_cache,
            nxt.click_cache.hp_tail,
            nxt.click_cache.ds1_cache,
            nxt.click_cache.ds2_cache,
            nxt.pitch_cache.c1_cache,
            nxt.pitch_cache.c2_cache,
            nxt.pos_conv_cache,
            nxt.k_caches,
            nxt.v_caches,
            nxt.cache_mask,
            nxt.is_first_chunk,
        )


class _PredictorStepWrapper(nn.Module):
    def __init__(self, model: ClickFormerMini) -> None:
        super().__init__()
        self.predictor = model.heads.predictor

    def forward(
        self, token_id: torch.Tensor, h: torch.Tensor, c: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.predictor.step(token_id, h, c)


class _JoinerStepWrapper(nn.Module):
    def __init__(self, model: ClickFormerMini) -> None:
        super().__init__()
        self.joiner = model.heads.joiner

    def forward(
        self, enc_proj_t: torch.Tensor, pred_out_u: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.joiner.forward_step(enc_proj_t, pred_out_u)


class _AuxCTCOfflineWrapper(nn.Module):
    """Exports bonus 1-file sherpa-onnx-compatible auxiliary CTC graph."""

    def __init__(self, model: ClickFormerMini) -> None:
        super().__init__()
        self.model = model

    def forward(self, input_values: torch.Tensor) -> torch.Tensor:
        out = self.model.encode(input_values, chunk_size_frames=None, normalize_waveform=True)
        return out["ctc_logits"]  # type: ignore[return-value]


STREAM_STATE_NAMES: tuple[str, ...] = (
    "audio_tail",
    "ema_mean",
    "ema_sq",
    "ema_step",
    "click_fir_cache",
    "click_hp_tail",
    "click_ds1_cache",
    "click_ds2_cache",
    "pitch_c1_cache",
    "pitch_c2_cache",
    "pos_conv_cache",
    "k_caches",
    "v_caches",
    "cache_mask",
    "is_first_chunk",
)


def quantize_matmul_only_int8(
    fp32_path: Path,
    int8_path: Path,
    *,
    external_data: bool = False,
) -> Path:
    """Quantize ONLY `MatMul` ops to INT8, keeping ALL `Conv1d` ops strictly in FP32 (#4509 fix)."""
    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        op_types_to_quantize=["MatMul"],
        weight_type=QuantType.QUInt8,
        use_external_data_format=external_data,
    )
    if external_data:
        # Ensure clean single-file `.weights` companion for mmap (`sherpa-onnx #4557`)
        m = onnx.load(str(int8_path), load_external_data=True)
        weights_name = f"{int8_path.stem}.weights"
        onnx.save_model(
            m,
            str(int8_path),
            save_as_external_data=True,
            all_tensors_to_one_file=True,
            location=weights_name,
            size_threshold=1024,
        )
    return int8_path


def _onnx_export_compat(
    module: nn.Module,
    args: tuple[torch.Tensor, ...],
    path: Path,
    **kwargs: object,
) -> None:
    """Call `torch.onnx.export` with `dynamo=False` on PyTorch >=2.9 for deterministic `dynamic_axes`."""
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        kwargs.setdefault("dynamo", False)
    torch.onnx.export(module, args, str(path), **kwargs)  # type: ignore[arg-type]


def export_clickformer_onnx(
    model: ClickFormerMini,
    output_dir: str | Path,
    *,
    opset: int = 17,
    stream_chunk_samples: int = 5120,
    offline_sample_len: int = 16000,
    quantize_int8: bool = True,
    external_data: bool = False,
) -> dict[str, object]:
    """Export streaming encoder, offline encoder, shared FP32 predictor/joiner, and 1-file aux CTC."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.eval()
    model.to("cpu")

    # 1. Offline TDT encoder (folded W_e, aux CTC stripped)
    off_fp32 = out_dir / "encoder_offline.onnx"
    off_dummy = torch.randn(1, 1, offline_sample_len, dtype=torch.float32)
    with torch.no_grad():
        _onnx_export_compat(
            _OfflineTDTEncoderWrapper(model),
            (off_dummy,),
            off_fp32,
            opset_version=opset,
            do_constant_folding=True,
            input_names=["waveform"],
            output_names=["enc_proj", "regime_probs", "lang_probs"],
            dynamic_axes={
                "waveform": {0: "batch_size", 2: "num_samples"},
                "enc_proj": {0: "batch_size", 1: "num_frames"},
                "regime_probs": {0: "batch_size", 1: "num_frames"},
                "lang_probs": {0: "batch_size", 1: "num_frames"},
            },
        )

    # 2. Live Streaming 320 ms TDT encoder (stateful caches + Attention Sinks + folded W_e)
    st_fp32 = out_dir / "encoder_stream.onnx"
    init_state = model.init_streaming_state(batch_size=1, device=torch.device("cpu"))
    st_chunk = torch.randn(1, 1, stream_chunk_samples, dtype=torch.float32)
    st_inputs = (
        st_chunk,
        init_state.audio_tail,
        init_state.ema_mean,
        init_state.ema_sq,
        init_state.ema_step,
        init_state.click_cache.fir_cache,
        init_state.click_cache.hp_tail,
        init_state.click_cache.ds1_cache,
        init_state.click_cache.ds2_cache,
        init_state.pitch_cache.c1_cache,
        init_state.pitch_cache.c2_cache,
        init_state.pos_conv_cache,
        init_state.k_caches,
        init_state.v_caches,
        init_state.cache_mask,
        init_state.is_first_chunk,
    )
    st_in_names = ["chunk_waveform", *STREAM_STATE_NAMES]
    st_out_names = [
        "enc_proj",
        "regime_probs",
        "lang_probs",
        *(f"next_{n}" for n in STREAM_STATE_NAMES),
    ]
    with torch.no_grad():
        _onnx_export_compat(
            _StreamingTDTEncoderWrapper(model),
            st_inputs,
            st_fp32,
            opset_version=opset,
            do_constant_folding=True,
            input_names=st_in_names,
            output_names=st_out_names,
        )

    # 3. Shared FP32 Predictor & Joiner (NEVER INT8 quantized!)
    pred_path = out_dir / "predictor.onnx"
    h0, c0 = model.heads.predictor.init_state(1, device=torch.device("cpu"))
    tok0 = torch.zeros((1, 1), dtype=torch.long)
    with torch.no_grad():
        _onnx_export_compat(
            _PredictorStepWrapper(model),
            (tok0, h0, c0),
            pred_path,
            opset_version=opset,
            do_constant_folding=True,
            input_names=["token_id", "h", "c"],
            output_names=["pred_out", "next_h", "next_c"],
        )

    join_path = out_dir / "joiner.onnx"
    enc_j = torch.randn(1, model.config.tdt_joiner_dim, dtype=torch.float32)
    pred_j = torch.randn(1, model.config.tdt_predictor_hidden_dim, dtype=torch.float32)
    with torch.no_grad():
        _onnx_export_compat(
            _JoinerStepWrapper(model),
            (enc_j, pred_j),
            join_path,
            opset_version=opset,
            do_constant_folding=True,
            input_names=["enc_proj_t", "pred_out_u"],
            output_names=["token_logits", "duration_logits"],
        )

    # 4. Bonus 1-file auxiliary CTC ONNX (drop-in sherpa-onnx compatible)
    ctc_fp32 = out_dir / "model_aux_ctc.onnx"
    with torch.no_grad():
        _onnx_export_compat(
            _AuxCTCOfflineWrapper(model),
            (off_dummy,),
            ctc_fp32,
            opset_version=opset,
            do_constant_folding=True,
            input_names=["input_values"],
            output_names=["logits"],
            dynamic_axes={
                "input_values": {0: "batch_size", 2: "num_samples"},
                "logits": {0: "batch_size", 1: "num_frames"},
            },
        )

    report: dict[str, object] = {
        "opset": opset,
        "stream_chunk_samples": stream_chunk_samples,
        "durations": list(model.config.tdt_durations),
        "blank_id": model.config.blank_id,
        "encoder_offline_fp32": str(off_fp32),
        "encoder_stream_fp32": str(st_fp32),
        "predictor_fp32": str(pred_path),
        "joiner_fp32": str(join_path),
        "aux_ctc_fp32": str(ctc_fp32),
    }

    if quantize_int8:
        off_int8 = quantize_matmul_only_int8(
            off_fp32, out_dir / "encoder_offline.int8.onnx", external_data=external_data
        )
        st_int8 = quantize_matmul_only_int8(
            st_fp32, out_dir / "encoder_stream.int8.onnx", external_data=external_data
        )
        ctc_int8 = quantize_matmul_only_int8(
            ctc_fp32, out_dir / "model_aux_ctc.int8.onnx", external_data=external_data
        )
        report["encoder_offline_int8"] = str(off_int8)
        report["encoder_stream_int8"] = str(st_int8)
        report["aux_ctc_int8"] = str(ctc_int8)

    (out_dir / "export_manifest.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
