"""ONNX Export & Numerical Parity Tests (Streaming TDT, Offline TDT, 1-file CTC, MatMul-only INT8)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

from clickformer.export.tdt_ort import ClickFormerOfflineORT
from clickformer.export.tdt_stream_ort import ClickFormerStreamingORT
from clickformer.export.to_onnx import export_clickformer_onnx
from clickformer.model.clickformer_mini import ClickFormerConfig, ClickFormerMini
from clickformer.tokenizer.build_sa_vocab import TokenizerBuildConfig, build_sa_tokenizer
from scripts.build_vocab_and_audit import SEED_CORPUS_BY_LANG


def test_triple_onnx_export_fp32_conv1d_guard_and_parity(tmp_path: Path) -> None:
    """Export streaming + offline TDT + aux CTC ONNX, verify ZERO quantized Conv nodes & parity."""
    torch.manual_seed(30)
    tok_dir = tmp_path / "tok"
    tok_info = build_sa_tokenizer(
        {lang: lines * 20 for lang, lines in SEED_CORPUS_BY_LANG.items()},
        tok_dir,
        config=TokenizerBuildConfig(vocab_size=256),
    )

    cfg = ClickFormerConfig.tiny_for_tests(vocab_size=256)
    model = ClickFormerMini(cfg)
    with torch.no_grad():
        model.click_cnn.alpha.fill_(0.25)
        model.pitch_cnn.pitch_gate.fill_(0.25)
        for layer in model.layers:
            if layer.soft_moe is not None:
                layer.soft_moe.b_all.weight.normal_(std=0.04)
    model.eval()

    onnx_dir = tmp_path / "onnx"
    report = export_clickformer_onnx(
        model,
        onnx_dir,
        opset=17,
        stream_chunk_samples=5120,
        offline_sample_len=16000,
        quantize_int8=True,
        external_data=False,
    )

    # 1. Critical `sherpa-onnx #4509` guard: ZERO quantized Conv nodes (ConvInteger / QLinearConv)!
    for key in ("encoder_offline_int8", "encoder_stream_int8", "aux_ctc_int8"):
        m = onnx.load(str(report[key]))
        op_types = {node.op_type for node in m.graph.node}
        assert "ConvInteger" not in op_types, f"{key} illegally quantized Conv to INT8!"
        assert "QLinearConv" not in op_types, f"{key} illegally quantized Conv to INT8!"
        assert "MatMulInteger" in op_types or "DynamicQuantizeLinear" in op_types

    # 2. Offline FP32 ONNX vs PyTorch numerical parity on BOTH 320-multiple (12,800) & non-multiple (12,345)!
    off_sess = ort.InferenceSession(str(report["encoder_offline_fp32"]), providers=["CPUExecutionProvider"])
    ctc_sess = ort.InferenceSession(str(report["aux_ctc_fp32"]), providers=["CPUExecutionProvider"])
    for dyn_len in (12800, 12345):
        test_wav = torch.randn(1, 1, dyn_len)
        with torch.no_grad():
            pt_off = model.encode(test_wav, chunk_size_frames=None)
            pt_enc_proj = pt_off["enc_proj"].numpy()
            pt_lang_probs = pt_off["lang_probs"].numpy()
            pt_ctc = pt_off["ctc_logits"].numpy()

        ort_enc_proj, ort_regime, ort_lang_probs = off_sess.run(None, {"waveform": test_wav.numpy()})
        assert float(np.max(np.abs(pt_enc_proj - ort_enc_proj))) < 1e-4
        assert float(np.max(np.abs(pt_lang_probs - ort_lang_probs))) < 1e-4

        # 3. Bonus 1-file auxiliary CTC ONNX vs PyTorch parity
        ort_ctc = ctc_sess.run(["logits"], {"input_values": test_wav.numpy()})[0]
        assert float(np.max(np.abs(pt_ctc - ort_ctc))) < 1e-4

    # 4. End-to-end Offline ORT runner (with ARM64 disable_prepacking=True + hotwords!)
    offline_runner = ClickFormerOfflineORT(
        report["encoder_offline_int8"],
        report["predictor_fp32"],
        report["joiner_fp32"],
        tok_info["model_path"],
        num_threads=2,
        disable_prepacking=True,
    )
    res_off = offline_runner.transcribe(test_wav.numpy().reshape(-1), hotwords=["Capitec", "Khayelitsha"])
    assert isinstance(res_off["text"], str)

    # 5. End-to-end Streaming 320 ms ORT runner vs PyTorch streaming encoder numerical parity
    st_runner = ClickFormerStreamingORT(
        report["encoder_stream_fp32"],
        report["predictor_fp32"],
        report["joiner_fp32"],
        tok_info["model_path"],
        num_threads=2,
        disable_prepacking=True,
    )
    session = st_runner.new_session(hotwords=["Capitec", "eWallet"])
    pt_state = model.init_streaming_state(batch_size=1)

    for _ in range(3):
        chunk = torch.randn(1, 1, 5120)
        with torch.no_grad():
            pt_ep, pt_rp, pt_lp, _, pt_state = model.encode_stream_chunk(chunk, pt_state)
        # Also assert exact FP32 ONNX streaming encoder numerical parity against PyTorch!
        feed = {"chunk_waveform": chunk.numpy(), **session.enc_state}
        ort_outs = st_runner.encoder.run(None, feed)
        assert float(np.max(np.abs(pt_ep.numpy() - ort_outs[0]))) < 1e-4
        assert float(np.max(np.abs(pt_rp.numpy() - ort_outs[1]))) < 1e-4
        assert float(np.max(np.abs(pt_lp.numpy() - ort_outs[2]))) < 1e-4
        out = session.push_chunk(chunk.numpy().reshape(-1))
        assert "active_regime_probs" in out
        assert len(out["active_regime_probs"]) == 4
        assert "active_lang_probs" in out
        assert len(out["active_lang_probs"]) == 13
        assert "switch_events" in out

    # Also smoke-test INT8 streaming encoder end-to-end
    st_int8 = ClickFormerStreamingORT(
        report["encoder_stream_int8"],
        report["predictor_fp32"],
        report["joiner_fp32"],
        tok_info["model_path"],
        num_threads=2,
    )
    sess_i8 = st_int8.new_session()
    out_i8 = sess_i8.push_chunk(np.random.randn(5120).astype(np.float32) * 0.1)
    assert isinstance(out_i8["full_text"], str)
