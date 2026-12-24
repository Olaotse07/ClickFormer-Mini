"""Phase 0 CPU Smoke Test: Dual-mode forward/backward + MCR-TDT + streaming parity + ONNX trace."""

from __future__ import annotations

import tempfile
import time
from pathlib import Path

import torch

from clickformer import lang_to_id, lang_to_regime_id
from clickformer.export.to_onnx import export_clickformer_onnx
from clickformer.model.clickformer_mini import ClickFormerConfig, ClickFormerMini
from clickformer.model.pitch_branch import compute_pitch_distillation_loss
from clickformer.model.soft_moe import (
    compute_frame_lal_loss,
    compute_load_balance_loss,
    compute_regime_supervision_loss,
)
from clickformer.model.tdt_head import (
    compute_ctc_loss_safe,
    compute_mcr_consistency_loss,
    tdt_loss_reference,
)


def main() -> None:
    t0 = time.perf_counter()
    torch.manual_seed(42)

    cfg = ClickFormerConfig.tiny_for_tests(vocab_size=128)
    model = ClickFormerMini(cfg)
    model.train()

    # Batch of 2: 1 monolingual Zulu clip (U=4) + 1 empty-target silence/noise clip (U=0)
    wav = torch.randn(2, 1, 10240)
    in_lens = torch.tensor([10240, 8000], dtype=torch.long)
    targets = torch.tensor([[10, 22, 35, 41], [0, 0, 0, 0]], dtype=torch.long)
    tgt_lens = torch.tensor([4, 0], dtype=torch.long)
    regime_ids = torch.tensor([lang_to_regime_id("zul"), lang_to_regime_id(None, is_code_switched=True)])
    lang_ids = torch.tensor([lang_to_id("zul"), lang_to_id(None, is_code_switched=True)])

    # Dual-mode forward (offline + 320 ms chunk-causal streaming for in-place MCR-TDT & Frame-LAL)
    off = model.encode(wav, input_lengths=in_lens, chunk_size_frames=None)
    st = model.encode(wav, input_lengths=in_lens, chunk_size_frames=16)

    out_lens = off["output_lengths"]
    out_mask = off["output_mask"]

    tok_logits, dur_logits = model.heads.tdt_logits(
        st["encoder_out"], targets, regime_probs=st["regime_probs"]
    )
    loss_tdt = tdt_loss_reference(tok_logits, dur_logits, targets, out_lens, tgt_lens)
    loss_ctc = compute_ctc_loss_safe(st["ctc_logits"], targets, out_lens, tgt_lens)
    loss_mcr = compute_mcr_consistency_loss(st["ctc_logits"], off["ctc_logits"], frame_mask=out_mask)
    loss_lal = compute_frame_lal_loss(st["lang_logits"], lang_ids, frame_mask=out_mask)

    t_enc = st["encoder_out"].shape[1]
    loss_f0 = compute_pitch_distillation_loss(
        st["pitch_preds"],
        torch.randn(2, t_enc),
        torch.randn(2, t_enc),
        (torch.rand(2, t_enc) > 0.3).float(),
        frame_mask=out_mask,
    )
    loss_bal = sum(compute_load_balance_loss(g, frame_mask=out_mask) for g in st["moe_gates"]) / len(st["moe_gates"])
    loss_reg = sum(
        compute_regime_supervision_loss(rl, regime_ids, frame_mask=out_mask) for rl in st["moe_router_logits"]
    ) / len(st["moe_router_logits"])

    total_loss = (
        loss_tdt
        + 0.3 * loss_ctc
        + 0.15 * loss_f0
        + 0.05 * loss_reg
        + 0.01 * loss_bal
        + 0.05 * loss_lal
        + 0.25 * loss_mcr
    )
    total_loss.backward()

    # Check optimizer param groups step cleanly
    opt = torch.optim.AdamW(model.get_optimizer_param_groups())
    opt.step()

    with tempfile.TemporaryDirectory() as td:
        report = export_clickformer_onnx(model, Path(td), quantize_int8=True)
        print("ONNX exported:", list(report.keys()))

    elapsed = time.perf_counter() - t0
    print(
        f"CPU smoke test PASSED in {elapsed:.2f}s | "
        f"L_total={total_loss.item():.3f} (TDT={loss_tdt.item():.3f}, CTC={loss_ctc.item():.3f}, "
        f"F0={loss_f0.item():.3f}, Reg={loss_reg.item():.3f}, Bal={loss_bal.item():.4f}, MCR={loss_mcr.item():.4f})"
    )


if __name__ == "__main__":
    main()
