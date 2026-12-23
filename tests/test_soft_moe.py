"""Unit tests for Module 3: 50 Hz Fused 2-MatMul Low-Rank Soft-MoE."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from clickformer import REGIME_IGNORE_INDEX, lang_to_regime_id
from clickformer.model.soft_moe import (
    FusedLowRankSoftMoE,
    compute_load_balance_loss,
    compute_regime_supervision_loss,
    summarize_router_telemetry,
)


def test_fused_2matmul_exact_equivalence_to_explicit_experts() -> None:
    """Fused 2-MatMul forward must equal explicit `h + sum_i g_i * B_i(SiLU(A_i(LN(h))))`."""
    torch.manual_seed(7)
    moe = FusedLowRankSoftMoE(hidden_size=64, num_experts=4, rank=8, tau=1.0)
    with torch.no_grad():
        moe.b_all.weight.normal_(std=0.05)

    x = torch.randn(2, 16, 64)
    y_fused, gates, logits = moe(x)

    # Explicit 4-expert reference computation
    u = moe.norm(x)
    g_ref = F.softmax(moe.router(u) / moe.tau, dim=-1)
    assert torch.allclose(gates, g_ref, atol=1e-6)

    delta_ref = torch.zeros_like(x)
    for i in range(4):
        w_a = moe.a_all.weight[i * 8 : (i + 1) * 8]
        b_a = moe.a_all.bias[i * 8 : (i + 1) * 8]
        w_b = moe.b_all.weight[:, i * 8 : (i + 1) * 8]
        h_i = F.silu(F.linear(u, w_a, b_a))
        out_i = F.linear(h_i, w_b)
        delta_ref = delta_ref + g_ref[..., i : i + 1] * out_i

    y_ref = x + delta_ref
    assert torch.allclose(y_fused, y_ref, atol=1e-5)


def test_zero_init_b_all_identity_and_regime_losses() -> None:
    """Verify exact step-0 identity, masked monolingual router CE (ignoring CS), and telemetry."""
    torch.manual_seed(8)
    moe = FusedLowRankSoftMoE(hidden_size=64, num_experts=4, rank=8)
    x = torch.randn(3, 12, 64)

    y, gates, r_logits = moe(x)
    assert torch.allclose(y, x, atol=0.0)
    assert torch.allclose(gates.sum(dim=-1), torch.ones(3, 12), atol=1e-6)

    # Regime IDs: zul -> 0, naq -> 2, code-switched -> -100 (ignored!)
    regime_ids = torch.tensor(
        [
            lang_to_regime_id("zul"),
            lang_to_regime_id("naq"),
            lang_to_regime_id("zul", is_code_switched=True),
        ],
        dtype=torch.long,
    )
    assert int(regime_ids[2].item()) == REGIME_IGNORE_INDEX

    mask = torch.ones(3, 12, dtype=torch.bool)
    mask[1, 8:] = False
    loss_bal = compute_load_balance_loss(gates, frame_mask=mask)
    loss_reg = compute_regime_supervision_loss(r_logits, regime_ids, frame_mask=mask)
    assert torch.isfinite(loss_bal) and float(loss_bal.item()) >= -1e-6
    assert torch.isfinite(loss_reg) and float(loss_reg.item()) > 0.0

    # All-CS batch must safely return 0.0 without NaN
    all_cs = torch.full((3,), REGIME_IGNORE_INDEX, dtype=torch.long)
    assert float(compute_regime_supervision_loss(r_logits, all_cs, frame_mask=mask).item()) == 0.0

    stats = summarize_router_telemetry(gates, ["zul", "naq", "cs"], frame_mask=mask)
    assert set(stats["per_lang_expert_weights"].keys()) == {"cs", "naq", "zul"}
    assert float(stats["mean_router_entropy"]) > 0.0
