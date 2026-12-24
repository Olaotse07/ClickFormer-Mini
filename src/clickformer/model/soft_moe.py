"""Module 3: 50 Hz Fused 2-MatMul Output-Level Low-Rank Soft-MoE.

Frame-wise (zero lookahead, zero streaming cache!) routing across Southern Africa's 4
linguistic regimes without any `<|lang|>` prompt at inference:
  0: Conjunctive agglutinative Nguni (`zul`, `xho`, `ssw`, `nbl`, `nde`)
  1: Disjunctive Sotho-Tswana / Venda / Tsonga (`nso`, `sot`, `tsn`, `tso`, `ven`)
  2: Khoe-Kwadi 20-click tonal (`naq`)
  3: Germanic + Urban SA Code-Switching (`afr`, `eng`, intra-word borrowings)

Key engineering properties:
- Mathematically identical to `h + sum_{i=1..E} g_i * B_i(SiLU(A_i(LN(h))))`, fused into
  ONLY 2 batched MatMuls (`A_all: D -> E*r`, `B_all: E*r -> D`) for fast CPU INT8 ONNX.
- Zero-initialized `B_all` with Kaiming-initialized `A_all` / `W_router` -> exact step-0 identity.
- Light auxiliary 4-regime cross-entropy supervision (`lambda_reg = 0.05`) on monolingual training
  clips only (masked out via `REGIME_IGNORE_INDEX = -100` on code-switched clips so the router
  blends freely frame-by-frame during CS; backed by LR-MoE, SC-MoE 2024, MoLGE 2026).
- Exposes live 50 Hz gate probabilities for zero-cost language-switch telemetry in streaming mode.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from clickformer import REGIME_IGNORE_INDEX


class FusedLowRankSoftMoE(nn.Module):
    """Fused 2-MatMul output-level low-rank Soft-MoE attached to top Transformer layers."""

    def __init__(
        self,
        hidden_size: int = 1024,
        num_experts: int = 4,
        rank: int = 32,
        tau: float = 1.0,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_experts = num_experts
        self.rank = rank
        self.tau = tau

        self.norm = nn.LayerNorm(hidden_size)
        self.router = nn.Linear(hidden_size, num_experts, bias=True)
        # Fused projections: 2 MatMuls instead of 2*E MatMuls
        self.a_all = nn.Linear(hidden_size, num_experts * rank, bias=True)
        self.b_all = nn.Linear(num_experts * rank, hidden_size, bias=False)

        # Kaiming-init A_all & standard-init router; STRICTLY zero-init B_all for step-0 identity
        nn.init.kaiming_uniform_(self.a_all.weight, a=0.0)
        nn.init.zeros_(self.a_all.bias)
        nn.init.zeros_(self.b_all.weight)

    def forward(
        self,
        hidden_states: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass returning `(output, gates, router_logits)`.

        Args:
            hidden_states: `(B, T, D)`.

        Returns:
            - `output`: `(B, T, D)`
            - `gates`: `(B, T, E)` softmax routing probabilities
            - `router_logits`: `(B, T, E)` raw logits (pre-temperature softmax)
        """
        bsz, seq_len, _ = hidden_states.shape
        u = self.norm(hidden_states)
        router_logits = self.router(u)
        gates = F.softmax(router_logits / self.tau, dim=-1)  # (B, T, E)

        # Fused expert bottleneck: SiLU(A_all(u)) -> (B, T, E, r) -> gate -> (B, T, E*r) -> B_all
        expert_h = F.silu(self.a_all(u)).view(bsz, seq_len, self.num_experts, self.rank)
        gated_h = (expert_h * gates.unsqueeze(-1)).reshape(bsz, seq_len, self.num_experts * self.rank)
        output = hidden_states + self.b_all(gated_h)
        return output, gates, router_logits


def compute_load_balance_loss(
    gates: torch.Tensor,
    frame_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Encourage balanced non-collapsed expert utilization across active frames.

    Computes `E * sum_i (mean_gate_i)^2 - 1.0`, which equals `0.0` at exact uniform utilization
    and increases smoothly if a single expert monopolizes all frames.
    """
    num_experts = gates.shape[-1]
    if frame_mask is not None:
        mask_f = frame_mask.to(gates.dtype).unsqueeze(-1)  # (B, T, 1)
        denom = mask_f.sum().clamp(min=1.0)
        mean_probs = (gates * mask_f).sum(dim=(0, 1)) / denom
    else:
        mean_probs = gates.mean(dim=(0, 1))
    return (num_experts * (mean_probs ** 2).sum()) - 1.0


def compute_regime_supervision_loss(
    router_logits: torch.Tensor,
    regime_ids: torch.Tensor,
    frame_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Masked 4-regime router cross-entropy loss (supports 1D utterance or 2D frame-level targets).

    Accepts EITHER:
    - `1D` `(B,)` utterance-level regime IDs in `{0, 1, 2, 3, -100}` (monolingual clips; organic
      unsegmented CS clips use `-100`), OR
    - `2D` `(B, T)` frame-level `50 Hz` regime switch targets from `Latent-CutMix` / spliced CS
      clips (e.g. `[0, 0, ..., -100, -100, 3, 3, ...]`), explicitly training the Soft-MoE router
      to snap cleanly across mid-utterance language boundaries!
    """
    bsz, seq_len, num_experts = router_logits.shape
    if regime_ids.dim() == 1:
        targets = regime_ids.unsqueeze(1).expand(bsz, seq_len).clone()  # (B, T)
    elif regime_ids.dim() == 2:
        t_align = min(seq_len, regime_ids.shape[1])
        targets = torch.full(
            (bsz, seq_len), REGIME_IGNORE_INDEX, dtype=torch.long, device=router_logits.device
        )
        targets[:, :t_align] = regime_ids[:, :t_align]
    else:
        raise ValueError(f"Expected 1D or 2D regime_ids, got shape {tuple(regime_ids.shape)}.")

    if frame_mask is not None:
        targets = targets.masked_fill(~frame_mask.bool(), REGIME_IGNORE_INDEX)

    valid_mask = targets != REGIME_IGNORE_INDEX
    if not valid_mask.any():
        return router_logits.new_zeros(())

    return F.cross_entropy(
        router_logits.reshape(-1, num_experts),
        targets.reshape(-1),
        ignore_index=REGIME_IGNORE_INDEX,
    )


def compute_frame_lal_loss(
    lang_logits: torch.Tensor,
    lang_ids: torch.Tensor,
    frame_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """50 Hz 13-Language Frame-Level Language Alignment Loss (`Frame-LAL`, IEEE TASLP 2025).

    Supervises the lightweight 13-language auxiliary head (`1024 -> 13`, 0.013M params) on BOTH
    monolingual clips (`1D` `(B,)` labels) AND `Latent-CutMix` / spliced CS clips (`2D` `(B, T)`
    exact frame-by-frame language labels with `-100` transition cushions at switch seams).
    Enables live `50 Hz` detection of ALL 156 ordered SA language pairs — including intra-regime
    switches like `eng <-> afr` and `zul <-> xho` — to drive Switch-Triggered ILM Dampening.
    """
    bsz, seq_len, num_langs = lang_logits.shape
    if lang_ids.dim() == 1:
        targets = lang_ids.unsqueeze(1).expand(bsz, seq_len).clone()
    elif lang_ids.dim() == 2:
        t_align = min(seq_len, lang_ids.shape[1])
        targets = torch.full(
            (bsz, seq_len), REGIME_IGNORE_INDEX, dtype=torch.long, device=lang_logits.device
        )
        targets[:, :t_align] = lang_ids[:, :t_align]
    else:
        raise ValueError(f"Expected 1D or 2D lang_ids, got shape {tuple(lang_ids.shape)}.")

    if frame_mask is not None:
        targets = targets.masked_fill(~frame_mask.bool(), REGIME_IGNORE_INDEX)

    valid_mask = targets != REGIME_IGNORE_INDEX
    if not valid_mask.any():
        return lang_logits.new_zeros(())

    return F.cross_entropy(
        lang_logits.reshape(-1, num_langs),
        targets.reshape(-1),
        ignore_index=REGIME_IGNORE_INDEX,
    )


def summarize_router_telemetry(
    gates: torch.Tensor,
    lang_codes: Sequence[str],
    frame_mask: torch.Tensor | None = None,
) -> dict[str, object]:
    """Compute router entropy and per-language mean expert gate matrix (`L x 4`) for dev audits."""
    with torch.no_grad():
        probs = gates.detach().float().clamp(min=1e-8)
        entropy_per_frame = -(probs * probs.log()).sum(dim=-1)  # (B, T)

        if frame_mask is not None:
            m = frame_mask.detach().bool()
            mean_entropy = float(entropy_per_frame[m].mean().item()) if m.any() else 0.0
        else:
            m = torch.ones(probs.shape[:2], dtype=torch.bool, device=probs.device)
            mean_entropy = float(entropy_per_frame.mean().item())

        lang_sums: dict[str, torch.Tensor] = defaultdict(
            lambda: torch.zeros(probs.shape[-1], dtype=torch.float64)
        )
        lang_counts: dict[str, int] = defaultdict(int)
        for idx, lang in enumerate(lang_codes):
            valid_frames = probs[idx][m[idx]]
            if valid_frames.numel() == 0:
                continue
            lang_sums[lang] += valid_frames.sum(dim=0).cpu().to(torch.float64)
            lang_counts[lang] += int(valid_frames.shape[0])

        per_lang_matrix = {
            lang: [round(float(v / lang_counts[lang]), 4) for v in lang_sums[lang]]
            for lang in sorted(lang_sums)
        }
        return {
            "mean_router_entropy": round(mean_entropy, 5),
            "per_lang_expert_weights": per_lang_matrix,
        }
