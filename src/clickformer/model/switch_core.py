"""SWITCH-CORE: Zero-CS-Data Frontier Any-Pair Code-Switching Engine for Streaming TDT ASR.

Implements the core algorithmic pillars grounded in 2024-2026 zero-CS-data ASR research:
1. **On-the-Fly Latent Frame Splicing (`Latent-CutMix`)** with boundary feature-statistic alignment
   (kills the raw-audio microphone/room-seam shortcut!) and exact `50 Hz` `2D` frame-level
   regime & 13-language `Frame-LAL` supervision targets (`Speech Collage` arXiv:2309.15674;
   `LAL` IEEE TASLP 2025 arXiv:2403.05887; `SC-MoE` arXiv:2406.18021; `arXiv:2506.14177`).
2. **Switch-Triggered Internal-LM Dampening (`ST-ILMD`)**: Causal `50 Hz` streaming/offline
   detector monitoring Total-Variation shift `0.5 * ||p_t - p_ema||_1` across all 13 SA languages;
   soft-decays the TDT Predictor LSTM state `(h, c) <- (1 - gamma) * (h, c)` at the exact
   millisecond of a language switch to eliminate monolingual Predictor lock-in (`ILME`
   arXiv:2207.04176; `arXiv:2210.12214`; `ICASSP 2023 10097151`; `arXiv:2609.11786`).
3. **Bayesian Diagonal-Fisher Predictor Anchoring**: Estimates empirical Diagonal Fisher
   information `F_i = E[(dL/dtheta_i)^2]` over monolingual dev text so Step 3 CS Predictor
   adaptation locks in monolingual grammar while absorbing all 156 language pairs + Bantu-English
   intra-word hybrids (`arXiv:2606.21990`, Jun 2026).
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from clickformer import ID_TO_LANG, LANG_IGNORE_INDEX, REGIME_IGNORE_INDEX


@dataclass
class LatentCutMixBatch:
    """Output of on-the-fly `50 Hz` latent encoder-space code-switching splice."""

    hidden: torch.Tensor                        # (B, T_new, D)
    output_lengths: torch.Tensor                # (B,)
    output_mask: torch.Tensor                   # (B, T_new) bool
    targets: torch.Tensor                       # (B, U_new)
    target_lengths: torch.Tensor                # (B,)
    frame_regime_ids: torch.Tensor              # (B, T_new) exact 50 Hz regime IDs (-100 on seam)
    frame_lang_ids: torch.Tensor                # (B, T_new) exact 50 Hz 13-lang IDs (-100 on seam)
    switch_token_positions: list[list[int]]     # Per-item exact token indices where language switches
    num_spliced: int                            # How many batch items were latent-spliced


def _align_segment_stats(
    seg_b: torch.Tensor,
    ref_a: torch.Tensor,
    *,
    strength: float = 0.5,
    eps: float = 1e-5,
) -> torch.Tensor:
    """Align Segment B's per-channel feature stats toward Segment A to remove channel/mic seams.

    Operates on `(T, D)` encoder latent frames BEFORE the 24 Transformer layers.
    """
    if seg_b.shape[0] < 2 or ref_a.shape[0] < 2 or strength <= 0.0:
        return seg_b
    mu_a = ref_a.mean(dim=0, keepdim=True)
    std_a = ref_a.std(dim=0, keepdim=True, unbiased=False).clamp(min=eps)
    mu_b = seg_b.mean(dim=0, keepdim=True)
    std_b = seg_b.std(dim=0, keepdim=True, unbiased=False).clamp(min=eps)
    aligned = (seg_b - mu_b) * (std_a / std_b) + mu_a
    return (1.0 - strength) * seg_b + strength * aligned


def _concat_with_seam_blend(
    seg_a: torch.Tensor,
    seg_b: torch.Tensor,
    *,
    blend_frames: int = 2,
) -> torch.Tensor:
    """Concatenate `(T_a, D)` and `(T_b, D)` with a smooth `blend_frames` linear feature transition."""
    k = min(int(blend_frames), seg_a.shape[0] // 2, seg_b.shape[0] // 2)
    if k <= 0:
        return torch.cat([seg_a, seg_b], dim=0)
    # Soft boundary smoothing WITHOUT dropping frame count (preserves exact T_a + T_b!)
    w = torch.linspace(0.15, 0.35, k, device=seg_a.device, dtype=seg_a.dtype).unsqueeze(-1)
    a_tail = (1.0 - w) * seg_a[-k:] + w * seg_b[:k]
    b_head = w.flip(0) * seg_a[-k:] + (1.0 - w.flip(0)) * seg_b[:k]
    return torch.cat([seg_a[:-k], a_tail, b_head, seg_b[k:]], dim=0)


def apply_latent_cutmix(
    hidden: torch.Tensor,
    output_lengths: torch.Tensor,
    targets: torch.Tensor,
    target_lengths: torch.Tensor,
    regime_ids: torch.Tensor,
    lang_ids: torch.Tensor,
    *,
    cutmix_prob: float = 0.30,
    triple_prob: float = 0.35,
    cross_regime_pref: float = 0.70,
    max_frames: int = 750,
    stat_align_strength: float = 0.5,
    seam_blend_frames: int = 2,
    seam_ignore_radius: int = 2,
    rng: random.Random | None = None,
) -> LatentCutMixBatch:
    """Splice `50 Hz` latent frames across ANY pair of the 13 SA languages on-the-fly in a batch.

    - Strictly uses monolingual non-empty items (`lang_ids >= 0`, `target_lengths > 0`) as splice
      donors so concatenated transcripts `y_A + y_B` (or `y_A1 + y_B + y_A2`) have 0% label noise.
    - Applies per-channel feature-statistic alignment + soft seam blending so the 24 Transformer
      layers cannot cheat off microphone/room jumps.
    - Generates EXACT `50 Hz` frame-level `frame_regime_ids` and `frame_lang_ids` with a
      `±seam_ignore_radius` (`-100`) soft transition cushion right at every switch boundary.
    - Records exact `switch_token_positions` (`u_switch`) so `TDTPredictor` can train with
      explicit switch-boundary LSTM state resets!
    """
    bsz, seq_len, dim = hidden.shape
    device = hidden.device
    gen = rng if rng is not None else random.Random()

    # Expand baseline 1D utterance labels to exact 2D frame targets for unspliced items
    base_reg = regime_ids.unsqueeze(1).expand(bsz, seq_len)
    base_lang = lang_ids.unsqueeze(1).expand(bsz, seq_len)

    # Identify eligible monolingual speech clips in this minibatch
    eligible: list[int] = [
        i
        for i in range(bsz)
        if int(lang_ids[i].item()) >= 0
        and int(target_lengths[i].item()) > 0
        and int(output_lengths[i].item()) >= 4
    ]
    distinct_langs = {int(lang_ids[i].item()) for i in eligible}

    if cutmix_prob <= 0.0 or len(distinct_langs) < 2:
        out_mask = torch.arange(seq_len, device=device).unsqueeze(0) < output_lengths.unsqueeze(1)
        return LatentCutMixBatch(
            hidden=hidden,
            output_lengths=output_lengths,
            output_mask=out_mask,
            targets=targets,
            target_lengths=target_lengths,
            frame_regime_ids=base_reg.masked_fill(~out_mask, REGIME_IGNORE_INDEX),
            frame_lang_ids=base_lang.masked_fill(~out_mask, LANG_IGNORE_INDEX),
            switch_token_positions=[[] for _ in range(bsz)],
            num_spliced=0,
        )

    new_h_list: list[torch.Tensor] = []
    new_t_list: list[torch.Tensor] = []
    new_r_list: list[torch.Tensor] = []
    new_l_list: list[torch.Tensor] = []
    switch_positions: list[list[int]] = []
    num_spliced = 0

    for i in range(bsz):
        t_i = int(output_lengths[i].item())
        u_i = int(target_lengths[i].item())
        lang_i = int(lang_ids[i].item())
        reg_i = int(regime_ids[i].item())

        should_splice = (
            i in eligible
            and gen.random() < cutmix_prob
        )
        if not should_splice:
            new_h_list.append(hidden[i, :t_i])
            new_t_list.append(targets[i, :u_i])
            new_r_list.append(torch.full((t_i,), reg_i, dtype=torch.long, device=device))
            new_l_list.append(torch.full((t_i,), lang_i, dtype=torch.long, device=device))
            switch_positions.append([])
            continue

        # Candidate Language-B donors that fit within `max_frames`
        cross_reg_donors = [
            j
            for j in eligible
            if int(lang_ids[j].item()) != lang_i
            and int(regime_ids[j].item()) != reg_i
            and (t_i + int(output_lengths[j].item())) <= max_frames
        ]
        intra_reg_donors = [
            j
            for j in eligible
            if int(lang_ids[j].item()) != lang_i
            and int(regime_ids[j].item()) == reg_i
            and (t_i + int(output_lengths[j].item())) <= max_frames
        ]

        donor_pool: list[int]
        if cross_reg_donors and intra_reg_donors:
            donor_pool = cross_reg_donors if gen.random() < cross_regime_pref else intra_reg_donors
        elif cross_reg_donors:
            donor_pool = cross_reg_donors
        else:
            donor_pool = intra_reg_donors

        if not donor_pool:
            # Batch items too long to fit under `max_frames`: leave untouched safely
            new_h_list.append(hidden[i, :t_i])
            new_t_list.append(targets[i, :u_i])
            new_r_list.append(torch.full((t_i,), reg_i, dtype=torch.long, device=device))
            new_l_list.append(torch.full((t_i,), lang_i, dtype=torch.long, device=device))
            switch_positions.append([])
            continue

        j = gen.choice(donor_pool)
        t_j = int(output_lengths[j].item())
        u_j = int(target_lengths[j].item())
        lang_j = int(lang_ids[j].item())
        reg_j = int(regime_ids[j].item())

        seg_a = hidden[i, :t_i]
        seg_b = _align_segment_stats(hidden[j, :t_j], seg_a, strength=stat_align_strength)

        # Optional 3-part matrix-return switch: A1 -> B -> A2 (when duration fits max_frames)
        chain_segs = [seg_a, seg_b]
        chain_tgts = [targets[i, :u_i], targets[j, :u_j]]
        chain_regs = [reg_i, reg_j]
        chain_langs = [lang_i, lang_j]

        if gen.random() < triple_prob:
            return_donors = [
                k
                for k in eligible
                if int(lang_ids[k].item()) == lang_i
                and (t_i + t_j + int(output_lengths[k].item())) <= max_frames
            ]
            if return_donors:
                k = gen.choice(return_donors)
                t_k = int(output_lengths[k].item())
                u_k = int(target_lengths[k].item())
                seg_c = _align_segment_stats(hidden[k, :t_k], seg_a, strength=stat_align_strength)
                chain_segs.append(seg_c)
                chain_tgts.append(targets[k, :u_k])
                chain_regs.append(reg_i)
                chain_langs.append(lang_i)

        # Concatenate latent frames with smooth boundary transition
        fused_h = chain_segs[0]
        frame_boundaries: list[int] = [int(chain_segs[0].shape[0])]
        for seg in chain_segs[1:]:
            fused_h = _concat_with_seam_blend(fused_h, seg, blend_frames=seam_blend_frames)
            frame_boundaries.append(int(fused_h.shape[0]))

        # Exact 50 Hz frame-level regime & language labels with ±seam_ignore_radius (-100) cushion
        total_t = int(fused_h.shape[0])
        reg_vec = torch.empty((total_t,), dtype=torch.long, device=device)
        lang_vec = torch.empty((total_t,), dtype=torch.long, device=device)
        prev_b = 0
        for seg_idx, bnd in enumerate(frame_boundaries):
            reg_vec[prev_b:bnd] = chain_regs[seg_idx]
            lang_vec[prev_b:bnd] = chain_langs[seg_idx]
            prev_b = bnd
        # Mask ±seam_ignore_radius frames right around each switch boundary
        if seam_ignore_radius > 0:
            for bnd in frame_boundaries[:-1]:
                lo = max(0, bnd - seam_ignore_radius)
                hi = min(total_t, bnd + seam_ignore_radius)
                reg_vec[lo:hi] = REGIME_IGNORE_INDEX
                lang_vec[lo:hi] = LANG_IGNORE_INDEX

        # Exact switch token boundaries `u_switch` in concatenated target sequence
        tok_switches: list[int] = []
        acc_u = 0
        for tgt_seg in chain_tgts[:-1]:
            acc_u += int(tgt_seg.shape[0])
            tok_switches.append(acc_u)

        new_h_list.append(fused_h)
        new_t_list.append(torch.cat(chain_tgts, dim=0))
        new_r_list.append(reg_vec)
        new_l_list.append(lang_vec)
        switch_positions.append(tok_switches)
        num_spliced += 1

    # Re-pad batch tensors cleanly
    new_out_lens = torch.tensor([int(h.shape[0]) for h in new_h_list], dtype=torch.long, device=device)
    t_new_max = int(new_out_lens.max().item())
    padded_h = hidden.new_zeros((bsz, t_new_max, dim))
    padded_r = torch.full((bsz, t_new_max), REGIME_IGNORE_INDEX, dtype=torch.long, device=device)
    padded_l = torch.full((bsz, t_new_max), LANG_IGNORE_INDEX, dtype=torch.long, device=device)
    for b in range(bsz):
        tb = int(new_out_lens[b].item())
        padded_h[b, :tb] = new_h_list[b]
        padded_r[b, :tb] = new_r_list[b]
        padded_l[b, :tb] = new_l_list[b]

    new_tgt_lens = torch.tensor([int(t.shape[0]) for t in new_t_list], dtype=torch.long, device=device)
    u_new_max = max(1, int(new_tgt_lens.max().item()))
    padded_tgt = targets.new_zeros((bsz, u_new_max))
    for b in range(bsz):
        ub = int(new_tgt_lens[b].item())
        if ub > 0:
            padded_tgt[b, :ub] = new_t_list[b]

    out_mask = torch.arange(t_new_max, device=device).unsqueeze(0) < new_out_lens.unsqueeze(1)
    return LatentCutMixBatch(
        hidden=padded_h,
        output_lengths=new_out_lens,
        output_mask=out_mask,
        targets=padded_tgt,
        target_lengths=new_tgt_lens,
        frame_regime_ids=padded_r,
        frame_lang_ids=padded_l,
        switch_token_positions=switch_positions,
        num_spliced=num_spliced,
    )


class SwitchTriggeredILMDampener:
    """Causal `50 Hz` Switch-Triggered Internal-LM Dampener (`ST-ILMD`) for Streaming & Offline TDT.

    Tracks a running EMA `p_ema` over the live `50 Hz` 13-language `Frame-LAL` probabilities.
    When the caller stays in one language (`TV_distance < threshold`), the LSTM Predictor keeps
    100% of its monolingual / agglutinative memory. The exact millisecond the caller switches
    languages (`0.5 * ||p_t - p_ema||_1 >= threshold` AND dominant language changes), `ST-ILMD`
    signals a soft decay `(h, c) <- (1 - gamma) * (h, c)`, instantaneously eliminating monolingual
    Predictor inertia right at the switch boundary!

    Strictly causal frame-by-frame update guarantees bit-exact parity between 320 ms streaming
    and chunk-causal offline decoding.
    """

    def __init__(
        self,
        num_langs: int = 13,
        *,
        ema_alpha: float = 0.20,
        switch_threshold: float = 0.45,
        decay_gamma: float = 0.70,
        min_warmup_frames: int = 6,
        cooldown_frames: int = 8,
    ) -> None:
        self.num_langs = int(num_langs)
        self.ema_alpha = float(ema_alpha)
        self.switch_threshold = float(switch_threshold)
        self.decay_gamma = float(decay_gamma)
        self.min_warmup_frames = int(min_warmup_frames)
        self.cooldown_frames = int(cooldown_frames)
        self.reset()

    def reset(self) -> None:
        self.p_ema: np.ndarray | None = None
        self.frames_seen: int = 0
        self.cooldown_remaining: int = 0
        self.switch_events: list[dict[str, object]] = []

    def step_frame(
        self,
        lang_probs_1d: np.ndarray,
        *,
        abs_frame: int | None = None,
    ) -> tuple[bool, float]:
        """Update causal EMA with one `50 Hz` frame's `lang_probs` `(13,)` and check for a switch.

        Returns:
            `(triggered, tv_divergence)`: If `triggered` is True, decay Predictor `(h, c)` by
            `(1.0 - self.decay_gamma)`.
        """
        p = np.asarray(lang_probs_1d, dtype=np.float32).reshape(-1)
        frame_idx = self.frames_seen if abs_frame is None else int(abs_frame)
        self.frames_seen += 1

        if self.decay_gamma <= 0.0:
            return False, 0.0

        if self.p_ema is None:
            self.p_ema = p.copy()
            return False, 0.0

        tv_div = float(0.5 * np.abs(p - self.p_ema).sum())
        prev_lang = int(np.argmax(self.p_ema))
        curr_lang = int(np.argmax(p))

        triggered = False
        if (
            self.frames_seen > self.min_warmup_frames
            and self.cooldown_remaining <= 0
            and curr_lang != prev_lang
            and tv_div >= self.switch_threshold
        ):
            triggered = True
            self.p_ema = p.copy()
            self.cooldown_remaining = self.cooldown_frames
            self.switch_events.append(
                {
                    "frame": frame_idx,
                    "time_ms": round(frame_idx * 20.0, 1),
                    "from_lang": ID_TO_LANG.get(prev_lang, str(prev_lang)),
                    "to_lang": ID_TO_LANG.get(curr_lang, str(curr_lang)),
                    "divergence": round(tv_div, 4),
                }
            )
        else:
            self.p_ema = (1.0 - self.ema_alpha) * self.p_ema + self.ema_alpha * p
            if self.cooldown_remaining > 0:
                self.cooldown_remaining -= 1

        return triggered, tv_div

    @property
    def retain_factor(self) -> float:
        return max(0.0, min(1.0, 1.0 - self.decay_gamma))


def estimate_predictor_diagonal_fisher(
    model: nn.Module,
    monolingual_token_sequences: Sequence[Sequence[int]],
    *,
    blank_id: int = 0,
    vocab_size: int = 2048,
    max_sequences: int = 512,
    batch_size: int = 32,
    device: torch.device | None = None,
) -> dict[str, torch.Tensor]:
    """Estimate normalized empirical Diagonal Fisher information `F_i` for `TDTPredictor` weights.

    Grounded in Bayesian Factorized CS Adaptation (`arXiv:2606.21990`, Jun 2026) & Elastic Weight
    Consolidation (EWC): identifies which Predictor weights are critical for monolingual grammar
    so Step 3 text-only CS adaptation protects monolingual accuracy while freeing unused capacity
    to absorb all 156 language pairs + SA Bantu-English intra-word hybrids!
    """
    dev = device or next(model.parameters()).device
    predictor = model.heads.predictor  # type: ignore[attr-defined]
    joiner = model.heads.joiner        # type: ignore[attr-defined]

    was_training = model.training
    model.eval()
    predictor.train()  # Required for cuDNN LSTM backward!

    fisher: dict[str, torch.Tensor] = {
        name: torch.zeros_like(param, dtype=torch.float32, device=dev)
        for name, param in predictor.named_parameters()
    }

    seqs = [list(s) for s in monolingual_token_sequences if len(s) > 0][:max_sequences]
    if not seqs:
        if was_training:
            model.train()
        return {k: torch.ones_like(v) for k, v in fisher.items()}

    # Temporarily ensure predictor params require grad and joiner stays frozen
    orig_pred_grad = {n: p.requires_grad for n, p in predictor.named_parameters()}
    orig_join_grad = {n: p.requires_grad for n, p in joiner.named_parameters()}
    for p in predictor.parameters():
        p.requires_grad_(True)
    for p in joiner.parameters():
        p.requires_grad_(False)

    num_batches = 0
    for start in range(0, len(seqs), batch_size):
        chunk = seqs[start : start + batch_size]
        max_u = max(len(s) for s in chunk)
        tgt = torch.zeros((len(chunk), max_u), dtype=torch.long, device=dev)
        lens = torch.tensor([len(s) for s in chunk], dtype=torch.long, device=dev)
        for i, s in enumerate(chunk):
            tgt[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)

        sos = torch.full((len(chunk), 1), blank_id, dtype=torch.long, device=dev)
        inp_ids = torch.cat([sos, tgt[:, :-1]], dim=1) if max_u > 1 else sos

        predictor.zero_grad(set_to_none=True)
        pred_out, _ = predictor(inp_ids)
        joint = torch.tanh(joiner.pred_proj(pred_out))
        tok_logits = joiner.out_proj(joint)[..., :vocab_size]

        pos = torch.arange(max_u, device=dev).unsqueeze(0)
        masked_tgt = tgt.masked_fill(~(pos < lens.unsqueeze(1)), -100)
        loss = F.cross_entropy(
            tok_logits.reshape(-1, vocab_size),
            masked_tgt.reshape(-1),
            ignore_index=-100,
        )
        loss.backward()

        for name, param in predictor.named_parameters():
            if param.grad is not None:
                fisher[name] = fisher[name] + param.grad.detach().float().pow(2)
        num_batches += 1

    predictor.zero_grad(set_to_none=True)
    for n, p in predictor.named_parameters():
        p.requires_grad_(orig_pred_grad[n])
    for n, p in joiner.named_parameters():
        p.requires_grad_(orig_join_grad[n])
    if was_training:
        model.train()
    else:
        model.eval()

    # Mean-normalize across all Predictor parameters so `lambda_anchor` stays scale-invariant!
    denom = max(1, num_batches)
    all_means: list[torch.Tensor] = []
    for k in fisher:
        fisher[k] = fisher[k] / float(denom)
        all_means.append(fisher[k].mean())
    global_mean = torch.stack(all_means).mean().clamp(min=1e-12)
    return {k: (v / global_mean).clamp(max=20.0).detach().clone() for k, v in fisher.items()}
