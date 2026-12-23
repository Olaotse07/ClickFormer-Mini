"""Module 4: Lightweight Morpheme TDT Decoder (LSTM Predictor + Factored Additive Joiner),
Pure-PyTorch Reference TDT Loss, In-Place MCR-TDT Consistency Loss, and Stateful Streaming Decoder.

Key engineering guardrails implemented:
- Predictor seeded with `blank_id = 0` as SOS; never appends `<eos>` to CTC/TDT targets.
- Factored additive Joiner (`W_e(f_t) + W_p(g_u)`) eliminates ~3x `(B, T, U)` concat VRAM bloat
  and allows folding `W_e` (`1024 -> 512`) into `encoder_*.int8.onnx`.
- Pure-PyTorch reference TDT forward-backward DP supports `U = 0` (empty-target silence/noise clips),
  masks `d = 0` on `<blank>`, and passes `torch.autograd.gradcheck` in float64.
- Stateful greedy TDT decoder enforces `d >= 1` on `<blank>`, caps `max_symbols_per_step`,
  carries `skip_frames_remaining` across 320 ms streaming chunk boundaries, and emits exact
  frame/millisecond timestamps for every token.
- In-Place Mode-Consistency Regularization (`MCR-TDT`, NVIDIA Apr 2026) closes the offline vs.
  streaming gap without holding a separate frozen teacher model in GPU VRAM.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from clickformer.tokenizer.build_sa_vocab import BLANK_ID

DEFAULT_TDT_DURATIONS: tuple[int, ...] = (0, 1, 2, 3, 4)


@dataclass
class TDTTokenEvent:
    """Single emitted token with exact frame & millisecond timestamps from TDT duration skips."""

    token_id: int
    start_frame: int
    end_frame: int
    duration_frames: int

    @property
    def start_ms(self) -> float:
        return self.start_frame * 20.0

    @property
    def end_ms(self) -> float:
        return self.end_frame * 20.0


@dataclass
class TDTDecodeState:
    """Persistent decoder state carried across 320 ms streaming chunks."""

    h: torch.Tensor              # (num_layers, 1, hidden_dim)
    c: torch.Tensor              # (num_layers, 1, hidden_dim)
    last_token: int = BLANK_ID
    skip_frames_remaining: int = 0
    global_frame_offset: int = 0


class TDTPredictor(nn.Module):
    """2-layer LSTM Predictor over previous non-blank tokens (SOS = `blank_id = 0`)."""

    def __init__(
        self,
        vocab_size: int = 2048,
        embed_dim: int = 384,
        hidden_dim: int = 384,
        num_layers: int = 2,
        dropout: float = 0.1,
        blank_id: int = BLANK_ID,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.blank_id = blank_id

        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def init_state(
        self, batch_size: int, device: torch.device, dtype: torch.dtype = torch.float32
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h = torch.zeros(self.num_layers, batch_size, self.hidden_dim, device=device, dtype=dtype)
        c = torch.zeros(self.num_layers, batch_size, self.hidden_dim, device=device, dtype=dtype)
        return h, c

    def forward(
        self,
        targets_with_sos: torch.Tensor,
        state: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """Run Predictor over `(B, U+1)` token IDs (column 0 = `blank_id` SOS)."""
        emb = self.embedding(targets_with_sos)
        out, next_state = self.lstm(emb, state)
        return self.norm(out), next_state

    def step(
        self,
        token_id: torch.Tensor,
        h: torch.Tensor,
        c: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Single-step ONNX-exportable Predictor call: `(B, 1)` + `(h, c)` -> `(g, next_h, next_c)`."""
        emb = self.embedding(token_id)
        out, (next_h, next_c) = self.lstm(emb, (h, c))
        return self.norm(out), next_h, next_c


class TDTFactoredJoiner(nn.Module):
    """Factored additive Joiner: `out(tanh(W_e(f_t) + W_p(g_u))) -> (V tokens, D durations)`.

    Separating `enc_proj` (`W_e`) lets us:
    1. Avoid ~3x `(B, T, U, 1024+H)` concat activation VRAM during training.
    2. Fold `enc_proj` directly into `encoder_*.int8.onnx` at export time so `joiner.onnx`
       receives 512-dim projected frames without recomputing `W_e` on `d = 0` steps.
    """

    def __init__(
        self,
        encoder_dim: int = 1024,
        predictor_dim: int = 384,
        joiner_dim: int = 512,
        vocab_size: int = 2048,
        durations: Sequence[int] = DEFAULT_TDT_DURATIONS,
    ) -> None:
        super().__init__()
        self.encoder_dim = encoder_dim
        self.predictor_dim = predictor_dim
        self.joiner_dim = joiner_dim
        self.vocab_size = vocab_size
        self.durations = tuple(int(d) for d in durations)
        self.num_durations = len(self.durations)

        self.enc_proj = nn.Linear(encoder_dim, joiner_dim, bias=True)
        self.pred_proj = nn.Linear(predictor_dim, joiner_dim, bias=False)
        self.out_proj = nn.Linear(joiner_dim, vocab_size + self.num_durations, bias=True)

    def project_encoder(self, enc_out: torch.Tensor) -> torch.Tensor:
        """Project encoder states `(B, T, D_enc) -> (B, T, D_join)` (foldable into encoder ONNX)."""
        return self.enc_proj(enc_out)

    def project_predictor(self, pred_out: torch.Tensor) -> torch.Tensor:
        """Project predictor states `(B, U+1, D_pred) -> (B, U+1, D_join)`."""
        return self.pred_proj(pred_out)

    def forward_projected(
        self,
        enc_proj: torch.Tensor,
        pred_proj: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Fuse already-projected `(B, T, J)` and `(B, U+1, J)` -> `(tok_logits, dur_logits)`."""
        joint = torch.tanh(enc_proj.unsqueeze(2) + pred_proj.unsqueeze(1))  # (B, T, U+1, J)
        logits = self.out_proj(joint)  # (B, T, U+1, V + D)
        return logits[..., : self.vocab_size], logits[..., self.vocab_size :]

    def forward(
        self,
        enc_out: torch.Tensor,
        pred_out: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Full factored joiner forward returning `(token_logits, duration_logits)`."""
        return self.forward_projected(self.project_encoder(enc_out), self.project_predictor(pred_out))

    def forward_step(
        self,
        enc_proj_t: torch.Tensor,
        pred_out_u: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Single-step ONNX-exportable Joiner: `enc_proj_t (B, J)` + `pred_out_u (B, D_pred)`."""
        joint = torch.tanh(enc_proj_t + self.pred_proj(pred_out_u))
        logits = self.out_proj(joint)
        return logits[..., : self.vocab_size], logits[..., self.vocab_size :]


class HybridCTCTDTHead(nn.Module):
    """Module 4 bundle: Auxiliary CTC head (2,048 SA vocab) + Lightweight TDT Predictor & Joiner."""

    def __init__(
        self,
        encoder_dim: int = 1024,
        vocab_size: int = 2048,
        predictor_embed_dim: int = 384,
        predictor_hidden_dim: int = 384,
        predictor_layers: int = 2,
        joiner_dim: int = 512,
        durations: Sequence[int] = DEFAULT_TDT_DURATIONS,
        blank_id: int = BLANK_ID,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.blank_id = blank_id
        self.durations = tuple(int(d) for d in durations)

        self.ctc_head = nn.Linear(encoder_dim, vocab_size)
        self.predictor = TDTPredictor(
            vocab_size=vocab_size,
            embed_dim=predictor_embed_dim,
            hidden_dim=predictor_hidden_dim,
            num_layers=predictor_layers,
            blank_id=blank_id,
        )
        self.joiner = TDTFactoredJoiner(
            encoder_dim=encoder_dim,
            predictor_dim=predictor_hidden_dim,
            joiner_dim=joiner_dim,
            vocab_size=vocab_size,
            durations=self.durations,
        )

    def ctc_logits(self, enc_out: torch.Tensor) -> torch.Tensor:
        return self.ctc_head(enc_out)

    def tdt_logits(
        self,
        enc_out: torch.Tensor,
        targets: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute `(token_logits, duration_logits)` given encoder states & `(B, U)` target IDs."""
        bsz = targets.shape[0]
        sos = torch.full((bsz, 1), self.blank_id, dtype=targets.dtype, device=targets.device)
        targets_with_sos = torch.cat([sos, targets], dim=1)
        pred_out, _ = self.predictor(targets_with_sos)
        return self.joiner(enc_out, pred_out)


def tdt_loss_reference(
    token_logits: torch.Tensor,
    duration_logits: torch.Tensor,
    targets: torch.Tensor,
    input_lengths: torch.Tensor,
    target_lengths: torch.Tensor,
    *,
    durations: Sequence[int] = DEFAULT_TDT_DURATIONS,
    blank_id: int = BLANK_ID,
    reduction: str = "mean",
) -> torch.Tensor:
    """Exact differentiable pure-PyTorch reference TDT forward-backward loss (Xu et al., 2023).

    - Strictly masks `d = 0` on `<blank>` transitions (a blank MUST advance `d >= 1`).
    - Supports `U = 0` (empty-target noise/silence clips -> exact all-blank path log-prob!).
    - Passes `torch.autograd.gradcheck` in float64 on both `token_logits` and `duration_logits`.
    - For Phase 2 multi-GPU training on 24 GB RTX 4090s, swap in a fused Triton / pruned kernel
      validated against this exact reference implementation.
    """
    dur_tuple = tuple(int(d) for d in durations)
    if 1 not in dur_tuple:
        raise ValueError(f"TDT durations must contain 1 to guarantee reachability; got {dur_tuple}.")

    bsz = token_logits.shape[0]
    neg_inf = -1e30 if token_logits.dtype == torch.float64 else -1e9
    zero_dur_idx = dur_tuple.index(0) if 0 in dur_tuple else None

    losses: list[torch.Tensor] = []
    for b in range(bsz):
        t_len = int(input_lengths[b].item())
        u_len = int(target_lengths[b].item())
        if t_len <= 0:
            raise ValueError(f"Invalid input_length {t_len} at batch index {b}.")

        tok_lp = F.log_softmax(token_logits[b, :t_len, : u_len + 1], dim=-1)  # (T, U+1, V)
        dur_raw = duration_logits[b, :t_len, : u_len + 1]                     # (T, U+1, D)
        dur_lp_emit = F.log_softmax(dur_raw, dim=-1)

        if zero_dur_idx is not None:
            dur_masked = dur_raw.clone()
            dur_masked[..., zero_dur_idx] = float("-inf")
            dur_lp_blank = F.log_softmax(dur_masked, dim=-1)
        else:
            dur_lp_blank = dur_lp_emit

        blank_lp = tok_lp[..., blank_id]  # (T, U+1)
        y_b = targets[b, :u_len].long() if u_len > 0 else None

        # Forward DP lattice: alpha[t][u] for t in 0..T, u in 0..U
        alpha: list[list[torch.Tensor]] = [
            [token_logits.new_tensor(neg_inf) for _ in range(u_len + 1)] for _ in range(t_len + 1)
        ]
        alpha[0][0] = token_logits.new_zeros(())

        for t in range(t_len + 1):
            for u in range(u_len + 1):
                if t == 0 and u == 0:
                    continue
                terms: list[torch.Tensor] = []

                # 1. Intra-frame emit (d = 0): (t, u - 1) -> (t, u) (valid only for t < T, u > 0)
                if t < t_len and u > 0 and zero_dur_idx is not None and y_b is not None:
                    emit_0 = tok_lp[t, u - 1, y_b[u - 1]] + dur_lp_emit[t, u - 1, zero_dur_idx]
                    terms.append(alpha[t][u - 1] + emit_0)

                # 2. Time-advancing transitions (d >= 1): from t_prev = t - d >= 0
                for d_idx, d_val in enumerate(dur_tuple):
                    if d_val <= 0:
                        continue
                    t_prev = t - d_val
                    if t_prev < 0:
                        continue
                    # Blank skip: (t_prev, u) -> (t, u)
                    terms.append(alpha[t_prev][u] + blank_lp[t_prev, u] + dur_lp_blank[t_prev, u, d_idx])
                    # Emit skip: (t_prev, u - 1) -> (t, u)
                    if u > 0 and y_b is not None:
                        emit_d = tok_lp[t_prev, u - 1, y_b[u - 1]] + dur_lp_emit[t_prev, u - 1, d_idx]
                        terms.append(alpha[t_prev][u - 1] + emit_d)

                if terms:
                    alpha[t][u] = torch.logsumexp(torch.stack(terms), dim=0)

        losses.append(-alpha[t_len][u_len])

    loss_vec = torch.stack(losses)
    if reduction == "none":
        return loss_vec
    if reduction == "sum":
        return loss_vec.sum()
    return loss_vec.mean()


def tdt_loss_batched(
    token_logits: torch.Tensor,
    duration_logits: torch.Tensor,
    targets: torch.Tensor,
    input_lengths: torch.Tensor,
    target_lengths: torch.Tensor,
    *,
    durations: Sequence[int] = DEFAULT_TDT_DURATIONS,
    blank_id: int = BLANK_ID,
    reduction: str = "mean",
) -> torch.Tensor:
    """Fast GPU/CPU-vectorized batched TDT forward loss mathematically identical to `tdt_loss_reference`.

    Replaces the `O(B * T * U * D)` per-element Python loop with `O(T_max)` batched tensor ops
    using closed-form `cumsum + logcumsumexp` propagation for intra-frame `d = 0` emissions!
    - Masks `d = 0` on `<blank>` transitions (`d >= 1`).
    - Supports `U = 0` empty-target noise/silence clips alongside normal clips.
    - Passes float64 `torch.autograd.gradcheck` and matches `tdt_loss_reference` to `< 1e-4`.
    """
    dur_tuple = tuple(int(d) for d in durations)
    if 1 not in dur_tuple:
        raise ValueError(f"TDT durations must contain 1 to guarantee reachability; got {dur_tuple}.")

    bsz, t_max_tensor, u_plus_1, _ = token_logits.shape
    u_max = int(target_lengths.max().item()) if target_lengths.numel() > 0 else 0
    if u_max + 1 > u_plus_1:
        raise ValueError(f"Targets max len {u_max} exceeds joiner U+1 dimension {u_plus_1}.")
    t_max = int(input_lengths.max().item())
    if t_max > t_max_tensor or t_max <= 0:
        raise ValueError(f"Invalid max input_length {t_max} for tensor T={t_max_tensor}.")

    work_dtype = torch.float64 if token_logits.dtype == torch.float64 else torch.float32
    neg_inf = -1e30 if work_dtype == torch.float64 else -1e9
    zero_dur_idx = dur_tuple.index(0) if 0 in dur_tuple else None
    time_adv_durs = [(idx, d) for idx, d in enumerate(dur_tuple) if d > 0]

    tok_lp = F.log_softmax(token_logits[:, :t_max, : u_max + 1, :].to(work_dtype), dim=-1)
    dur_raw = duration_logits[:, :t_max, : u_max + 1, :].to(work_dtype)
    dur_lp_emit = F.log_softmax(dur_raw, dim=-1)

    if zero_dur_idx is not None:
        dur_masked = dur_raw.clone()
        dur_masked[..., zero_dur_idx] = float("-inf")
        dur_lp_blank = F.log_softmax(dur_masked, dim=-1)
    else:
        dur_lp_blank = dur_lp_emit

    blank_skip_lp = tok_lp[..., blank_id].unsqueeze(-1) + dur_lp_blank  # (B, T, U+1, D)

    if u_max > 0:
        safe_targets = targets[:, :u_max].long().clamp(min=0, max=tok_lp.shape[-1] - 1)
        idx_exp = safe_targets.unsqueeze(1).expand(bsz, t_max, u_max).unsqueeze(-1)
        target_lp = torch.gather(tok_lp[:, :, :u_max, :], dim=-1, index=idx_exp).squeeze(-1)  # (B, T, U)
        emit_lp = target_lp.unsqueeze(-1) + dur_lp_emit[:, :, :u_max, :]  # (B, T, U, D)
    else:
        emit_lp = tok_lp.new_empty((bsz, t_max, 0, len(dur_tuple)))

    # Initial frame t = 0: reachable at u = 0 only before d = 0 propagation
    a0_init = tok_lp.new_full((bsz, u_max + 1), neg_inf)
    zero_col = tok_lp.new_zeros((bsz, 1))
    a0_init = torch.cat([zero_col, a0_init[:, 1:]], dim=1)
    neg_col = tok_lp.new_full((bsz, 1), neg_inf)

    alphas: list[torch.Tensor] = []
    for t in range(t_max + 1):
        if t == 0:
            a0 = a0_init
        else:
            terms: list[torch.Tensor] = []
            for d_idx, d_val in time_adv_durs:
                t_prev = t - d_val
                if t_prev < 0:
                    continue
                prev_a = alphas[t_prev]
                # Blank skip: (t_prev, u) -> (t, u)
                terms.append(prev_a + blank_skip_lp[:, t_prev, :, d_idx])
                # Emit skip: (t_prev, u - 1) -> (t, u)
                if u_max > 0:
                    emit_step = prev_a[:, :u_max] + emit_lp[:, t_prev, :, d_idx]
                    terms.append(torch.cat([neg_col, emit_step], dim=1))
            a0 = torch.logsumexp(torch.stack(terms, dim=0), dim=0)

        # Intra-frame d = 0 propagation via closed-form cumsum + logcumsumexp (active frames only!)
        if u_max > 0 and zero_dur_idx is not None and t < t_max:
            e0 = emit_lp[:, t, :, zero_dur_idx]  # (B, U)
            prefix = torch.cat([zero_col, torch.cumsum(e0, dim=1)], dim=1)  # (B, U+1)
            # Only apply d = 0 for samples where t < input_lengths[b]
            shifted = a0 - prefix
            alpha_d0 = prefix + torch.logcumsumexp(shifted, dim=1)
            active_t = (t < input_lengths).unsqueeze(1)
            alpha_t = torch.where(active_t, alpha_d0, a0)
        else:
            alpha_t = a0

        alphas.append(alpha_t)

    # Gather exact terminal log-prob -alpha[b, input_lengths[b], target_lengths[b]]
    batch_losses: list[torch.Tensor] = []
    for b in range(bsz):
        t_b = int(input_lengths[b].item())
        u_b = int(target_lengths[b].item())
        batch_losses.append(-alphas[t_b][b, u_b])

    loss_vec = torch.stack(batch_losses)
    if reduction == "none":
        return loss_vec
    if reduction == "sum":
        return loss_vec.sum()
    return loss_vec.mean()


def compute_ctc_loss_safe(
    ctc_logits: torch.Tensor,
    targets: torch.Tensor,
    input_lengths: torch.Tensor,
    target_lengths: torch.Tensor,
    *,
    blank_id: int = BLANK_ID,
) -> torch.Tensor:
    """CTC loss that cleanly handles `U = 0` empty-target noise/silence clips alongside normal clips."""
    log_probs = F.log_softmax(ctc_logits, dim=-1)  # (B, T, V)
    non_empty = target_lengths > 0
    losses: list[torch.Tensor] = []

    if non_empty.any():
        ne_lp = log_probs[non_empty].transpose(0, 1)  # (T, B_ne, V)
        ne_targets = targets[non_empty]
        ne_in_len = input_lengths[non_empty]
        ne_tgt_len = target_lengths[non_empty]
        ctc_val = F.ctc_loss(
            ne_lp,
            ne_targets,
            ne_in_len,
            ne_tgt_len,
            blank=blank_id,
            reduction="none",
            zero_infinity=True,
        )
        losses.append(ctc_val)

    empty_mask = ~non_empty
    if empty_mask.any():
        # Exact CTC loss for U = 0: -sum_{t=0}^{T-1} log P(blank | t)
        for idx in torch.where(empty_mask)[0].tolist():
            t_len = int(input_lengths[idx].item())
            blank_nll = -log_probs[idx, :t_len, blank_id].sum()
            losses.append(blank_nll.unsqueeze(0))

    return torch.cat(losses, dim=0).mean()


def compute_mcr_consistency_loss(
    streaming_logits: torch.Tensor,
    offline_logits: torch.Tensor,
    frame_mask: torch.Tensor | None = None,
    *,
    temperature: float = 1.5,
) -> torch.Tensor:
    """In-Place Mode-Consistency Regularization (`MCR-TDT`, NVIDIA Apr 2026 arXiv:2604.19079).

    Encourages the streaming chunk-causal pass to match the detached full-context offline pass
    inside the exact same model (zero extra teacher VRAM).
    """
    t = float(temperature)
    teacher_probs = F.softmax(offline_logits.detach().float() / t, dim=-1)
    student_log_probs = F.log_softmax(streaming_logits.float() / t, dim=-1)
    kl_per_frame = F.kl_div(student_log_probs, teacher_probs, reduction="none").sum(dim=-1) * (t * t)
    if frame_mask is not None:
        m = frame_mask.to(kl_per_frame.dtype)
        return (kl_per_frame * m).sum() / m.sum().clamp(min=1.0)
    return kl_per_frame.mean()


@torch.no_grad()
def greedy_tdt_decode(
    enc_proj_chunk: torch.Tensor,
    predictor: TDTPredictor,
    joiner: TDTFactoredJoiner,
    *,
    state: TDTDecodeState | None = None,
    max_symbols_per_step: int = 8,
    logit_bias_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    on_token_emit: Callable[[int], None] | None = None,
) -> tuple[list[TDTTokenEvent], TDTDecodeState]:
    """Stateful greedy TDT decoding for both offline clips and 320 ms streaming chunks.

    Enforces:
    - `d >= 1` whenever `<blank>` is emitted (eliminating blank+d=0 infinite loops).
    - `max_symbols_per_step` cap for non-blank `d = 0` emissions.
    - Exact cross-chunk duration carry-over (`skip_frames_remaining`).

    Args:
        enc_proj_chunk: Already-projected encoder frames `(1, T_chunk, joiner_dim)` or `(T_chunk, J)`.
        predictor: `TDTPredictor`.
        joiner: `TDTFactoredJoiner`.
        state: Optional `TDTDecodeState` from previous chunk.
        max_symbols_per_step: Max non-blank `d = 0` emissions allowed at one frame.
        logit_bias_fn: Optional callable modifying `(V,)` token logits (e.g. Trie context biasing).
        on_token_emit: Optional callback invoked when a non-blank token is emitted (advances Trie).
    """
    if enc_proj_chunk.dim() == 2:
        enc_proj_chunk = enc_proj_chunk.unsqueeze(0)
    if enc_proj_chunk.shape[0] != 1:
        raise ValueError("greedy_tdt_decode operates on batch_size=1 streams.")

    device = enc_proj_chunk.device
    dtype = enc_proj_chunk.dtype
    t_chunk = int(enc_proj_chunk.shape[1])
    durations = joiner.durations
    blank_id = predictor.blank_id

    if state is None:
        h, c = predictor.init_state(1, device=device, dtype=dtype)
        last_token = blank_id
        skip_rem = 0
        global_offset = 0
    else:
        h, c = state.h, state.c
        last_token = state.last_token
        skip_rem = state.skip_frames_remaining
        global_offset = state.global_frame_offset

    # Evaluate Predictor once for `last_token` to obtain initial `g_u`
    tok_in = torch.tensor([[last_token]], dtype=torch.long, device=device)
    g_u, next_h, next_c = predictor.step(tok_in, h, c)
    g_vec = g_u[:, 0, :]  # (1, H)
    # Note: only advance `(h, c)` to `(next_h, next_c)` when we actually consume `last_token`?
    # Standard transducer convention: `(h, c)` IS the state AFTER feeding `last_token`,
    # so on init (before feeding SOS) we step SOS once; on subsequent chunks we must NOT re-feed
    # `last_token`! To keep chunk-boundary equivalence exact, `state` stores the state BEFORE
    # feeding `last_token` — i.e., stepping `last_token` yields `g_vec` and `(next_h, next_c)`
    # becomes the committed state ONLY when a new non-blank token is emitted!
    events: list[TDTTokenEvent] = []
    t = skip_rem
    symbols_on_frame = 0

    while t < t_chunk:
        enc_t = enc_proj_chunk[:, t, :]  # (1, J)
        tok_logits, dur_logits = joiner.forward_step(enc_t, g_vec)
        tok_1d = tok_logits[0]
        dur_1d = dur_logits[0]

        if logit_bias_fn is not None:
            tok_1d = logit_bias_fn(tok_1d)

        pred_tok = int(torch.argmax(tok_1d).item())

        if pred_tok == blank_id:
            # Mask d = 0 on <blank>: blank MUST advance at least 1 frame
            dur_masked = dur_1d.clone()
            for idx, d_val in enumerate(durations):
                if d_val <= 0:
                    dur_masked[idx] = float("-inf")
            pred_dur = durations[int(torch.argmax(dur_masked).item())]
            step = max(1, pred_dur)
            t += step
            symbols_on_frame = 0
        else:
            pred_dur = durations[int(torch.argmax(dur_1d).item())]
            abs_start = global_offset + t
            abs_end = abs_start + max(1, pred_dur)
            events.append(
                TDTTokenEvent(
                    token_id=pred_tok,
                    start_frame=abs_start,
                    end_frame=abs_end,
                    duration_frames=pred_dur,
                )
            )
            # Commit state transition and compute next predictor vector
            h, c = next_h, next_c
            last_token = pred_tok
            if on_token_emit is not None:
                on_token_emit(pred_tok)
            tok_in = torch.tensor([[last_token]], dtype=torch.long, device=device)
            g_u, next_h, next_c = predictor.step(tok_in, h, c)
            g_vec = g_u[:, 0, :]

            if pred_dur > 0:
                t += pred_dur
                symbols_on_frame = 0
            else:
                symbols_on_frame += 1
                if symbols_on_frame >= max_symbols_per_step:
                    t += 1
                    symbols_on_frame = 0

    next_state = TDTDecodeState(
        h=h,
        c=c,
        last_token=last_token,
        skip_frames_remaining=max(0, t - t_chunk),
        global_frame_offset=global_offset + t_chunk,
    )
    return events, next_state
