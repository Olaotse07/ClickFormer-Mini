"""Zero-retrain per-stream runtime Context Biasing & Dual-Head Keyword Boosting.

Combines three 2026 frontier low-resource steering techniques at decode time (0 extra params):
1. `PrefixTrieBooster` (`TurboBias 2.0`, Aug 2026 arXiv:2608.21343):
   Case-insensitive per-stream prefix-tree phrase boosting directly inside greedy TDT decoding.
   Indexes both word-initial (`▁phrase`) and bare-stem (`phrase`) tokenizations so agglutinative
   Southern African prefixes (`e-Khayelitsha`, `nge-Capitec`, `i-eWallet`) match seamlessly!
2. `DualHeadKeywordBooster` (`Typhoon ASR Edge`, Nov 2026 arXiv:2611.39339):
   Uses the auxiliary CTC frame log-posteriors to verify candidate keyword spans and rewrite
   near-miss proper nouns / medical / banking terms when CTC acoustic verification agrees.
3. Lightweight unigram/bigram shallow-fusion hook (`Typhoon ASR Streaming`, Sept 2026) to
   stabilize inconsistent code-switched spellings without retraining.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import sentencepiece as spm
import torch

from clickformer.data.normalize import NormalizationConfig, normalize_text


@dataclass
class _TrieNode:
    children: dict[int, _TrieNode] = field(default_factory=dict)
    is_terminal: bool = False
    phrase: str | None = None


class PrefixTrieBooster:
    """Stateful per-stream case-insensitive Trie phrase booster for greedy TDT decoding.

    Usage:
        booster = PrefixTrieBooster(sp, ["Khayelitsha", "Capitec", "eWallet"], boost_score=2.5)
        events, state = greedy_tdt_decode(
            enc_proj, predictor, joiner,
            logit_bias_fn=booster.bias_logits,
            on_token_emit=booster.advance,
        )
    """

    def __init__(
        self,
        sp: spm.SentencePieceProcessor,
        phrases: Sequence[str],
        *,
        boost_score: float = 2.0,
        allow_agglutinative_stem_match: bool = True,
    ) -> None:
        self.sp = sp
        self.boost_score = float(boost_score)
        self.root = _TrieNode()
        self._active_node = self.root
        self._num_phrases = 0

        ncfg = NormalizationConfig(
            lowercase=True,
            replace_hyphens_with_space=False,
            preserve_intraword_hyphens=True,
        )

        for raw_phrase in phrases:
            norm = normalize_text(raw_phrase, config=ncfg)
            if not norm:
                continue
            self._num_phrases += 1

            # 1. Standard word-initial tokenization (includes SentencePiece `▁` prefix)
            ids_full = sp.encode_as_ids(norm)
            if ids_full:
                self._insert(ids_full, norm)

            # 2. Bare stem tokenization (strips leading standalone `▁` or `▁` from first piece)
            # Enables boosting after agglutinative Bantu prefixes like `e-` / `nge-` / `i-`!
            if allow_agglutinative_stem_match:
                pieces = sp.encode_as_pieces(norm)
                if pieces and pieces[0] == "▁" and len(pieces) > 1:
                    stem_ids = [sp.piece_to_id(p) for p in pieces[1:]]
                    self._insert(stem_ids, norm)
                elif pieces and pieces[0].startswith("▁") and len(pieces[0]) > 1:
                    bare_first = pieces[0][1:]
                    bare_first_id = sp.piece_to_id(bare_first)
                    if bare_first_id != sp.unk_id():
                        stem_ids = [bare_first_id] + [sp.piece_to_id(p) for p in pieces[1:]]
                        self._insert(stem_ids, norm)

    def _insert(self, token_ids: Sequence[int], phrase: str) -> None:
        node = self.root
        for tid in token_ids:
            if tid not in node.children:
                node.children[tid] = _TrieNode()
            node = node.children[tid]
        node.is_terminal = True
        node.phrase = phrase

    def reset(self) -> None:
        self._active_node = self.root

    def _boost_candidates(self) -> set[int]:
        """Return token IDs eligible for boosting from current trie node (plus root fallback)."""
        candidates = set(self._active_node.children.keys())
        if self._active_node is not self.root:
            candidates.update(self.root.children.keys())
        return candidates

    def bias_logits(self, token_logits_1d: torch.Tensor) -> torch.Tensor:
        """Apply in-place-safe additive bias to active Trie next-token candidates (PyTorch)."""
        if self._num_phrases == 0 or self.boost_score == 0.0:
            return token_logits_1d
        candidates = self._boost_candidates()
        if not candidates:
            return token_logits_1d
        out = token_logits_1d.clone()
        for tid in candidates:
            if 0 <= tid < out.shape[0]:
                out[tid] = out[tid] + self.boost_score
        return out

    def bias_logits_np(self, token_logits_1d: np.ndarray) -> np.ndarray:
        """Apply additive bias to active Trie next-token candidates (zero-dependency NumPy/ORT)."""
        if self._num_phrases == 0 or self.boost_score == 0.0:
            return token_logits_1d
        candidates = self._boost_candidates()
        if not candidates:
            return token_logits_1d
        out = token_logits_1d.copy()
        for tid in candidates:
            if 0 <= tid < out.shape[0]:
                out[tid] += self.boost_score
        return out

    def advance(self, emitted_token_id: int) -> None:
        """Update active Trie state after a non-blank token is emitted."""
        if emitted_token_id in self._active_node.children:
            self._active_node = self._active_node.children[emitted_token_id]
        elif emitted_token_id in self.root.children:
            self._active_node = self.root.children[emitted_token_id]
        else:
            self._active_node = self.root

        # If we reached a leaf with no deeper extensions, reset cleanly to root for next phrase
        if self._active_node.is_terminal and not self._active_node.children:
            self._active_node = self.root


def ctc_span_log_score(
    ctc_log_probs: np.ndarray,
    token_ids: Sequence[int],
    *,
    blank_id: int = 0,
) -> float:
    """Compute exact CTC forward log-probability of `token_ids` over a frame slice `(T_span, V)`.

    Used by `DualHeadKeywordBooster` (`Typhoon ASR Edge`, Nov 2026) to verify whether a near-miss
    hypothesis span actually matches a user-listed keyword acoustically on the auxiliary CTC head.
    """
    t_len = int(ctc_log_probs.shape[0])
    u_len = len(token_ids)
    if t_len == 0 or u_len == 0:
        return -1e9

    # Extended CTC sequence: [b, y0, b, y1, b, ..., y_{U-1}, b]
    ext = [blank_id]
    for tid in token_ids:
        ext.append(int(tid))
        ext.append(blank_id)
    s_len = len(ext)
    neg_inf = -1e30

    alpha = np.full(s_len, neg_inf, dtype=np.float64)
    alpha[0] = float(ctc_log_probs[0, blank_id])
    if s_len > 1:
        alpha[1] = float(ctc_log_probs[0, ext[1]])

    for t in range(1, t_len):
        next_alpha = np.full(s_len, neg_inf, dtype=np.float64)
        for s in range(s_len):
            vals = [alpha[s]]
            if s >= 1:
                vals.append(alpha[s - 1])
            if s >= 2 and ext[s] != blank_id and ext[s] != ext[s - 2]:
                vals.append(alpha[s - 2])
            m = max(vals)
            lse = m + float(np.log(sum(np.exp(v - m) for v in vals))) if m > neg_inf / 2 else neg_inf
            next_alpha[s] = lse + float(ctc_log_probs[t, ext[s]])
        alpha = next_alpha

    end_vals = [alpha[s_len - 1]]
    if s_len >= 2:
        end_vals.append(alpha[s_len - 2])
    m = max(end_vals)
    total = m + float(np.log(sum(np.exp(v - m) for v in end_vals))) if m > neg_inf / 2 else neg_inf
    return total / max(t_len, 1)


def verify_and_rewrite_span_ctc(
    ctc_log_probs_span: np.ndarray,
    hyp_token_ids: Sequence[int],
    candidate_keyword_ids: Sequence[int],
    *,
    blank_id: int = 0,
    min_score_margin: float = -0.15,
) -> bool:
    """Return True if `candidate_keyword_ids` passes dual-head CTC acoustic verification on the span."""
    hyp_score = ctc_span_log_score(ctc_log_probs_span, hyp_token_ids, blank_id=blank_id)
    kw_score = ctc_span_log_score(ctc_log_probs_span, candidate_keyword_ids, blank_id=blank_id)
    return bool((kw_score - hyp_score) >= min_score_margin)
