"""Protected 2,048 Click-Atomic Southern African SentencePiece Unigram tokenizer + warm-start mapper.

Key design rules (per README Module 4):
1. Special IDs: `<blank>=0` (also TDT Predictor SOS), `<pad>=1`, `<eos>=2`, `<unk>=3`.
2. Indivisible `user_defined_symbols` (longest-first): ONLY the 20 Khoekhoegowab click effluxes
   (`ǀkh..ǀ`, `ǁkh..ǁ`, `ǃkh..ǃ`, `ǂkh..ǂ`) — zero collision with Latin-script languages.
3. Mergeable `required_chars` (`character_coverage=1.0`): all Latin letters (`a-z`, `'`, `-`) and
   all SA/Khoekhoegowab diacritics (`ḓḽṋṱṅšâêîôûäëïöüáéíóúèàìòùāēīōū`) -> guaranteed 0% OOV.
4. Mergeable guaranteed click clusters (NOT `user_defined_symbols`!): all 18 Latin-script Nguni
   click clusters + key SA pieces are retained as `NORMAL` pieces in the Unigram model protobuf so
   English/CS stems (`uku-checka`, `i-account`, `function`, `next`) stay intact while unseen Nguni
   click roots still decode cleanly as atomic click clusters.
5. Warm-start mapper copies matching single-char, click, `<blank>`, and `|` -> `▁` rows from
   `hf-audio/omniasr-ctc-300m-v2`'s 10,288 CTC head into our 2,048 head.
"""

from __future__ import annotations

import json
import tempfile
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import sentencepiece as spm
import torch
import yaml
from sentencepiece import sentencepiece_model_pb2 as sp_pb2

from clickformer.data.normalize import (
    KHOEKHOE_CLICK_EFFLUXES,
    NGUNI_CLICK_CLUSTERS,
    NormalizationConfig,
    normalize_text,
)

BLANK_ID = 0
PAD_ID = 1
EOS_ID = 2
UNK_ID = 3

DEFAULT_REQUIRED_CHARS = "abcdefghijklmnopqrstuvwxyz'-ḓḽṋṱṅšâêîôûäëïöüáéíóúèàìòùāēīōū"
DEFAULT_GUARANTEED_SA_PIECES: tuple[str, ...] = ("'n", "tša", "uku", "ngi", "aba")


@dataclass(frozen=True)
class TokenizerBuildConfig:
    """Parameters for building the protected 2,048 Click-Atomic SA SentencePiece tokenizer."""

    vocab_size: int = 2048
    model_type: str = "unigram"
    character_coverage: float = 1.0
    input_sentence_size: int = 2_000_000
    khoekhoe_click_effluxes: tuple[str, ...] = KHOEKHOE_CLICK_EFFLUXES
    nguni_click_clusters: tuple[str, ...] = NGUNI_CLICK_CLUSTERS
    guaranteed_sa_pieces: tuple[str, ...] = DEFAULT_GUARANTEED_SA_PIECES
    required_chars: str = DEFAULT_REQUIRED_CHARS
    exclude_from_subword_merges: tuple[str, ...] = ("naq",)
    add_dummy_prefix: bool = True

    @classmethod
    def from_yaml(cls, path: str | Path) -> TokenizerBuildConfig:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        return cls(
            vocab_size=int(raw.get("vocab_size", 2048)),
            model_type=str(raw.get("model_type", "unigram")),
            character_coverage=float(raw.get("character_coverage", 1.0)),
            input_sentence_size=int(raw.get("input_sentence_size", 2_000_000)),
            khoekhoe_click_effluxes=tuple(raw.get("khoekhoe_click_effluxes", KHOEKHOE_CLICK_EFFLUXES)),
            nguni_click_clusters=tuple(raw.get("nguni_click_clusters", NGUNI_CLICK_CLUSTERS)),
            guaranteed_sa_pieces=tuple(raw.get("guaranteed_sa_pieces", DEFAULT_GUARANTEED_SA_PIECES)),
            required_chars=str(raw.get("required_chars", DEFAULT_REQUIRED_CHARS)),
            exclude_from_subword_merges=tuple(raw.get("exclude_from_subword_merges", ("naq",))),
            add_dummy_prefix=bool(raw.get("add_dummy_prefix", True)),
        )


def _ensure_mergeable_pieces(
    model_path: Path,
    required_mergeable_pieces: Sequence[str],
    protected_exact_pieces: set[str],
    target_vocab_size: int,
) -> list[str]:
    """Ensure all guaranteed Nguni click clusters & SA pieces exist as NORMAL (mergeable) tokens.

    If SentencePiece Unigram EM pruned a rare cluster (e.g. `kx` or `ngq`) on a small corpus,
    replace the lowest-scoring non-protected multi-character NORMAL pieces so the final vocab
    size stays strictly equal to `target_vocab_size` and every cluster remains mergeable
    (`type == NORMAL`, never `USER_DEFINED`).
    """
    proto = sp_pb2.ModelProto()
    proto.ParseFromString(model_path.read_bytes())

    existing = {p.piece: idx for idx, p in enumerate(proto.pieces)}
    missing = [piece for piece in required_mergeable_pieces if piece not in existing]
    if not missing:
        return []

    # Compute a reasonable fallback log-prob (25th percentile of existing 2-char NORMAL pieces)
    two_char_scores = sorted(
        p.score
        for p in proto.pieces
        if p.type == sp_pb2.ModelProto.SentencePiece.NORMAL and len(p.piece.lstrip("▁")) == 2
    )
    fallback_score = two_char_scores[len(two_char_scores) // 4] if two_char_scores else -8.5

    # Candidate slots eligible for replacement: lowest-scoring multi-char NORMAL pieces
    # not in protected_exact_pieces and not single characters (which guarantee 0% OOV).
    replaceable: list[tuple[float, int]] = []
    for idx, p in enumerate(proto.pieces):
        if idx < 4:
            continue
        if p.type != sp_pb2.ModelProto.SentencePiece.NORMAL:
            continue
        if p.piece in protected_exact_pieces:
            continue
        if len(p.piece) <= 1 or p.piece == "▁":
            continue
        replaceable.append((p.score, idx))
    replaceable.sort(key=lambda item: item[0])

    injected: list[str] = []
    for piece in missing:
        if len(proto.pieces) < target_vocab_size:
            sp_item = proto.pieces.add()
            sp_item.piece = piece
            sp_item.score = float(fallback_score)
            sp_item.type = sp_pb2.ModelProto.SentencePiece.NORMAL
            injected.append(piece)
        elif replaceable:
            _, slot_idx = replaceable.pop(0)
            proto.pieces[slot_idx].piece = piece
            proto.pieces[slot_idx].score = float(fallback_score)
            proto.pieces[slot_idx].type = sp_pb2.ModelProto.SentencePiece.NORMAL
            injected.append(piece)
        else:
            raise RuntimeError(
                f"Cannot inject guaranteed piece {piece!r} into vocab of size {target_vocab_size}: "
                "no replaceable multi-char slots remaining."
            )

    model_path.write_bytes(proto.SerializeToString())
    return injected


def build_sa_tokenizer(
    lines_by_lang: Mapping[str, Sequence[str]],
    output_dir: str | Path,
    *,
    model_prefix_name: str = "sa2048",
    config: TokenizerBuildConfig | None = None,
    norm_config: NormalizationConfig | None = None,
) -> dict[str, object]:
    """Train and post-verify the protected 2,048 Click-Atomic SA SentencePiece tokenizer.

    Args:
        lines_by_lang: Mapping of ISO 639-3 lang code -> sequence of transcripts.
        output_dir: Directory where `<name>.model`, `<name>.vocab`, and `tokens.txt` are written.
        model_prefix_name: Filename stem (default `"sa2048"`).
        config: Optional `TokenizerBuildConfig`.
        norm_config: Optional `NormalizationConfig`.
    """
    cfg = config or TokenizerBuildConfig()
    ncfg = norm_config or NormalizationConfig(
        replace_hyphens_with_space=False,
        preserve_intraword_hyphens=True,
        normalize_naq_ascii_clicks=True,
    )
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_prefix = out_dir / model_prefix_name

    # Collect normalized lines, excluding low-hour `naq` from aggressive subword merges
    # (naq still gets 0% OOV via 20 indivisible click effluxes + required_chars).
    train_lines: list[str] = []
    excluded = {lang.lower() for lang in cfg.exclude_from_subword_merges}
    for lang, lines in lines_by_lang.items():
        if lang.lower() in excluded:
            continue
        for raw in lines:
            norm = normalize_text(raw, lang=lang, config=ncfg)
            if norm:
                train_lines.append(norm)

    if not train_lines:
        raise ValueError("No training lines provided (after excluding protected low-hour languages).")

    # Ensure every single required_char & space appears so hard vocab constraints never fail
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", suffix=".txt", delete=False) as tf:
        corpus_path = Path(tf.name)
        for line in train_lines:
            tf.write(line + "\n")
        # Add 1 synthetic coverage line containing required chars & click clusters
        tf.write(" ".join(list(cfg.required_chars)) + "\n")
        tf.write(" ".join(cfg.nguni_click_clusters) + "\n")
        tf.write(" ".join(cfg.guaranteed_sa_pieces) + "\n")

    try:
        # Longest-first ordering guarantees `ǀkh` is matched before `ǀ`, etc.
        ordered_naq_effluxes = sorted(
            dict.fromkeys(cfg.khoekhoe_click_effluxes),
            key=lambda s: (-len(s), s),
        )
        # Note: SentencePiece reserves `bos_id=0` as `<blank>` so IDs match CTC/TDT exactly:
        # <blank>=0 (Predictor SOS), <pad>=1, <eos>=2, <unk>=3.
        spm.SentencePieceTrainer.train(
            input=str(corpus_path),
            model_prefix=str(model_prefix),
            model_type=cfg.model_type,
            vocab_size=cfg.vocab_size,
            character_coverage=cfg.character_coverage,
            input_sentence_size=cfg.input_sentence_size,
            shuffle_input_sentence=True,
            normalization_rule_name="identity",
            add_dummy_prefix=cfg.add_dummy_prefix,
            split_by_whitespace=True,
            split_digits=True,
            hard_vocab_limit=False,
            bos_id=BLANK_ID,
            bos_piece="<blank>",
            pad_id=PAD_ID,
            pad_piece="<pad>",
            eos_id=EOS_ID,
            eos_piece="<eos>",
            unk_id=UNK_ID,
            unk_piece="<unk>",
            user_defined_symbols=ordered_naq_effluxes,
            required_chars=cfg.required_chars,
        )
    finally:
        corpus_path.unlink(missing_ok=True)

    model_path = Path(f"{model_prefix}.model")
    required_mergeable = tuple(
        dict.fromkeys((*cfg.nguni_click_clusters, *cfg.guaranteed_sa_pieces, "▁"))
    )
    protected_exact = set(ordered_naq_effluxes) | set(required_mergeable) | set(cfg.required_chars)
    injected = _ensure_mergeable_pieces(
        model_path=model_path,
        required_mergeable_pieces=required_mergeable,
        protected_exact_pieces=protected_exact,
        target_vocab_size=cfg.vocab_size,
    )

    # Load back and write sherpa-onnx / ORT friendly tokens.txt and vocab.json
    sp = spm.SentencePieceProcessor(model_file=str(model_path))
    vocab_dict = {sp.id_to_piece(i): i for i in range(sp.get_piece_size())}
    tokens_txt = out_dir / "tokens.txt"
    with tokens_txt.open("w", encoding="utf-8") as fh:
        for i in range(sp.get_piece_size()):
            fh.write(f"{sp.id_to_piece(i)} {i}\n")
    (out_dir / "vocab.json").write_text(
        json.dumps(vocab_dict, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    return {
        "model_path": str(model_path),
        "tokens_txt_path": str(tokens_txt),
        "vocab_size": sp.get_piece_size(),
        "blank_id": sp.piece_to_id("<blank>"),
        "pad_id": sp.piece_to_id("<pad>"),
        "eos_id": sp.piece_to_id("<eos>"),
        "unk_id": sp.piece_to_id("<unk>"),
        "num_naq_effluxes": len(ordered_naq_effluxes),
        "injected_mergeable_pieces": injected,
    }


def load_sa_tokenizer(model_path: str | Path) -> spm.SentencePieceProcessor:
    """Load a trained ClickFormer-Mini SentencePiece processor."""
    return spm.SentencePieceProcessor(model_file=str(model_path))


def build_omniasr_warmstart_map(
    sa_tokenizer: spm.SentencePieceProcessor,
    omniasr_vocab: Mapping[str, int],
    *,
    omniasr_blank_id: int = 0,
) -> dict[int, int]:
    """Map new SA 2,048 token IDs -> matching pretrained OmniASR 10,288 CTC row indices.

    Handles OmniASR's `|` vs SentencePiece `▁` word-boundary delimiter translation, `<blank>`
    mapping, exact piece matches, and stripped-`▁` single-character / click fallbacks.
    """
    mapping: dict[int, int] = {BLANK_ID: omniasr_blank_id}

    # Resolve word-boundary delimiter in OmniASR vocab (`|` or `▁` or `" "`)
    omni_space_id: int | None = None
    for candidate in ("|", "▁", " "):
        if candidate in omniasr_vocab:
            omni_space_id = int(omniasr_vocab[candidate])
            break

    for dst_id in range(sa_tokenizer.get_piece_size()):
        if dst_id in (BLANK_ID, PAD_ID, EOS_ID, UNK_ID):
            if dst_id == PAD_ID and "<pad>" in omniasr_vocab:
                mapping[dst_id] = int(omniasr_vocab["<pad>"])
            elif dst_id == EOS_ID and ("</s>" in omniasr_vocab or "<eos>" in omniasr_vocab):
                mapping[dst_id] = int(omniasr_vocab.get("</s>", omniasr_vocab.get("<eos>", 2)))
            elif dst_id == UNK_ID and "<unk>" in omniasr_vocab:
                mapping[dst_id] = int(omniasr_vocab["<unk>"])
            continue

        piece = sa_tokenizer.id_to_piece(dst_id)
        if piece == "▁":
            if omni_space_id is not None:
                mapping[dst_id] = omni_space_id
            continue

        # 1. Exact string match
        if piece in omniasr_vocab:
            mapping[dst_id] = int(omniasr_vocab[piece])
            continue

        # 2. Translate leading `▁` -> `|` (or bare single char/click fallback)
        if piece.startswith("▁"):
            bare = piece[1:]
            pipe_variant = "|" + bare
            if pipe_variant in omniasr_vocab:
                mapping[dst_id] = int(omniasr_vocab[pipe_variant])
                continue
            if bare in omniasr_vocab:
                mapping[dst_id] = int(omniasr_vocab[bare])
                continue

        # 3. Trailing/leading `▁` variant in OmniASR
        sp_variant = "▁" + piece
        if sp_variant in omniasr_vocab:
            mapping[dst_id] = int(omniasr_vocab[sp_variant])
            continue

    return mapping


def apply_ctc_warmstart(
    src_weight: torch.Tensor,
    src_bias: torch.Tensor | None,
    dst_linear: torch.nn.Linear,
    warmstart_map: Mapping[int, int],
) -> int:
    """Copy matched pretrained CTC rows from OmniASR (10,288) into our 2,048 CTC head."""
    copied = 0
    with torch.no_grad():
        for dst_id, src_id in warmstart_map.items():
            if 0 <= dst_id < dst_linear.weight.shape[0] and 0 <= src_id < src_weight.shape[0]:
                dst_linear.weight[dst_id].copy_(src_weight[src_id].to(dst_linear.weight.dtype))
                if src_bias is not None and dst_linear.bias is not None:
                    dst_linear.bias[dst_id].copy_(src_bias[src_id].to(dst_linear.bias.dtype))
                copied += 1
    return copied


def audit_tokenizer(
    sp: spm.SentencePieceProcessor,
    eval_samples_by_lang: Mapping[str, Iterable[str]],
    *,
    cs_stem_probes: Sequence[str] = ("account", "function", "next", "check"),
    norm_config: NormalizationConfig | None = None,
) -> dict[str, object]:
    """Audit 0% OOV, 20 atomic naq effluxes, 18 mergeable Nguni clusters, and intact CS stems."""
    ncfg = norm_config or NormalizationConfig(
        replace_hyphens_with_space=False,
        preserve_intraword_hyphens=True,
        normalize_naq_ascii_clicks=True,
    )
    proto = sp_pb2.ModelProto()
    proto.ParseFromString(sp.serialized_model_proto())
    piece_types = {p.piece: p.type for p in proto.pieces}

    # 1. Verify all 20 naq effluxes are atomic USER_DEFINED pieces
    naq_atomic_ok = True
    naq_failures: list[str] = []
    for efflux in KHOEKHOE_CLICK_EFFLUXES:
        pieces = sp.encode_as_pieces(efflux)
        non_space = [p for p in pieces if p != "▁"]
        if non_space != [efflux] or piece_types.get(efflux) != sp_pb2.ModelProto.SentencePiece.USER_DEFINED:
            naq_atomic_ok = False
            naq_failures.append(f"{efflux}->{pieces}")

    # 2. Verify all 18 Nguni clusters exist as NORMAL (mergeable, NOT USER_DEFINED) pieces
    nguni_mergeable_ok = True
    nguni_failures: list[str] = []
    for cluster in NGUNI_CLICK_CLUSTERS:
        if piece_types.get(cluster) != sp_pb2.ModelProto.SentencePiece.NORMAL:
            nguni_mergeable_ok = False
            nguni_failures.append(f"{cluster} (type={piece_types.get(cluster)})")

    # 3. Verify 0% <unk> across all 13 languages + code-switching probes
    total_tokens = 0
    unk_tokens = 0
    unk_by_lang: dict[str, int] = {}
    for lang, samples in eval_samples_by_lang.items():
        lang_unk = 0
        for text in samples:
            norm = normalize_text(text, lang=lang, config=ncfg)
            ids = sp.encode_as_ids(norm)
            total_tokens += len(ids)
            c = sum(1 for i in ids if i == UNK_ID)
            unk_tokens += c
            lang_unk += c
        unk_by_lang[lang] = lang_unk

    # 4. Verify English/CS stems aren't shattered into 1-char pieces around c/ch/nc/q/x
    cs_segmentations = {word: sp.encode_as_pieces(word) for word in cs_stem_probes}
    cs_not_shattered = all(len(pieces) < len(word) for word, pieces in cs_segmentations.items())

    return {
        "vocab_size": sp.get_piece_size(),
        "special_ids": {
            "blank": sp.piece_to_id("<blank>"),
            "pad": sp.piece_to_id("<pad>"),
            "eos": sp.piece_to_id("<eos>"),
            "unk": sp.piece_to_id("<unk>"),
        },
        "naq_20_efflux_atomic": naq_atomic_ok,
        "naq_failures": naq_failures,
        "nguni_18_clusters_mergeable": nguni_mergeable_ok,
        "nguni_failures": nguni_failures,
        "total_tokens_audited": total_tokens,
        "unk_tokens": unk_tokens,
        "unk_rate": (unk_tokens / total_tokens) if total_tokens else 0.0,
        "unk_by_lang": unk_by_lang,
        "cs_segmentations": cs_segmentations,
        "cs_stems_not_shattered": cs_not_shattered,
    }
