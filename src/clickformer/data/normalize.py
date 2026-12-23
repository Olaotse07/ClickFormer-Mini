"""Deterministic text normalization & orthography hygiene for all 13 Southern African languages.

Preserves 100% evaluation compatibility with `click-asr-omni-300m` (`v1.1`) while adding
ClickFormer-Mini guardrails:
- Unicode NFC applied strictly BEFORE lowercasing (and re-verified after).
- Khoekhoegowab (`naq`) ASCII click lookalike canonicalization (`||`, `|`, `≠`, word-onset `!`
  -> `ǁ`, `ǀ`, `ǂ`, `ǃ`) gated strictly to `naq` transcripts (never converting English/Zulu `!`).
- Full SA + Khoekhoegowab diacritic preservation (`ḓḽṋṱṅšâêîôûäëïöüáéíóúèàìòùāēīōū`).
- Configurable hyphen policy (`replace_hyphens_with_space=True` by default for v1.1/eval parity,
  or `preserve_intraword_hyphens=True` to keep `ngi-late`, `uku-checka`, `i-account`).
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

# Official IPA / Khoekhoegowab Unicode click letters:
#   U+01C0 LATIN LETTER DENTAL CLICK       (ǀ)
#   U+01C1 LATIN LETTER LATERAL CLICK      (ǁ)
#   U+01C2 LATIN LETTER ALVEOLAR CLICK     (ǂ)  [palatal in Khoekhoe orthography]
#   U+01C3 LATIN LETTER RETROFLEX CLICK    (ǃ)  [alveolar in Khoekhoe orthography]
KHOEKHOE_CLICK_CHARS: frozenset[str] = frozenset({"\u01c0", "\u01c1", "\u01c2", "\u01c3"})

# All 20 Khoekhoegowab click effluxes ordered longest-first (for greedy/atomic matching)
KHOEKHOE_CLICK_EFFLUXES: tuple[str, ...] = (
    "\u01c0kh", "\u01c0g", "\u01c0h", "\u01c0n", "\u01c0",
    "\u01c1kh", "\u01c1g", "\u01c1h", "\u01c1n", "\u01c1",
    "\u01c3kh", "\u01c3g", "\u01c3h", "\u01c3n", "\u01c3",
    "\u01c2kh", "\u01c2g", "\u01c2h", "\u01c2n", "\u01c2",
)

# All 18 Latin-script Nguni click clusters (mergeable guaranteed fallback pieces, NEVER user_defined_symbols)
NGUNI_CLICK_CLUSTERS: tuple[str, ...] = (
    "ngc", "ngq", "ngx",
    "ch", "gc", "nc", "kc",
    "qh", "gq", "nq", "kq",
    "xh", "gx", "nx", "kx",
    "c", "q", "x",
)

# Language-critical diacritics across Tshivenda, Sepedi/Sotho, Afrikaans, and Khoekhoegowab
# Explicitly includes Khoekhoegowab nasalized vowels (â, ê, î, ô, û) and Afrikaans accents.
SA_DIACRITIC_CHARS: frozenset[str] = frozenset(
    "ḓḽṋṱṅ"
    "š"
    "áàâäéèêëíìîïóòôöúùûüāēīōū"
)

_BRACKET_CUE_RE = re.compile(r"\[[^\[\]]*\]")
_ANGLE_TAG_RE = re.compile(r"<[^<>]*>")
_WHITESPACE_RE = re.compile(r"\s+")

_APOSTROPHE_MAP = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u02bc": "'",
        "\u0060": "'",
        "\u00b4": "'",
    }
)

_NON_ASCII_DASH_TO_HYPHEN = str.maketrans(
    {
        "\u2010": "-",
        "\u2011": "-",
        "\u2012": "-",
        "\u2013": "-",
        "\u2014": "-",
        "\u2212": "-",
    }
)

_DASH_TO_SPACE_MAP = str.maketrans(
    {
        "\u2010": " ",
        "\u2011": " ",
        "\u2012": " ",
        "\u2013": " ",
        "\u2014": " ",
        "\u2212": " ",
        "-": " ",
    }
)

# Punctuation to strip (explicitly excludes Khoekhoe clicks ǀ ǁ ǃ ǂ, apostrophe ', and hyphen -)
_PUNCT_STRIP_RE = re.compile(r'["“”„‟«»()\{\}.,;:?¡¿…/\\|@#$%^&*_+=~`]+')
_TRAILING_EXCL_RE = re.compile(r"(?<!\S)!+(?!\S)|(?<=\w)!+(?=\s|$)")
_NAQ_LANG_ALIASES: frozenset[str] = frozenset({"naq", "nama", "damara", "khoekhoe", "khoekhoegowab"})


@dataclass(frozen=True)
class NormalizationConfig:
    """Configuration controlling text normalization for training and evaluation."""

    lowercase: bool = True
    strip_bracket_cues: bool = True
    strip_angle_tags: bool = True
    strip_punctuation: bool = True
    replace_hyphens_with_space: bool = True
    preserve_intraword_hyphens: bool = False
    keep_apostrophes: bool = True
    # Canonicalize ASCII Khoekhoegowab click fallbacks (||, |, //, /, ≠, #, word-onset !)
    # strictly when lang is Khoekhoegowab (`naq`).
    normalize_naq_ascii_clicks: bool = True


def strip_non_speech_cues(
    text: str,
    *,
    strip_brackets: bool = True,
    strip_angles: bool = True,
) -> str:
    """Remove bracketed stage/paralinguistic cues like `[sigh]` or `[tongue click]`."""
    cleaned = text
    if strip_brackets:
        cleaned = _BRACKET_CUE_RE.sub(" ", cleaned)
    if strip_angles:
        cleaned = _ANGLE_TAG_RE.sub(" ", cleaned)
    return _WHITESPACE_RE.sub(" ", cleaned).strip()


def normalize_naq_ascii_clicks(text: str) -> str:
    """Convert common ASCII Khoekhoegowab click fallbacks to canonical Unicode click letters.

    Applied strictly on `naq` transcripts (order prevents partial matches):
    - `||`, `//`, `‖` -> `ǁ` (U+01C1 lateral click)
    - `|`, `/`        -> `ǀ` (U+01C0 dental click)
    - `≠`, `#`        -> `ǂ` (U+01C2 palatal click)
    - `!` preceding a word letter/vowel -> `ǃ` (U+01C3 alveolar click)
    """
    out = text.replace("||", "\u01c1").replace("//", "\u01c1").replace("\u2016", "\u01c1")
    out = out.replace("|", "\u01c0").replace("/", "\u01c0")
    out = out.replace("≠", "\u01c2").replace("#", "\u01c2")
    out = re.sub(r"!(?=[A-Za-zÀ-ÖØ-öø-ÿāēīōū])", "\u01c3", out)
    return out


def normalize_text(
    text: str,
    *,
    lang: str | None = None,
    config: NormalizationConfig | None = None,
) -> str:
    """Normalize a transcript deterministically while preserving SA diacritics and clicks."""
    if not text:
        return ""

    cfg = config or NormalizationConfig()

    # 1. Canonical Unicode NFC BEFORE lowercasing
    out = unicodedata.normalize("NFC", text)

    # 2. Strip bracketed non-speech cues and angle tags
    out = strip_non_speech_cues(
        out,
        strip_brackets=cfg.strip_bracket_cues,
        strip_angles=cfg.strip_angle_tags,
    )

    # 3. Normalize typographic apostrophes
    out = out.translate(_APOSTROPHE_MAP)

    # 4. Khoekhoegowab-only ASCII click canonicalization BEFORE punctuation stripping
    is_naq = (lang or "").strip().lower() in _NAQ_LANG_ALIASES
    if is_naq and cfg.normalize_naq_ascii_clicks:
        out = normalize_naq_ascii_clicks(out)

    # 5. Hyphen policy (either space-separated for v1.1/jiwer parity or intra-word preserved)
    if cfg.preserve_intraword_hyphens:
        out = out.translate(_NON_ASCII_DASH_TO_HYPHEN)
        # Keep only hyphens flanked by word characters (e.g. ngi-late, uku-checka, i-account)
        out = re.sub(r"(?<!\w)-+|-(?!\w)", " ", out)
    elif cfg.replace_hyphens_with_space:
        out = out.translate(_DASH_TO_SPACE_MAP)

    # 6. Punctuation stripping (preserving Khoekhoe clicks and optional apostrophes/hyphens)
    if cfg.strip_punctuation:
        if is_naq:
            out = _TRAILING_EXCL_RE.sub(" ", out)
            if not cfg.normalize_naq_ascii_clicks:
                out = re.sub(r'["“”„‟«»()\{\}.,;:?¡¿…\\@$%^&*_+=~`]+', " ", out)
            else:
                out = _PUNCT_STRIP_RE.sub(" ", out)
                out = out.replace("!", " ")
        else:
            out = _PUNCT_STRIP_RE.sub(" ", out)
            out = out.replace("!", " ")

        if not cfg.keep_apostrophes:
            out = out.replace("'", "")
        else:
            out = re.sub(r"(?<!\S)'+(?!\S)", " ", out)
            out = re.sub(r"'{2,}", " ", out)

    # 7. Lowercase AFTER NFC & collapse whitespace (re-NFC for safety)
    if cfg.lowercase:
        out = out.lower()

    out = unicodedata.normalize("NFC", out)
    out = _WHITESPACE_RE.sub(" ", out).strip()
    return out


def is_valid_utterance(
    duration_sec: float,
    normalized_text: str,
    *,
    min_duration_sec: float = 0.5,
    max_duration_sec: float = 18.0,
    min_chars: int = 1,
    min_chars_per_sec: float = 1.5,
    max_chars_per_sec: float = 35.0,
    allow_empty_noise: bool = False,
) -> tuple[bool, str]:
    """Validate audio duration and transcript length/rate (supports empty noise clips when enabled)."""
    if duration_sec < min_duration_sec:
        return False, f"too_short ({duration_sec:.2f}s < {min_duration_sec}s)"
    if duration_sec > max_duration_sec:
        return False, f"too_long ({duration_sec:.2f}s > {max_duration_sec}s)"

    text = normalized_text.strip()
    n_chars = len(text)
    if n_chars == 0:
        if allow_empty_noise:
            return True, "ok_empty_noise"
        return False, "empty_text"
    if n_chars < min_chars:
        return False, "empty_text"

    cps = n_chars / duration_sec
    if cps < min_chars_per_sec:
        return False, f"low_char_rate ({cps:.2f} cps < {min_chars_per_sec})"
    if cps > max_chars_per_sec:
        return False, f"high_char_rate ({cps:.2f} cps > {max_chars_per_sec})"

    return True, "ok"


def find_oov_characters(
    texts: Iterable[str],
    vocab_tokens: set[str] | Iterable[str],
    *,
    word_delimiter_token: str = "▁",
) -> Counter[str]:
    """Count characters in `texts` absent from `vocab_tokens`."""
    vocab = set(vocab_tokens)
    has_space = (" " in vocab) or (word_delimiter_token in vocab) or ("|" in vocab) or ("▁" in vocab)
    oov: Counter[str] = Counter()
    for text in texts:
        for ch in text:
            if ch == " " and has_space:
                continue
            if ch not in vocab:
                oov[ch] += 1
    return oov
