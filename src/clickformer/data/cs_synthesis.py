"""Organic Southern African Code-Switching (CS) Mining & Seam-Free Crossfade CS Synthesis.

Two complementary Apache-2.0-clean mechanisms to train zero-LID mid-sentence code-switching
without ever touching NC/SA benchmarks like `AfriSwitch` during training:
1. `mine_organic_code_switching`: Identifies natural English-in-Bantu switches inside `Swivuriso`
   and other SA Bantu corpora (including intra-word morphological hybrids like `ngi-late`,
   `uku-checka`, `i-account`, `e-bank`), flagging `is_code_switched=True` so Module 3 masks
   monolingual regime supervision (`-100`) and lets the 50 Hz router blend experts freely.
2. `crossfade_stitch_waveforms` & `build_synthetic_cs_manifest`: Pairs clean Bantu phrases with
   SA-English / Afrikaans phrases using matched RMS loudness, `50 ms` raised-cosine crossfading,
   and optional shared post-stitch channel noise/telephony so the encoder learns true linguistic
   switching rather than splice-boundary artifacts.
"""

from __future__ import annotations

import random
import re
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import soundfile as sf

from clickformer.data.augment import ClickFormerAudioAugmenter, resample_audio
from clickformer.data.splits import ManifestRecord

# High-precision South African urban English lexical switch markers (explicitly excludes
# short false-friend tokens like `in`, `is`, `to`, `a`, `na`, `ba`, `ku`, `la`, `ma`, `ka`).
SA_ENGLISH_CS_LEXICON: frozenset[str] = frozenset(
    {
        "account", "actually", "address", "afternoon", "already", "always", "ambulance",
        "amount", "another", "application", "appointment", "august", "available", "balance",
        "bank", "banking", "battery", "because", "before", "between", "billion", "birthday",
        "booking", "branch", "breakfast", "brother", "budget", "building", "business", "button",
        "calendar", "cancel", "card", "cash", "cellphone", "center", "centre", "certificate",
        "change", "charge", "check", "children", "church", "clinic", "coffee", "college",
        "comment", "community", "company", "computer", "confirm", "connect", "contact", "contract",
        "country", "credit", "customer", "data", "december", "deliver", "delivery", "department",
        "deposit", "details", "different", "dinner", "doctor", "document", "download", "driver",
        "electricity", "email", "emergency", "english", "enough", "everything", "ewallet",
        "example", "excuse", "expensive", "facebook", "family", "february", "feeling", "finance",
        "finish", "first", "flight", "folder", "follow", "football", "friday", "friend", "friends",
        "future", "garage", "government", "grocery", "group", "happen", "happening", "happy",
        "health", "holiday", "hospital", "hotel", "house", "hundred", "important", "include",
        "information", "insurance", "internet", "interview", "invoice", "january", "july", "june",
        "kitchen", "language", "laptop", "later", "lawyer", "letter", "library", "licence",
        "license", "listen", "loadshedding", "location", "login", "machine", "manager", "march",
        "market", "marriage", "material", "maybe", "medical", "medicine", "meeting", "member",
        "message", "meter", "million", "minute", "minutes", "mobile", "monday", "money", "month",
        "morning", "mother", "network", "november", "number", "october", "office", "online",
        "order", "package", "paper", "parcel", "parents", "parking", "party", "password", "patient",
        "payment", "people", "percent", "perfect", "person", "pharmacy", "phone", "picture",
        "place", "plastic", "please", "police", "policy", "power", "practice", "present", "price",
        "printer", "private", "problem", "process", "product", "profile", "program", "project",
        "promise", "public", "question", "quickly", "radio", "ready", "really", "reason", "receipt",
        "receive", "record", "reference", "refund", "register", "remember", "remind", "rent",
        "repair", "report", "request", "result", "return", "salary", "saturday", "schedule",
        "school", "screen", "second", "security", "september", "serious", "service", "shopping",
        "signal", "sister", "situation", "social", "software", "something", "sometimes", "sorry",
        "special", "station", "status", "store", "story", "street", "student", "studio", "subject",
        "submit", "sunday", "supermarket", "support", "system", "table", "tablet", "tax", "taxi",
        "teacher", "telephone", "television", "thank", "thanks", "thousand", "thursday", "ticket",
        "tickets", "today", "together", "tomorrow", "tonight", "total", "town", "traffic", "train",
        "transfer", "transport", "travel", "treatment", "trouble", "tuesday", "understand",
        "university", "update", "upload", "urgent", "vacation", "verify", "version", "video",
        "village", "visit", "voucher", "waiting", "wallet", "water", "weather", "website",
        "wedding", "wednesday", "weekend", "welcome", "whatsapp", "window", "winter", "without",
        "working", "yesterday",
    }
)

# Common Nguni/Sotho agglutinative prefixes attached to English stems (`ngi-late`, `uku-checka`, `i-account`)
_BANTU_HYBRID_RE = re.compile(
    r"^(?:ngi|si|ni|ba|ku|uku|ama|izi|imi|ubu|umu|esi|ezi|nge|nga|kwa|ka|le|li|e|i|u|o)-([a-z]{3,})$"
)

NGUNI_LANGS: frozenset[str] = frozenset({"zul", "xho", "ssw", "nbl", "nde"})
SOTHO_VENDA_TSONGA_LANGS: frozenset[str] = frozenset({"nso", "sot", "tsn", "tso", "ven"})
GERMANIC_LANGS: frozenset[str] = frozenset({"afr", "eng"})
KHOE_LANGS: frozenset[str] = frozenset({"naq"})
BANTU_LANGS: frozenset[str] = NGUNI_LANGS | SOTHO_VENDA_TSONGA_LANGS


def detect_english_switches_in_bantu(
    text: str,
    *,
    lexicon: frozenset[str] = SA_ENGLISH_CS_LEXICON,
) -> tuple[list[str], float]:
    """Detect English switch tokens and compute approximate Code-Mixing Index (CMI) in `[0, 50]`."""
    tokens = [tok.strip("'") for tok in text.lower().split() if tok.strip("'")]
    if not tokens:
        return [], 0.0

    switches: list[str] = []
    for tok in tokens:
        if tok in lexicon:
            switches.append(tok)
            continue
        m = _BANTU_HYBRID_RE.match(tok)
        if m is not None:
            stem = m.group(1)
            if stem in lexicon or (stem.endswith("a") and stem[:-1] in lexicon):
                switches.append(tok)

    n = len(tokens)
    k = len(switches)
    if k == 0 or k == n:
        return switches, 0.0
    # Standard Gambäck & Das CMI: 100 * (1 - max(w_i) / N) -> in [0, 50] for 2 languages
    cmi = 100.0 * (1.0 - max(k, n - k) / float(n))
    return switches, round(cmi, 3)


def mine_organic_code_switching(
    records: Sequence[ManifestRecord],
    *,
    min_switch_tokens: int = 1,
    min_cmi: float = 5.0,
) -> tuple[list[ManifestRecord], list[dict[str, object]]]:
    """Flag organic English-in-Bantu CS utterances inside Bantu manifests (`is_code_switched=True`).

    Returns:
        `(updated_records, cs_audit_hits)` where `updated_records` preserves all input records
        with `is_code_switched=True` set on mined utterances, and `cs_audit_hits` lists switch info.
    """
    updated: list[ManifestRecord] = []
    hits: list[dict[str, object]] = []

    for rec in records:
        data = rec.to_dict()
        if rec.lang in BANTU_LANGS and not rec.is_empty_noise:
            switches, cmi = detect_english_switches_in_bantu(rec.text)
            if len(switches) >= min_switch_tokens and cmi >= min_cmi:
                data["is_code_switched"] = True
                hits.append(
                    {
                        "id": rec.id,
                        "lang": rec.lang,
                        "cmi": cmi,
                        "switch_tokens": switches,
                        "text": rec.text,
                    }
                )
        updated.append(ManifestRecord.from_dict(data))

    return updated, hits


def _match_rms(source: np.ndarray, target_rms: float, eps: float = 1e-6) -> np.ndarray:
    rms = float(np.sqrt(np.mean(source * source)))
    if rms < eps:
        return source.copy()
    return np.clip(source * (target_rms / rms), -1.0, 1.0).astype(np.float32)


def crossfade_stitch_waveforms(
    wav_a: np.ndarray,
    wav_b: np.ndarray,
    *,
    sample_rate: int = 16000,
    crossfade_ms: float = 50.0,
    match_loudness: bool = True,
) -> np.ndarray:
    """Seamlessly splice two 1D float32 clips using RMS matching + raised-cosine crossfade."""
    a = np.asarray(wav_a, dtype=np.float32).reshape(-1)
    b = np.asarray(wav_b, dtype=np.float32).reshape(-1)
    if a.size == 0:
        return b.copy()
    if b.size == 0:
        return a.copy()

    if match_loudness:
        rms_a = float(np.sqrt(np.mean(a * a)))
        rms_b = float(np.sqrt(np.mean(b * b)))
        if rms_a > 1e-5 and rms_b > 1e-5:
            target_rms = 0.5 * (rms_a + rms_b)
            a = _match_rms(a, target_rms)
            b = _match_rms(b, target_rms)

    xfade = int(round(sample_rate * crossfade_ms / 1000.0))
    xfade = min(xfade, a.shape[0] // 2, b.shape[0] // 2)
    if xfade <= 1:
        return np.concatenate([a, b], axis=0)

    # Equal-power raised-cosine fade curves
    t = np.linspace(0.0, 0.5 * np.pi, xfade, dtype=np.float32)
    fade_out = np.cos(t)
    fade_in = np.sin(t)
    seam = a[-xfade:] * fade_out + b[:xfade] * fade_in

    stitched = np.concatenate([a[:-xfade], seam, b[xfade:]], axis=0)
    return np.clip(stitched, -1.0, 1.0).astype(np.float32)


def build_synthetic_cs_manifest(
    bantu_records: Sequence[ManifestRecord],
    matrix_or_embedded_records: Sequence[ManifestRecord],
    output_dir: str | Path,
    *,
    num_samples: int = 100,
    max_duration_sec: float = 14.0,
    crossfade_ms: float = 50.0,
    sample_rate: int = 16000,
    shared_channel_augmenter: ClickFormerAudioAugmenter | None = None,
    seed: int = 42,
) -> list[ManifestRecord]:
    """Generate seam-free synthetic CS utterances (Bantu <-> English/Afrikaans) for training ONLY.

    Applies matched loudness + 50 ms raised-cosine crossfade + optional shared post-stitch
    channel augmentation so the encoder never cheats by detecting recording-environment seams.
    All generated records have `is_code_switched=True` (Module 3 masks regime CE to `-100`).
    """
    if not bantu_records or not matrix_or_embedded_records or num_samples <= 0:
        return []

    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    # Group by language for balanced sampling across all Bantu & embedded languages
    bantu_by_lang: dict[str, list[ManifestRecord]] = defaultdict(list)
    for r in bantu_records:
        if not r.is_empty_noise and r.text.strip():
            bantu_by_lang[r.lang].append(r)
    emb_by_lang: dict[str, list[ManifestRecord]] = defaultdict(list)
    for r in matrix_or_embedded_records:
        if not r.is_empty_noise and r.text.strip():
            emb_by_lang[r.lang].append(r)

    b_langs = sorted(bantu_by_lang)
    e_langs = sorted(emb_by_lang)
    if not b_langs or not e_langs:
        return []

    # Full Cartesian product avoids modulo-GCD blind spots (e.g., 10 Bantu x 2 Germanic)
    all_pairs = [(bl, el) for bl in b_langs for el in e_langs if bl != el]
    if not all_pairs:
        return []
    rng.shuffle(all_pairs)

    created: list[ManifestRecord] = []
    attempts = 0
    max_attempts = num_samples * 5

    while len(created) < num_samples and attempts < max_attempts:
        bl, el = all_pairs[attempts % len(all_pairs)]
        attempts += 1
        rec_a = rng.choice(bantu_by_lang[bl])
        rec_b = rng.choice(emb_by_lang[el])

        if rec_a.duration_sec + rec_b.duration_sec > max_duration_sec:
            continue

        # Randomly alternate A -> B and B -> A ordering
        first, second = (rec_a, rec_b) if rng.random() < 0.55 else (rec_b, rec_a)

        wav_1, sr1 = sf.read(first.audio_path, dtype="float32")
        wav_2, sr2 = sf.read(second.audio_path, dtype="float32")
        if wav_1.ndim > 1:
            wav_1 = wav_1.mean(axis=1)
        if wav_2.ndim > 1:
            wav_2 = wav_2.mean(axis=1)
        if sr1 != sample_rate:
            wav_1 = resample_audio(wav_1, sr1, sample_rate)
        if sr2 != sample_rate:
            wav_2 = resample_audio(wav_2, sr2, sample_rate)

        stitched = crossfade_stitch_waveforms(
            wav_1, wav_2, sample_rate=sample_rate, crossfade_ms=crossfade_ms, match_loudness=True
        )
        if shared_channel_augmenter is not None:
            stitched = shared_channel_augmenter(stitched, is_telephony=False)

        dur_sec = float(stitched.shape[0]) / float(sample_rate)
        if dur_sec > max_duration_sec or dur_sec < 1.0:
            continue

        idx = len(created)
        rec_id = f"cs_synth_{first.lang}_{second.lang}_{idx:06d}"
        out_wav = out_root / f"{rec_id}.wav"
        sf.write(str(out_wav), stitched, sample_rate)

        created.append(
            ManifestRecord(
                id=rec_id,
                audio_path=str(out_wav),
                text=f"{first.text.strip()} {second.text.strip()}",
                raw_text=f"{first.raw_text.strip()} {second.raw_text.strip()}",
                lang=first.lang,
                speaker_id=f"cs_synth:{first.speaker_id}+{second.speaker_id}",
                dataset="cs_synthetic",
                split="train",
                duration_sec=round(dur_sec, 4),
                sample_rate=sample_rate,
                is_telephony=False,
                sub_split=f"{first.lang}_{second.lang}",
                is_code_switched=True,
            )
        )

    return created


def _load_mono_16k(path: str, sample_rate: int = 16000) -> np.ndarray:
    wav, sr = sf.read(path, dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != sample_rate:
        wav = resample_audio(wav, sr, sample_rate)
    return wav


def build_any_pair_cs_manifest(
    train_records: Sequence[ManifestRecord],
    output_dir: str | Path,
    *,
    num_samples: int = 100,
    max_duration_sec: float = 14.0,
    crossfade_ms: float = 50.0,
    triple_switch_prob: float = 0.30,
    sample_rate: int = 16000,
    shared_channel_augmenter: ClickFormerAudioAugmenter | None = None,
    seed: int = 42,
) -> list[ManifestRecord]:
    """Generate balanced ANY-PAIR Southern African CS utterances across all 13 languages.

    Explicitly covers every real-world SA switching pattern in BOTH directions (plus `A -> B -> A`
    mid-sentence return switches when duration fits `<= max_duration_sec`):
      - ~45% Bantu (all 10 Nguni + Sotho/Venda/Tsonga) <-> Germanic (`eng`, `afr`)
      - ~25% Nguni (`zul, xho, ssw, nbl, nde`) <-> Sotho/Venda/Tsonga (`nso, sot, tsn, tso, ven`)
      - ~15% Afrikaans (`afr`) <-> English (`eng`)
      - ~15% Khoekhoegowab (`naq`) <-> any + intra-family switches (e.g. `zul <-> xho`, `sot <-> tsn`)

    Every generated record is tagged `is_code_switched=True` so Module 3's 50 Hz Soft-MoE masks
    monolingual regime supervision (`-100`) and learns fluid frame-level transitions across any pair!
    """
    if not train_records or num_samples <= 0:
        return []

    by_lang: dict[str, list[ManifestRecord]] = defaultdict(list)
    for rec in train_records:
        if rec.split == "train" and not rec.is_empty_noise and not rec.is_code_switched and rec.text.strip():
            by_lang[rec.lang].append(rec)

    avail = sorted(by_lang)
    if len(avail) < 2:
        return []

    # Build stratified directional pair buckets covering ALL available pairs
    bantu_x_germ: list[tuple[str, str]] = []
    nguni_x_sotho: list[tuple[str, str]] = []
    germ_pair: list[tuple[str, str]] = []
    other_pairs: list[tuple[str, str]] = []

    for la in avail:
        for lb in avail:
            if la == lb:
                continue
            pair = (la, lb)
            if (la in BANTU_LANGS and lb in GERMANIC_LANGS) or (la in GERMANIC_LANGS and lb in BANTU_LANGS):
                bantu_x_germ.append(pair)
            elif (la in NGUNI_LANGS and lb in SOTHO_VENDA_TSONGA_LANGS) or (
                la in SOTHO_VENDA_TSONGA_LANGS and lb in NGUNI_LANGS
            ):
                nguni_x_sotho.append(pair)
            elif la in GERMANIC_LANGS and lb in GERMANIC_LANGS:
                germ_pair.append(pair)
            else:
                other_pairs.append(pair)

    raw_buckets: list[tuple[float, list[tuple[str, str]]]] = [
        (0.45, bantu_x_germ),
        (0.25, nguni_x_sotho),
        (0.15, germ_pair),
        (0.15, other_pairs),
    ]
    active_buckets = [(w, pairs) for w, pairs in raw_buckets if pairs]
    if not active_buckets:
        return []

    rng = random.Random(seed)
    bucket_weights = [w for w, _ in active_buckets]
    bucket_lists = [list(pairs) for _, pairs in active_buckets]
    for blist in bucket_lists:
        rng.shuffle(blist)
    bucket_cursors = [0] * len(bucket_lists)

    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    created: list[ManifestRecord] = []
    attempts = 0
    max_attempts = num_samples * 6

    while len(created) < num_samples and attempts < max_attempts:
        attempts += 1
        b_idx = rng.choices(range(len(bucket_lists)), weights=bucket_weights, k=1)[0]
        pairs_pool = bucket_lists[b_idx]
        la, lb = pairs_pool[bucket_cursors[b_idx] % len(pairs_pool)]
        bucket_cursors[b_idx] += 1

        rec_a = rng.choice(by_lang[la])
        rec_b = rng.choice(by_lang[lb])

        # Optional 3-segment matrix-return switch (`A -> B -> A`, e.g., Zulu -> English -> Zulu)
        chain: list[ManifestRecord] = [rec_a, rec_b]
        if rng.random() < triple_switch_prob and len(by_lang[la]) >= 1:
            rec_c = rng.choice(by_lang[la])
            if rec_a.duration_sec + rec_b.duration_sec + rec_c.duration_sec <= max_duration_sec:
                chain.append(rec_c)

        if sum(r.duration_sec for r in chain) > max_duration_sec:
            continue

        stitched = _load_mono_16k(chain[0].audio_path, sample_rate)
        for nxt in chain[1:]:
            nxt_wav = _load_mono_16k(nxt.audio_path, sample_rate)
            stitched = crossfade_stitch_waveforms(
                stitched, nxt_wav, sample_rate=sample_rate, crossfade_ms=crossfade_ms, match_loudness=True
            )

        if shared_channel_augmenter is not None:
            stitched = shared_channel_augmenter(stitched, is_telephony=False)

        dur_sec = float(stitched.shape[0]) / float(sample_rate)
        if dur_sec > max_duration_sec or dur_sec < 1.0:
            continue

        idx = len(created)
        lang_tag = "_".join(r.lang for r in chain)
        rec_id = f"cs_any_{lang_tag}_{idx:06d}"
        out_wav = out_root / f"{rec_id}.wav"
        sf.write(str(out_wav), stitched, sample_rate)

        created.append(
            ManifestRecord(
                id=rec_id,
                audio_path=str(out_wav),
                text=" ".join(r.text.strip() for r in chain),
                raw_text=" ".join(r.raw_text.strip() for r in chain),
                lang=chain[0].lang,
                speaker_id="cs_synth:" + "+".join(r.speaker_id for r in chain),
                dataset="cs_synthetic",
                split="train",
                duration_sec=round(dur_sec, 4),
                sample_rate=sample_rate,
                is_telephony=False,
                sub_split=lang_tag,
                is_code_switched=True,
            )
        )

    return created


# SWITCH-CORE Pillar 4: SA Matrix-Language-Frame (MLF) Intra-Word & Clause CS Text Synthesis
# Grounded in Script-Anchored Loanword Injection (`arXiv:2611.15691`, Nov 2026) and SECT
# (`arXiv:2509.24310`, IEEE TASLP 2026). Synthesizes realistic SA urban intra-word switches
# (`ngi-check-ile`, `ngicheckile`, `i-account`, `uku-confirm-a`, `ke tlo checka`, `gecall`)
# strictly from Apache-2.0 monolingual manifests so Step 3 Fisher-anchored Predictor adaptation
# learns intra-word transitions that audio splicing alone can never create!
_NGUNI_VERB_FRAMES: tuple[tuple[str, str], ...] = (
    ("ngi", "ile"),
    ("si", "ile"),
    ("ba", "ile"),
    ("ndi", "ile"),
    ("uku", "a"),
    ("ngizo", "a"),
    ("sizo", "a"),
    ("bazo", "a"),
    ("ngiya", "a"),
    ("siya", "a"),
    ("angika", "i"),
)
_NGUNI_NOUN_PREFIXES: tuple[str, ...] = (
    "i", "ama", "e", "nge", "kwi", "kuma", "ne", "ye",
)
_SOTHO_VERB_FRAMES: tuple[tuple[str, str], ...] = (
    ("ke tlo ", "a"),
    ("o ka ", "a"),
    ("re tshwanetse go ", "a"),
    ("ba ile ba ", "a"),
    ("ke batla go ", "a"),
    ("re tla ", "a"),
)
_SOTHO_NOUN_PREPS: tuple[str, ...] = ("mo ", "ka ", "ko ", "tsa ", "ya ")
_AFR_URBAN_FRAMES: tuple[tuple[str, str], ...] = (
    ("ek gaan net die ", " check"),
    ("ons moet die ", " confirm"),
    ("kan jy asseblief my ", " update"),
    ("hy het my ", " gestuur"),
    ("sy het gou die ", " ge"),
)
_MLF_VERB_STEMS: tuple[str, ...] = (
    "check", "confirm", "cancel", "submit", "register", "deliver", "verify", "reset",
    "update", "upload", "download", "transfer", "deposit", "refund", "book", "call",
    "text", "whatsapp", "email", "pay", "login", "connect", "fix", "finish", "start",
    "apply", "approve", "collect", "order", "print", "record", "remind", "report",
    "return", "save", "send", "share", "sign", "track", "wait",
)
_MLF_NOUN_STEMS: tuple[str, ...] = (
    "account", "balance", "bank", "branch", "card", "cash", "clinic", "contract",
    "data", "delivery", "details", "doctor", "document", "email", "ewallet", "hospital",
    "insurance", "invoice", "laptop", "license", "loadshedding", "manager", "meeting",
    "message", "meter", "network", "number", "office", "order", "parcel", "password",
    "patient", "payment", "phone", "policy", "price", "receipt", "reference", "refund",
    "rent", "salary", "schedule", "school", "signal", "statement", "status", "system",
    "taxi", "ticket", "transfer", "voucher", "wallet", "whatsapp", "wifi",
)


def _synthesize_mlf_hybrid_token(rng: random.Random, family: str, extra_stems: Sequence[str]) -> str:
    """Create one linguistically grounded SA Matrix-Language-Frame (MLF) intra-word switch."""
    if family == "nguni":
        if rng.random() < 0.55:
            pre, suf = rng.choice(_NGUNI_VERB_FRAMES)
            stem = rng.choice(_MLF_VERB_STEMS)
            # Emit both hyphenated (`ngi-check-ile`) & conjunctive (`ngicheckile`) orthographic forms
            if rng.random() < 0.5:
                return f"{pre}-{stem}-{suf}"
            return f"{pre}{stem}{suf}"
        pre = rng.choice(_NGUNI_NOUN_PREFIXES)
        stem = rng.choice(extra_stems) if (extra_stems and rng.random() < 0.35) else rng.choice(_MLF_NOUN_STEMS)
        loc_suf = "ini" if (pre == "e" and rng.random() < 0.45) else ""
        if rng.random() < 0.55:
            return f"{pre}-{stem}" + (f"-{loc_suf}" if loc_suf else "")
        return f"{pre}{stem}{loc_suf}"

    if family == "sotho_vt":
        if rng.random() < 0.60:
            pre, suf = rng.choice(_SOTHO_VERB_FRAMES)
            stem = rng.choice(_MLF_VERB_STEMS)
            return f"{pre}{stem}{suf}" if rng.random() < 0.65 else f"{pre}{stem}"
        prep = rng.choice(_SOTHO_NOUN_PREPS)
        stem = rng.choice(extra_stems) if (extra_stems and rng.random() < 0.35) else rng.choice(_MLF_NOUN_STEMS)
        return f"{prep}{stem}eng" if (prep == "mo " and rng.random() < 0.4) else f"{prep}{stem}"

    # Afrikaans <-> English urban verb/noun blending
    pre, suf = rng.choice(_AFR_URBAN_FRAMES)
    if suf.endswith(" ge"):
        return f"{pre}{rng.choice(_MLF_NOUN_STEMS)} ge{rng.choice(_MLF_VERB_STEMS)}"
    return f"{pre}{rng.choice(_MLF_NOUN_STEMS)}{suf}"


def generate_sa_mlf_cs_text_corpus(
    train_records: Sequence[ManifestRecord],
    output_path: str | Path,
    *,
    num_lines: int = 20000,
    seed: int = 42,
) -> dict[str, int]:
    """Generate SWITCH-CORE Step 3 text adaptation corpus strictly from Apache-2.0 train manifests.

    Composition:
      - 40% SA Matrix-Language-Frame (MLF) intra-word & morphosyntactic hybrids embedded inside
        real Bantu/Afrikaans sentences (`ngi-check-ile`, `i-account`, `ke tlo checka`, `geconfirm`)
      - 40% Stratified ANY-PAIR clause-level CS across ALL available pairs (including `A -> B -> A`)
      - 20% Monolingual anchor replay across all 13 languages
    """
    by_lang: dict[str, list[str]] = defaultdict(list)
    for rec in train_records:
        if rec.split == "train" and not rec.is_empty_noise and rec.text.strip():
            by_lang[rec.lang].append(rec.text.strip())

    avail = sorted(by_lang)
    if not avail:
        return {"total_lines": 0, "mlf_hybrids": 0, "any_pair_clauses": 0, "monolingual_replay": 0}

    # Mine domain stems (4+ alpha chars) from English & Afrikaans train transcripts
    extra_stems_set: set[str] = set()
    for glang in ("eng", "afr"):
        for txt in by_lang.get(glang, [])[:2000]:
            for w in txt.split():
                if w.isalpha() and 4 <= len(w) <= 12:
                    extra_stems_set.add(w)
    extra_stems = sorted(extra_stems_set)

    # Stratified directional pairs for clause-level any-pair CS
    bantu_x_germ = [
        (a, b)
        for a in avail
        for b in avail
        if a != b and ((a in BANTU_LANGS and b in GERMANIC_LANGS) or (a in GERMANIC_LANGS and b in BANTU_LANGS))
    ]
    nguni_x_sotho = [
        (a, b)
        for a in avail
        for b in avail
        if a != b
        and (
            (a in NGUNI_LANGS and b in SOTHO_VENDA_TSONGA_LANGS)
            or (a in SOTHO_VENDA_TSONGA_LANGS and b in NGUNI_LANGS)
        )
    ]
    germ_pairs = [(a, b) for a in avail for b in avail if a != b and a in GERMANIC_LANGS and b in GERMANIC_LANGS]
    other_pairs = [
        (a, b)
        for a in avail
        for b in avail
        if a != b and (a, b) not in bantu_x_germ and (a, b) not in nguni_x_sotho and (a, b) not in germ_pairs
    ]
    buckets = [(w, p) for w, p in ((0.45, bantu_x_germ), (0.25, nguni_x_sotho), (0.15, germ_pairs), (0.15, other_pairs)) if p]

    rng = random.Random(seed)
    n_mlf = int(round(num_lines * 0.40))
    n_clause = int(round(num_lines * 0.40)) if buckets else 0
    n_mono = max(0, num_lines - n_mlf - n_clause)

    lines: list[str] = []

    # 1. SA Matrix-Language-Frame (MLF) intra-word hybrids spliced into natural matrix clauses
    nguni_avail = [lang for lang in avail if lang in NGUNI_LANGS]
    sotho_avail = [lang for lang in avail if lang in SOTHO_VENDA_TSONGA_LANGS]
    afr_avail = [lang for lang in avail if lang == "afr"]
    mlf_families = [
        fam
        for fam, pool in (("nguni", nguni_avail), ("sotho_vt", sotho_avail), ("afr", afr_avail))
        if pool
    ] or ["nguni"]

    for _ in range(n_mlf):
        fam = rng.choice(mlf_families)
        hybrid = _synthesize_mlf_hybrid_token(rng, fam, extra_stems)
        pool = nguni_avail if fam == "nguni" else (sotho_avail if fam == "sotho_vt" else afr_avail)
        if pool:
            base_sent = rng.choice(by_lang[rng.choice(pool)])
            words = base_sent.split()
            if len(words) >= 2:
                pos = rng.randint(1, len(words) - 1)
                line = " ".join([*words[:pos], hybrid, *words[pos:]])
            else:
                line = f"{base_sent} {hybrid}"
        else:
            line = hybrid
        lines.append(line.strip())

    # 2. Stratified ANY-PAIR clause-level CS across all 156 ordered pairs (with 35% A -> B -> A)
    bucket_weights = [w for w, _ in buckets]
    bucket_pools = [p for _, p in buckets]
    for _ in range(n_clause):
        b_idx = rng.choices(range(len(bucket_pools)), weights=bucket_weights, k=1)[0]
        la, lb = rng.choice(bucket_pools[b_idx])
        wa = rng.choice(by_lang[la]).split()
        wb = rng.choice(by_lang[lb]).split()
        span_a = wa[: rng.randint(1, max(1, min(6, len(wa))))]
        span_b = wb[: rng.randint(1, max(1, min(6, len(wb))))]
        if rng.random() < 0.35:
            wc = rng.choice(by_lang[la]).split()
            span_c = wc[: rng.randint(1, max(1, min(5, len(wc))))]
            lines.append(" ".join([*span_a, *span_b, *span_c]))
        else:
            lines.append(" ".join([*span_a, *span_b]))

    # 3. Balanced monolingual replay across all available languages
    for i in range(n_mono):
        lang = avail[i % len(avail)]
        lines.append(rng.choice(by_lang[lang]))

    rng.shuffle(lines)
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {
        "total_lines": len(lines),
        "mlf_hybrids": n_mlf,
        "any_pair_clauses": n_clause,
        "monolingual_replay": n_mono,
    }
