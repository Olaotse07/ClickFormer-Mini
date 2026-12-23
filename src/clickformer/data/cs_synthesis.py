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

BANTU_LANGS: frozenset[str] = frozenset(
    {"zul", "xho", "ssw", "nbl", "nde", "nso", "sot", "tsn", "tso", "ven"}
)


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

    created: list[ManifestRecord] = []
    attempts = 0
    max_attempts = num_samples * 5

    while len(created) < num_samples and attempts < max_attempts:
        attempts += 1
        bl = b_langs[attempts % len(b_langs)]
        el = e_langs[attempts % len(e_langs)]
        rec_a = rng.choice(bantu_by_lang[bl])
        rec_b = rng.choice(emb_by_lang[el])

        if rec_a.duration_sec + rec_b.duration_sec > max_duration_sec:
            continue

        # Randomly alternate Bantu -> Eng/Afr and Eng/Afr -> Bantu ordering
        first, second = (rec_a, rec_b) if rng.random() < 0.65 else (rec_b, rec_a)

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
                lang=bl,  # Track primary Bantu matrix language for manifest stats; regime_id=-100!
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
