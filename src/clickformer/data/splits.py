"""Strictly speaker-disjoint dataset splitting, manifest I/O, same-speaker concatenation, and balancing.

Data-hygiene guarantees enforced across ClickFormer-Mini:
1. Zero `speaker_id` leakage across `train` / `dev` / `test`:
   - Collapses `nchlt`, `nchlt_aux1`, `nchlt_aux2` into `nchlt:<lang>:<id>`.
   - Collapses `basis` scripted (`119.62h`) and conversational (`181.08h`) into the shared
     `basis:<id>` namespace so pseudo-labeled conversation speakers can NEVER overlap the
     `n=3,482` test set.
2. Tracks all 13 canonical Southern African ISO 639-3 languages (`nbl` != `nde`), plus
   `f0_path`, `is_code_switched`, `is_empty_noise`, `is_pseudo_labeled`, and per-sample `weight`.
3. Provides `concatenate_same_speaker_utterances` to merge short fragments (e.g., 2-3 s NCHLT
   `afr` prompts) into natural `<= 12 s` multi-clause sentences with zero speaker mixing.
4. Deterministic JSONL I/O and temperature-balanced multilingual sampling weights (`p_i ∝ h_i^alpha`).
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import soundfile as sf

from clickformer import canonicalize_lang, lang_to_id, lang_to_regime_id


class SpeakerLeakageError(ValueError):
    """Raised when one or more speaker IDs appear in multiple dataset splits."""


@dataclass
class ManifestRecord:
    """Single utterance entry in a deterministic ClickFormer-Mini JSONL manifest."""

    id: str
    audio_path: str
    text: str
    raw_text: str
    lang: str  # Canonical ISO 639-3 (zul, xho, ssw, nde, nbl, nso, sot, tsn, tso, ven, naq, afr, eng)
    speaker_id: str
    dataset: str  # e.g. basis_click_speech, nchlt, swivuriso, lwazi, fleurs, afriswitch
    split: str  # train | dev | test
    duration_sec: float
    sample_rate: int = 16000
    is_telephony: bool = False
    sub_split: str = ""
    f0_path: str = ""
    is_code_switched: bool = False
    is_empty_noise: bool = False
    is_pseudo_labeled: bool = False
    weight: float = 1.0

    @property
    def regime_id(self) -> int:
        """Module 3 Soft-MoE regime label (`0..3`), or `-100` for code-switched / empty noise clips."""
        if self.is_code_switched or self.is_empty_noise:
            return lang_to_regime_id(None, is_code_switched=True)
        return lang_to_regime_id(self.lang, is_code_switched=False)

    @property
    def lang_id(self) -> int:
        """SWITCH-CORE 13-language `Frame-LAL` label (`0..12`), or `-100` for CS / empty noise."""
        if self.is_code_switched or self.is_empty_noise:
            return lang_to_id(None, is_code_switched=True)
        return lang_to_id(self.lang, is_code_switched=False)

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> ManifestRecord:
        return cls(
            id=str(data["id"]),
            audio_path=str(data["audio_path"]),
            text=str(data["text"]),
            raw_text=str(data.get("raw_text", data["text"])),
            lang=canonicalize_lang(str(data["lang"])),
            speaker_id=str(data["speaker_id"]),
            dataset=str(data["dataset"]),
            split=str(data["split"]),
            duration_sec=float(data["duration_sec"]),
            sample_rate=int(data.get("sample_rate", 16000)),
            is_telephony=bool(data.get("is_telephony", False)),
            sub_split=str(data.get("sub_split", "")),
            f0_path=str(data.get("f0_path", "")),
            is_code_switched=bool(data.get("is_code_switched", False)),
            is_empty_noise=bool(data.get("is_empty_noise", False)),
            is_pseudo_labeled=bool(data.get("is_pseudo_labeled", False)),
            weight=float(data.get("weight", 1.0)),
        )


def write_manifest(records: Iterable[ManifestRecord], path: str | Path) -> int:
    """Write `ManifestRecord` items to a JSONL file. Returns count written."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with out_path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec.to_dict(), ensure_ascii=False) + "\n")
            count += 1
    return count


def read_manifest(path: str | Path) -> list[ManifestRecord]:
    """Read a JSONL manifest into a list of `ManifestRecord` objects."""
    in_path = Path(path)
    records: list[ManifestRecord] = []
    with in_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            records.append(ManifestRecord.from_dict(json.loads(line)))
    return records


def canonicalize_speaker_id(
    dataset: str,
    raw_speaker_id: str,
    *,
    lang: str | None = None,
    strip_nchlt_aux_prefix: bool = True,
) -> str:
    """Build a canonical speaker key collapsing cross-subset aliases to prevent split leakage.

    - `nchlt` / `nchlt_aux1` / `nchlt_aux2` -> `nchlt:<lang>:<id>`
    - `basis` / `basis_click_speech` / `basis_scripted` / `basis_conversation` -> `basis:<id>`
    - `swivuriso` / `za_african_next_voices` / `anv` -> `swivuriso:<lang>:<id>`
    """
    ds = dataset.strip().lower()
    spk = str(raw_speaker_id).strip()
    if not spk:
        raise ValueError(f"Empty speaker_id encountered for dataset={dataset!r}")

    lowered = spk.lower()
    if strip_nchlt_aux_prefix and ds.startswith("nchlt"):
        for prefix in ("nchlt_aux1_", "nchlt_aux2_", "aux1_", "aux2_", "nchlt_"):
            if lowered.startswith(prefix):
                spk = spk[len(prefix) :]
                break
        if lang:
            return f"nchlt:{canonicalize_lang(lang)}:{spk}"
        return f"nchlt:{spk}"

    if ds.startswith("basis"):
        for prefix in ("basis_conversation_", "basis_scripted_", "conversation_", "scripted_", "conv_", "basis_"):
            if lowered.startswith(prefix):
                spk = spk[len(prefix) :]
                break
        return f"basis:{spk}"

    if ds in {"swivuriso", "za_african_next_voices", "za-african-next-voices", "anv"}:
        if lang:
            return f"swivuriso:{canonicalize_lang(lang)}:{spk}"
        return f"swivuriso:{spk}"

    return f"{ds}:{spk}"


def deduplicate_records(
    records: Sequence[ManifestRecord],
    *,
    by_audio_and_text: bool = True,
) -> list[ManifestRecord]:
    """Deterministically remove duplicate utterances while preserving first occurrence."""
    seen: set[str] = set()
    unique: list[ManifestRecord] = []
    for rec in records:
        if by_audio_and_text and not rec.is_empty_noise:
            key_str = f"{rec.speaker_id}|{rec.lang}|{rec.text}|{rec.duration_sec:.2f}"
        else:
            key_str = f"{rec.dataset}|{rec.id}|{rec.audio_path}"
        digest = hashlib.sha1(key_str.encode("utf-8")).hexdigest()
        if digest in seen:
            continue
        seen.add(digest)
        unique.append(rec)
    return unique


def assign_speaker_disjoint_splits(
    records: Sequence[ManifestRecord],
    *,
    train_ratio: float = 0.85,
    dev_ratio: float = 0.05,
    test_ratio: float = 0.10,
    seed: int = 42,
    stratify_by_lang: bool = True,
) -> tuple[list[ManifestRecord], list[ManifestRecord], list[ManifestRecord]]:
    """Partition records into strictly speaker-disjoint train/dev/test splits."""
    total_ratio = train_ratio + dev_ratio + test_ratio
    if abs(total_ratio - 1.0) > 1e-6:
        raise ValueError(
            f"Split ratios must sum to 1.0, got {train_ratio}+{dev_ratio}+{test_ratio}={total_ratio}"
        )
    if any(r < 0 for r in (train_ratio, dev_ratio, test_ratio)):
        raise ValueError("Split ratios must be non-negative.")

    if not records:
        return [], [], []

    speaker_records: dict[str, list[ManifestRecord]] = defaultdict(list)
    for rec in records:
        speaker_records[rec.speaker_id].append(rec)

    strata_speakers: dict[str, list[tuple[str, float]]] = defaultdict(list)
    for spk, recs in speaker_records.items():
        total_dur = sum(r.duration_sec for r in recs)
        if stratify_by_lang:
            lang_durs: dict[str, float] = defaultdict(float)
            for r in recs:
                lang_durs[r.lang] += r.duration_sec
            primary_stratum = max(lang_durs.items(), key=lambda kv: (kv[1], kv[0]))[0]
        else:
            primary_stratum = "all"
        strata_speakers[primary_stratum].append((spk, total_dur))

    rng = random.Random(seed)
    target_ratios = {"train": train_ratio, "dev": dev_ratio, "test": test_ratio}
    active_splits = [s for s, r in target_ratios.items() if r > 0]

    speaker_to_split: dict[str, str] = {}
    for stratum in sorted(strata_speakers):
        spk_list = list(strata_speakers[stratum])
        rng.shuffle(spk_list)
        spk_list.sort(key=lambda item: item[1], reverse=True)

        stratum_total_dur = sum(d for _, d in spk_list) or 1.0
        target_dur = {s: stratum_total_dur * target_ratios[s] for s in active_splits}
        current_dur = {s: 0.0 for s in active_splits}
        current_cnt = {s: 0 for s in active_splits}

        for spk, dur in spk_list:
            empty_splits = [s for s in active_splits if current_cnt[s] == 0]
            if len(spk_list) >= len(active_splits) and empty_splits:
                if "train" in empty_splits:
                    chosen = "train"
                else:
                    chosen = max(
                        empty_splits,
                        key=lambda s: (target_dur[s] - current_dur[s]) / max(target_dur[s], 1e-9),
                    )
            else:
                chosen = max(
                    active_splits,
                    key=lambda s: (target_dur[s] - current_dur[s]) / max(target_dur[s], 1e-9),
                )

            speaker_to_split[spk] = chosen
            current_dur[chosen] += dur
            current_cnt[chosen] += 1

    train_out: list[ManifestRecord] = []
    dev_out: list[ManifestRecord] = []
    test_out: list[ManifestRecord] = []

    for rec in records:
        assigned = speaker_to_split[rec.speaker_id]
        data = rec.to_dict()
        data["split"] = assigned
        updated = ManifestRecord.from_dict(data)
        if assigned == "train":
            train_out.append(updated)
        elif assigned == "dev":
            dev_out.append(updated)
        else:
            test_out.append(updated)

    verify_zero_speaker_leakage(train_out, dev_out, test_out)
    return train_out, dev_out, test_out


def verify_zero_speaker_leakage(
    train_records: Sequence[ManifestRecord],
    dev_records: Sequence[ManifestRecord],
    test_records: Sequence[ManifestRecord],
) -> None:
    """Assert that zero `speaker_id`s appear in more than one split."""
    train_spks = {r.speaker_id for r in train_records if not r.is_empty_noise}
    dev_spks = {r.speaker_id for r in dev_records if not r.is_empty_noise}
    test_spks = {r.speaker_id for r in test_records if not r.is_empty_noise}

    overlaps = {
        "train∩dev": sorted(train_spks & dev_spks),
        "train∩test": sorted(train_spks & test_spks),
        "dev∩test": sorted(dev_spks & test_spks),
    }
    found = {k: v for k, v in overlaps.items() if v}
    if found:
        details = "; ".join(f"{k}: {len(v)} speakers (e.g. {v[:5]})" for k, v in found.items())
        raise SpeakerLeakageError(f"Speaker leakage detected across splits! {details}")


def cap_hours_per_language(
    records: Sequence[ManifestRecord],
    max_hours_per_lang: float,
    *,
    seed: int = 42,
) -> list[ManifestRecord]:
    """Deterministically cap training duration per language while preserving speaker diversity."""
    if max_hours_per_lang <= 0:
        return []

    max_sec = max_hours_per_lang * 3600.0
    rng = random.Random(seed)

    by_lang: dict[str, list[ManifestRecord]] = defaultdict(list)
    for rec in records:
        by_lang[rec.lang].append(rec)

    selected: list[ManifestRecord] = []
    for lang in sorted(by_lang):
        by_spk: dict[str, list[ManifestRecord]] = defaultdict(list)
        for rec in by_lang[lang]:
            by_spk[rec.speaker_id].append(rec)

        speakers = sorted(by_spk.keys())
        rng.shuffle(speakers)
        for spk in speakers:
            rng.shuffle(by_spk[spk])

        lang_sec = 0.0
        idx = 0
        while lang_sec < max_sec:
            progressed = False
            for spk in speakers:
                spk_recs = by_spk[spk]
                if idx < len(spk_recs):
                    rec = spk_recs[idx]
                    if lang_sec + rec.duration_sec <= max_sec or lang_sec == 0.0:
                        selected.append(rec)
                        lang_sec += rec.duration_sec
                    progressed = True
                    if lang_sec >= max_sec:
                        break
            if not progressed:
                break
            idx += 1

    return selected


def concatenate_same_speaker_utterances(
    records: Sequence[ManifestRecord],
    output_dir: str | Path,
    *,
    target_max_sec: float = 12.0,
    min_utterances_per_group: int = 2,
    pause_sec_range: tuple[float, float] = (0.15, 0.35),
    sample_rate: int = 16000,
    seed: int = 42,
) -> list[ManifestRecord]:
    """Stitch short same-speaker utterances (e.g. NCHLT `afr` 2-3 s prompts) into <=12 s sentences.

    Strictly preserves `speaker_id`, `lang`, `split`, and `is_telephony` boundaries so zero
    speaker leakage or acoustic-channel jumps are ever introduced.
    """
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    groups: dict[tuple[str, str, str, str, bool], list[ManifestRecord]] = defaultdict(list)
    for rec in records:
        if rec.is_empty_noise or not rec.text.strip():
            continue
        key = (rec.speaker_id, rec.lang, rec.dataset, rec.split, rec.is_telephony)
        groups[key].append(rec)

    def _flush(
        items: list[ManifestRecord],
        idx: int,
        *,
        spk: str,
        lang: str,
        ds: str,
        split: str,
        is_tel: bool,
    ) -> None:
        if len(items) < min_utterances_per_group:
            return
        wav_parts: list[np.ndarray] = []
        texts: list[str] = []
        raw_texts: list[str] = []
        for j, item in enumerate(items):
            audio, sr = sf.read(item.audio_path, dtype="float32")
            if audio.ndim > 1:
                audio = audio.mean(axis=1)
            if sr != sample_rate:
                raise ValueError(
                    f"Expected {sample_rate} Hz audio for concatenation, got {sr} Hz ({item.audio_path})."
                )
            if j > 0:
                pause_s = rng.uniform(pause_sec_range[0], pause_sec_range[1])
                wav_parts.append(np.zeros(int(pause_s * sample_rate), dtype=np.float32))
            wav_parts.append(audio)
            texts.append(item.text.strip())
            raw_texts.append(item.raw_text.strip())

        merged_wav = np.concatenate(wav_parts, axis=0)
        dur_sec = float(merged_wav.shape[0]) / float(sample_rate)
        safe_spk = spk.replace(":", "_").replace("/", "_")
        rec_id = f"{ds}_concat_{lang}_{safe_spk}_{idx:04d}"
        out_wav = out_root / f"{rec_id}.wav"
        sf.write(str(out_wav), merged_wav, sample_rate)
        stitched.append(
            ManifestRecord(
                id=rec_id,
                audio_path=str(out_wav),
                text=" ".join(texts),
                raw_text=" ".join(raw_texts),
                lang=lang,
                speaker_id=spk,
                dataset=f"{ds}_concat",
                split=split,
                duration_sec=round(dur_sec, 4),
                sample_rate=sample_rate,
                is_telephony=is_tel,
                sub_split="same_speaker_concat",
                is_code_switched=any(i.is_code_switched for i in items),
            )
        )

    stitched: list[ManifestRecord] = []
    for (spk, lang, ds, split, is_tel), group_recs in sorted(groups.items()):
        ordered = list(group_recs)
        rng.shuffle(ordered)
        bucket: list[ManifestRecord] = []
        bucket_dur = 0.0
        group_idx = 0

        for rec in ordered:
            est_pause = pause_sec_range[1] if bucket else 0.0
            if bucket and (bucket_dur + est_pause + rec.duration_sec > target_max_sec):
                _flush(bucket, group_idx, spk=spk, lang=lang, ds=ds, split=split, is_tel=is_tel)
                group_idx += 1
                bucket = [rec]
                bucket_dur = rec.duration_sec
            else:
                bucket.append(rec)
                bucket_dur += est_pause + rec.duration_sec

        if bucket:
            _flush(bucket, group_idx, spk=spk, lang=lang, ds=ds, split=split, is_tel=is_tel)

    return stitched


def temperature_sample_weights(
    lang_hours: dict[str, float],
    *,
    alpha: float = 0.5,
) -> dict[str, float]:
    """Compute multilingual temperature-balanced sampling probabilities `p_i ∝ h_i^alpha`."""
    if not lang_hours:
        return {}
    if alpha < 0:
        raise ValueError(f"alpha must be >= 0, got {alpha}")

    raw = {lang: (max(hrs, 0.0) ** alpha) for lang, hrs in lang_hours.items() if hrs > 0}
    total = sum(raw.values())
    if total <= 0:
        raise ValueError("At least one language must have positive hours.")
    return {lang: val / total for lang, val in raw.items()}


def summarize_manifest(records: Sequence[ManifestRecord]) -> dict[str, dict[str, float | int]]:
    """Return per-language utterance count, unique speakers, hours, telephony, CS, and pseudo counts."""
    stats: dict[str, dict[str, object]] = {}
    by_lang: dict[str, list[ManifestRecord]] = defaultdict(list)
    for rec in records:
        by_lang[rec.lang].append(rec)

    for lang in sorted(by_lang):
        recs = by_lang[lang]
        stats[lang] = {
            "utterances": len(recs),
            "speakers": len({r.speaker_id for r in recs}),
            "hours": round(sum(r.duration_sec for r in recs) / 3600.0, 3),
            "telephony_utterances": sum(1 for r in recs if r.is_telephony),
            "cs_utterances": sum(1 for r in recs if r.is_code_switched),
            "pseudo_utterances": sum(1 for r in recs if r.is_pseudo_labeled),
            "empty_noise_utterances": sum(1 for r in recs if r.is_empty_noise),
        }
    return stats  # type: ignore[return-value]
