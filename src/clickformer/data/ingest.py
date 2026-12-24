"""Streaming-safe dataset download & ingestion adapters for ClickFormer-Mini (Apache-2.0 clean).

Every training corpus here is verified commercial/Apache-2.0-weight-clean (zero NC, zero SA,
zero Esethu/proprietary restrictions; gated `AfriSwitch` explicitly omitted):

Training Corpora:
- `basis_scripted`: `basis-ai/basis-click-speech` (13 scripted configs: `naq, nde, ssw, xho, zul`)
- `basis_conversation`: `basis-ai/basis-click-speech` (5 unscripted `conversation-*` configs,
  1-112 min 48 kHz tracks streamed via `Audio(decode=False)` + VAD turn segmentation `<= 15 s`,
  strictly excluding any speaker present in held-out Basis dev/test!)
- `afrivoice_nde`: `498.87h` Northern/Zimbabwean Ndebele (`nde`, `CC-BY-4.0`, Education + Health)
  via non-gated Parquet mirror `Teleagents/zimbabwe-all-speech` (`ndebele_afrivoice`) or official
  `DigitalUmuganda/Afrivoice_V2`
- `swivuriso`: `dsfsi-anv/za-african-next-voices-compressed` (`nbl, sot, tsn, tso, ven, xho, zul`,
  `CC-BY-4.0`, 32 kbps `.opus`)
- `nchlt`: Full 11-lang Base NCHLT (`danielshaps/nchlt_speech_<lang>`, `CC-BY-3.0`, fixing the
  ~90%-missing `xho`/`nbl` gap) + optional NCHLT Aux (`dsfsi-anv/multilingual-nchlt-dataset`,
  `CC-BY-4.0`), unified under canonical `nchlt:<lang>:<id>` speaker namespace
- `lwazi`: `dsfsi/lwazi-asr-corpus-compressed` (fallback `rareRabbit/lwazi-asr-corpus-compressed`,
  `CC-BY-3.0`), real 8 kHz telephony (`is_telephony=True`) across 9 SA languages
- `afrikaans_30s`: `andreoosthuizen/afrikaans-30s` (`CC-BY-4.0`, spontaneous Afrikaans 30s chunks
  with optional CTC forced-alignment splitting to `<= 15 s`)
- `common_voice_sa`: `fsicoli/common_voice_22_0` (`CC0-1.0`, non-gated) — Setswana (`tn`),
  Afrikaans (`af`), and South African-accented English (`en`)
- `librispeech_clean`: `openslr/librispeech_asr` (`clean`, `train.100`, `CC-BY-4.0`) for English
  full-sentence spacing calibration

Eval-Only Benchmarks (NEVER mixed into training):
- `fleurs_eval`: `google/fleurs` (`af_za, zu_za, xh_za, nso_za, en_us`, `CC-BY-4.0`)
- `odyssey_eval`: `ODYSSEYAILABS/odyssey-sa-voice-corpus-v0.1` (`CC-BY-4.0`, 1h SA CS sampler)
- `sunbird_eval`: `Sunbird/speech-benchmark` SA slice (`afr, eng, nbl, sot, tsn, xho, zul`)

Augmentation Assets:
- `musan_rirs`: `bilguun/musan-noise` (`CC-BY-4.0`) + `EaseZh/rirs_noises` (`Apache-2.0`)
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import logging
import subprocess
import tarfile
import tempfile
import zipfile
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from tqdm import tqdm

from clickformer import canonicalize_lang
from clickformer.data.augment import resample_audio
from clickformer.data.normalize import NormalizationConfig, is_valid_utterance, normalize_text
from clickformer.data.pseudo_label import segment_long_audio_file_vad
from clickformer.data.splits import (
    ManifestRecord,
    assign_speaker_disjoint_splits,
    canonicalize_speaker_id,
    cap_hours_per_language,
    deduplicate_records,
    summarize_manifest,
    verify_zero_speaker_leakage,
    write_manifest,
)

logger = logging.getLogger(__name__)

TARGET_SR = 16000

ALL_11_SA_NCHLT_LANGS: tuple[str, ...] = (
    "afr", "eng", "nbl", "nso", "sot", "ssw", "tsn", "tso", "ven", "xho", "zul"
)
NCHLT_AUX_CONFIGS: tuple[str, ...] = (
    "afr", "nbl", "nso", "sot", "ssw", "tsn", "tso", "ven", "xho", "zul"
)
SWIVURISO_LANGS: tuple[str, ...] = ("nbl", "sot", "tsn", "tso", "ven", "xho", "zul")
FLEURS_SA_CONFIGS: dict[str, str] = {
    "af_za": "afr",
    "zu_za": "zul",
    "xh_za": "xho",
    "nso_za": "nso",
    "en_us": "eng",
}
SUNBIRD_SA_LANGS: tuple[str, ...] = ("afr", "eng", "nbl", "sot", "tsn", "xho", "zul")

# Verified 13 scripted configs in `basis-ai/basis-click-speech`
BASIS_SCRIPTED_CONFIGS: tuple[tuple[str, str, str], ...] = (
    ("emotion-series-naq", "emotion-series", "naq"),
    ("emotion-series-nd", "emotion-series", "nde"),
    ("emotion-series-ss", "emotion-series", "ssw"),
    ("emotion-series-xh", "emotion-series", "xho"),
    ("emotion-series-zu", "emotion-series", "zul"),
    ("emotion-single-naq", "emotion-single", "naq"),
    ("emotion-single-xh", "emotion-single", "xho"),
    ("emotion-single-zu", "emotion-single", "zul"),
    ("read-naq", "read", "naq"),
    ("read-nd", "read", "nde"),
    ("read-ss", "read", "ssw"),
    ("read-xh", "read", "xho"),
    ("read-zu", "read", "zul"),
)

# Verified 5 conversational configs in `basis-ai/basis-click-speech` (1-112 min 48 kHz tracks)
BASIS_CONVERSATION_CONFIGS: tuple[tuple[str, str], ...] = (
    ("conversation-naq", "naq"),
    ("conversation-nd", "nde"),
    ("conversation-ss", "ssw"),
    ("conversation-xh", "xho"),
    ("conversation-zu", "zul"),
)


@dataclass(frozen=True)
class DatasetRegistryEntry:
    """Declarative metadata for every cleared dataset adapter."""

    key: str
    repo_id: str
    role: str  # train | pseudo_candidate | eval_only | augment
    license: str
    gated: str  # no | auto | manual
    languages: tuple[str, ...]
    notes: str


DATASET_REGISTRY: dict[str, DatasetRegistryEntry] = {
    "basis_scripted": DatasetRegistryEntry(
        key="basis_scripted",
        repo_id="basis-ai/basis-click-speech",
        role="train",
        license="basis-data-license-1.0",
        gated="manual",
        languages=("naq", "nde", "ssw", "xho", "zul"),
        notes="119.62h scripted click anchor (read + emotion-series + emotion-single).",
    ),
    "basis_conversation": DatasetRegistryEntry(
        key="basis_conversation",
        repo_id="basis-ai/basis-click-speech",
        role="pseudo_candidate",
        license="basis-data-license-1.0",
        gated="manual",
        languages=("naq", "nde", "ssw", "xho", "zul"),
        notes="181.08h unscripted 1-112 min tracks -> windowed VAD turns (<=15s) for 2-teacher consensus.",
    ),
    "afrivoice_nde": DatasetRegistryEntry(
        key="afrivoice_nde",
        repo_id="Teleagents/zimbabwe-all-speech (mirror of DigitalUmuganda/Afrivoice_V2)",
        role="train",
        license="cc-by-4.0",
        gated="no",
        languages=("nde",),
        notes="498.87h spontaneous Northern/Zimbabwean Ndebele (Education 101h + Health 398h).",
    ),
    "swivuriso": DatasetRegistryEntry(
        key="swivuriso",
        repo_id="dsfsi-anv/za-african-next-voices-compressed",
        role="train",
        license="cc-by-4.0 (anti-TTS addendum)",
        gated="auto",
        languages=SWIVURISO_LANGS,
        notes="~3,000h 7-lang SA backbone (32 kbps opus) + primary source for organic CS mining.",
    ),
    "nchlt": DatasetRegistryEntry(
        key="nchlt",
        repo_id="danielshaps/nchlt_speech_<lang> + dsfsi-anv/multilingual-nchlt-dataset",
        role="train",
        license="cc-by-3.0 / cc-by-4.0",
        gated="no",
        languages=ALL_11_SA_NCHLT_LANGS,
        notes="Complete 11-lang Base NCHLT (~50h/lang incl. full xho/nbl/eng) + Aux1/Aux2 speaker-deduped.",
    ),
    "lwazi": DatasetRegistryEntry(
        key="lwazi",
        repo_id="dsfsi/lwazi-asr-corpus-compressed",
        role="train",
        license="cc-by-3.0",
        gated="no",
        languages=("nbl", "nso", "sot", "ssw", "tsn", "tso", "ven", "xho", "zul"),
        notes="Real 8 kHz South African telephone speech (is_telephony=True) + held-out Lwazi-8k test.",
    ),
    "afrikaans_30s": DatasetRegistryEntry(
        key="afrikaans_30s",
        repo_id="andreoosthuizen/afrikaans-30s",
        role="train",
        license="cc-by-4.0",
        gated="no",
        languages=("afr",),
        notes="~46.6h spontaneous Afrikaans (30s overlapping chunks -> CTC forced-align to <=15s).",
    ),
    "common_voice_sa": DatasetRegistryEntry(
        key="common_voice_sa",
        repo_id="fsicoli/common_voice_22_0",
        role="train",
        license="cc0-1.0",
        gated="no",
        languages=("tsn", "afr", "eng"),
        notes="CC0 Public Domain Setswana (3.5k), Afrikaans (395), and SA-accented English clips.",
    ),
    "librispeech_clean": DatasetRegistryEntry(
        key="librispeech_clean",
        repo_id="openslr/librispeech_asr",
        role="train",
        license="cc-by-4.0",
        gated="no",
        languages=("eng",),
        notes="Full-sentence English spacing calibration (clean train.100, >=5 words, capped).",
    ),
    "fleurs_eval": DatasetRegistryEntry(
        key="fleurs_eval",
        repo_id="google/fleurs",
        role="eval_only",
        license="cc-by-4.0",
        gated="no",
        languages=("afr", "eng", "nso", "xho", "zul"),
        notes="Zero-leakage FLEURS test benchmark (direct TSV + tar.gz download).",
    ),
    "odyssey_eval": DatasetRegistryEntry(
        key="odyssey_eval",
        repo_id="ODYSSEYAILABS/odyssey-sa-voice-corpus-v0.1",
        role="eval_only",
        license="cc-by-4.0",
        gated="auto",
        languages=("eng", "zul", "afr", "xho"),
        notes="1h South African code-switching eval sampler (AfriSwitch omitted).",
    ),
    "sunbird_eval": DatasetRegistryEntry(
        key="sunbird_eval",
        repo_id="Sunbird/speech-benchmark",
        role="eval_only",
        license="mixed-source-licenses (eval-only)",
        gated="auto",
        languages=SUNBIRD_SA_LANGS,
        notes="Multi-source African ASR test suite (7 SA langs, eval-only).",
    ),
    "musan_rirs": DatasetRegistryEntry(
        key="musan_rirs",
        repo_id="bilguun/musan-noise + EaseZh/rirs_noises",
        role="augment",
        license="cc-by-4.0 / apache-2.0",
        gated="no",
        languages=(),
        notes="Real MUSAN ambient noises & OpenSLR-28 Room Impulse Responses for post-F0 augmentation.",
    ),
}


def _decode_bytes_with_ffmpeg(raw_bytes: bytes, *, target_sr: int = TARGET_SR) -> tuple[np.ndarray, int]:
    """Fallback decoder via `ffmpeg` for malformed Ogg/Opus, MP3, or M4A audio payloads."""
    proc = subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            "pipe:0",
            "-f",
            "f32le",
            "-ac",
            "1",
            "-ar",
            str(target_sr),
            "pipe:1",
        ],
        input=raw_bytes,
        capture_output=True,
        check=True,
    )
    arr = np.frombuffer(proc.stdout, dtype=np.float32).copy()
    if arr.size == 0:
        raise ValueError("ffmpeg decoded 0 audio samples")
    return arr, target_sr


def extract_audio_array(audio_obj: Any) -> tuple[np.ndarray, int]:
    """Decode an HF `Audio(decode=False)` or decoded audio object into 1D float32 + sample rate."""
    if isinstance(audio_obj, dict) and "array" in audio_obj and audio_obj["array"] is not None:
        arr = np.asarray(audio_obj["array"], dtype=np.float32)
        sr = int(audio_obj["sampling_rate"])
    elif hasattr(audio_obj, "get_all_samples"):
        samples = audio_obj.get_all_samples()
        arr = samples.data.numpy()
        if arr.ndim == 2:
            arr = arr.mean(axis=0)
        arr = np.asarray(arr, dtype=np.float32)
        sr = int(samples.sample_rate)
    elif isinstance(audio_obj, dict) and audio_obj.get("bytes") is not None:
        try:
            arr, sr = sf.read(io.BytesIO(audio_obj["bytes"]), dtype="float32", always_2d=False)
        except Exception:
            arr, sr = _decode_bytes_with_ffmpeg(bytes(audio_obj["bytes"]))
    elif isinstance(audio_obj, dict) and audio_obj.get("path"):
        try:
            arr, sr = sf.read(str(audio_obj["path"]), dtype="float32", always_2d=False)
        except Exception:
            arr, sr = _decode_bytes_with_ffmpeg(Path(str(audio_obj["path"])).read_bytes())
    else:
        raise TypeError(f"Unsupported HF audio object: {type(audio_obj)}")

    if arr.ndim == 2:
        arr = np.mean(arr, axis=1, dtype=np.float32)
    return np.asarray(arr, dtype=np.float32), int(sr)


def save_wav_16k(
    audio_obj_or_bytes: Any,
    out_wav_path: Path,
    *,
    target_sr: int = TARGET_SR,
) -> float:
    """Decode & cache audio as 16 kHz mono PCM16 WAV (skipping if already cached); returns duration."""
    if out_wav_path.exists():
        return float(sf.info(str(out_wav_path)).duration)

    if isinstance(audio_obj_or_bytes, (bytes, bytearray)):
        try:
            arr, sr = sf.read(io.BytesIO(audio_obj_or_bytes), dtype="float32", always_2d=False)
        except Exception:
            arr, sr = _decode_bytes_with_ffmpeg(bytes(audio_obj_or_bytes), target_sr=target_sr)
        if arr.ndim == 2:
            arr = np.mean(arr, axis=1, dtype=np.float32)
    else:
        arr, sr = extract_audio_array(audio_obj_or_bytes)

    if sr != target_sr:
        arr = resample_audio(arr, sr, target_sr)
    out_wav_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_wav_path), arr, target_sr, subtype="PCM_16")
    return float(arr.shape[0]) / float(target_sr)


def _pick_first(row: dict[str, Any], keys: tuple[str, ...], default: Any = None) -> Any:
    for k in keys:
        if k in row and row[k] is not None and str(row[k]).strip() != "":
            return row[k]
    return default


def _write_triplet(
    out_dir: Path,
    prefix: str,
    train_r: Sequence[ManifestRecord],
    dev_r: Sequence[ManifestRecord],
    test_r: Sequence[ManifestRecord],
) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "train": out_dir / f"{prefix}_train.jsonl",
        "dev": out_dir / f"{prefix}_dev.jsonl",
        "test": out_dir / f"{prefix}_test.jsonl",
    }
    write_manifest(train_r, paths["train"])
    write_manifest(dev_r, paths["dev"])
    write_manifest(test_r, paths["test"])
    summary = {
        "train": summarize_manifest(train_r),
        "dev": summarize_manifest(dev_r),
        "test": summarize_manifest(test_r),
    }
    (out_dir / f"{prefix}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return paths


def parse_lwazi_speaker_id(audio_rel_path: str, lang: str) -> str:
    """Extract canonical Lwazi speaker ID from `Audio` path (`.../isindebele_001/file.wav`)."""
    parent = Path(audio_rel_path).parent.name
    if not parent or parent == ".":
        parent = Path(audio_rel_path).stem
    return canonicalize_speaker_id("lwazi", parent, lang=lang)


def parse_basis_scripted_rows(
    rows: Iterable[dict[str, Any]],
    *,
    cfg_name: str,
    part: str,
    iso: str,
    audio_dir: Path,
    max_duration_sec: float = 15.0,
    norm_cfg: NormalizationConfig | None = None,
    limit: int | None = None,
) -> tuple[list[ManifestRecord], int]:
    """Pure row parser for `basis-ai/basis-click-speech` scripted configs (unit-testable offline)."""
    ncfg = norm_cfg or NormalizationConfig()
    records: list[ManifestRecord] = []
    skipped = 0

    for idx, row in enumerate(rows):
        if limit is not None and len(records) >= limit:
            break
        meta_dur = row.get("duration_s")
        if meta_dur is not None and (float(meta_dur) < 0.5 or float(meta_dur) > max_duration_sec):
            skipped += 1
            continue

        raw_text = str(_pick_first(row, ("given_line", "text", "transcription"), ""))
        norm_text = normalize_text(raw_text, lang=iso, config=ncfg)
        if not norm_text:
            skipped += 1
            continue

        raw_spk = str(_pick_first(row, ("speaker_id", "speaker"), ""))
        if not raw_spk:
            skipped += 1
            continue

        spk = canonicalize_speaker_id("basis_click_speech", raw_spk)
        rec_id = f"basis_{cfg_name}_{row.get('recording_id', row.get('id', idx))}"
        wav_path = audio_dir / iso / f"{rec_id}.wav"
        dur = save_wav_16k(row["audio"], wav_path)

        ok, _ = is_valid_utterance(dur, norm_text, max_duration_sec=max_duration_sec)
        if not ok:
            skipped += 1
            continue

        records.append(
            ManifestRecord(
                id=rec_id,
                audio_path=str(wav_path),
                text=norm_text,
                raw_text=raw_text,
                lang=iso,
                speaker_id=spk,
                dataset="basis_click_speech",
                split="unassigned",
                duration_sec=round(dur, 4),
                sample_rate=TARGET_SR,
                is_telephony=False,
                sub_split=part,
            )
        )
    return records, skipped


def ingest_basis_scripted(
    audio_dir: Path,
    out_dir: Path,
    *,
    train_ratio: float = 0.85,
    dev_ratio: float = 0.05,
    test_ratio: float = 0.10,
    max_duration_sec: float = 15.0,
    seed: int = 42,
    limit: int | None = None,
    norm_cfg: NormalizationConfig | None = None,
) -> dict[str, Path]:
    """Ingest all 13 scripted `basis-ai/basis-click-speech` configs with speaker-disjoint splits."""
    from datasets import Audio, load_dataset

    all_recs: list[ManifestRecord] = []
    for cfg_name, part, iso in BASIS_SCRIPTED_CONFIGS:
        rem = None if limit is None else max(0, limit - len(all_recs))
        if rem == 0:
            break
        logger.info("Streaming basis-ai/basis-click-speech %s (%s)...", cfg_name, iso)
        ds = load_dataset("basis-ai/basis-click-speech", cfg_name, split="train", streaming=True)
        ds = ds.cast_column("audio", Audio(decode=False))
        recs, _ = parse_basis_scripted_rows(
            tqdm(ds, desc=f"Basis {cfg_name}"),
            cfg_name=cfg_name,
            part=part,
            iso=iso,
            audio_dir=audio_dir / "basis_scripted",
            max_duration_sec=max_duration_sec,
            norm_cfg=norm_cfg,
            limit=rem,
        )
        all_recs.extend(recs)

    all_recs = deduplicate_records(all_recs)
    train_r, dev_r, test_r = assign_speaker_disjoint_splits(
        all_recs, train_ratio=train_ratio, dev_ratio=dev_ratio, test_ratio=test_ratio, seed=seed
    )
    return _write_triplet(out_dir, "basis_scripted", train_r, dev_r, test_r)


def ingest_basis_conversation(
    audio_dir: Path,
    out_dir: Path,
    *,
    excluded_speaker_ids: set[str] | None = None,
    max_hours_per_lang: float = 40.0,
    max_turn_sec: float = 15.0,
    min_turn_sec: float = 1.0,
    limit_tracks_per_lang: int | None = None,
) -> Path:
    """Download 1-112 min `basis-click-speech` conversation FLACs -> VAD turns (`<= 15 s`) for consensus.

    Strictly excludes any speaker in `excluded_speaker_ids` (e.g. Basis scripted dev/test speakers)
    using the shared `basis:<id>` canonical namespace to guarantee 0.0% speaker leakage!
    """
    from huggingface_hub import HfApi, hf_hub_download

    blocked = set(excluded_speaker_ids or ())
    turns_out: list[dict[str, object]] = []
    cap_sec = max_hours_per_lang * 3600.0 if max_hours_per_lang > 0 else float("inf")

    api = HfApi()
    all_files = api.list_repo_files("basis-ai/basis-click-speech", repo_type="dataset")

    for cfg_name, iso in BASIS_CONVERSATION_CONFIGS:
        # Repo stores raw FLACs under `conversation/{naq,nd,ss,xh,zu}/audio/<rec>/<file>.flac`
        lang_folder = cfg_name.split("-", 1)[1]
        prefix = f"conversation/{lang_folder}/audio/"
        lang_flacs = sorted(
            f for f in all_files if f.startswith(prefix) and f.lower().endswith((".flac", ".wav"))
        )
        logger.info(
            "Ingesting basis-ai/basis-click-speech %s (%d FLAC tracks -> VAD <=%.1fs turns)...",
            cfg_name,
            len(lang_flacs),
            max_turn_sec,
        )

        lang_sec = 0.0
        for idx, rel_path in enumerate(tqdm(lang_flacs, desc=f"Basis-Conv {iso}")):
            if limit_tracks_per_lang is not None and idx >= limit_tracks_per_lang:
                break
            if lang_sec >= cap_sec:
                break

            stem = Path(rel_path).stem
            # Filename convention: `<rec_id>_<num>.u_<speaker_hash>.flac`
            raw_spk = stem.split(".u_", 1)[1] if ".u_" in stem else stem
            spk = canonicalize_speaker_id("basis_conversation", raw_spk)
            if spk in blocked:
                continue

            track_id = f"basis_conv_{iso}_{stem}".replace(".", "_")
            turn_dir = audio_dir / "basis_conversation_turns" / iso
            try:
                local_flac = hf_hub_download(
                    "basis-ai/basis-click-speech", rel_path, repo_type="dataset"
                )
                turns = segment_long_audio_file_vad(
                    str(local_flac),
                    turn_dir,
                    track_id=track_id,
                    speaker_id=spk,
                    lang=iso,
                    min_turn_sec=min_turn_sec,
                    max_turn_sec=max_turn_sec,
                )
            except Exception as exc:
                logger.warning("Skipping Basis-Conv %s: %s", rel_path, exc)
                continue

            for t in turns:
                lang_sec += t.duration_sec
                turns_out.append(
                    {
                        "id": t.turn_id,
                        "audio_path": t.audio_path,
                        "lang": t.lang,
                        "speaker_id": t.speaker_id,
                        "dataset": "basis_conversation",
                        "duration_sec": t.duration_sec,
                        "start_sec": t.start_sec,
                        "end_sec": t.end_sec,
                    }
                )

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "basis_conversation_unlabeled_turns.jsonl"
    with out_path.open("w", encoding="utf-8") as fh:
        for item in turns_out:
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")
    return out_path


def parse_afrivoice_ndebele_rows(
    rows: Iterable[dict[str, Any]],
    *,
    split_target: str,
    audio_dir: Path,
    max_hours: float = 0.0,
    max_duration_sec: float = 25.0,
    norm_cfg: NormalizationConfig | None = None,
    limit: int | None = None,
) -> list[ManifestRecord]:
    """Pure row parser for Northern/Zimbabwean Ndebele (`nde`) Afrivoice V2 Parquet rows.

    Note: Digital Umuganda `ndebele_afrivoice` clips are image descriptions spanning 15-30s
    (median ~18s). Default `max_duration_sec=25.0` retains ~95% of valid clips, which are then
    CTC forced-aligned into clean `<= 14.5s` segments by `run_phase1_gpu_prep.py --task align-long`.
    """
    ncfg = norm_cfg or NormalizationConfig()
    cap_sec = max_hours * 3600.0 if max_hours > 0 else float("inf")
    acc_sec = 0.0
    records: list[ManifestRecord] = []

    for idx, row in enumerate(rows):
        if limit is not None and len(records) >= limit:
            break
        if acc_sec >= cap_sec:
            break

        meta_dur = row.get("duration")
        if meta_dur is not None:
            try:
                md = float(meta_dur)
                if md < 0.5 or md > max_duration_sec:
                    continue
            except (TypeError, ValueError):
                pass

        raw_text = str(
            _pick_first(row, ("transcription", "normalized_transcription", "text", "transcript"), "")
        )
        norm_text = normalize_text(raw_text, lang="nde", config=ncfg)
        if not norm_text:
            continue

        raw_spk = str(_pick_first(row, ("voice_creator_id", "speaker_id", "uid"), f"nde_{split_target}_{idx}"))
        spk = canonicalize_speaker_id("afrivoice_v2", raw_spk, lang="nde")
        rid = str(_pick_first(row, ("id", "key", "uid"), f"{split_target}_{idx}"))
        rec_id = f"afrivoice_nde_{split_target}_{rid}".replace("/", "_")
        wav_path = audio_dir / "nde" / f"{rec_id}.wav"
        try:
            dur = save_wav_16k(row["audio"], wav_path)
        except Exception:
            continue

        ok, _ = is_valid_utterance(dur, norm_text, max_duration_sec=max_duration_sec)
        if not ok:
            continue

        acc_sec += dur
        records.append(
            ManifestRecord(
                id=rec_id,
                audio_path=str(wav_path),
                text=norm_text,
                raw_text=raw_text,
                lang="nde",
                speaker_id=spk,
                dataset="afrivoice_v2",
                split=split_target,
                duration_sec=round(dur, 4),
                sample_rate=TARGET_SR,
                is_telephony=False,
                sub_split=str(row.get("category", row.get("source_partition", split_target))),
            )
        )
    return records


def ingest_afrivoice_ndebele(
    audio_dir: Path,
    out_dir: Path,
    *,
    repo_id: str = "Teleagents/zimbabwe-all-speech",
    config_name: str = "ndebele_afrivoice",
    max_train_hours: float = 80.0,
    max_duration_sec: float = 25.0,
    seed: int = 42,
    norm_cfg: NormalizationConfig | None = None,
) -> dict[str, Path]:
    """Ingest `CC-BY-4.0` Northern/Zimbabwean Ndebele (`nde`, 498.87h total) via Parquet streaming."""
    from datasets import Audio, load_dataset

    split_map = (
        ("train", "train", max_train_hours),
        ("dev", "dev", 2.0),
        ("test", "dev_test", 4.0),
    )
    out_splits: dict[str, list[ManifestRecord]] = {"train": [], "dev": [], "test": []}

    for target_split, hf_split, cap_h in split_map:
        logger.info("Streaming %s (%s / %s, cap=%.1fh)...", repo_id, config_name, hf_split, cap_h)
        ds = load_dataset(repo_id, config_name, split=hf_split, streaming=True)
        ds = ds.cast_column("audio", Audio(decode=False))
        if target_split == "train" and cap_h > 0:
            ds = ds.shuffle(seed=seed, buffer_size=2000)
        out_splits[target_split] = parse_afrivoice_ndebele_rows(
            tqdm(ds, desc=f"Afrivoice-nde/{hf_split}"),
            split_target=target_split,
            audio_dir=audio_dir / "afrivoice_nde",
            max_hours=cap_h,
            max_duration_sec=max_duration_sec,
            norm_cfg=norm_cfg,
        )

    # Guarantee 0.0% speaker leakage (re-split if upstream shares voice_creator_ids across dev/test)
    try:
        verify_zero_speaker_leakage(out_splits["train"], out_splits["dev"], out_splits["test"])
        train_r, dev_r, test_r = out_splits["train"], out_splits["dev"], out_splits["test"]
    except Exception:
        combined = deduplicate_records(out_splits["train"] + out_splits["dev"] + out_splits["test"])
        train_r, dev_r, test_r = assign_speaker_disjoint_splits(combined, seed=seed)

    return _write_triplet(out_dir, "afrivoice_nde", train_r, dev_r, test_r)


def ingest_swivuriso(
    audio_dir: Path,
    out_dir: Path,
    *,
    dataset_id: str = "dsfsi-anv/za-african-next-voices-compressed",
    langs: Sequence[str] | None = None,
    prefix: str = "swivuriso",
    max_hours_per_lang: float = 60.0,
    max_duration_sec: float = 15.0,
    seed: int = 42,
    norm_cfg: NormalizationConfig | None = None,
) -> dict[str, Path]:
    """Stream a balanced slice (or full corpus with `max_hours_per_lang=0`) of Swivuriso (`CC-BY-4.0`)."""
    from datasets import Audio, load_dataset

    ncfg = norm_cfg or NormalizationConfig()
    selected = [canonicalize_lang(x) for x in langs] if langs else list(SWIVURISO_LANGS)
    cap_train_sec = max_hours_per_lang * 3600.0 if max_hours_per_lang > 0 else float("inf")

    train_r: list[ManifestRecord] = []
    dev_r: list[ManifestRecord] = []
    test_r: list[ManifestRecord] = []

    for iso in selected:
        if iso not in SWIVURISO_LANGS:
            continue
        for split_target, hf_split, cap_sec in (
            ("train", "train", cap_train_sec),
            ("dev", "dev", 1.5 * 3600.0),
            ("test", "dev_test", 2.5 * 3600.0),
        ):
            logger.info("Streaming %s (%s / %s)...", dataset_id, iso, hf_split)
            try:
                ds = load_dataset(dataset_id, iso, split=hf_split, streaming=True)
                ds = ds.cast_column("audio", Audio(decode=False))
                if split_target == "train" and max_hours_per_lang > 0:
                    ds = ds.shuffle(seed=seed, buffer_size=500)
            except Exception as exc:
                logger.warning("Skipping Swivuriso %s/%s: %s", iso, hf_split, exc)
                continue

            acc_sec = 0.0
            for idx, row in enumerate(tqdm(ds, desc=f"Swivuriso {iso}/{hf_split}")):
                if acc_sec >= cap_sec:
                    break
                meta_dur = row.get("duration")
                if meta_dur is not None:
                    try:
                        md = float(meta_dur)
                        if md < 0.5 or md > max_duration_sec:
                            continue
                    except (TypeError, ValueError):
                        pass
                raw_text = str(_pick_first(row, ("transcript", "text", "transcription"), ""))
                norm_text = normalize_text(raw_text, lang=iso, config=ncfg)
                if not norm_text:
                    continue
                raw_spk = str(
                    _pick_first(row, ("recorder_uuid", "speaker_id", "speaker"), f"{iso}_{hf_split}_{idx}")
                )
                spk = canonicalize_speaker_id("swivuriso", raw_spk, lang=iso)
                audio_id = str(row.get("audio_id", idx))
                rec_id = f"swivuriso_{iso}_{hf_split}_{audio_id}"
                wav_path = audio_dir / "swivuriso" / iso / f"{rec_id}.wav"
                try:
                    dur = save_wav_16k(row["audio"], wav_path)
                except Exception:
                    continue

                ok, _ = is_valid_utterance(dur, norm_text, max_duration_sec=max_duration_sec)
                if not ok:
                    continue
                acc_sec += dur
                rec = ManifestRecord(
                    id=rec_id,
                    audio_path=str(wav_path),
                    text=norm_text,
                    raw_text=raw_text,
                    lang=iso,
                    speaker_id=spk,
                    dataset="swivuriso",
                    split=split_target,
                    duration_sec=round(dur, 4),
                    sample_rate=TARGET_SR,
                    is_telephony=False,
                    sub_split=hf_split,
                )
                if split_target == "train":
                    train_r.append(rec)
                elif split_target == "dev":
                    dev_r.append(rec)
                else:
                    test_r.append(rec)

    verify_zero_speaker_leakage(train_r, dev_r, test_r)
    return _write_triplet(out_dir, prefix, train_r, dev_r, test_r)


def ingest_nchlt_full(
    audio_dir: Path,
    out_dir: Path,
    *,
    langs: Sequence[str] | None = None,
    prefix: str = "nchlt",
    include_aux: bool = True,
    max_hours_per_lang: float = 40.0,
    max_duration_sec: float = 15.0,
    seed: int = 42,
    norm_cfg: NormalizationConfig | None = None,
) -> dict[str, Path]:
    """Ingest complete 11-lang Base NCHLT (`danielshaps/nchlt_speech_<lang>`) + optional NCHLT Aux.

    Fixes the missing 90% `xho`/`nbl` gap in `multilingual-nchlt-dataset` while unifying all
    speakers into the shared `nchlt:<lang>:<id>` namespace so zero speakers leak across splits.
    """
    from datasets import Audio, load_dataset

    ncfg = norm_cfg or NormalizationConfig()
    selected = (
        [canonicalize_lang(x) for x in langs]
        if langs
        else list(ALL_11_SA_NCHLT_LANGS)
    )
    stream_cap_sec = max_hours_per_lang * 3600.0 * 1.3 if max_hours_per_lang > 0 else float("inf")
    records: list[ManifestRecord] = []

    # 1. Complete 11-lang Base NCHLT (`danielshaps/nchlt_speech_<lang>`, CC-BY-3.0)
    for iso in selected:
        if iso not in ALL_11_SA_NCHLT_LANGS:
            continue
        repo = f"danielshaps/nchlt_speech_{iso}"
        for split_name in ("train", "test"):
            logger.info("Streaming %s (%s)...", repo, split_name)
            try:
                ds = load_dataset(repo, split=split_name, streaming=True).cast_column(
                    "audio", Audio(decode=False)
                )
                if split_name == "train" and max_hours_per_lang > 0:
                    ds = ds.shuffle(seed=seed, buffer_size=2000)
            except Exception as exc:
                logger.warning("Skipping %s/%s: %s", repo, split_name, exc)
                continue

            acc_sec = 0.0
            for idx, row in enumerate(tqdm(ds, desc=f"NCHLT-base {iso}/{split_name}")):
                if split_name == "train" and acc_sec >= stream_cap_sec:
                    break
                if row.get("typos") is True or row.get("disfluency") is True:
                    continue
                raw_text = str(row.get("text", ""))
                norm_text = normalize_text(raw_text, lang=iso, config=ncfg)
                if not norm_text:
                    continue
                raw_spk = str(row.get("speaker_id") or f"{iso}_unk_{idx}")
                spk = canonicalize_speaker_id("nchlt", raw_spk, lang=iso, strip_nchlt_aux_prefix=True)
                utt_id = str(row.get("utterance_id", idx))
                rec_id = f"nchlt_base_{iso}_{split_name}_{raw_spk}_{utt_id}".replace("/", "_")
                wav_path = audio_dir / "nchlt" / iso / f"{rec_id}.wav"
                try:
                    dur = save_wav_16k(row["audio"], wav_path)
                except Exception:
                    continue

                ok, _ = is_valid_utterance(dur, norm_text, max_duration_sec=max_duration_sec)
                if not ok:
                    continue
                acc_sec += dur
                records.append(
                    ManifestRecord(
                        id=rec_id,
                        audio_path=str(wav_path),
                        text=norm_text,
                        raw_text=raw_text,
                        lang=iso,
                        speaker_id=spk,
                        dataset="nchlt",
                        split="unassigned",
                        duration_sec=round(dur, 4),
                        sample_rate=TARGET_SR,
                        is_telephony=False,
                        sub_split=f"base_{split_name}",
                    )
                )

    # 2. Optional NCHLT Auxiliary (`dsfsi-anv/multilingual-nchlt-dataset`, CC-BY-4.0)
    if include_aux:
        for iso in selected:
            if iso not in NCHLT_AUX_CONFIGS:
                continue
            for split_name in ("train", "validation", "test"):
                logger.info("Streaming dsfsi-anv/multilingual-nchlt-dataset (%s / %s)...", iso, split_name)
                try:
                    ds = load_dataset(
                        "dsfsi-anv/multilingual-nchlt-dataset", iso, split=split_name, streaming=True
                    ).cast_column("audio", Audio(decode=False))
                    if split_name == "train" and max_hours_per_lang > 0:
                        ds = ds.shuffle(seed=seed, buffer_size=2000)
                except Exception as exc:
                    logger.warning("Skipping NCHLT-aux %s/%s: %s", iso, split_name, exc)
                    continue

                acc_sec = 0.0
                for idx, row in enumerate(tqdm(ds, desc=f"NCHLT-aux {iso}/{split_name}")):
                    if split_name == "train" and acc_sec >= stream_cap_sec * 0.5:
                        break
                    raw_text = str(row.get("text", ""))
                    norm_text = normalize_text(raw_text, lang=iso, config=ncfg)
                    if not norm_text:
                        continue
                    raw_spk = str(row.get("speaker") or f"{iso}_aux_{idx}")
                    spk = canonicalize_speaker_id("nchlt_aux", raw_spk, lang=iso, strip_nchlt_aux_prefix=True)
                    fname = Path(str(row.get("filename", idx))).stem
                    rec_id = f"nchlt_aux_{iso}_{split_name}_{fname}_{idx}"
                    wav_path = audio_dir / "nchlt" / iso / f"{rec_id}.wav"
                    dur = save_wav_16k(row["audio"], wav_path)

                    ok, _ = is_valid_utterance(dur, norm_text, max_duration_sec=max_duration_sec)
                    if not ok:
                        continue
                    acc_sec += dur
                    records.append(
                        ManifestRecord(
                            id=rec_id,
                            audio_path=str(wav_path),
                            text=norm_text,
                            raw_text=raw_text,
                            lang=iso,
                            speaker_id=spk,
                            dataset="nchlt",
                            split="unassigned",
                            duration_sec=round(dur, 4),
                            sample_rate=TARGET_SR,
                            is_telephony=False,
                            sub_split=f"aux_{split_name}",
                        )
                    )

    records = deduplicate_records(records)
    train_r, dev_r, test_r = assign_speaker_disjoint_splits(records, seed=seed)
    if max_hours_per_lang > 0:
        train_r = cap_hours_per_language(train_r, max_hours_per_lang=max_hours_per_lang, seed=seed)
        verify_zero_speaker_leakage(train_r, dev_r, test_r)
    return _write_triplet(out_dir, prefix, train_r, dev_r, test_r)


def parse_lwazi_archive(
    csv_path: Path,
    zip_path: Path,
    audio_dir: Path,
    *,
    max_duration_sec: float = 15.0,
    limit: int | None = None,
    norm_cfg: NormalizationConfig | None = None,
) -> list[ManifestRecord]:
    """Pure parser for Lwazi-8k metadata CSV + ZIP archive (unit-testable offline)."""
    ncfg = norm_cfg or NormalizationConfig()
    records: list[ManifestRecord] = []

    with zipfile.ZipFile(zip_path, "r") as zf:
        zip_names = set(zf.namelist())
        by_basename = {Path(name).name: name for name in zip_names}

        with csv_path.open("r", encoding="utf-8", newline="") as fh:
            for idx, row in enumerate(csv.DictReader(fh)):
                if limit is not None and len(records) >= limit:
                    break
                try:
                    iso = canonicalize_lang(str(row.get("Language", "")))
                except ValueError:
                    continue

                raw_text = str(row.get("transcription", ""))
                norm_text = normalize_text(raw_text, lang=iso, config=ncfg)
                if not norm_text:
                    continue

                audio_rel = str(row.get("Audio", "")).strip()
                member = audio_rel if audio_rel in zip_names else by_basename.get(Path(audio_rel).name)
                if not member:
                    continue

                spk = parse_lwazi_speaker_id(audio_rel, iso)
                rec_id = f"lwazi_{iso}_{row.get('file_name', idx)}"
                wav_path = audio_dir / "lwazi" / iso / f"{rec_id}.wav"
                dur = save_wav_16k(zf.read(member), wav_path)

                ok, _ = is_valid_utterance(dur, norm_text, max_duration_sec=max_duration_sec)
                if not ok:
                    continue

                records.append(
                    ManifestRecord(
                        id=rec_id,
                        audio_path=str(wav_path),
                        text=norm_text,
                        raw_text=raw_text,
                        lang=iso,
                        speaker_id=spk,
                        dataset="lwazi",
                        split="unassigned",
                        duration_sec=round(dur, 4),
                        sample_rate=TARGET_SR,
                        is_telephony=True,
                        sub_split=str(row.get("line", "telephony")),
                    )
                )
    return records


def ingest_lwazi(
    audio_dir: Path,
    out_dir: Path,
    *,
    repo_id: str = "dsfsi/lwazi-asr-corpus-compressed",
    train_ratio: float = 0.70,
    dev_ratio: float = 0.10,
    test_ratio: float = 0.20,
    seed: int = 42,
    norm_cfg: NormalizationConfig | None = None,
) -> dict[str, Path]:
    """Download & split real 8 kHz South African telephony speech from Lwazi (`CC-BY-3.0`)."""
    from huggingface_hub import hf_hub_download

    try:
        csv_p = Path(hf_hub_download(repo_id, "metadata.csv", repo_type="dataset"))
        zip_p = Path(hf_hub_download(repo_id, "lwazi_asr_corpus_compressed.zip", repo_type="dataset"))
    except Exception:
        fallback = "rareRabbit/lwazi-asr-corpus-compressed"
        csv_p = Path(hf_hub_download(fallback, "metadata.csv", repo_type="dataset"))
        zip_p = Path(hf_hub_download(fallback, "lwazi_asr_corpus_compressed.zip", repo_type="dataset"))

    records = deduplicate_records(parse_lwazi_archive(csv_p, zip_p, audio_dir, norm_cfg=norm_cfg))
    train_r, dev_r, test_r = assign_speaker_disjoint_splits(
        records, train_ratio=train_ratio, dev_ratio=dev_ratio, test_ratio=test_ratio, seed=seed
    )
    return _write_triplet(out_dir, "lwazi", train_r, dev_r, test_r)


def ingest_afrikaans_30s(
    audio_dir: Path,
    out_dir: Path,
    *,
    max_train_hours: float = 40.0,
    split_fn: Callable[[np.ndarray, str], list[tuple[np.ndarray, str, float, float]]] | None = None,
    seed: int = 42,
    norm_cfg: NormalizationConfig | None = None,
) -> dict[str, Path]:
    """Ingest `andreoosthuizen/afrikaans-30s` (`CC-BY-4.0`, ~46.6h spontaneous Afrikaans).

    Because upstream uses fixed 30s chunks with 3s overlaps and zero timestamps, pass `split_fn`
    (wrapping `split_overlapping_30s_chunk_by_alignment` with CTC forced alignment) to produce
    clean `<= 15 s` segments directly during ingestion, OR omit `split_fn` to export raw 30s chunks
    ready for a separate GPU forced-alignment pass.
    """
    from datasets import Audio, load_dataset

    ncfg = norm_cfg or NormalizationConfig()
    cap_sec = max_train_hours * 3600.0 if max_train_hours > 0 else float("inf")
    splits_out: dict[str, list[ManifestRecord]] = {"train": [], "dev": [], "test": []}

    for target_split, hf_split, lim_sec in (
        ("train", "train", cap_sec),
        ("dev", "validation", 3.0 * 3600.0),
        ("test", "test", 3.0 * 3600.0),
    ):
        logger.info("Streaming andreoosthuizen/afrikaans-30s (%s)...", hf_split)
        ds = load_dataset("andreoosthuizen/afrikaans-30s", split=hf_split, streaming=True)
        ds = ds.cast_column("audio", Audio(decode=False))
        if target_split == "train" and max_train_hours > 0:
            ds = ds.shuffle(seed=seed, buffer_size=1000)

        acc_sec = 0.0
        for idx, row in enumerate(tqdm(ds, desc=f"Afrikaans-30s/{hf_split}")):
            if acc_sec >= lim_sec:
                break
            raw_text = str(row.get("transcript", ""))
            norm_text = normalize_text(raw_text, lang="afr", config=ncfg)
            if not norm_text:
                continue
            aid = str(row.get("audio_id", f"vid{idx}"))
            cidx = int(row.get("chunk_index", idx))
            spk = canonicalize_speaker_id("afrikaans_30s", aid, lang="afr")

            if split_fn is not None:
                arr, sr = extract_audio_array(row["audio"])
                if sr != TARGET_SR:
                    arr = resample_audio(arr, sr, TARGET_SR)
                for s_i, (seg_wav, seg_text, _, _) in enumerate(split_fn(arr, norm_text)):
                    seg_norm = normalize_text(seg_text, lang="afr", config=ncfg)
                    dur = float(seg_wav.shape[0]) / float(TARGET_SR)
                    if not is_valid_utterance(dur, seg_norm, max_duration_sec=15.0)[0]:
                        continue
                    rec_id = f"afr30s_{hf_split}_{aid}_{cidx:04d}_s{s_i:02d}"
                    wav_path = audio_dir / "afrikaans_30s" / f"{rec_id}.wav"
                    wav_path.parent.mkdir(parents=True, exist_ok=True)
                    sf.write(str(wav_path), seg_wav, TARGET_SR, subtype="PCM_16")
                    acc_sec += dur
                    splits_out[target_split].append(
                        ManifestRecord(
                            id=rec_id,
                            audio_path=str(wav_path),
                            text=seg_norm,
                            raw_text=seg_text,
                            lang="afr",
                            speaker_id=spk,
                            dataset="afrikaans_30s",
                            split=target_split,
                            duration_sec=round(dur, 4),
                            sample_rate=TARGET_SR,
                            sub_split=f"{hf_split}_ctc_aligned",
                        )
                    )
            else:
                rec_id = f"afr30s_{hf_split}_{aid}_{cidx:04d}"
                wav_path = audio_dir / "afrikaans_30s_raw30s" / f"{rec_id}.wav"
                dur = save_wav_16k(row["audio"], wav_path)
                if dur < 1.0 or dur > 32.0:
                    continue
                acc_sec += dur
                splits_out[target_split].append(
                    ManifestRecord(
                        id=rec_id,
                        audio_path=str(wav_path),
                        text=norm_text,
                        raw_text=raw_text,
                        lang="afr",
                        speaker_id=spk,
                        dataset="afrikaans_30s",
                        split=target_split,
                        duration_sec=round(dur, 4),
                        sample_rate=TARGET_SR,
                        sub_split=f"{hf_split}_raw30s",
                    )
                )

    return _write_triplet(out_dir, "afrikaans_30s", splits_out["train"], splits_out["dev"], splits_out["test"])


def ingest_common_voice_sa(
    audio_dir: Path,
    out_dir: Path,
    *,
    include_sa_english: bool = False,
    max_sa_english_hours: float = 15.0,
    max_duration_sec: float = 15.0,
    seed: int = 42,
    norm_cfg: NormalizationConfig | None = None,
) -> dict[str, Path]:
    """Ingest `CC0-1.0` Public Domain Common Voice 22.0 (`tsn`, `afr`) directly via TSV + TAR.

    Bypasses `datasets>=4.0` deprecated `.py` script error by downloading raw `transcript/{code}/{split}.tsv`
    and `audio/{code}/{split}/{code}_{split}_0.tar` directly via `hf_hub_download`!
    """
    from huggingface_hub import hf_hub_download

    ncfg = norm_cfg or NormalizationConfig()
    records: list[ManifestRecord] = []

    for cv_code, iso in (("tn", "tsn"), ("af", "afr")):
        for split_name in ("train", "dev", "test"):
            logger.info("Downloading fsicoli/common_voice_22_0 (%s/%s -> %s)...", cv_code, split_name, iso)
            try:
                tsv_p = Path(
                    hf_hub_download(
                        "fsicoli/common_voice_22_0",
                        f"transcript/{cv_code}/{split_name}.tsv",
                        repo_type="dataset",
                    )
                )
                tar_p = Path(
                    hf_hub_download(
                        "fsicoli/common_voice_22_0",
                        f"audio/{cv_code}/{split_name}/{cv_code}_{split_name}_0.tar",
                        repo_type="dataset",
                    )
                )
            except Exception as exc:
                logger.warning("Skipping Common Voice 22.0 %s/%s: %s", cv_code, split_name, exc)
                continue

            meta_by_name: dict[str, tuple[str, str]] = {}
            with tsv_p.open("r", encoding="utf-8", newline="") as fh:
                for row in csv.DictReader(fh, delimiter="\t"):
                    rel_clip = Path(str(row.get("path", ""))).name
                    sent = str(row.get("sentence", ""))
                    cid = str(row.get("client_id", ""))
                    if rel_clip and sent:
                        meta_by_name[rel_clip] = (sent, cid)

            with tarfile.open(tar_p, "r:*") as tf:
                for idx, member in enumerate(tqdm(tf, desc=f"CV22 {iso}/{split_name}")):
                    if not member.isfile():
                        continue
                    bname = Path(member.name).name
                    if bname not in meta_by_name:
                        continue
                    raw_text, raw_spk = meta_by_name[bname]
                    norm_text = normalize_text(raw_text, lang=iso, config=ncfg)
                    if not norm_text:
                        continue
                    extracted = tf.extractfile(member)
                    if extracted is None:
                        continue
                    spk = canonicalize_speaker_id(
                        "common_voice_22", (raw_spk or f"cv22_{iso}_{idx}")[:20], lang=iso
                    )
                    uid = hashlib.sha1(f"{cv_code}:{split_name}:{bname}".encode()).hexdigest()[:12]
                    rec_id = f"cv22_{iso}_{uid}"
                    wav_path = audio_dir / "common_voice_22" / iso / f"{rec_id}.wav"
                    try:
                        # Decode MP3 via librosa/soundfile through temp file when needed
                        if not wav_path.exists():
                            with tempfile.NamedTemporaryFile(suffix=Path(bname).suffix or ".mp3", delete=True) as tf_in:
                                tf_in.write(extracted.read())
                                tf_in.flush()
                                try:
                                    arr, sr = sf.read(tf_in.name, dtype="float32", always_2d=False)
                                except Exception:
                                    import librosa
                                    arr, sr = librosa.load(tf_in.name, sr=TARGET_SR, mono=True)
                                if arr.ndim == 2:
                                    arr = np.mean(arr, axis=1, dtype=np.float32)
                                if int(sr) != TARGET_SR:
                                    arr = resample_audio(arr, int(sr), TARGET_SR)
                                wav_path.parent.mkdir(parents=True, exist_ok=True)
                                sf.write(str(wav_path), arr, TARGET_SR, subtype="PCM_16")
                                dur = float(arr.shape[0]) / float(TARGET_SR)
                        else:
                            dur = float(sf.info(str(wav_path)).duration)
                    except Exception:
                        continue

                    ok, _ = is_valid_utterance(dur, norm_text, max_duration_sec=max_duration_sec)
                    if not ok:
                        continue
                    records.append(
                        ManifestRecord(
                            id=rec_id,
                            audio_path=str(wav_path),
                            text=norm_text,
                            raw_text=raw_text,
                            lang=iso,
                            speaker_id=spk,
                            dataset="common_voice_22",
                            split="unassigned",
                            duration_sec=round(dur, 4),
                            sample_rate=TARGET_SR,
                            sub_split=f"{cv_code}_{split_name}",
                        )
                    )

    records = deduplicate_records(records)
    if not records:
        return _write_triplet(out_dir, "common_voice_sa", [], [], [])
    train_r, dev_r, test_r = assign_speaker_disjoint_splits(records, seed=seed)
    return _write_triplet(out_dir, "common_voice_sa", train_r, dev_r, test_r)


def ingest_librispeech_clean(
    audio_dir: Path,
    out_dir: Path,
    *,
    max_hours: float = 15.0,
    min_words: int = 5,
    max_duration_sec: float = 15.0,
    seed: int = 42,
    norm_cfg: NormalizationConfig | None = None,
) -> Path:
    """Ingest a capped full-sentence English calibration slice from `openslr/librispeech_asr` (`CC-BY-4.0`)."""
    from datasets import Audio, load_dataset

    ncfg = norm_cfg or NormalizationConfig()
    cap_sec = max_hours * 3600.0
    ds = load_dataset("openslr/librispeech_asr", "clean", split="train.100", streaming=True)
    ds = ds.cast_column("audio", Audio(decode=False)).shuffle(seed=seed, buffer_size=2000)

    records: list[ManifestRecord] = []
    acc_sec = 0.0
    for idx, row in enumerate(tqdm(ds, desc="LibriSpeech-clean")):
        if acc_sec >= cap_sec:
            break
        raw_text = str(row.get("text", ""))
        norm_text = normalize_text(raw_text, lang="eng", config=ncfg)
        if len(norm_text.split()) < min_words:
            continue
        lid = str(row.get("id", idx))
        spk = canonicalize_speaker_id("librispeech", str(row.get("speaker_id", "unk")), lang="eng")
        rec_id = f"librispeech_eng_{lid}"
        wav_path = audio_dir / "librispeech_clean" / f"{rec_id}.wav"
        dur = save_wav_16k(row["audio"], wav_path)
        if not is_valid_utterance(dur, norm_text, max_duration_sec=max_duration_sec)[0]:
            continue
        acc_sec += dur
        records.append(
            ManifestRecord(
                id=rec_id,
                audio_path=str(wav_path),
                text=norm_text,
                raw_text=raw_text,
                lang="eng",
                speaker_id=spk,
                dataset="librispeech_clean",
                split="train",
                duration_sec=round(dur, 4),
                sample_rate=TARGET_SR,
                sub_split="train.100",
            )
        )

    out_path = out_dir / "librispeech_clean_train.jsonl"
    write_manifest(records, out_path)
    return out_path


def parse_fleurs_tsv_and_tar(
    tsv_path: Path,
    tar_path: Path,
    *,
    cfg_name: str,
    iso: str,
    audio_dir: Path,
    limit: int | None = None,
    norm_cfg: NormalizationConfig | None = None,
) -> list[ManifestRecord]:
    """Pure parser for `google/fleurs` test TSV + `test.tar.gz` (unit-testable offline)."""
    ncfg = norm_cfg or NormalizationConfig()
    rows_by_file: dict[str, tuple[str, str]] = {}
    with tsv_path.open("r", encoding="utf-8") as fh:
        for idx, line in enumerate(fh):
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            rows_by_file[Path(parts[1]).name] = (parts[0] or str(idx), parts[2])

    records: list[ManifestRecord] = []
    with tarfile.open(tar_path, "r:gz") as tf:
        for member in tf:
            if not member.isfile():
                continue
            if limit is not None and len(records) >= limit:
                break
            bname = Path(member.name).name
            if bname not in rows_by_file:
                continue
            utt_id, raw_text = rows_by_file[bname]
            norm_text = normalize_text(raw_text, lang=iso, config=ncfg)
            if not norm_text:
                continue
            extracted = tf.extractfile(member)
            if extracted is None:
                continue
            rec_id = f"fleurs_{iso}_{utt_id}_{Path(bname).stem}"
            wav_path = audio_dir / "fleurs" / iso / f"{rec_id}.wav"
            dur = save_wav_16k(extracted.read(), wav_path)
            spk = canonicalize_speaker_id("fleurs", f"{utt_id}_{Path(bname).stem}", lang=iso)
            records.append(
                ManifestRecord(
                    id=rec_id,
                    audio_path=str(wav_path),
                    text=norm_text,
                    raw_text=raw_text,
                    lang=iso,
                    speaker_id=spk,
                    dataset="fleurs",
                    split="test",
                    duration_sec=round(dur, 4),
                    sample_rate=TARGET_SR,
                    sub_split=cfg_name,
                )
            )
    return records


def ingest_fleurs_eval(
    audio_dir: Path,
    out_dir: Path,
    *,
    langs: Sequence[str] | None = None,
    limit_per_lang: int | None = None,
    norm_cfg: NormalizationConfig | None = None,
) -> Path:
    """Download strictly eval-only FLEURS SA test sets directly via `hf_hub_download`."""
    from huggingface_hub import hf_hub_download

    wanted = {canonicalize_lang(x) for x in langs} if langs else None
    records: list[ManifestRecord] = []
    for cfg_name, iso in FLEURS_SA_CONFIGS.items():
        if wanted and iso not in wanted:
            continue
        tsv_p = Path(hf_hub_download("google/fleurs", f"data/{cfg_name}/test.tsv", repo_type="dataset"))
        tar_p = Path(
            hf_hub_download("google/fleurs", f"data/{cfg_name}/audio/test.tar.gz", repo_type="dataset")
        )
        records.extend(
            parse_fleurs_tsv_and_tar(
                tsv_p, tar_p, cfg_name=cfg_name, iso=iso, audio_dir=audio_dir, limit=limit_per_lang, norm_cfg=norm_cfg
            )
        )

    out_path = out_dir / "fleurs_eval_test.jsonl"
    write_manifest(records, out_path)
    return out_path


def ingest_odyssey_eval(
    audio_dir: Path,
    out_dir: Path,
    *,
    norm_cfg: NormalizationConfig | None = None,
) -> Path:
    """Download strictly eval-only 1h SA code-switching ZIP (`ODYSSEYAILABS/odyssey-sa-voice-corpus-v0.1`)."""
    from huggingface_hub import HfApi, hf_hub_download

    ncfg = norm_cfg or NormalizationConfig()
    api = HfApi()
    repo_files = api.list_repo_files("ODYSSEYAILABS/odyssey-sa-voice-corpus-v0.1", repo_type="dataset")
    zips = [f for f in repo_files if f.lower().endswith(".zip")]
    records: list[ManifestRecord] = []

    if zips:
        zip_p = Path(
            hf_hub_download("ODYSSEYAILABS/odyssey-sa-voice-corpus-v0.1", zips[0], repo_type="dataset")
        )
        with zipfile.ZipFile(zip_p, "r") as zf:
            names = zf.namelist()
            csvs = [n for n in names if n.lower().endswith((".csv", ".tsv", ".jsonl"))]
            by_base = {Path(n).name: n for n in names if n.lower().endswith((".wav", ".flac", ".mp3", ".ogg"))}
            for meta_name in csvs:
                raw_meta = zf.read(meta_name).decode("utf-8", errors="ignore")
                if meta_name.lower().endswith(".jsonl"):
                    rows_iter = [json.loads(ln) for ln in raw_meta.splitlines() if ln.strip()]
                else:
                    delim = "\t" if meta_name.lower().endswith(".tsv") else ","
                    rows_iter = list(csv.DictReader(io.StringIO(raw_meta), delimiter=delim))
                for idx, row in enumerate(rows_iter):
                    raw_text = str(_pick_first(row, ("transcript", "transcription", "text", "sentence"), ""))
                    audio_ref = str(_pick_first(row, ("audio", "file", "filename", "path", "audio_path"), ""))
                    member = audio_ref if audio_ref in names else by_base.get(Path(audio_ref).name)
                    if not member or not raw_text:
                        continue
                    lang_field = str(_pick_first(row, ("language", "primary_language", "lang"), "eng"))
                    primary = lang_field.replace("/", ",").replace("+", ",").split(",")[0].strip()
                    try:
                        iso = canonicalize_lang(primary)
                    except ValueError:
                        iso = "eng"
                    norm_text = normalize_text(raw_text, lang=iso, config=ncfg)
                    if not norm_text:
                        continue
                    rec_id = f"odyssey_{idx:05d}"
                    wav_path = audio_dir / "odyssey_eval" / f"{rec_id}.wav"
                    try:
                        dur = save_wav_16k(zf.read(member), wav_path)
                    except Exception:
                        continue
                    records.append(
                        ManifestRecord(
                            id=rec_id,
                            audio_path=str(wav_path),
                            text=norm_text,
                            raw_text=raw_text,
                            lang=iso,
                            speaker_id=canonicalize_speaker_id("odyssey_eval", str(row.get("speaker", idx)), lang=iso),
                            dataset="odyssey_eval",
                            split="test",
                            duration_sec=round(dur, 4),
                            sample_rate=TARGET_SR,
                            sub_split="preview",
                            is_code_switched=True,
                        )
                    )

    out_path = out_dir / "odyssey_cs_eval_test.jsonl"
    write_manifest(records, out_path)
    return out_path


def ingest_sunbird_eval(
    audio_dir: Path,
    out_dir: Path,
    *,
    langs: Sequence[str] | None = None,
    norm_cfg: NormalizationConfig | None = None,
) -> Path:
    """Download strictly eval-only SA slice (`afr, eng, nbl, sot, tsn, xho, zul`) of `Sunbird/speech-benchmark`."""
    from datasets import Audio, load_dataset
    from huggingface_hub import HfApi

    ncfg = norm_cfg or NormalizationConfig()
    selected = set(canonicalize_lang(x) for x in langs) if langs else set(SUNBIRD_SA_LANGS)
    api = HfApi()
    repo_files = api.list_repo_files("Sunbird/speech-benchmark", repo_type="dataset")
    records: list[ManifestRecord] = []

    for rel in sorted(repo_files):
        if not (rel.startswith("data/") and rel.endswith(".parquet")):
            continue
        subset = rel.split("/")[1]  # e.g. `zul_fleurs`, `afr_afrikaans30s`
        iso_prefix = subset.split("_", 1)[0]
        if iso_prefix not in selected:
            continue
        logger.info("Loading Sunbird/speech-benchmark subset %s (%s, eval-only)...", subset, iso_prefix)
        ds = load_dataset(
            "parquet",
            data_files=f"hf://datasets/Sunbird/speech-benchmark/{rel}",
            split="train",
            streaming=True,
        ).cast_column("audio", Audio(decode=False))
        for idx, row in enumerate(tqdm(ds, desc=f"Sunbird-eval {subset}")):
            raw_text = str(row.get("text", ""))
            norm_text = normalize_text(raw_text, lang=iso_prefix, config=ncfg)
            if not norm_text:
                continue
            rid = str(row.get("id", idx)).replace("/", "_")
            rec_id = f"sunbird_{subset}_{rid}"
            wav_path = audio_dir / "sunbird_eval" / iso_prefix / f"{rec_id}.wav"
            dur = save_wav_16k(row["audio"], wav_path)
            records.append(
                ManifestRecord(
                    id=rec_id,
                    audio_path=str(wav_path),
                    text=norm_text,
                    raw_text=raw_text,
                    lang=iso_prefix,
                    speaker_id=f"sunbird:{iso_prefix}:{rid}",
                    dataset="sunbird_eval",
                    split="test",
                    duration_sec=round(dur, 4),
                    sample_rate=TARGET_SR,
                    sub_split=subset,
                )
            )

    out_path = out_dir / "sunbird_sa_eval_test.jsonl"
    write_manifest(records, out_path)
    return out_path


def download_musan_and_rirs(aug_dir: Path) -> dict[str, Path]:
    """Download real `MUSAN` noise WAVs (`CC-BY-4.0`) + `OpenSLR-28` RIR WAVs (`Apache-2.0`)."""
    from huggingface_hub import hf_hub_download, snapshot_download

    musan_dir = aug_dir / "musan_noise"
    rirs_dir = aug_dir / "rirs_noises"
    musan_dir.mkdir(parents=True, exist_ok=True)
    rirs_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Downloading bilguun/musan-noise (CC-BY-4.0)...")
    snapshot_download(
        repo_id="bilguun/musan-noise",
        repo_type="dataset",
        local_dir=str(musan_dir),
        allow_patterns=["noise/**/*.wav"],
    )

    logger.info("Downloading EaseZh/rirs_noises (Apache-2.0)...")
    rir_zip = Path(hf_hub_download("EaseZh/rirs_noises", "rirs_noises.zip", repo_type="dataset"))
    with zipfile.ZipFile(rir_zip, "r") as zf:
        for member in zf.namelist():
            if member.lower().endswith(".wav") and "pointsource_noises" not in member.lower():
                target = rirs_dir / member
                if not target.exists():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(zf.read(member))

    return {"musan_dir": musan_dir, "rirs_dir": rirs_dir}
