"""Offline unit tests for ClickFormer-Mini dataset download & ingestion adapters."""

from __future__ import annotations

import csv
import io
import tarfile
import zipfile
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from clickformer.data.ingest import (
    DATASET_REGISTRY,
    parse_afrivoice_ndebele_rows,
    parse_basis_scripted_rows,
    parse_fleurs_tsv_and_tar,
    parse_lwazi_archive,
    parse_lwazi_speaker_id,
    save_wav_16k,
)
from scripts.download_and_ingest import resolve_dataset_selection
from scripts.prepare_all_data import FORBIDDEN_TRAIN_DATASETS


def _make_wav_bytes(*, sr: int = 48000, dur_sec: float = 1.2) -> bytes:
    t = np.arange(int(sr * dur_sec), dtype=np.float32) / float(sr)
    wav = (0.25 * np.sin(2.0 * np.pi * 200.0 * t)).astype(np.float32)
    buf = io.BytesIO()
    sf.write(buf, wav, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def test_registry_firewall_and_selection_excludes_afriswitch() -> None:
    # AfriSwitch must be omitted from the ingestion registry and blocked in training firewall
    assert "afriswitch" not in DATASET_REGISTRY
    assert "afriswitch" in FORBIDDEN_TRAIN_DATASETS
    assert "openslr-32" in FORBIDDEN_TRAIN_DATASETS
    assert "vixsd" in FORBIDDEN_TRAIN_DATASETS
    assert "common_voice" not in FORBIDDEN_TRAIN_DATASETS  # CC0-1.0 is Apache-2.0 clean!

    # Key newly audited datasets are registered
    assert "afrivoice_nde" in DATASET_REGISTRY
    assert "common_voice_sa" in DATASET_REGISTRY
    assert "sunbird_eval" in DATASET_REGISTRY
    assert "musan_rirs" in DATASET_REGISTRY

    open_keys = resolve_dataset_selection(["open"])
    assert "afrivoice_nde" in open_keys and "nchlt" in open_keys and "basis_scripted" not in open_keys
    assert resolve_dataset_selection(["all"]) == list(DATASET_REGISTRY.keys())

    with pytest.raises(ValueError):
        resolve_dataset_selection(["afriswitch"])


def test_parse_basis_scripted_and_afrivoice_ndebele_rows(tmp_path: Path) -> None:
    wav_48k = _make_wav_bytes(sr=48000, dur_sec=1.5)

    basis_rows = [
        {
            "recording_id": "rec1",
            "speaker_id": "spk_01",
            "given_line": "!Gâi tsēs [sigh]!",
            "duration_s": 1.5,
            "audio": {"bytes": wav_48k},
        },
        {
            "recording_id": "rec_too_long",
            "speaker_id": "spk_01",
            "given_line": "ǃgâi tsēs",
            "duration_s": 25.0,
            "audio": {"bytes": wav_48k},
        },
    ]
    b_recs, skipped = parse_basis_scripted_rows(
        basis_rows,
        cfg_name="read-naq",
        part="read",
        iso="naq",
        audio_dir=tmp_path / "basis",
        max_duration_sec=15.0,
    )
    assert len(b_recs) == 1 and skipped == 1
    assert b_recs[0].text == "ǃgâi tsēs"
    assert b_recs[0].speaker_id == "basis:spk_01"
    assert sf.info(b_recs[0].audio_path).samplerate == 16000

    # Northern/Zimbabwean Ndebele (`nde`) Afrivoice V2 Parquet row parsing
    afri_rows = [
        {
            "id": "nd_001",
            "voice_creator_id": "vc_99",
            "transcription": "Abantwana bayafunda esikolweni",
            "category": "Education",
            "audio": {"bytes": wav_48k},
        }
    ]
    a_recs = parse_afrivoice_ndebele_rows(
        afri_rows, split_target="train", audio_dir=tmp_path / "afrivoice", max_hours=1.0
    )
    assert len(a_recs) == 1
    assert a_recs[0].lang == "nde"
    assert a_recs[0].dataset == "afrivoice_v2"
    assert a_recs[0].speaker_id == "afrivoice_v2:vc_99"
    assert a_recs[0].text == "abantwana bayafunda esikolweni"


def test_parse_lwazi_zip_and_fleurs_tsv_tar(tmp_path: Path) -> None:
    wav_8k = _make_wav_bytes(sr=8000, dur_sec=1.5)
    wav_16k = _make_wav_bytes(sr=16000, dur_sec=1.5)

    # 1. Mock Lwazi metadata.csv + zip archive
    csv_path = tmp_path / "metadata.csv"
    zip_path = tmp_path / "lwazi.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("isizulu/zul_spk04/utt1.wav", wav_8k)
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["file_name", "Language", "Audio", "duration", "transcription"])
        w.writeheader()
        w.writerow(
            {
                "file_name": "utt1",
                "Language": "isiZulu",
                "Audio": "isizulu/zul_spk04/utt1.wav",
                "duration": "1.5",
                "transcription": "Ngicela amanzi apholile",
            }
        )

    assert parse_lwazi_speaker_id("isizulu/zul_spk04/utt1.wav", "zul") == "lwazi:zul_spk04"
    lwazi_recs = parse_lwazi_archive(csv_path, zip_path, tmp_path / "audio")
    assert len(lwazi_recs) == 1
    assert lwazi_recs[0].is_telephony is True
    assert lwazi_recs[0].lang == "zul"
    assert sf.info(lwazi_recs[0].audio_path).samplerate == 16000

    # 2. Mock FLEURS test.tsv + test.tar.gz
    tsv_path = tmp_path / "test.tsv"
    tsv_path.write_text("101\tclip1.wav\tGoeie môre almal\tgoeie more almal\n", encoding="utf-8")
    tar_path = tmp_path / "test.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tf:
        ti = tarfile.TarInfo(name="test/clip1.wav")
        ti.size = len(wav_16k)
        tf.addfile(ti, io.BytesIO(wav_16k))

    fleurs_recs = parse_fleurs_tsv_and_tar(
        tsv_path, tar_path, cfg_name="af_za", iso="afr", audio_dir=tmp_path / "audio"
    )
    assert len(fleurs_recs) == 1
    assert fleurs_recs[0].split == "test"
    assert fleurs_recs[0].lang == "afr"
    assert fleurs_recs[0].text == "goeie môre almal"

    # Caching guard: second call to save_wav_16k returns cached duration without rewriting
    cached_dur = save_wav_16k(b"ignored_since_cached", Path(fleurs_recs[0].audio_path))
    assert abs(cached_dur - 1.5) < 0.05
