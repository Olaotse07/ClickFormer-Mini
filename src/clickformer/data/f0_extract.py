"""Clean-audio 50 Hz F0 / Voicing Distillation Target Extractor (Module 2).

Extracts speaker-relative `(rel_log_f0, delta_f0, voicing)` strictly at the exact valid-conv
frame centers of OmniASR and Module 2 (`t_k = (200 + 320 * k) / 16000`), saving compact
`float16` `.npy` caches (`shape: (T_enc, 3)`) on disk BEFORE training starts!

Backends:
- `"parselmouth"` (Praat autocorrelation via `praat-parselmouth`): preferred high-accuracy backend
  on Linux GPU training pods (`uv sync --extra pitch`).
- `"autocorr"` (pure-NumPy normalized autocorrelation tracker): deterministic zero-dependency
  fallback for macOS CI / environments without Praat installed.
- `"auto"`: automatically uses `parselmouth` when installed, else `"autocorr"`.
"""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from clickformer.data.augment import resample_audio
from clickformer.data.splits import ManifestRecord
from clickformer.model.click_cnn import OMNIASR_RF, OMNIASR_STRIDE, omniasr_output_length
from clickformer.model.pitch_branch import (
    normalize_speaker_relative_f0,
    pitch_frame_center_timestamps,
)


def _has_parselmouth() -> bool:
    try:
        import parselmouth  # noqa: F401
    except ImportError:
        return False
    return True


def _extract_f0_parselmouth(
    waveform_1d: np.ndarray,
    frame_times: np.ndarray,
    *,
    sample_rate: int = 16000,
    f0_min_hz: float = 50.0,
    f0_max_hz: float = 600.0,
) -> tuple[np.ndarray, np.ndarray]:
    import parselmouth

    snd = parselmouth.Sound(waveform_1d.astype(np.float64), sampling_frequency=float(sample_rate))
    pitch = snd.to_pitch_ac(
        time_step=0.01,
        pitch_floor=float(f0_min_hz),
        pitch_ceiling=float(f0_max_hz),
    )
    n_frames = frame_times.shape[0]
    f0_hz = np.zeros(n_frames, dtype=np.float32)
    voicing = np.zeros(n_frames, dtype=np.float32)
    for k, t_k in enumerate(frame_times):
        val = pitch.get_value_at_time(float(t_k))
        if val is not None and np.isfinite(val) and val > 0.0:
            f0_hz[k] = float(val)
            voicing[k] = 1.0
    return f0_hz, voicing


def _extract_f0_autocorr(
    waveform_1d: np.ndarray,
    frame_times: np.ndarray,
    *,
    sample_rate: int = 16000,
    f0_min_hz: float = 50.0,
    f0_max_hz: float = 600.0,
    voicing_corr_thresh: float = 0.45,
    rms_floor: float = 0.008,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic pure-NumPy normalized autocorrelation F0 estimator centered on each `t_k`."""
    wav = np.asarray(waveform_1d, dtype=np.float32).reshape(-1)
    n_samples = wav.shape[0]
    n_frames = frame_times.shape[0]

    min_lag = max(1, int(np.floor(sample_rate / f0_max_hz)))
    max_lag = max(min_lag + 2, int(np.ceil(sample_rate / f0_min_hz)))
    # Window large enough to hold >2 periods of f0_min_hz
    win_len = max(OMNIASR_RF, 2 * max_lag + 64)
    half_win = win_len // 2
    window = np.hanning(win_len).astype(np.float32)

    f0_hz = np.zeros(n_frames, dtype=np.float32)
    voicing = np.zeros(n_frames, dtype=np.float32)

    for k, t_k in enumerate(frame_times):
        center = int(round(float(t_k) * sample_rate))
        start = center - half_win
        end = start + win_len

        if start < 0 or end > n_samples:
            seg = np.zeros(win_len, dtype=np.float32)
            src_s = max(0, start)
            src_e = min(n_samples, end)
            dst_s = src_s - start
            seg[dst_s : dst_s + (src_e - src_s)] = wav[src_s:src_e]
        else:
            seg = wav[start:end]

        seg = seg - float(np.mean(seg))
        rms = float(np.sqrt(np.mean(seg * seg)))
        if rms < rms_floor:
            continue

        wseg = seg * window
        # Fast FFT autocorrelation
        nfft = 1 << int(np.ceil(np.log2(2 * win_len)))
        spec = np.fft.rfft(wseg, n=nfft)
        ac = np.fft.irfft(spec * np.conj(spec), n=nfft)[: max_lag + 1]
        energy0 = float(ac[0])
        if energy0 <= 1e-10:
            continue

        norm_ac = ac[min_lag : max_lag + 1] / energy0
        best_rel_idx = int(np.argmax(norm_ac))
        best_corr = float(norm_ac[best_rel_idx])

        if best_corr >= voicing_corr_thresh:
            lag = min_lag + best_rel_idx
            # Parabolic peak refinement for sub-sample frequency precision
            if 0 < best_rel_idx < len(norm_ac) - 1:
                y0 = float(norm_ac[best_rel_idx - 1])
                y1 = float(norm_ac[best_rel_idx])
                y2 = float(norm_ac[best_rel_idx + 1])
                denom = y0 - 2.0 * y1 + y2
                if abs(denom) > 1e-9:
                    lag_refined = lag + 0.5 * (y0 - y2) / denom
                else:
                    lag_refined = float(lag)
            else:
                lag_refined = float(lag)

            if lag_refined > 0.0:
                f0_hz[k] = float(sample_rate) / lag_refined
                voicing[k] = 1.0

    return f0_hz, voicing


def extract_f0_frame_aligned(
    waveform_1d: np.ndarray,
    *,
    sample_rate: int = 16000,
    f0_min_hz: float = 50.0,
    f0_max_hz: float = 600.0,
    backend: str = "auto",
) -> np.ndarray:
    """Extract speaker-relative `(rel_log_f0, delta_f0, voicing)` at exact OmniASR frame centers.

    Returns:
        `np.ndarray` of shape `(T_enc, 3)` and dtype `float16`, where:
          `[:, 0]` = speaker-relative normalized log-F0 (0 on unvoiced frames)
          `[:, 1]` = causal first-order delta log-F0 (0 if current or prev frame unvoiced)
          `[:, 2]` = binary voicing mask in `{0.0, 1.0}`
    """
    wav = np.asarray(waveform_1d, dtype=np.float32).reshape(-1)
    if wav.shape[0] < OMNIASR_RF:
        return np.zeros((0, 3), dtype=np.float16)

    t_enc = int(omniasr_output_length(wav.shape[0]))
    frame_times = pitch_frame_center_timestamps(t_enc, sample_rate=sample_rate).numpy()

    chosen = backend.lower()
    if chosen == "auto":
        chosen = "parselmouth" if _has_parselmouth() else "autocorr"

    if chosen == "parselmouth":
        f0_hz, voicing = _extract_f0_parselmouth(
            wav, frame_times, sample_rate=sample_rate, f0_min_hz=f0_min_hz, f0_max_hz=f0_max_hz
        )
    elif chosen == "autocorr":
        f0_hz, voicing = _extract_f0_autocorr(
            wav, frame_times, sample_rate=sample_rate, f0_min_hz=f0_min_hz, f0_max_hz=f0_max_hz
        )
    else:
        raise ValueError(f"Unknown F0 backend {backend!r}. Expected 'auto', 'parselmouth', or 'autocorr'.")

    rel_log_f0, delta_f0 = normalize_speaker_relative_f0(
        torch.from_numpy(f0_hz), torch.from_numpy(voicing)
    )
    stacked = np.stack(
        [
            rel_log_f0.numpy().astype(np.float32),
            delta_f0.numpy().astype(np.float32),
            voicing.astype(np.float32),
        ],
        axis=-1,
    )
    return stacked.astype(np.float16)


def save_f0_cache(f0_features: np.ndarray, path: str | Path) -> Path:
    """Save `(T_enc, 3)` float16 F0 target array to a `.npy` file."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(str(out), np.asarray(f0_features, dtype=np.float16))
    return out


def load_f0_cache(path: str | Path) -> np.ndarray:
    """Load `(T_enc, 3)` F0 target array as `float32` for training."""
    arr = np.load(str(path))
    return np.asarray(arr, dtype=np.float32)


def _worker_extract_one(task: tuple[str, str, str, int, bool, str]) -> tuple[str, str]:
    rec_id, audio_path, out_path, target_sr, is_empty_noise, backend = task
    out = Path(out_path)
    if out.exists():
        return rec_id, str(out)

    if is_empty_noise:
        info = sf.info(audio_path) if Path(audio_path).exists() else None
        n_samples = int(info.frames * target_sr / info.samplerate) if info is not None else OMNIASR_RF
        t_enc = max(1, (max(n_samples, OMNIASR_RF) - OMNIASR_RF) // OMNIASR_STRIDE + 1)
        save_f0_cache(np.zeros((t_enc, 3), dtype=np.float16), out)
        return rec_id, str(out)

    audio, sr = sf.read(audio_path, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != target_sr:
        audio = resample_audio(audio, sr, target_sr)

    feats = extract_f0_frame_aligned(audio, sample_rate=target_sr, backend=backend)
    save_f0_cache(feats, out)
    return rec_id, str(out)


def extract_f0_for_manifest(
    records: Sequence[ManifestRecord],
    cache_dir: str | Path,
    *,
    target_sr: int = 16000,
    backend: str = "auto",
    num_workers: int = 1,
) -> list[ManifestRecord]:
    """Batch-extract frame-aligned F0 targets for a manifest, updating each record's `f0_path`."""
    root = Path(cache_dir)
    root.mkdir(parents=True, exist_ok=True)

    tasks: list[tuple[str, str, str, int, bool, str]] = []
    for rec in records:
        safe_id = rec.id.replace("/", "_").replace(":", "_")
        out_path = str(root / rec.lang / f"{safe_id}.npy")
        tasks.append((rec.id, rec.audio_path, out_path, target_sr, rec.is_empty_noise, backend))

    id_to_f0: dict[str, str] = {}
    if num_workers <= 1:
        for t in tasks:
            rid, fpath = _worker_extract_one(t)
            id_to_f0[rid] = fpath
    else:
        with ProcessPoolExecutor(max_workers=num_workers) as pool:
            for rid, fpath in pool.map(_worker_extract_one, tasks):
                id_to_f0[rid] = fpath

    updated: list[ManifestRecord] = []
    for rec in records:
        data = rec.to_dict()
        data["f0_path"] = id_to_f0[rec.id]
        updated.append(ManifestRecord.from_dict(data))
    return updated
