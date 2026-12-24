"""On-the-fly South African telephony, MUSAN/RIR reverberation, and empty-noise augmentation.

CRITICAL ALIGNMENT INVARIANT:
All waveform augmentations here are strictly **length-preserving** and **pitch-preserving**
(NO speed perturbation or pitch shifting after clean F0 target extraction!), so cached
clean-audio `F0` targets remain aligned to every exact 20 ms encoder frame!

Channels simulated (pure NumPy + SciPy, zero external codec binaries):
1. 8 kHz narrowband PSTN telephony (`16 kHz -> 8 kHz -> 16 kHz` + 300-3400 Hz bandpass + G.711 mu-law).
2. Additive ambient/MUSAN noise at configurable SNR (8-25 dB) + Room Impulse Response (RIR)
   direct-path-aligned convolution (loads real WAV RIR/MUSAN pools when provided, with realistic
   synthetic pink/brown noise & exponentially-decaying RIR fallbacks).
3. Empty-target silence / dead-air / transient line-pop synthesis (`text=""`, `U=0`) so Module 1
   (`CausalClickTransientCNN`) learns to reject non-speech pops and never hallucinates clicks.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import butter, fftconvolve, resample_poly, sosfilt


@dataclass(frozen=True)
class TelephonyAugmentConfig:
    """Configuration for 8 kHz PSTN / call-center narrowband channel degradation."""

    prob: float = 0.22
    target_sr: int = 16000
    telephony_sr: int = 8000
    bandpass_low_hz: float = 300.0
    bandpass_high_hz: float = 3400.0
    apply_bandpass: bool = True
    apply_mulaw: bool = True
    mulaw_mu: int = 255
    noise_prob: float = 0.85
    snr_db_min: float = 10.0
    snr_db_max: float = 25.0
    gain_db_min: float = -6.0
    gain_db_max: float = 4.0


@dataclass(frozen=True)
class ClickFormerAugmentConfig:
    """Combined post-F0 training augmentation config (telephony + mobile/WhatsApp + MUSAN/RIR)."""

    telephony: TelephonyAugmentConfig = TelephonyAugmentConfig()
    musan_rir_prob: float = 0.25
    rir_prob: float = 0.50
    musan_snr_db_min: float = 8.0
    musan_snr_db_max: float = 22.0
    mobile_codec_prob: float = 0.15   # WhatsApp low-bitrate Opus / mobile mic AGC + bandpass
    packet_loss_prob: float = 0.12    # GSM / VoLTE cellular micro-dropouts (20-80 ms)
    empty_noise_prob: float = 0.015
    target_sr: int = 16000


def resample_audio(
    waveform: np.ndarray,
    orig_sr: int,
    target_sr: int,
) -> np.ndarray:
    """Resample 1D float32 audio cleanly using polyphase filtering."""
    wav = np.asarray(waveform, dtype=np.float32)
    if orig_sr == target_sr or wav.size == 0:
        return wav.copy()
    gcd = int(np.gcd(orig_sr, target_sr))
    up = target_sr // gcd
    down = orig_sr // gcd
    return resample_poly(wav, up, down).astype(np.float32)


def apply_narrowband_8k(
    waveform: np.ndarray,
    *,
    orig_sr: int = 16000,
    telephony_sr: int = 8000,
    bandpass_low_hz: float = 300.0,
    bandpass_high_hz: float = 3400.0,
    apply_bandpass: bool = True,
) -> np.ndarray:
    """Downsample to 8 kHz (+ 300-3400 Hz PSTN bandpass) and upsample back preserving exact length."""
    wav = np.asarray(waveform, dtype=np.float32)
    orig_len = wav.shape[0]
    if orig_len == 0:
        return wav.copy()

    down = resample_audio(wav, orig_sr, telephony_sr)
    if apply_bandpass and down.shape[0] > 16:
        nyq = telephony_sr / 2.0
        low = max(bandpass_low_hz / nyq, 1e-4)
        high = min(bandpass_high_hz / nyq, 0.99)
        if low < high:
            sos = butter(4, [low, high], btype="bandpass", output="sos")
            down = sosfilt(sos, down).astype(np.float32)

    up = resample_audio(down, telephony_sr, orig_sr)
    if up.shape[0] > orig_len:
        up = up[:orig_len]
    elif up.shape[0] < orig_len:
        up = np.pad(up, (0, orig_len - up.shape[0]), mode="constant")
    return up.astype(np.float32)


def apply_mulaw_codec(waveform: np.ndarray, *, mu: int = 255) -> np.ndarray:
    """Simulate G.711 mu-law 8-bit logarithmic companding quantization."""
    wav = np.clip(np.asarray(waveform, dtype=np.float32), -1.0, 1.0)
    if wav.size == 0:
        return wav.copy()

    mu_f = float(mu)
    encoded = np.sign(wav) * np.log1p(mu_f * np.abs(wav)) / np.log1p(mu_f)
    quantized = np.round((encoded + 1.0) * 0.5 * mu_f) / mu_f * 2.0 - 1.0
    decoded = np.sign(quantized) * (1.0 / mu_f) * (np.power(1.0 + mu_f, np.abs(quantized)) - 1.0)
    return np.clip(decoded, -1.0, 1.0).astype(np.float32)


def _generate_colored_noise(length: int, rng: np.random.Generator, pink: bool = True) -> np.ndarray:
    """Generate zero-mean white or pink-tilted ambient/line noise."""
    white = rng.standard_normal(length).astype(np.float32)
    if not pink or length < 16:
        return white
    freqs = np.fft.rfftfreq(length)
    spectrum = np.fft.rfft(white)
    scale = np.ones_like(freqs)
    scale[1:] = 1.0 / np.sqrt(freqs[1:] * length)
    return np.fft.irfft(spectrum * scale, n=length).astype(np.float32)


def add_snr_noise(
    waveform: np.ndarray,
    *,
    snr_db: float,
    rng: np.random.Generator | None = None,
    noise: np.ndarray | None = None,
) -> np.ndarray:
    """Mix additive noise into `waveform` at exact target SNR (dB), preserving exact length."""
    wav = np.asarray(waveform, dtype=np.float32)
    if wav.size == 0:
        return wav.copy()

    sig_power = float(np.mean(wav * wav))
    if sig_power < 1e-12:
        return wav.copy()

    gen = rng or np.random.default_rng()
    if noise is None:
        use_pink = bool(gen.integers(0, 2))
        noise_arr = _generate_colored_noise(wav.shape[0], gen, pink=use_pink)
    else:
        noise_arr = np.asarray(noise, dtype=np.float32).reshape(-1)
        if noise_arr.shape[0] < wav.shape[0]:
            reps = int(np.ceil(wav.shape[0] / max(noise_arr.shape[0], 1)))
            noise_arr = np.tile(noise_arr, reps)[: wav.shape[0]]
        else:
            start = int(gen.integers(0, noise_arr.shape[0] - wav.shape[0] + 1))
            noise_arr = noise_arr[start : start + wav.shape[0]]

    noise_power = float(np.mean(noise_arr * noise_arr))
    if noise_power < 1e-12:
        return wav.copy()

    target_noise_power = sig_power / (10.0 ** (snr_db / 10.0))
    scaled_noise = noise_arr * np.sqrt(target_noise_power / noise_power)
    return np.clip(wav + scaled_noise, -1.0, 1.0).astype(np.float32)


def generate_synthetic_rir(
    rng: np.random.Generator,
    *,
    sample_rate: int = 16000,
    rt60_sec: float | None = None,
) -> np.ndarray:
    """Generate a lightweight direct-path-aligned synthetic room impulse response (RIR)."""
    rt60 = float(rng.uniform(0.12, 0.55)) if rt60_sec is None else float(rt60_sec)
    length = max(64, int(rt60 * sample_rate))
    t = np.arange(length, dtype=np.float32) / float(sample_rate)
    decay = np.exp(-6.907755 * t / max(rt60, 0.05))
    tail = rng.standard_normal(length).astype(np.float32) * decay * 0.25
    # Direct path impulse strictly at index 0 -> zero timestamp shift!
    rir = tail
    rir[0] = 1.0
    norm = float(np.sqrt(np.sum(rir * rir))) + 1e-8
    return (rir / norm).astype(np.float32)


def apply_rir_convolution(
    waveform: np.ndarray,
    rir: np.ndarray,
    *,
    wet_mix: float = 1.0,
) -> np.ndarray:
    """Convolve `waveform` with `rir` aligned to direct-path peak so frame timestamps never drift."""
    wav = np.asarray(waveform, dtype=np.float32)
    orig_len = wav.shape[0]
    if orig_len == 0 or rir.size == 0:
        return wav.copy()

    rir_1d = np.asarray(rir, dtype=np.float32).reshape(-1)
    peak_idx = int(np.argmax(np.abs(rir_1d)))
    rir_norm = rir_1d / (float(np.sqrt(np.sum(rir_1d * rir_1d))) + 1e-8)

    conv = fftconvolve(wav, rir_norm, mode="full").astype(np.float32)
    aligned = conv[peak_idx : peak_idx + orig_len]
    if aligned.shape[0] < orig_len:
        aligned = np.pad(aligned, (0, orig_len - aligned.shape[0]))

    # Match input RMS so reverberation doesn't distort loudness wildly
    in_rms = float(np.sqrt(np.mean(wav * wav))) + 1e-8
    out_rms = float(np.sqrt(np.mean(aligned * aligned))) + 1e-8
    aligned = aligned * (in_rms / out_rms)

    blended = (1.0 - wet_mix) * wav + wet_mix * aligned
    return np.clip(blended, -1.0, 1.0).astype(np.float32)


def synthesize_empty_noise_clip(
    length_samples: int,
    *,
    rng: np.random.Generator | None = None,
    sample_rate: int = 16000,
    include_transient_pops: bool = True,
) -> np.ndarray:
    """Synthesize a realistic non-speech clip (silence, line-static, ambient hum + mic/line pops).

    Used for the 1-2% empty-target (`text=""`, `U=0`) training clips so Module 1's 5 ms
    Click-Transient CNN learns to reject broadband line clicks/taps and never hallucinates text.
    """
    gen = rng or np.random.default_rng()
    n = max(400, int(length_samples))
    mode = int(gen.integers(0, 3))

    if mode == 0:
        # Near-silent dead air / low-level thermal floor
        clip = gen.standard_normal(n).astype(np.float32) * float(gen.uniform(1e-4, 4e-3))
    elif mode == 1:
        # Pink ambient room tone + optional 50 Hz SA mains hum
        clip = _generate_colored_noise(n, gen, pink=True)
        clip = clip / (float(np.std(clip)) + 1e-6) * float(gen.uniform(0.005, 0.04))
        t = np.arange(n, dtype=np.float32) / float(sample_rate)
        hum = np.sin(2.0 * np.pi * 50.0 * t).astype(np.float32) * float(gen.uniform(0.0, 0.015))
        clip = clip + hum
    else:
        # Telephony narrowband line static
        raw = gen.standard_normal(n).astype(np.float32) * float(gen.uniform(0.01, 0.05))
        clip = apply_narrowband_8k(raw, orig_sr=sample_rate)

    if include_transient_pops and float(gen.random()) < 0.7:
        # Inject 1-4 sharp 1-4 ms broadband impulses (simulating mic taps / line pops / keyboard clicks)
        num_pops = int(gen.integers(1, 5))
        for _ in range(num_pops):
            pop_len = int(gen.integers(16, 64))  # 1-4 ms @ 16 kHz
            if n <= pop_len + 10:
                continue
            pos = int(gen.integers(0, n - pop_len))
            env = np.exp(-np.linspace(0.0, 5.0, pop_len, dtype=np.float32))
            pop = gen.standard_normal(pop_len).astype(np.float32) * env * float(gen.uniform(0.15, 0.65))
            clip[pos : pos + pop_len] += pop

    return np.clip(clip, -1.0, 1.0).astype(np.float32)


def apply_telephony_degradation(
    waveform: np.ndarray,
    *,
    config: TelephonyAugmentConfig | None = None,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Unconditionally apply full 8 kHz telephony channel degradation preserving exact length."""
    cfg = config or TelephonyAugmentConfig()
    gen = rng or np.random.default_rng()

    out = np.asarray(waveform, dtype=np.float32)
    if out.size == 0:
        return out.copy()

    gain_db = float(gen.uniform(cfg.gain_db_min, cfg.gain_db_max))
    out = np.clip(out * (10.0 ** (gain_db / 20.0)), -1.0, 1.0)

    if float(gen.random()) < cfg.noise_prob:
        snr_db = float(gen.uniform(cfg.snr_db_min, cfg.snr_db_max))
        out = add_snr_noise(out, snr_db=snr_db, rng=gen)

    out = apply_narrowband_8k(
        out,
        orig_sr=cfg.target_sr,
        telephony_sr=cfg.telephony_sr,
        bandpass_low_hz=cfg.bandpass_low_hz,
        bandpass_high_hz=cfg.bandpass_high_hz,
        apply_bandpass=cfg.apply_bandpass,
    )

    if cfg.apply_mulaw:
        out = apply_mulaw_codec(out, mu=cfg.mulaw_mu)

    return np.clip(out, -1.0, 1.0).astype(np.float32)


def apply_packet_loss_dropout(
    waveform: np.ndarray,
    *,
    sample_rate: int = 16000,
    min_bursts: int = 1,
    max_bursts: int = 3,
    min_burst_ms: float = 20.0,
    max_burst_ms: float = 80.0,
    fade_ms: float = 4.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Simulate GSM/VoLTE cellular packet-loss micro-dropouts (strictly length- & F0-preserving).

    Applies 1-3 short `20-80 ms` signal attenuations with smooth cosine ramps (preventing
    artificial DC clicks) so ClickFormer-Mini stays resilient on choppy South African mobile calls.
    """
    out = np.asarray(waveform, dtype=np.float32).copy().reshape(-1)
    n = out.shape[0]
    min_len = int(round(sample_rate * min_burst_ms / 1000.0))
    if n <= min_len * 2:
        return out

    gen = rng or np.random.default_rng()
    num_bursts = int(gen.integers(min_bursts, max_bursts + 1))
    fade = max(2, int(round(sample_rate * fade_ms / 1000.0)))

    for _ in range(num_bursts):
        burst_ms = float(gen.uniform(min_burst_ms, max_burst_ms))
        b_len = min(int(round(sample_rate * burst_ms / 1000.0)), n // 4)
        if b_len <= 4:
            continue
        start = int(gen.integers(0, n - b_len))
        # Attenuate to 0-8% residual comfort noise rather than hard-zeroing (matches AMR/Opus PLC)
        floor_gain = float(gen.uniform(0.0, 0.08))
        env = np.full(b_len, floor_gain, dtype=np.float32)
        f_len = min(fade, b_len // 3)
        if f_len >= 2:
            ramp = 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, f_len, dtype=np.float32)))
            env[:f_len] = floor_gain + (1.0 - floor_gain) * ramp
            env[-f_len:] = floor_gain + (1.0 - floor_gain) * ramp[::-1]
        out[start : start + b_len] *= env

    return np.clip(out, -1.0, 1.0).astype(np.float32)


def apply_whatsapp_mobile_codec(
    waveform: np.ndarray,
    *,
    sample_rate: int = 16000,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Simulate low-bitrate WhatsApp Opus (`12-16 kbps`) & mobile mic AGC (length- & F0-preserving).

    Combines mobile bandwidth limiting (`150-5500 Hz`), soft-clip dynamic compression (`tanh` AGC),
    and subtle perceptual quantization noise without shifting frame timestamps or F0 contours.
    """
    wav = np.asarray(waveform, dtype=np.float32).reshape(-1)
    n = wav.shape[0]
    if n < 32:
        return wav.copy()

    gen = rng or np.random.default_rng()
    nyq = sample_rate / 2.0
    low_hz = float(gen.uniform(120.0, 260.0))
    high_hz = float(gen.uniform(3800.0, 5800.0))
    sos = butter(4, [max(low_hz / nyq, 1e-4), min(high_hz / nyq, 0.98)], btype="bandpass", output="sos")
    out = sosfilt(sos, wav).astype(np.float32)

    # Mobile microphone AGC soft saturation + slight low-bitrate spectral quantization floor
    drive = float(gen.uniform(1.3, 2.6))
    rms_before = float(np.sqrt(np.mean(out * out))) + 1e-8
    out = np.tanh(out * drive).astype(np.float32)
    rms_after = float(np.sqrt(np.mean(out * out))) + 1e-8
    out = out * (rms_before / rms_after)

    # Mild 7-bit-equivalent low-bitrate quantization grain
    levels = float(gen.choice([64, 96, 128]))
    out = np.round(np.clip(out, -1.0, 1.0) * levels) / levels
    return np.clip(out, -1.0, 1.0).astype(np.float32)


class ClickFormerAudioAugmenter:
    """Length- and pitch-preserving stochastic augmenter for Phase 2 training.

    Applies optional MUSAN/RIR reverberation and/or 8 kHz PSTN telephony degradation
    without shifting frame timestamps or altering F0 contour alignment.
    """

    def __init__(
        self,
        config: ClickFormerAugmentConfig | None = None,
        *,
        musan_noise_paths: Sequence[str | Path] | None = None,
        rir_paths: Sequence[str | Path] | None = None,
        seed: int = 42,
    ) -> None:
        self.config = config or ClickFormerAugmentConfig()
        self.musan_paths = [Path(p) for p in (musan_noise_paths or []) if Path(p).exists()]
        self.rir_paths = [Path(p) for p in (rir_paths or []) if Path(p).exists()]
        self.rng = np.random.default_rng(seed)

    def _load_random_wav(self, paths: list[Path]) -> np.ndarray | None:
        if not paths:
            return None
        chosen = paths[int(self.rng.integers(0, len(paths)))]
        audio, sr = sf.read(str(chosen), dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        if sr != self.config.target_sr:
            audio = resample_audio(audio, sr, self.config.target_sr)
        return audio

    def __call__(
        self,
        waveform: np.ndarray,
        *,
        is_telephony: bool = False,
        is_empty_noise: bool = False,
    ) -> np.ndarray:
        wav = np.asarray(waveform, dtype=np.float32).reshape(-1)
        if wav.size == 0 or is_empty_noise:
            return wav.copy()

        out = wav
        # 1. Optional room reverberation + ambient/MUSAN noise (strictly timestamp-preserving)
        if self.config.musan_rir_prob > 0.0 and float(self.rng.random()) < self.config.musan_rir_prob:
            if float(self.rng.random()) < self.config.rir_prob:
                rir = self._load_random_wav(self.rir_paths)
                if rir is None:
                    rir = generate_synthetic_rir(self.rng, sample_rate=self.config.target_sr)
                out = apply_rir_convolution(out, rir, wet_mix=float(self.rng.uniform(0.3, 0.85)))

            noise = self._load_random_wav(self.musan_paths)
            snr_db = float(
                self.rng.uniform(self.config.musan_snr_db_min, self.config.musan_snr_db_max)
            )
            out = add_snr_noise(out, snr_db=snr_db, rng=self.rng, noise=noise)

        # 2. Optional 8 kHz PSTN telephony OR WhatsApp/mobile codec degradation
        if (
            not is_telephony
            and self.config.telephony.prob > 0.0
            and float(self.rng.random()) < self.config.telephony.prob
        ):
            out = apply_telephony_degradation(out, config=self.config.telephony, rng=self.rng)
        elif (
            not is_telephony
            and self.config.mobile_codec_prob > 0.0
            and float(self.rng.random()) < self.config.mobile_codec_prob
        ):
            out = apply_whatsapp_mobile_codec(out, sample_rate=self.config.target_sr, rng=self.rng)

        # 3. Optional cellular packet-loss burst dropouts (20-80 ms, timestamp/F0-preserving!)
        if (
            self.config.packet_loss_prob > 0.0
            and float(self.rng.random()) < self.config.packet_loss_prob
        ):
            out = apply_packet_loss_dropout(out, sample_rate=self.config.target_sr, rng=self.rng)

        return np.clip(out, -1.0, 1.0).astype(np.float32)
