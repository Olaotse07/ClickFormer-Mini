"""Multi-GPU / CPU Dual-Mode Trainer for ClickFormer-Mini (Steps 1, 2a/2b, and 3).

Supports all 3 Phase-2 training stages from `configs/train_*.yaml`:
- **Step 1 (`train_warmup_head.yaml`)**: Freezes backbone + Modules 1-3 (`alpha=0, pitch_gate=0, B_all=0`),
  warming up the warm-started 2,048 CTC head and TDT Predictor/Joiner (`L_tdt + 0.3 * L_ctc`).
- **Step 2a/2b (`train_clickformer_mini.yaml`)**: Unfreezes with differential LRs (zero weight decay on
  gates/biases/LayerNorms), dynamic chunk-causal sampling (`full / 320 ms / 560 ms / 1120 ms`),
  In-Place `MCR-TDT` mode consistency (offline `stop_grad` -> streaming, zero extra teacher VRAM),
  masked monolingual 4-regime Soft-MoE CE (`-100` on CS), clean-audio F0 distillation, and
  `diagnostic_stop_step` telemetry audits (`alpha`, `pitch_gate`, router entropy, `13x4` gate matrix).
- **Step 3 (`train_tdt_text_adapt.yaml`)**: Freezes encoder, CTC head, and Joiner; adapts the
  Predictor on SA code-switched text through the frozen Joiner's exact coordinate frame
  (`joiner.forward_step(0, g_u)`) with L2 parameter anchoring `lambda * ||theta - theta_0||^2`
  and optional paired audio-TDT replay + strict dev-WER regression guard.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
from collections import defaultdict
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import sentencepiece as spm
import soundfile as sf
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
import yaml
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset, Sampler

from clickformer import LANG_IGNORE_INDEX
from clickformer.data.augment import (
    ClickFormerAudioAugmenter,
    ClickFormerAugmentConfig,
    TelephonyAugmentConfig,
    resample_audio,
    synthesize_empty_noise_clip,
)
from clickformer.data.f0_extract import load_f0_cache
from clickformer.data.splits import (
    ManifestRecord,
    read_manifest,
    temperature_sample_weights,
)
from clickformer.model.click_cnn import OMNIASR_RF, omniasr_output_length
from clickformer.model.clickformer_mini import ClickFormerConfig, ClickFormerMini
from clickformer.model.pitch_branch import compute_pitch_distillation_loss
from clickformer.model.soft_moe import (
    compute_frame_lal_loss,
    compute_load_balance_loss,
    compute_regime_supervision_loss,
    summarize_router_telemetry,
)
from clickformer.model.switch_core import estimate_predictor_diagonal_fisher
from clickformer.model.tdt_head import (
    compute_ctc_loss_safe,
    compute_mcr_consistency_loss,
    tdt_loss_batched,
)
from clickformer.tokenizer.build_sa_vocab import (
    apply_ctc_warmstart,
    build_omniasr_warmstart_map,
    load_sa_tokenizer,
)

CHUNK_KEY_TO_FRAMES: dict[str, int | None] = {
    "full": None,
    "offline": None,
    "320ms": 16,
    "560ms": 28,
    "1120ms": 56,
}


def sample_chunk_size_frames(
    chunk_sampling: dict[str, float],
    rng: random.Random,
) -> tuple[str, int | None]:
    """Sample one dual-mode chunk regime (`full`, `320ms`, `560ms`, `1120ms`)."""
    if not chunk_sampling:
        return "full", None
    keys = list(chunk_sampling.keys())
    weights = [max(0.0, float(chunk_sampling[k])) for k in keys]
    total = sum(weights)
    if total <= 0.0:
        return "full", None
    chosen = rng.choices(keys, weights=weights, k=1)[0]
    key_lower = chosen.strip().lower()
    if key_lower in CHUNK_KEY_TO_FRAMES:
        return key_lower, CHUNK_KEY_TO_FRAMES[key_lower]
    if key_lower.endswith("ms"):
        ms = float(key_lower[:-2])
        return key_lower, max(1, int(round(ms / 20.0)))
    raise ValueError(f"Unrecognized chunk_sampling key: {chosen!r}")


class LengthBucketedBatchSampler(Sampler[list[int]]):
    """Packs utterances up to `max_batch_seconds` with optional multilingual temperature balancing.

    Prevents 24 GB RTX 4090 OOMs by filtering `duration_sec <= max_audio_sec` and grouping
    similar-length clips into compact padded tensors while sharding deterministically across DDP ranks.
    """

    def __init__(
        self,
        records: Sequence[ManifestRecord],
        *,
        max_batch_seconds: float = 140.0,
        max_audio_sec: float = 15.0,
        max_batch_size: int = 64,
        lang_sampling_alpha: float | None = 0.5,
        seed: int = 42,
        rank: int = 0,
        world_size: int = 1,
    ) -> None:
        self.records = list(records)
        self.max_batch_seconds = float(max_batch_seconds)
        self.max_audio_sec = float(max_audio_sec)
        self.max_batch_size = int(max_batch_size)
        self.lang_sampling_alpha = lang_sampling_alpha
        self.seed = int(seed)
        self.rank = int(rank)
        self.world_size = max(1, int(world_size))
        self.epoch = 0

        self.valid_indices = [
            i
            for i, rec in enumerate(self.records)
            if 0.0 < rec.duration_sec <= self.max_audio_sec
        ]
        self._batches: list[list[int]] = self._build_epoch_batches(epoch=0)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)
        self._batches = self._build_epoch_batches(epoch=self.epoch)

    def _build_epoch_batches(self, epoch: int) -> list[list[int]]:
        if not self.valid_indices:
            return []
        rng = random.Random(self.seed + epoch * 9973)

        # Optional temperature-balanced multilingual resampling across epoch indices
        if self.lang_sampling_alpha is not None:
            by_lang: dict[str, list[int]] = defaultdict(list)
            lang_hours: dict[str, float] = defaultdict(float)
            for idx in self.valid_indices:
                rec = self.records[idx]
                by_lang[rec.lang].append(idx)
                lang_hours[rec.lang] += rec.duration_sec / 3600.0

            if len(by_lang) > 1:
                probs = temperature_sample_weights(lang_hours, alpha=self.lang_sampling_alpha)
                total_items = len(self.valid_indices)
                epoch_indices: list[int] = []
                for lang in sorted(by_lang):
                    pool = by_lang[lang]
                    target_n = max(1, int(round(probs[lang] * total_items)))
                    if target_n <= len(pool):
                        epoch_indices.extend(rng.sample(pool, target_n))
                    else:
                        reps, rem = divmod(target_n, len(pool))
                        epoch_indices.extend(pool * reps)
                        if rem > 0:
                            epoch_indices.extend(rng.sample(pool, rem))
            else:
                epoch_indices = list(self.valid_indices)
        else:
            epoch_indices = list(self.valid_indices)

        # Sort by duration + small jitter so length buckets stay tight but varied across epochs
        jittered = [
            (self.records[i].duration_sec + rng.uniform(-0.35, 0.35), i)
            for i in epoch_indices
        ]
        jittered.sort(key=lambda pair: pair[0])

        batches: list[list[int]] = []
        cur_batch: list[int] = []
        cur_max_dur = 0.0

        for _, idx in jittered:
            dur = self.records[idx].duration_sec
            next_max = max(cur_max_dur, dur)
            projected_padded_sec = next_max * (len(cur_batch) + 1)
            if cur_batch and (
                projected_padded_sec > self.max_batch_seconds
                or len(cur_batch) >= self.max_batch_size
            ):
                batches.append(cur_batch)
                cur_batch = [idx]
                cur_max_dur = dur
            else:
                cur_batch.append(idx)
                cur_max_dur = next_max

        if cur_batch:
            batches.append(cur_batch)

        rng.shuffle(batches)

        # Shard evenly across DDP ranks
        if self.world_size > 1:
            usable = (len(batches) // self.world_size) * self.world_size
            batches = batches[:usable]
            batches = batches[self.rank :: self.world_size]

        return batches

    def __iter__(self) -> Iterator[list[int]]:
        yield from self._batches

    def __len__(self) -> int:
        return len(self._batches)


class ClickFormerDataset(Dataset[dict[str, object]]):
    """Audio + cached clean F0 + SA SentencePiece target dataset with online noise/telephony aug."""

    def __init__(
        self,
        records: Sequence[ManifestRecord],
        tokenizer_model_path: str | Path,
        *,
        sample_rate: int = 16000,
        augmenter: ClickFormerAudioAugmenter | None = None,
        empty_noise_prob: float = 0.0,
        seed: int = 42,
    ) -> None:
        self.records = list(records)
        self.sp = spm.SentencePieceProcessor(model_file=str(tokenizer_model_path))
        self.sample_rate = int(sample_rate)
        self.augmenter = augmenter
        self.empty_noise_prob = float(empty_noise_prob)
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, object]:
        rec = self.records[index]

        # Stochastic on-the-fly empty-target silence/line-pop injection (1-2% of training items)
        if self.empty_noise_prob > 0.0 and float(self.rng.random()) < self.empty_noise_prob:
            n_samples = int(self.rng.uniform(1.0, 4.0) * self.sample_rate)
            wav = synthesize_empty_noise_clip(n_samples, rng=self.rng, sample_rate=self.sample_rate)
            t_enc = int(omniasr_output_length(wav.shape[0]))
            return {
                "id": f"empty_noise_{index}",
                "waveform": torch.from_numpy(wav),
                "target_ids": torch.zeros((0,), dtype=torch.long),
                "f0_targets": torch.zeros((t_enc, 3), dtype=torch.float32),
                "has_f0": True,
                "regime_id": -100,
                "lang_id": LANG_IGNORE_INDEX,
                "lang": rec.lang,
                "weight": 1.0,
                "text": "",
            }

        audio, sr = sf.read(rec.audio_path, dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        if sr != self.sample_rate:
            audio = resample_audio(audio, sr, self.sample_rate)
        if audio.shape[0] < OMNIASR_RF:
            audio = np.pad(audio, (0, OMNIASR_RF - audio.shape[0]))

        # Load clean-audio F0 target cache BEFORE post-F0 channel augmentation!
        t_enc = int(omniasr_output_length(audio.shape[0]))
        has_f0 = False
        f0_arr = np.zeros((t_enc, 3), dtype=np.float32)
        if rec.f0_path and Path(rec.f0_path).exists():
            loaded = load_f0_cache(rec.f0_path)
            if loaded.ndim == 2 and loaded.shape[1] == 3 and loaded.shape[0] > 0:
                copy_len = min(t_enc, loaded.shape[0])
                f0_arr[:copy_len] = loaded[:copy_len]
                has_f0 = True
        elif rec.is_empty_noise:
            has_f0 = True

        # Length- and pitch-preserving telephony / MUSAN / RIR augmentation
        if self.augmenter is not None:
            audio = self.augmenter(
                audio, is_telephony=rec.is_telephony, is_empty_noise=rec.is_empty_noise
            )

        # NEVER append <eos> to CTC / TDT targets!
        token_ids = (
            []
            if (rec.is_empty_noise or not rec.text.strip())
            else self.sp.encode_as_ids(rec.text.strip())
        )
        return {
            "id": rec.id,
            "waveform": torch.from_numpy(np.ascontiguousarray(audio, dtype=np.float32)),
            "target_ids": torch.tensor(token_ids, dtype=torch.long),
            "f0_targets": torch.from_numpy(f0_arr),
            "has_f0": has_f0,
            "regime_id": rec.regime_id,
            "lang_id": rec.lang_id,
            "lang": rec.lang,
            "weight": float(rec.weight),
            "text": rec.text,
        }


def collate_clickformer_batch(items: Sequence[dict[str, object]]) -> dict[str, object]:
    """Pad variable-length waveforms, token targets (including `U=0`), and `(T_enc, 3)` F0 arrays."""
    bsz = len(items)
    wavs = [item["waveform"] for item in items]  # type: ignore[misc]
    in_lens = torch.tensor([int(w.shape[0]) for w in wavs], dtype=torch.long)  # type: ignore[union-attr]
    max_wav = int(in_lens.max().item())

    padded_wav = torch.zeros((bsz, max_wav), dtype=torch.float32)
    for b, w in enumerate(wavs):
        padded_wav[b, : w.shape[0]] = w  # type: ignore[index,union-attr]

    tgt_list = [item["target_ids"] for item in items]
    tgt_lens = torch.tensor([int(t.shape[0]) for t in tgt_list], dtype=torch.long)  # type: ignore[union-attr]
    max_u = max(1, int(tgt_lens.max().item()))
    padded_tgts = torch.zeros((bsz, max_u), dtype=torch.long)
    for b, t in enumerate(tgt_list):
        if t.shape[0] > 0:  # type: ignore[union-attr]
            padded_tgts[b, : t.shape[0]] = t  # type: ignore[index,union-attr]

    t_enc_max = int(omniasr_output_length(max_wav))
    padded_f0 = torch.zeros((bsz, t_enc_max, 3), dtype=torch.float32)
    has_f0 = torch.tensor([bool(item["has_f0"]) for item in items], dtype=torch.bool)
    for b, item in enumerate(items):
        f0 = item["f0_targets"]
        n_f = min(t_enc_max, int(f0.shape[0]))  # type: ignore[union-attr]
        if n_f > 0:
            padded_f0[b, :n_f] = f0[:n_f]  # type: ignore[index]

    return {
        "ids": [str(item["id"]) for item in items],
        "waveforms": padded_wav,
        "input_lengths": in_lens,
        "targets": padded_tgts,
        "target_lengths": tgt_lens,
        "f0_targets": padded_f0,
        "has_f0_mask": has_f0,
        "regime_ids": torch.tensor([int(item["regime_id"]) for item in items], dtype=torch.long),
        "lang_ids": torch.tensor(
            [int(item.get("lang_id", LANG_IGNORE_INDEX)) for item in items], dtype=torch.long
        ),
        "sample_weights": torch.tensor([float(item["weight"]) for item in items], dtype=torch.float32),
        "langs": [str(item["lang"]) for item in items],
        "texts": [str(item["text"]) for item in items],
    }


@dataclass
class LossWeights:
    """Joint loss weights matching `configs/train_*.yaml` (including SWITCH-CORE, InterCTC & FastEmit)."""

    w_tdt: float = 1.0
    w_ctc: float = 0.3
    w_inter_ctc: float = 0.15
    w_f0: float = 0.15
    lambda_reg: float = 0.05
    lambda_bal: float = 0.01
    lambda_mcr: float = 0.25
    lambda_lal: float = 0.05
    fastemit_lambda: float = 0.0
    mcr_temperature: float = 1.5
    latent_cutmix_prob: float = 0.0
    latent_cutmix_max_frames: int = 750


class ModelWeightEMA:
    """Zero-GPU-VRAM CPU-backed Polyak Exponential Moving Average of model weights.

    Maintains FP32 shadow weights on CPU (saving ~1.3 GB on 24 GB RTX 4090s!) updated every
    `update_every` steps with warmup ramp-in. Produces `latest_ema.pt` checkpoints with smoothed
    generalization across noisy telephony and `Latent-CutMix` batches at zero inference cost.
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        decay: float = 0.999,
        warmup_steps: int = 1000,
        update_every: int = 10,
    ) -> None:
        self.decay = float(decay)
        self.warmup_steps = max(0, int(warmup_steps))
        self.update_every = max(1, int(update_every))
        self.num_updates = 0
        self.shadow: dict[str, torch.Tensor] = {
            k: v.detach().to(device="cpu", dtype=torch.float32).clone()
            for k, v in model.state_dict().items()
            if v.is_floating_point()
        }

    def effective_decay(self, step: int) -> float:
        if self.warmup_steps > 0 and step < self.warmup_steps:
            # Standard ramp-in so early noisy steps never pollute the EMA shadow
            ramp = float(step + 1) / float(self.warmup_steps + 10)
            return min(self.decay, ramp)
        # Scale decay cleanly for multi-step update cadence (`d_eff = decay ** update_every`)
        return self.decay ** self.update_every

    @torch.no_grad()
    def update(self, model: nn.Module, step: int) -> bool:
        if step % self.update_every != 0:
            return False
        d = self.effective_decay(step)
        one_minus_d = 1.0 - d
        for k, v in model.state_dict().items():
            if k in self.shadow:
                src = v.detach().to(device="cpu", dtype=torch.float32)
                self.shadow[k].mul_(d).add_(src, alpha=one_minus_d)
        self.num_updates += 1
        return True

    def build_ema_state_dict(self, model: nn.Module) -> dict[str, torch.Tensor]:
        """Return a complete drop-in `state_dict` with EMA floating-point weights + live buffers."""
        out: dict[str, torch.Tensor] = {}
        for k, v in model.state_dict().items():
            if k in self.shadow:
                out[k] = self.shadow[k].to(dtype=v.dtype).clone()
            else:
                out[k] = v.detach().cpu().clone()
        return out

    def state_dict(self) -> dict[str, object]:
        return {
            "decay": self.decay,
            "warmup_steps": self.warmup_steps,
            "update_every": self.update_every,
            "num_updates": self.num_updates,
            "shadow": self.shadow,
        }

    def load_state_dict(self, state: dict[str, object]) -> None:
        self.num_updates = int(state.get("num_updates", 0))
        loaded_shadow = state.get("shadow")
        if isinstance(loaded_shadow, dict):
            for k, v in loaded_shadow.items():
                if k in self.shadow and isinstance(v, torch.Tensor):
                    self.shadow[k] = v.detach().to(device="cpu", dtype=torch.float32).clone()


def compute_clickformer_step_loss(
    model: ClickFormerMini,
    batch: dict[str, object],
    *,
    weights: LossWeights,
    chunk_size_frames: int | None = None,
    tdt_loss_fn: Callable[..., torch.Tensor] = tdt_loss_batched,
    latent_cutmix_rng: random.Random | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute the full ClickFormer-Mini + SWITCH-CORE training loss (including MCR-TDT & Frame-LAL)."""
    raw_model = model.module if isinstance(model, DDP) else model
    waveforms: torch.Tensor = batch["waveforms"]  # type: ignore[assignment]
    input_lengths: torch.Tensor = batch["input_lengths"]  # type: ignore[assignment]
    targets: torch.Tensor = batch["targets"]  # type: ignore[assignment]
    target_lengths: torch.Tensor = batch["target_lengths"]  # type: ignore[assignment]
    f0_targets: torch.Tensor = batch["f0_targets"]  # type: ignore[assignment]
    has_f0_mask: torch.Tensor = batch["has_f0_mask"]  # type: ignore[assignment]
    regime_ids: torch.Tensor = batch["regime_ids"]  # type: ignore[assignment]
    lang_ids: torch.Tensor = batch.get(
        "lang_ids",
        torch.full_like(regime_ids, LANG_IGNORE_INDEX),
    )  # type: ignore[assignment]

    use_chunked_tdt = weights.w_tdt > 0.0 and tdt_loss_fn is tdt_loss_batched
    fe_lam = (
        weights.fastemit_lambda
        if (chunk_size_frames is not None and weights.fastemit_lambda > 0.0)
        else 0.0
    )

    enc_out = model(
        waveforms,
        input_lengths=input_lengths,
        chunk_size_frames=chunk_size_frames,
        targets=targets if weights.w_tdt > 0.0 else None,
        target_lengths=target_lengths,
        regime_ids=regime_ids,
        lang_ids=lang_ids,
        latent_cutmix_prob=weights.latent_cutmix_prob,
        latent_cutmix_max_frames=weights.latent_cutmix_max_frames,
        latent_cutmix_rng=latent_cutmix_rng,
        return_tdt_loss=use_chunked_tdt,
        tdt_fastemit_lambda=fe_lam,
    )
    hidden: torch.Tensor = enc_out["encoder_out"]  # type: ignore[assignment]
    pre_hidden: torch.Tensor = enc_out["pre_transformer_hidden"]  # type: ignore[assignment]
    ctc_logits: torch.Tensor = enc_out["ctc_logits"]  # type: ignore[assignment]
    inter_ctc_logits: torch.Tensor | None = enc_out.get("inter_ctc_logits")  # type: ignore[assignment]
    pitch_preds: torch.Tensor = enc_out["pitch_preds"]  # type: ignore[assignment]
    moe_gates: list[torch.Tensor] = enc_out["moe_gates"]  # type: ignore[assignment]
    moe_logits: list[torch.Tensor] = enc_out["moe_router_logits"]  # type: ignore[assignment]
    lang_logits: torch.Tensor | None = enc_out.get("lang_logits")  # type: ignore[assignment]
    out_mask: torch.Tensor | None = enc_out["output_mask"]  # type: ignore[assignment]
    out_lens: torch.Tensor | None = enc_out["output_lengths"]  # type: ignore[assignment]
    pitch_out_mask: torch.Tensor | None = enc_out.get("pitch_output_mask", out_mask)  # type: ignore[assignment]

    eff_targets: torch.Tensor = (
        enc_out["effective_targets"] if enc_out.get("effective_targets") is not None else targets
    )  # type: ignore[assignment]
    eff_target_lengths: torch.Tensor = (
        enc_out["effective_target_lengths"]
        if enc_out.get("effective_target_lengths") is not None
        else target_lengths
    )  # type: ignore[assignment]
    eff_regime_ids: torch.Tensor = (
        enc_out["frame_regime_ids"] if enc_out.get("frame_regime_ids") is not None else regime_ids
    )  # type: ignore[assignment]
    eff_lang_ids: torch.Tensor = (
        enc_out["frame_lang_ids"] if enc_out.get("frame_lang_ids") is not None else lang_ids
    )  # type: ignore[assignment]

    if out_lens is None:
        out_lens = torch.full((hidden.shape[0],), hidden.shape[1], dtype=torch.long, device=hidden.device)
    if out_mask is None:
        out_mask = torch.ones(hidden.shape[:2], dtype=torch.bool, device=hidden.device)

    total_loss = hidden.new_zeros(())
    metrics: dict[str, float] = {"latent_spliced": float(enc_out.get("num_latent_spliced", 0))}  # type: ignore[arg-type]

    # 1. Primary TDT loss (chunked-T checkpointed joiner by default -> ~90x lower VRAM!)
    if weights.w_tdt > 0.0:
        if "tdt_loss" in enc_out and enc_out["tdt_loss"] is not None:
            l_tdt = enc_out["tdt_loss"]  # type: ignore[assignment]
        else:
            tok_logits: torch.Tensor = enc_out["tdt_token_logits"]  # type: ignore[assignment]
            dur_logits: torch.Tensor = enc_out["tdt_duration_logits"]  # type: ignore[assignment]
            tdt_kwargs: dict[str, object] = {
                "durations": raw_model.config.tdt_durations,
                "blank_id": raw_model.config.blank_id,
            }
            if fe_lam > 0.0 and tdt_loss_fn is tdt_loss_batched:
                tdt_kwargs["fastemit_lambda"] = fe_lam
            l_tdt = tdt_loss_fn(
                tok_logits.float(),
                dur_logits.float(),
                eff_targets,
                out_lens,
                eff_target_lengths,
                **tdt_kwargs,
            )
        total_loss = total_loss + weights.w_tdt * l_tdt
        metrics["loss_tdt"] = float(l_tdt.detach().item())

    # 2. Auxiliary 2,048 CTC loss + Zero-Param Shared Intermediate CTC (Layer 12)
    if weights.w_ctc > 0.0:
        l_ctc = compute_ctc_loss_safe(
            ctc_logits.float(),
            eff_targets,
            out_lens,
            eff_target_lengths,
            blank_id=raw_model.config.blank_id,
        )
        total_loss = total_loss + weights.w_ctc * l_ctc
        metrics["loss_ctc"] = float(l_ctc.detach().item())

    if weights.w_inter_ctc > 0.0 and inter_ctc_logits is not None:
        l_inter_ctc = compute_ctc_loss_safe(
            inter_ctc_logits.float(),
            eff_targets,
            out_lens,
            eff_target_lengths,
            blank_id=raw_model.config.blank_id,
        )
        total_loss = total_loss + weights.w_inter_ctc * l_inter_ctc
        metrics["loss_inter_ctc"] = float(l_inter_ctc.detach().item())

    # 3. Clean-audio 50 Hz F0 / voicing distillation loss (Module 2, pre-CutMix Stage A frames)
    if weights.w_f0 > 0.0 and has_f0_mask.any():
        t_align = min(pitch_preds.shape[1], f0_targets.shape[1])
        p_mask = (
            pitch_out_mask[:, :t_align]
            if pitch_out_mask is not None
            else torch.ones((pitch_preds.shape[0], t_align), dtype=torch.bool, device=pitch_preds.device)
        )
        f0_frame_mask = p_mask & has_f0_mask.unsqueeze(1)
        l_f0 = compute_pitch_distillation_loss(
            pitch_preds[:, :t_align].float(),
            f0_targets[:, :t_align, 0],
            f0_targets[:, :t_align, 1],
            f0_targets[:, :t_align, 2],
            frame_mask=f0_frame_mask,
        )
        total_loss = total_loss + weights.w_f0 * l_f0
        metrics["loss_f0"] = float(l_f0.detach().item())

    # 4 & 5. Module 3 Soft-MoE exact frame-level regime CE (monolingual + Latent-CutMix!) & load balance
    if moe_logits and weights.lambda_reg > 0.0:
        l_reg = torch.stack(
            [
                compute_regime_supervision_loss(r_log.float(), eff_regime_ids, frame_mask=out_mask)
                for r_log in moe_logits
            ]
        ).mean()
        total_loss = total_loss + weights.lambda_reg * l_reg
        metrics["loss_reg"] = float(l_reg.detach().item())

    if moe_gates and weights.lambda_bal > 0.0:
        l_bal = torch.stack(
            [compute_load_balance_loss(g.float(), frame_mask=out_mask) for g in moe_gates]
        ).mean()
        total_loss = total_loss + weights.lambda_bal * l_bal
        metrics["loss_bal"] = float(l_bal.detach().item())

    # 6. SWITCH-CORE 50 Hz 13-Language Frame-LAL supervision (drives live any-pair ST-ILMD!)
    if lang_logits is not None and weights.lambda_lal > 0.0:
        l_lal = compute_frame_lal_loss(lang_logits.float(), eff_lang_ids, frame_mask=out_mask)
        total_loss = total_loss + weights.lambda_lal * l_lal
        metrics["loss_lal"] = float(l_lal.detach().item())

    # 7. In-Place Mode-Consistency Regularization (`MCR-TDT`, NVIDIA Apr 2026):
    # Run detached full-context Stage B teacher on the exact same `pre_hidden` (works cleanly
    # with Latent-CutMix too, without recomputing Stage A CNNs!).
    if weights.lambda_mcr > 0.0 and chunk_size_frames is not None:
        was_training = raw_model.training
        raw_model.eval()
        with torch.no_grad():
            offline_out = raw_model.encode_from_features(
                pre_hidden.detach(),
                output_lengths=out_lens,
                output_mask=out_mask,
                chunk_size_frames=None,
            )
            offline_ctc_logits: torch.Tensor = offline_out["ctc_logits"]  # type: ignore[assignment]
        if was_training:
            raw_model.train()

        l_mcr = compute_mcr_consistency_loss(
            ctc_logits,
            offline_ctc_logits,
            frame_mask=out_mask,
            temperature=weights.mcr_temperature,
        )
        total_loss = total_loss + weights.lambda_mcr * l_mcr
        metrics["loss_mcr"] = float(l_mcr.detach().item())

    metrics["loss_total"] = float(total_loss.detach().item())
    metrics["click_alpha"] = float(raw_model.click_cnn.alpha.detach().item())
    metrics["pitch_gate"] = float(raw_model.pitch_cnn.pitch_gate.detach().item())
    return total_loss, metrics


def compute_anchored_predictor_text_loss(
    model: ClickFormerMini,
    token_id_batch: torch.Tensor,
    target_lengths: torch.Tensor,
    anchor_params: dict[str, torch.Tensor],
    *,
    l2_anchor_lambda: float = 0.05,
    fisher_weights: dict[str, torch.Tensor] | None = None,
    fisher_beta: float = 2.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Step 3: Adapt TDT Predictor on SA CS text through frozen Joiner's exact coordinate frame.

    Supports both isotropic L2 anchoring AND SWITCH-CORE Bayesian Diagonal-Fisher anchoring
    (`sum_i (1 + fisher_beta * F_i) * (theta_i - theta_{0,i})^2`, grounded in `arXiv:2606.21990`)
    so monolingual grammar weights stay locked while unused capacity absorbs all 156 language pairs
    and Bantu-English intra-word hybrids!
    """
    bsz, max_u = token_id_batch.shape
    device = token_id_batch.device
    blank_id = model.config.blank_id

    sos = torch.full((bsz, 1), blank_id, dtype=torch.long, device=device)
    inp_ids = torch.cat([sos, token_id_batch[:, :-1]], dim=1) if max_u > 1 else sos

    pred_out, _ = model.heads.predictor(inp_ids)  # (B, max_u, H)
    # Map through frozen Joiner with zero acoustic vector (exact Joiner output space!)
    joint = torch.tanh(model.heads.joiner.pred_proj(pred_out))
    tok_logits = model.heads.joiner.out_proj(joint)[..., : model.config.vocab_size]

    # Mask padded target positions
    pos = torch.arange(max_u, device=device).unsqueeze(0)
    valid = pos < target_lengths.unsqueeze(1)
    masked_targets = token_id_batch.masked_fill(~valid, -100)

    lm_loss = F.cross_entropy(
        tok_logits.reshape(-1, model.config.vocab_size),
        masked_targets.reshape(-1),
        ignore_index=-100,
    )

    anchor_loss = tok_logits.new_zeros(())
    for name, param in model.heads.predictor.named_parameters():
        if param.requires_grad and name in anchor_params:
            diff = param - anchor_params[name].to(device=param.device, dtype=param.dtype)
            if fisher_weights is not None and name in fisher_weights:
                f_w = fisher_weights[name].to(device=param.device, dtype=param.dtype)
                anchor_loss = anchor_loss + ((1.0 + fisher_beta * f_w) * diff * diff).sum()
            else:
                anchor_loss = anchor_loss + (diff * diff).sum()

    total = lm_loss + l2_anchor_lambda * anchor_loss
    return total, {
        "loss_text_lm": float(lm_loss.detach().item()),
        "loss_l2_anchor": float(anchor_loss.detach().item()),
        "loss_total": float(total.detach().item()),
    }


def _cosine_lr_multiplier(step: int, warmup_steps: int, max_steps: int) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return float(step + 1) / float(max(1, warmup_steps))
    progress = float(step - warmup_steps) / float(max(1, max_steps - warmup_steps))
    progress = min(max(progress, 0.0), 1.0)
    return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress))


class ClickFormerTrainer:
    """Unified Phase-2 trainer supporting Step 1 (warmup), Step 2a/2b (dual-mode MCR-TDT), and Step 3."""

    def __init__(
        self,
        model: ClickFormerMini,
        config: dict[str, object],
        *,
        output_dir: str | Path,
        backup_dir: str | Path | None = None,
        save_every_steps: int = 1000,
        device: torch.device | None = None,
        tdt_loss_fn: Callable[..., torch.Tensor] = tdt_loss_batched,
    ) -> None:
        self.raw_model = model
        self.config = config
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.backup_dir = Path(backup_dir) if backup_dir else None
        if self.backup_dir is not None:
            self.backup_dir.mkdir(parents=True, exist_ok=True)
        self.save_every_steps = max(0, int(save_every_steps))
        self.tdt_loss_fn = tdt_loss_fn

        self.rank = int(os.environ.get("RANK", "0"))
        self.world_size = int(os.environ.get("WORLD_SIZE", "1"))
        self.local_rank = int(os.environ.get("LOCAL_RANK", "0"))

        if device is not None:
            self.device = device
        elif torch.cuda.is_available():
            self.device = torch.device(f"cuda:{self.local_rank}")
        else:
            self.device = torch.device("cpu")

        self.raw_model.to(self.device)
        self._apply_freeze_policy()

        if self.world_size > 1 and dist.is_available() and dist.is_initialized():
            self.model: nn.Module = DDP(
                self.raw_model,
                device_ids=[self.local_rank] if self.device.type == "cuda" else None,
                find_unused_parameters=True,
            )
        else:
            self.model = self.raw_model

        self.optimizer = self._build_optimizer()
        train_cfg: dict[str, object] = config.get("training", {})  # type: ignore[assignment]
        self.max_steps = int(train_cfg.get("max_steps", 1000))
        self.warmup_steps = int(train_cfg.get("warmup_steps", 100))
        self.diagnostic_stop_step = train_cfg.get("diagnostic_stop_step")
        self.precision = str(train_cfg.get("precision", "fp32")).lower()
        self.grad_clip = float(train_cfg.get("max_grad_norm", 1.0))
        self.chunk_sampling: dict[str, float] = dict(
            train_cfg.get("chunk_sampling", {"full": 1.0})  # type: ignore[arg-type]
        )

        loss_cfg: dict[str, object] = config.get("loss", {})  # type: ignore[assignment]
        switch_cfg: dict[str, object] = train_cfg.get("switch_core", {})  # type: ignore[assignment]
        self.loss_weights = LossWeights(
            w_tdt=float(loss_cfg.get("w_tdt", 1.0)),
            w_ctc=float(loss_cfg.get("w_ctc", 0.3)),
            w_inter_ctc=float(loss_cfg.get("w_inter_ctc", 0.0)),
            w_f0=float(loss_cfg.get("w_f0", 0.0)),
            lambda_reg=float(loss_cfg.get("lambda_reg", 0.0)),
            lambda_bal=float(loss_cfg.get("lambda_bal", 0.0)),
            lambda_mcr=float(loss_cfg.get("lambda_mcr", 0.0)),
            lambda_lal=float(loss_cfg.get("lambda_lal", 0.0)),
            fastemit_lambda=float(loss_cfg.get("fastemit_lambda", 0.0)),
            latent_cutmix_prob=float(switch_cfg.get("latent_cutmix_prob", 0.0)),
            latent_cutmix_max_frames=int(switch_cfg.get("latent_cutmix_max_frames", 750)),
        )
        ema_cfg: dict[str, object] = train_cfg.get("ema", {})  # type: ignore[assignment]
        self.ema: ModelWeightEMA | None = (
            ModelWeightEMA(
                self.raw_model,
                decay=float(ema_cfg.get("decay", 0.999)),
                warmup_steps=int(ema_cfg.get("warmup_steps", 1000)),
                update_every=int(ema_cfg.get("update_every", 10)),
            )
            if bool(ema_cfg.get("enabled", False)) and self.rank == 0
            else None
        )
        self.global_step = 0

    def _apply_freeze_policy(self) -> None:
        if bool(self.config.get("train_predictor_only", False)):
            for p in self.raw_model.parameters():
                p.requires_grad_(False)
            for p in self.raw_model.heads.predictor.parameters():
                p.requires_grad_(True)
            return

        if bool(self.config.get("freeze_backbone", False)):
            for name, p in self.raw_model.named_parameters():
                if not name.startswith(("click_cnn.", "pitch_cnn.", "lang_head.", "heads.")) and ".soft_moe." not in name:
                    p.requires_grad_(False)

        if bool(self.config.get("freeze_cnn_frontend", False)):
            for p in self.raw_model.subsampling.conv_layers.parameters():
                p.requires_grad_(False)

        if bool(self.config.get("freeze_modules_1_to_3", False)):
            for p in self.raw_model.click_cnn.parameters():
                p.requires_grad_(False)
            for p in self.raw_model.pitch_cnn.parameters():
                p.requires_grad_(False)
            for p in self.raw_model.lang_head.parameters():
                p.requires_grad_(False)
            for layer in self.raw_model.layers:
                if layer.soft_moe is not None:
                    for p in layer.soft_moe.parameters():
                        p.requires_grad_(False)

    def _build_optimizer(self) -> torch.optim.Optimizer:
        train_cfg: dict[str, object] = self.config.get("training", {})  # type: ignore[assignment]
        wd = float(train_cfg.get("weight_decay", 0.01))

        if bool(self.config.get("train_predictor_only", False)):
            lr = float(train_cfg.get("lr", 2e-5))
            params = [p for p in self.raw_model.heads.predictor.parameters() if p.requires_grad]
            return torch.optim.AdamW(params, lr=lr, weight_decay=0.0)

        if bool(self.config.get("freeze_backbone", False)):
            lr_heads = float(train_cfg.get("lr_heads", 5e-4))
            params = [p for p in self.raw_model.parameters() if p.requires_grad]
            return torch.optim.AdamW(params, lr=lr_heads, weight_decay=wd)

        param_groups = self.raw_model.get_optimizer_param_groups(
            lr_backbone=float(train_cfg.get("lr_backbone", 4e-5)),
            lr_new_modules=float(train_cfg.get("lr_new_modules", 3.5e-4)),
            weight_decay=wd,
            freeze_cnn_frontend=bool(self.config.get("freeze_cnn_frontend", True)),
        )
        return torch.optim.AdamW(param_groups)

    def _update_lr(self, step: int) -> None:
        mult = _cosine_lr_multiplier(step, self.warmup_steps, self.max_steps)
        for group in self.optimizer.param_groups:
            if "initial_lr" not in group:
                group["initial_lr"] = float(group["lr"])
            group["lr"] = float(group["initial_lr"]) * mult

    def _move_batch(self, batch: dict[str, object]) -> dict[str, object]:
        moved: dict[str, object] = {}
        for k, v in batch.items():
            moved[k] = v.to(self.device, non_blocking=True) if isinstance(v, torch.Tensor) else v
        return moved

    def save_checkpoint(self, name: str = "latest.pt", extra: dict[str, object] | None = None) -> Path:
        """Atomically save checkpoint (plus optional Google Drive / external backup copy)."""
        ckpt_path = self.output_dir / name
        if self.rank == 0:
            payload: dict[str, object] = {
                "global_step": self.global_step,
                "config": self.config,
                "model_config": self.raw_model.config.__dict__,
                "model_state_dict": self.raw_model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
            }
            if self.ema is not None:
                payload["ema_state_dict"] = self.ema.state_dict()
            if extra:
                payload["extra"] = extra
            # Atomic write so a Colab disconnect mid-save never corrupts latest.pt!
            tmp_path = self.output_dir / f".{name}.tmp"
            torch.save(payload, tmp_path)
            tmp_path.replace(ckpt_path)

            # Also emit a clean drop-in EMA checkpoint (`latest_ema.pt`) ready for Step 3 / Phase 3!
            if self.ema is not None and self.ema.num_updates > 0 and name == "latest.pt":
                ema_payload = {
                    "global_step": self.global_step,
                    "config": self.config,
                    "model_config": self.raw_model.config.__dict__,
                    "model_state_dict": self.ema.build_ema_state_dict(self.raw_model),
                    "is_ema": True,
                    "ema_num_updates": self.ema.num_updates,
                }
                ema_path = self.output_dir / "latest_ema.pt"
                ema_tmp = self.output_dir / ".latest_ema.pt.tmp"
                torch.save(ema_payload, ema_tmp)
                ema_tmp.replace(ema_path)
                if self.backup_dir is not None:
                    b_ema = self.backup_dir / "latest_ema.pt"
                    b_tmp = self.backup_dir / ".latest_ema.pt.tmp"
                    shutil.copy2(ema_path, b_tmp)
                    b_tmp.replace(b_ema)

            if self.backup_dir is not None:
                backup_target = self.backup_dir / name
                backup_tmp = self.backup_dir / f".{name}.tmp"
                shutil.copy2(ckpt_path, backup_tmp)
                backup_tmp.replace(backup_target)
        return ckpt_path

    def resume_from_checkpoint(self, checkpoint_path: str | Path) -> int:
        """Restore exact model weights, optimizer state, EMA shadow, and `global_step`."""
        ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        self.raw_model.load_state_dict(ckpt["model_state_dict"], strict=True)
        if "optimizer_state_dict" in ckpt:
            self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if self.ema is not None and "ema_state_dict" in ckpt:
            self.ema.load_state_dict(ckpt["ema_state_dict"])
        self.global_step = int(ckpt.get("global_step", 0))
        return self.global_step

    def train_audio_steps(
        self,
        dataloader: DataLoader[dict[str, object]],
        *,
        max_steps_override: int | None = None,
        seed: int = 42,
    ) -> list[dict[str, float]]:
        """Run Steps 1 or 2a/2b audio training loop with dynamic chunk sampling & MCR-TDT."""
        self.model.train()
        stop_step = max_steps_override or self.max_steps
        if self.diagnostic_stop_step is not None and max_steps_override is None:
            stop_step = min(stop_step, int(self.diagnostic_stop_step))

        rng = random.Random(seed + self.rank)
        use_bf16 = self.precision == "bf16" and self.device.type == "cuda"
        history: list[dict[str, float]] = []
        epoch = 0

        while self.global_step < stop_step:
            sampler = getattr(dataloader, "batch_sampler", None)
            if sampler is not None and hasattr(sampler, "set_epoch"):
                sampler.set_epoch(epoch)
            epoch += 1

            for raw_batch in dataloader:
                if self.global_step >= stop_step:
                    break
                batch = self._move_batch(raw_batch)
                mode_name, chunk_frames = sample_chunk_size_frames(self.chunk_sampling, rng)
                self._update_lr(self.global_step)
                self.optimizer.zero_grad(set_to_none=True)

                with torch.autocast(
                    device_type=self.device.type,
                    dtype=torch.bfloat16,
                    enabled=use_bf16,
                ):
                    loss, metrics = compute_clickformer_step_loss(
                        self.model,  # type: ignore[arg-type]
                        batch,
                        weights=self.loss_weights,
                        chunk_size_frames=chunk_frames,
                        tdt_loss_fn=self.tdt_loss_fn,
                        latent_cutmix_rng=rng,
                    )

                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    [p for p in self.raw_model.parameters() if p.requires_grad],
                    max_norm=self.grad_clip,
                )
                self.optimizer.step()
                self.global_step += 1
                if self.ema is not None:
                    self.ema.update(self.raw_model, self.global_step)

                metrics["step"] = float(self.global_step)
                metrics["chunk_frames"] = float(chunk_frames or 0)
                history.append(metrics)

                if self.global_step % 50 == 0 and self.rank == 0:
                    print(
                        f"step {self.global_step}/{stop_step} | "
                        f"loss={metrics['loss_total']:.3f} tdt={metrics.get('loss_tdt', 0.0):.3f} "
                        f"ctc={metrics.get('loss_ctc', 0.0):.3f} lal={metrics.get('loss_lal', 0.0):.3f} "
                        f"mcr={metrics.get('loss_mcr', 0.0):.4f} "
                        f"alpha={metrics['click_alpha']:.4f} pitch={metrics['pitch_gate']:.4f}",
                        flush=True,
                    )
                if self.save_every_steps > 0 and self.global_step % self.save_every_steps == 0:
                    self.save_checkpoint("latest.pt", extra={"last_metrics": metrics})

        self.save_checkpoint("latest.pt", extra={"last_metrics": history[-1] if history else {}})
        return history

    def train_predictor_text_adapt(
        self,
        token_sequences: Sequence[Sequence[int]],
        *,
        monolingual_anchor_sequences: Sequence[Sequence[int]] | None = None,
        batch_size: int = 32,
        max_steps_override: int | None = None,
        seed: int = 42,
    ) -> list[dict[str, float]]:
        """Run Step 3: Bayesian Diagonal-Fisher / L2-anchored text-only Predictor CS adaptation."""
        self.raw_model.eval()
        self.raw_model.heads.predictor.train()

        anchor_cfg: dict[str, object] = self.config.get("anchor", {})  # type: ignore[assignment]
        l2_lambda = float(anchor_cfg.get("l2_anchor_lambda", 0.05))
        use_fisher = bool(anchor_cfg.get("use_fisher_anchor", True))
        fisher_beta = float(anchor_cfg.get("fisher_beta", 2.0))
        fisher_max_seqs = int(anchor_cfg.get("fisher_max_sequences", 512))
        stop_step = max_steps_override or self.max_steps

        # Snapshot initial Predictor weights `theta_0` for Bayesian Fisher / L2 anchor regularization
        anchor_params = {
            name: param.detach().clone()
            for name, param in self.raw_model.heads.predictor.named_parameters()
        }

        fisher_weights: dict[str, torch.Tensor] | None = None
        if use_fisher and monolingual_anchor_sequences:
            fisher_weights = estimate_predictor_diagonal_fisher(
                self.raw_model,
                monolingual_anchor_sequences,
                blank_id=self.raw_model.config.blank_id,
                vocab_size=self.raw_model.config.vocab_size,
                max_sequences=fisher_max_seqs,
                batch_size=min(batch_size, 32),
                device=self.device,
            )
            self.raw_model.eval()
            self.raw_model.heads.predictor.train()

        non_empty = [list(seq) for seq in token_sequences if len(seq) > 0]
        if not non_empty:
            return []

        rng = random.Random(seed)
        history: list[dict[str, float]] = []

        for step in range(stop_step):
            chosen = [rng.choice(non_empty) for _ in range(min(batch_size, len(non_empty)))]
            max_u = max(len(s) for s in chosen)
            tgt = torch.zeros((len(chosen), max_u), dtype=torch.long, device=self.device)
            lens = torch.tensor([len(s) for s in chosen], dtype=torch.long, device=self.device)
            for i, s in enumerate(chosen):
                tgt[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=self.device)

            self._update_lr(step)
            self.optimizer.zero_grad(set_to_none=True)
            loss, metrics = compute_anchored_predictor_text_loss(
                self.raw_model,
                tgt,
                lens,
                anchor_params,
                l2_anchor_lambda=l2_lambda,
                fisher_weights=fisher_weights,
                fisher_beta=fisher_beta,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in self.raw_model.heads.predictor.parameters() if p.requires_grad],
                max_norm=self.grad_clip,
            )
            self.optimizer.step()
            self.global_step += 1
            metrics["step"] = float(self.global_step)
            metrics["used_fisher"] = 1.0 if fisher_weights is not None else 0.0
            history.append(metrics)

        self.save_checkpoint("text_adapted.pt", extra={"last_metrics": history[-1] if history else {}})
        return history

    @torch.no_grad()
    def collect_diagnostic_telemetry(
        self,
        dataloader: DataLoader[dict[str, object]],
        *,
        max_batches: int = 10,
    ) -> dict[str, object]:
        """Step 2a diagnostic gate: verify gate activations (`alpha`, `pitch_gate`) & Soft-MoE matrix."""
        self.raw_model.eval()
        all_gates: list[torch.Tensor] = []
        all_masks: list[torch.Tensor] = []
        all_langs: list[str] = []

        for b_idx, raw_batch in enumerate(dataloader):
            if b_idx >= max_batches:
                break
            batch = self._move_batch(raw_batch)
            out = self.raw_model.encode(
                batch["waveforms"],  # type: ignore[arg-type]
                input_lengths=batch["input_lengths"],  # type: ignore[arg-type]
                chunk_size_frames=None,
            )
            r_probs: torch.Tensor = out["regime_probs"]  # type: ignore[assignment]
            mask: torch.Tensor | None = out["output_mask"]  # type: ignore[assignment]
            if mask is None:
                mask = torch.ones(r_probs.shape[:2], dtype=torch.bool, device=r_probs.device)
            all_gates.append(r_probs.cpu())
            all_masks.append(mask.cpu())
            all_langs.extend(batch["langs"])  # type: ignore[arg-type]

        telemetry: dict[str, object] = {
            "global_step": self.global_step,
            "click_alpha": round(float(self.raw_model.click_cnn.alpha.item()), 6),
            "pitch_gate": round(float(self.raw_model.pitch_cnn.pitch_gate.item()), 6),
        }
        if all_gates:
            max_t = max(g.shape[1] for g in all_gates)
            padded_g = torch.cat(
                [F.pad(g, (0, 0, 0, max_t - g.shape[1])) for g in all_gates], dim=0
            )
            padded_m = torch.cat(
                [F.pad(m, (0, max_t - m.shape[1]), value=False) for m in all_masks], dim=0
            )
            telemetry["router"] = summarize_router_telemetry(padded_g, all_langs, frame_mask=padded_m)

        out_file = self.output_dir / f"telemetry_step_{self.global_step}.json"
        if self.rank == 0:
            out_file.write_text(json.dumps(telemetry, indent=2), encoding="utf-8")
        return telemetry


def build_model_from_yaml(cfg: dict[str, object]) -> ClickFormerMini:
    """Instantiate `ClickFormerMini` directly from a Phase-2 YAML config dict."""
    mcfg: dict[str, object] = cfg.get("model", {})  # type: ignore[assignment]
    tcfg: dict[str, object] = cfg.get("training", {})  # type: ignore[assignment]
    spec: dict[str, object] = mcfg.get("spec_augment", {})  # type: ignore[assignment]
    cf_cfg = ClickFormerConfig(
        causal_pos_conv_kernel=int(mcfg.get("causal_pos_conv_kernel", 65)),
        attention_sink_frames=int(mcfg.get("attention_sink_frames", 4)),
        left_context_frames=int(mcfg.get("left_context_frames", 128)),
        ema_sigma_floor=float(mcfg.get("ema_sigma_floor", 0.015)),
        click_cnn_channels=int(mcfg.get("click_cnn_channels", 128)),
        pitch_cnn_channels=int(mcfg.get("pitch_cnn_channels", 96)),
        pitch_branch_dropout=float(mcfg.get("pitch_branch_dropout", 0.4)),
        soft_moe_layers=tuple(int(x) for x in mcfg.get("soft_moe_layers", [16, 17, 18, 19, 20, 21, 22, 23])),  # type: ignore[union-attr]
        soft_moe_num_experts=int(mcfg.get("soft_moe_num_experts", 4)),
        soft_moe_rank=int(mcfg.get("soft_moe_rank", 32)),
        soft_moe_tau=float(mcfg.get("soft_moe_tau", 1.0)),
        num_languages=int(mcfg.get("num_languages", 13)),
        use_camel_lang_bias=bool(mcfg.get("use_camel_lang_bias", True)),
        predictor_reset_prob=float(mcfg.get("predictor_reset_prob", 0.15)),
        predictor_scale_min=float(mcfg.get("predictor_scale_min", 0.35)),
        inter_ctc_layer=(
            int(mcfg["inter_ctc_layer"])
            if mcfg.get("inter_ctc_layer") is not None
            else 12
        ),
        vocab_size=int(cfg.get("vocab_size", 2048)),
        tdt_predictor_embed_dim=int(mcfg.get("tdt_predictor_embed_dim", 384)),
        tdt_predictor_hidden_dim=int(mcfg.get("tdt_predictor_hidden_dim", 384)),
        tdt_predictor_layers=int(mcfg.get("tdt_predictor_layers", 2)),
        tdt_joiner_dim=int(mcfg.get("tdt_joiner_dim", 512)),
        tdt_durations=tuple(int(d) for d in mcfg.get("tdt_durations", [0, 1, 2, 3, 4])),  # type: ignore[union-attr]
        mask_time_prob=float(spec.get("mask_time_prob", 0.05)),
        mask_time_length=int(spec.get("mask_time_length", 10)),
        mask_feature_prob=float(spec.get("mask_feature_prob", 0.05)),
        mask_feature_length=int(spec.get("mask_feature_length", 32)),
        gradient_checkpointing=bool(tcfg.get("gradient_checkpointing", False)),
    )
    return ClickFormerMini(cf_cfg)


def init_from_omniasr_hub(
    model: ClickFormerMini,
    model_id: str,
    tokenizer_model_path: str | Path,
) -> dict[str, int]:
    """Download pretrained `OmniASR` safetensors from HF Hub, truncate pos_conv to k=65, & warm-start CTC."""
    from huggingface_hub import hf_hub_download, list_repo_files
    from safetensors.torch import load_file

    repo_files = set(list_repo_files(model_id, repo_type="model"))
    state_dict: dict[str, torch.Tensor] = {}

    if "model.safetensors" in repo_files:
        st_path = hf_hub_download(model_id, "model.safetensors", repo_type="model")
        state_dict = load_file(st_path, device="cpu")
    elif "model.safetensors.index.json" in repo_files:
        idx_path = Path(hf_hub_download(model_id, "model.safetensors.index.json", repo_type="model"))
        weight_map = json.loads(idx_path.read_text(encoding="utf-8")).get("weight_map", {})
        for shard in sorted(set(weight_map.values())):
            shard_p = hf_hub_download(model_id, shard, repo_type="model")
            state_dict.update(load_file(shard_p, device="cpu"))
    else:
        raise FileNotFoundError(f"No safetensors weights found in HF repo {model_id!r}.")

    load_stats = model.load_omniasr_state_dict(state_dict)

    # Warm-start matching SA 2,048 CTC head rows from pretrained OmniASR CTC/LM head
    ctc_w: torch.Tensor | None = None
    ctc_b: torch.Tensor | None = None
    for k, v in state_dict.items():
        if k.endswith(("lm_head.weight", "ctc_head.weight")) and v.ndim == 2:
            ctc_w = v
        elif k.endswith(("lm_head.bias", "ctc_head.bias")) and v.ndim == 1:
            ctc_b = v

    omni_vocab: dict[str, int] = {}
    if "vocab.json" in repo_files:
        vp = Path(hf_hub_download(model_id, "vocab.json", repo_type="model"))
        raw_v = json.loads(vp.read_text(encoding="utf-8"))
        omni_vocab = {str(tok): int(idx) for tok, idx in raw_v.items()}
    elif "tokenizer.json" in repo_files:
        tp = Path(hf_hub_download(model_id, "tokenizer.json", repo_type="model"))
        raw_t = json.loads(tp.read_text(encoding="utf-8"))
        vocab_block = raw_t.get("model", {}).get("vocab", {})
        if isinstance(vocab_block, dict):
            omni_vocab = {str(tok): int(idx) for tok, idx in vocab_block.items()}
        elif isinstance(vocab_block, list):
            omni_vocab = {str(pair[0]): i for i, pair in enumerate(vocab_block)}

    copied_rows = 0
    if ctc_w is not None and omni_vocab:
        sp = load_sa_tokenizer(tokenizer_model_path)
        wmap = build_omniasr_warmstart_map(sp, omni_vocab, omniasr_blank_id=0)
        copied_rows = apply_ctc_warmstart(ctc_w, ctc_b, model.heads.ctc_head, wmap)

    return {**load_stats, "ctc_warmstart_rows_copied": copied_rows}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train ClickFormer-Mini (Steps 1, 2a/2b, or 3).")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--train-manifest", type=Path, default=None)
    parser.add_argument("--dev-manifest", type=Path, default=None)
    parser.add_argument("--text-adapt-file", type=Path, default=None, help="Plaintext SA CS lines for Step 3.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--backup-dir", type=Path, default=None, help="Optional Google Drive / external backup dir.")
    parser.add_argument("--init-from-omniasr", type=str, default=None, help="HF repo ID (e.g. hf-audio/omniasr-ctc-300m-v2).")
    parser.add_argument("--init-checkpoint", type=Path, default=None, help="Warm-start model weights only (new stage).")
    parser.add_argument("--resume", type=str, default=None, help="'auto' or path to .pt checkpoint (restores optimizer & step).")
    parser.add_argument("--musan-dir", type=Path, default=None, help="Directory of MUSAN noise WAVs.")
    parser.add_argument("--rir-dir", type=Path, default=None, help="Directory of OpenSLR-28 RIR WAVs.")
    parser.add_argument("--save-every-steps", type=int, default=1000)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=4)
    return parser.parse_args()


def _resolve_resume_path(resume_arg: str | None, output_dir: Path, backup_dir: Path | None) -> Path | None:
    if not resume_arg:
        return None
    if resume_arg.lower() == "auto":
        for candidate_dir in (output_dir, backup_dir):
            if candidate_dir is not None and (candidate_dir / "latest.pt").exists():
                return candidate_dir / "latest.pt"
        return None
    p = Path(resume_arg)
    return p if p.exists() else None


def main() -> None:
    args = parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if int(os.environ.get("WORLD_SIZE", "1")) > 1 and dist.is_available() and not dist.is_initialized():
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend)

    tok_path = Path(str(cfg["tokenizer_path"]))
    model = build_model_from_yaml(cfg)
    resume_path = _resolve_resume_path(args.resume, args.output_dir, args.backup_dir)

    if resume_path is None:
        if args.init_checkpoint and args.init_checkpoint.exists():
            ckpt = torch.load(args.init_checkpoint, map_location="cpu", weights_only=False)
            model.load_state_dict(ckpt.get("model_state_dict", ckpt), strict=False)
        elif args.init_from_omniasr:
            stats = init_from_omniasr_hub(model, args.init_from_omniasr, tok_path)
            print(f"Loaded pretrained OmniASR ({args.init_from_omniasr}): {stats}", flush=True)

    trainer = ClickFormerTrainer(
        model,
        cfg,
        output_dir=args.output_dir,
        backup_dir=args.backup_dir,
        save_every_steps=args.save_every_steps,
    )
    if resume_path is not None:
        step_restored = trainer.resume_from_checkpoint(resume_path)
        if trainer.rank == 0:
            print(f"Resumed cleanly from {resume_path} at global_step={step_restored}", flush=True)

    # Step 3: Bayesian Diagonal-Fisher anchored text-only Predictor CS adaptation
    if bool(cfg.get("train_predictor_only", False)):
        if args.text_adapt_file is None or not args.text_adapt_file.exists():
            raise ValueError("--text-adapt-file is required for train_predictor_only configs.")
        sp = load_sa_tokenizer(tok_path)
        lines = [ln.strip() for ln in args.text_adapt_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
        seqs = [sp.encode_as_ids(ln) for ln in lines]
        mono_anchor_seqs: list[list[int]] | None = None
        anchor_manifest = args.dev_manifest or args.train_manifest
        if anchor_manifest is not None and anchor_manifest.exists():
            anchor_recs = [
                r for r in read_manifest(anchor_manifest) if not r.is_code_switched and r.text.strip()
            ]
            mono_anchor_seqs = [sp.encode_as_ids(r.text.strip()) for r in anchor_recs]
        train_cfg: dict[str, object] = cfg.get("training", {})  # type: ignore[assignment]
        history = trainer.train_predictor_text_adapt(
            seqs,
            monolingual_anchor_sequences=mono_anchor_seqs,
            batch_size=int(train_cfg.get("batch_size", 128)),
            max_steps_override=args.max_steps,
        )
        if trainer.rank == 0:
            print(
                f"Step 3 text adapt complete ({len(history)} steps, "
                f"fisher_anchored={bool(mono_anchor_seqs)}).",
                flush=True,
            )
        return

    if args.train_manifest is None:
        raise ValueError("--train-manifest is required for audio training stages.")
    train_records = read_manifest(args.train_manifest)
    train_cfg = cfg.get("training", {})  # type: ignore[assignment]
    aug_cfg: dict[str, object] = train_cfg.get("augment", {})  # type: ignore[assignment]

    musan_wavs = sorted(args.musan_dir.rglob("*.wav")) if (args.musan_dir and args.musan_dir.exists()) else None
    rir_wavs = sorted(args.rir_dir.rglob("*.wav")) if (args.rir_dir and args.rir_dir.exists()) else None

    augmenter = ClickFormerAudioAugmenter(
        ClickFormerAugmentConfig(
            telephony=TelephonyAugmentConfig(prob=float(aug_cfg.get("telephony_8k_prob", 0.0))),
            musan_rir_prob=float(aug_cfg.get("musan_rir_prob", 0.0)),
            mobile_codec_prob=float(aug_cfg.get("mobile_codec_prob", 0.0)),
            packet_loss_prob=float(aug_cfg.get("packet_loss_prob", 0.0)),
            empty_noise_prob=float(aug_cfg.get("empty_noise_prob", 0.0)),
        ),
        musan_noise_paths=musan_wavs,
        rir_paths=rir_wavs,
    )
    ds = ClickFormerDataset(
        train_records,
        tok_path,
        augmenter=augmenter,
        empty_noise_prob=float(aug_cfg.get("empty_noise_prob", 0.0)),
    )
    sampler = LengthBucketedBatchSampler(
        train_records,
        max_batch_seconds=float(train_cfg.get("max_batch_seconds", 140.0)),
        max_audio_sec=float(train_cfg.get("max_audio_sec", 15.0)),
        lang_sampling_alpha=(
            float(train_cfg["lang_sampling_alpha"])
            if "lang_sampling_alpha" in train_cfg
            else None
        ),
        rank=trainer.rank,
        world_size=trainer.world_size,
    )
    loader = DataLoader(
        ds,
        batch_sampler=sampler,
        num_workers=args.num_workers,
        collate_fn=collate_clickformer_batch,
        pin_memory=(trainer.device.type == "cuda"),
    )

    history = trainer.train_audio_steps(loader, max_steps_override=args.max_steps)
    if args.dev_manifest and args.dev_manifest.exists():
        dev_records = read_manifest(args.dev_manifest)
        dev_ds = ClickFormerDataset(dev_records, tok_path)
        dev_loader = DataLoader(
            dev_ds, batch_size=8, shuffle=False, collate_fn=collate_clickformer_batch
        )
        trainer.collect_diagnostic_telemetry(dev_loader)

    if trainer.rank == 0:
        print(f"Training complete ({len(history)} steps). Checkpoints in {args.output_dir}", flush=True)
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
