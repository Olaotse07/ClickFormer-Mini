"""Phase 1 Turnkey Data Preparation Pipeline for ClickFormer-Mini.

Orchestrates strict Apache-2.0 hygiene end-to-end:
1. Ingests raw JSONL manifests, normalizes transcripts (`normalize_text` + `naq` click canonicalization),
   validates durations/char-rates (`is_valid_utterance`), canonicalizes speaker IDs across
   `nchlt`/`aux1`/`aux2` and `basis` scripted/conversation namespaces, and deduplicates.
2. Enforces 100% speaker-disjoint `train` / `dev` / `test` splitting (`verify_zero_speaker_leakage`).
3. Optional same-speaker fragment concatenation (cures short 2-3 s NCHLT `afr` prompts).
4. Organic English-in-Bantu code-switching mining (`is_code_switched=True` -> Module 3 `-100` mask)
   + optional seam-free crossfade synthetic CS stitching strictly from `train` speakers.
5. Multi-core clean-audio `F0` distillation target extraction (`float16` `.npy` caches at exact
   `OmniASR` frame centers) BEFORE any training-time noise/telephony augmentation.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from clickformer import canonicalize_lang
from clickformer.data.cs_synthesis import (
    build_any_pair_cs_manifest,
    generate_sa_mlf_cs_text_corpus,
    mine_organic_code_switching,
)
from clickformer.data.f0_extract import extract_f0_for_manifest
from clickformer.data.normalize import NormalizationConfig, is_valid_utterance, normalize_text
from clickformer.data.splits import (
    ManifestRecord,
    assign_speaker_disjoint_splits,
    canonicalize_speaker_id,
    cap_hours_per_language,
    concatenate_same_speaker_utterances,
    deduplicate_records,
    read_manifest,
    summarize_manifest,
    verify_zero_speaker_leakage,
    write_manifest,
)

# Strictly excluded NC / SA / proprietary / Esethu / eval-only datasets that must NEVER enter
# Apache-2.0 training manifests (note: Common Voice is CC0-1.0 Public Domain and IS allowed!).
FORBIDDEN_TRAIN_DATASETS: frozenset[str] = frozenset(
    {
        "openslr32",
        "openslr_32",
        "openslr-32",
        "afriswitch",
        "intron_afriswitch",
        "afrispeech",
        "afrispeech_200",
        "vixsd",
        "esethu",
        "labari",
        "soap_opera",
        "fleurs",
        "odyssey_eval",
        "sunbird_eval",
    }
)


def prepare_manifests(
    raw_records: Sequence[ManifestRecord],
    output_dir: str | Path,
    *,
    max_duration_sec: float = 15.0,
    max_hours_per_lang: float | None = None,
    concat_short_langs: Sequence[str] = ("afr",),
    num_synth_cs: int = 0,
    num_mlf_cs_text_lines: int = 0,
    extract_f0: bool = True,
    f0_backend: str = "auto",
    num_workers: int = 1,
    preserve_existing_splits: bool = False,
    seed: int = 42,
) -> dict[str, object]:
    """Run full Phase-1 normalization, leak-proof splitting, CS prep, and F0 caching."""
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    ncfg = NormalizationConfig()

    cleaned: list[ManifestRecord] = []
    dropped_invalid = 0
    dropped_forbidden = 0

    for rec in raw_records:
        ds_lower = rec.dataset.strip().lower()
        if rec.split == "train" and ds_lower in FORBIDDEN_TRAIN_DATASETS:
            dropped_forbidden += 1
            continue

        iso = canonicalize_lang(rec.lang)
        norm_text = normalize_text(rec.raw_text or rec.text, lang=iso, config=ncfg)
        ok, _ = is_valid_utterance(
            rec.duration_sec,
            norm_text,
            max_duration_sec=max_duration_sec,
            allow_empty_noise=rec.is_empty_noise,
        )
        if not ok:
            dropped_invalid += 1
            continue

        canon_spk = (
            rec.speaker_id
            if ":" in rec.speaker_id
            else canonicalize_speaker_id(rec.dataset, rec.speaker_id, lang=iso)
        )
        data = rec.to_dict()
        data["lang"] = iso
        data["text"] = norm_text
        data["speaker_id"] = canon_spk
        cleaned.append(ManifestRecord.from_dict(data))

    deduped = deduplicate_records(cleaned)

    if preserve_existing_splits:
        train_recs = [r for r in deduped if r.split == "train"]
        dev_recs = [r for r in deduped if r.split == "dev"]
        test_recs = [r for r in deduped if r.split == "test"]
        verify_zero_speaker_leakage(train_recs, dev_recs, test_recs)
    else:
        train_recs, dev_recs, test_recs = assign_speaker_disjoint_splits(
            deduped, train_ratio=0.85, dev_ratio=0.05, test_ratio=0.10, seed=seed
        )

    if max_hours_per_lang is not None and max_hours_per_lang > 0:
        train_recs = cap_hours_per_language(train_recs, max_hours_per_lang, seed=seed)

    # Same-speaker fragment concatenation (e.g. curing 2-3 s NCHLT Afrikaans prompts)
    concat_added = 0
    if concat_short_langs:
        concat_set = {canonicalize_lang(c) for c in concat_short_langs}
        short_candidates = [
            r for r in train_recs if r.lang in concat_set and r.duration_sec < 5.0 and not r.is_empty_noise
        ]
        if short_candidates:
            stitched = concatenate_same_speaker_utterances(
                short_candidates,
                out_root / "audio_concat",
                target_max_sec=min(12.0, max_duration_sec),
                seed=seed,
            )
            train_recs.extend(stitched)
            concat_added = len(stitched)

    # Mine organic English-in-Bantu code-switching in training split
    train_recs, cs_hits = mine_organic_code_switching(train_recs)

    # Optional seam-free crossfade ANY-PAIR synthetic CS strictly from `train` speakers!
    # Covers Bantu<->{eng,afr}, Nguni<->Sotho/Venda/Tsonga, afr<->eng, naq<->any, & A->B->A!
    synth_added = 0
    if num_synth_cs > 0:
        synth = build_any_pair_cs_manifest(
            train_recs,
            out_root / "audio_cs_synth",
            num_samples=num_synth_cs,
            max_duration_sec=min(14.0, max_duration_sec),
            seed=seed,
        )
        train_recs.extend(synth)
        synth_added = len(synth)

    # Final hard speaker-leakage assertion after all train-side enrichments
    verify_zero_speaker_leakage(train_recs, dev_recs, test_recs)

    # Extract clean-audio 50 Hz F0 distillation caches BEFORE training augmentation
    if extract_f0:
        f0_dir = out_root / "f0_cache"
        train_recs = extract_f0_for_manifest(
            train_recs, f0_dir / "train", backend=f0_backend, num_workers=num_workers
        )
        dev_recs = extract_f0_for_manifest(
            dev_recs, f0_dir / "dev", backend=f0_backend, num_workers=num_workers
        )

    write_manifest(train_recs, out_root / "train.jsonl")
    write_manifest(dev_recs, out_root / "dev.jsonl")
    write_manifest(test_recs, out_root / "test.jsonl")

    # Optional SWITCH-CORE Step 3 SA MLF + Any-Pair CS text adaptation corpus (Apache-2.0 clean!)
    cs_text_stats: dict[str, int] | None = None
    if num_mlf_cs_text_lines > 0:
        cs_text_stats = generate_sa_mlf_cs_text_corpus(
            train_recs,
            out_root / "cs_text_adapt.txt",
            num_lines=num_mlf_cs_text_lines,
            seed=seed,
        )

    summary: dict[str, object] = {
        "input_records": len(raw_records),
        "dropped_forbidden_license": dropped_forbidden,
        "dropped_invalid": dropped_invalid,
        "deduped_records": len(deduped),
        "same_speaker_concat_added": concat_added,
        "organic_cs_flagged": len(cs_hits),
        "synthetic_cs_added": synth_added,
        "cs_text_adapt": cs_text_stats,
        "splits": {
            "train": summarize_manifest(train_recs),
            "dev": summarize_manifest(dev_recs),
            "test": summarize_manifest(test_recs),
        },
    }
    (out_root / "data_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare leak-proof Apache-2.0 manifests & F0 caches.")
    parser.add_argument("--input-manifests", nargs="+", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-duration-sec", type=float, default=15.0)
    parser.add_argument("--max-hours-per-lang", type=float, default=None)
    parser.add_argument("--concat-short-langs", nargs="*", default=["afr"])
    parser.add_argument("--num-synth-cs", type=int, default=0)
    parser.add_argument("--num-mlf-cs-text-lines", type=int, default=20000)
    parser.add_argument("--skip-f0", action="store_true")
    parser.add_argument("--f0-backend", choices=["auto", "parselmouth", "autocorr"], default="auto")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--preserve-existing-splits", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    all_raw: list[ManifestRecord] = []
    for mp in args.input_manifests:
        all_raw.extend(read_manifest(mp))

    summary = prepare_manifests(
        all_raw,
        args.output_dir,
        max_duration_sec=args.max_duration_sec,
        max_hours_per_lang=args.max_hours_per_lang,
        concat_short_langs=args.concat_short_langs,
        num_synth_cs=args.num_synth_cs,
        num_mlf_cs_text_lines=args.num_mlf_cs_text_lines,
        extract_f0=not args.skip_f0,
        f0_backend=args.f0_backend,
        num_workers=args.num_workers,
        preserve_existing_splits=args.preserve_existing_splits,
        seed=args.seed,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
