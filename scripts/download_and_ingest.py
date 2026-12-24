"""Turnkey CLI for downloading and ingesting all verified Apache-2.0-clean SA ASR datasets.

Usage examples:
  # Show every cleared dataset, upstream license, gating status, and languages:
  .venv/bin/python scripts/download_and_ingest.py --list

  # Download all non-gated training + eval + MUSAN/RIR augmentation datasets:
  .venv/bin/python scripts/download_and_ingest.py \
    --datasets afrivoice_nde nchlt lwazi afrikaans_30s common_voice_sa librispeech_clean fleurs_eval musan_rirs \
    --audio-dir data/audio --out-dir data/raw

  # Download everything (including auto/manual-gated basis_scripted, basis_conversation, swivuriso, odyssey_eval, sunbird_eval):
  .venv/bin/python scripts/download_and_ingest.py --datasets all --audio-dir data/audio --out-dir data/raw
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from clickformer.data.ingest import (
    DATASET_REGISTRY,
    download_musan_and_rirs,
    ingest_afrikaans_30s,
    ingest_afrivoice_ndebele,
    ingest_basis_conversation,
    ingest_basis_scripted,
    ingest_common_voice_sa,
    ingest_fleurs_eval,
    ingest_librispeech_clean,
    ingest_lwazi,
    ingest_nchlt_full,
    ingest_odyssey_eval,
    ingest_sunbird_eval,
    ingest_swivuriso,
)
from clickformer.data.splits import read_manifest

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def print_registry() -> None:
    print(f"{'KEY':<20} {'ROLE':<16} {'GATED':<7} {'LICENSE':<28} {'LANGS'}")
    print("-" * 110)
    for key, entry in DATASET_REGISTRY.items():
        langs = ",".join(entry.languages) if entry.languages else "(audio aug)"
        print(f"{key:<20} {entry.role:<16} {entry.gated:<7} {entry.license:<28} {langs}")
        print(f"    repo:  {entry.repo_id}")
        print(f"    notes: {entry.notes}")


def resolve_dataset_selection(requested: list[str]) -> list[str]:
    """Expand shorthand groups (`all`, `train`, `eval`, `open`) into ordered registry keys."""
    expanded: list[str] = []
    for item in requested:
        key = item.strip().lower()
        if key == "all":
            expanded.extend(DATASET_REGISTRY.keys())
        elif key == "train":
            expanded.extend(k for k, v in DATASET_REGISTRY.items() if v.role == "train")
        elif key == "eval":
            expanded.extend(k for k, v in DATASET_REGISTRY.items() if v.role == "eval_only")
        elif key == "open":
            expanded.extend(k for k, v in DATASET_REGISTRY.items() if v.gated == "no")
        elif key in DATASET_REGISTRY:
            expanded.append(key)
        else:
            raise ValueError(
                f"Unknown dataset key {item!r}. Valid keys: {sorted(DATASET_REGISTRY)} "
                "(or shorthands: all, train, eval, open)."
            )
    # Deduplicate preserving order
    return list(dict.fromkeys(expanded))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download and ingest ClickFormer-Mini datasets.")
    parser.add_argument("--list", action="store_true", help="Print full cleared dataset registry and exit.")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=[],
        help="Dataset keys (or shorthands: all, train, eval, open).",
    )
    parser.add_argument("--audio-dir", type=Path, default=Path("data/audio"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--aug-dir", type=Path, default=Path("data/aug"))
    parser.add_argument("--max-hours-swivuriso", type=float, default=60.0)
    parser.add_argument("--max-hours-nchlt", type=float, default=40.0)
    parser.add_argument("--max-hours-afrivoice", type=float, default=80.0)
    parser.add_argument("--max-hours-afr30s", type=float, default=40.0)
    parser.add_argument("--max-hours-librispeech", type=float, default=15.0)
    parser.add_argument("--max-hours-basis-conv", type=float, default=40.0)
    parser.add_argument("--max-duration-afrivoice", type=float, default=25.0)
    parser.add_argument("--langs", nargs="*", default=None, help="Optional language subset for swivuriso/nchlt.")
    parser.add_argument("--prefix", type=str, default=None, help="Optional manifest prefix for parallel sharding.")
    parser.add_argument("--no-nchlt-aux", action="store_true", help="Skip NCHLT Aux supplement.")
    parser.add_argument("--no-cv-sa-english", action="store_true", help="Skip Common Voice SA English scan.")
    parser.add_argument("--force", action="store_true", help="Re-ingest even if manifest already exists.")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def _already_done(key: str, out_dir: Path, aug_dir: Path) -> bool:
    sentinel_map = {
        "basis_scripted": out_dir / "basis_scripted_train.jsonl",
        "basis_conversation": out_dir / "basis_conversation_unlabeled_turns.jsonl",
        "afrivoice_nde": out_dir / "afrivoice_nde_train.jsonl",
        "swivuriso": out_dir / "swivuriso_train.jsonl",
        "nchlt": out_dir / "nchlt_train.jsonl",
        "lwazi": out_dir / "lwazi_train.jsonl",
        "afrikaans_30s": out_dir / "afrikaans_30s_train.jsonl",
        "common_voice_sa": out_dir / "common_voice_sa_train.jsonl",
        "librispeech_clean": out_dir / "librispeech_clean_train.jsonl",
        "fleurs_eval": out_dir / "fleurs_eval_test.jsonl",
        "odyssey_eval": out_dir / "odyssey_cs_eval_test.jsonl",
        "sunbird_eval": out_dir / "sunbird_sa_eval_test.jsonl",
    }
    if key == "musan_rirs":
        return (aug_dir / "musan_noise").exists() and any((aug_dir / "rirs_noises").rglob("*.wav"))
    p = sentinel_map.get(key)
    return p is not None and p.exists() and p.stat().st_size > 0


def main() -> None:
    args = parse_args()
    if args.list or not args.datasets:
        print_registry()
        return

    selected = resolve_dataset_selection(args.datasets)
    logger.info("Selected %d datasets: %s", len(selected), ", ".join(selected))

    for key in selected:
        if not args.force and not args.prefix and _already_done(key, args.out_dir, args.aug_dir):
            logger.info("=== Skipping [%s] (already ingested on disk!) ===", key)
            continue
        if not args.force and args.prefix and (args.out_dir / f"{args.prefix}_train.jsonl").exists() and (args.out_dir / f"{args.prefix}_train.jsonl").stat().st_size > 0:
            logger.info("=== Skipping [%s] prefix=%s (already ingested on disk!) ===", key, args.prefix)
            continue
        logger.info("=== Ingesting [%s] ===", key)
        try:
            if key == "basis_scripted":
                ingest_basis_scripted(args.audio_dir, args.out_dir, seed=args.seed)
            elif key == "basis_conversation":
                # Automatically block ANY speaker already assigned to Basis scripted dev/test!
                excluded: set[str] = set()
                for split_file in ("basis_scripted_dev.jsonl", "basis_scripted_test.jsonl"):
                    p = args.out_dir / split_file
                    if p.exists():
                        excluded.update(r.speaker_id for r in read_manifest(p))
                logger.info("Blocking %d Basis dev/test speakers from conversation tracks.", len(excluded))
                ingest_basis_conversation(
                    args.audio_dir,
                    args.out_dir,
                    excluded_speaker_ids=excluded,
                    max_hours_per_lang=args.max_hours_basis_conv,
                )
            elif key == "afrivoice_nde":
                ingest_afrivoice_ndebele(
                    args.audio_dir,
                    args.out_dir,
                    max_train_hours=args.max_hours_afrivoice,
                    max_duration_sec=args.max_duration_afrivoice,
                    seed=args.seed,
                )
            elif key == "swivuriso":
                ingest_swivuriso(
                    args.audio_dir,
                    args.out_dir,
                    langs=args.langs,
                    prefix=args.prefix or "swivuriso",
                    max_hours_per_lang=args.max_hours_swivuriso,
                    seed=args.seed,
                )
            elif key == "nchlt":
                ingest_nchlt_full(
                    args.audio_dir,
                    args.out_dir,
                    langs=args.langs,
                    prefix=args.prefix or "nchlt",
                    include_aux=not args.no_nchlt_aux,
                    max_hours_per_lang=args.max_hours_nchlt,
                    seed=args.seed,
                )
            elif key == "lwazi":
                ingest_lwazi(args.audio_dir, args.out_dir, seed=args.seed)
            elif key == "afrikaans_30s":
                ingest_afrikaans_30s(
                    args.audio_dir, args.out_dir, max_train_hours=args.max_hours_afr30s, seed=args.seed
                )
            elif key == "common_voice_sa":
                ingest_common_voice_sa(
                    args.audio_dir,
                    args.out_dir,
                    include_sa_english=not args.no_cv_sa_english,
                    seed=args.seed,
                )
            elif key == "librispeech_clean":
                ingest_librispeech_clean(
                    args.audio_dir, args.out_dir, max_hours=args.max_hours_librispeech, seed=args.seed
                )
            elif key == "fleurs_eval":
                ingest_fleurs_eval(args.audio_dir, args.out_dir)
            elif key == "odyssey_eval":
                ingest_odyssey_eval(args.audio_dir, args.out_dir)
            elif key == "sunbird_eval":
                ingest_sunbird_eval(args.audio_dir, args.out_dir)
            elif key == "musan_rirs":
                download_musan_and_rirs(args.aug_dir)
        except Exception as exc:
            logger.error("Dataset [%s] failed (%s: %s) — continuing remaining datasets!", key, type(exc).__name__, exc)

    logger.info("All requested dataset adapters finished cleanly!")


if __name__ == "__main__":
    main()
