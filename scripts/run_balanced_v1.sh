#!/usr/bin/env bash
# Turnkey Stage-Gated Runner for ClickFormer-Mini Balanced v1.0 ($20 Lium 2x RTX 4090 Budget)
#
# Usage:
#   bash scripts/run_balanced_v1.sh phase1   # Download balanced ~200-250h slice, consensus, align, vocab, Praat F0
#   bash scripts/run_balanced_v1.sh step1    # Frozen-backbone head warmup (1,000 steps, ~15 min)
#   bash scripts/run_balanced_v1.sh step2a   # Diagnostic gate (4,000 steps, ~1.5 hrs -> inspect telemetry!)
#   bash scripts/run_balanced_v1.sh step2b   # Resume to full Balanced v1.0 (35,000 steps)
#   bash scripts/run_balanced_v1.sh step3    # SWITCH-CORE Fisher-anchored MLF CS Predictor adapt (~3 min)
#   bash scripts/run_balanced_v1.sh phase3   # Offline + 320ms streaming eval, ONNX export, & CPU bench
set -euo pipefail

STAGE="${1:-help}"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
PY=".venv/bin/python"
TORCHRUN=".venv/bin/torchrun"
NGPUS="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | wc -l | tr -d ' ')"
NGPUS="${NGPUS:-1}"
if [ "${NGPUS}" -lt 1 ]; then NGPUS=1; fi

run_ddp() {
  if [ "${NGPUS}" -gt 1 ]; then
    "${TORCHRUN}" --nproc_per_node="${NGPUS}" "$@"
  else
    "${PY}" "$@"
  fi
}

case "${STAGE}" in
  phase1)
    echo "=== [Phase 1] Downloading Balanced ~200-250h Slice & Preparing Clean F0 Caches ==="
    # Check if HF auth is present for gated datasets (basis-click-speech, Swivuriso, Odyssey, Sunbird)
    if "${PY}" -c "from huggingface_hub import whoami; whoami()" >/dev/null 2>&1; then
      DATASETS="all"
      echo "Hugging Face authenticated -> pulling ALL 13 cleared datasets (AfriSwitch omitted)."
    else
      DATASETS="open"
      echo "WARNING: Not logged into Hugging Face! Only pulling non-gated datasets (missing naq/Swivuriso)."
      echo "Run '.venv/bin/huggingface-cli login' first to include basis-click-speech (naq) & Swivuriso!"
    fi

    "${PY}" scripts/download_and_ingest.py \
      --datasets ${DATASETS} \
      --max-hours-swivuriso 15 \
      --max-hours-nchlt 12 \
      --max-hours-afrivoice 20 \
      --max-hours-afr30s 15 \
      --max-hours-librispeech 8 \
      --max-hours-basis-conv 4 \
      --audio-dir data/audio \
      --out-dir data/raw \
      --aug-dir data/aug

    if [ -f data/raw/basis_conversation_unlabeled_turns.jsonl ]; then
      echo "Running 2-teacher consensus pseudo-labeling on Basis conversation turns..."
      "${PY}" scripts/run_phase1_gpu_prep.py \
        --task basis-consensus \
        --input data/raw/basis_conversation_unlabeled_turns.jsonl \
        --output-manifest data/raw/basis_conv_consensus_train.jsonl
    fi

    if [ -f data/raw/afrikaans_30s_train.jsonl ]; then
      echo "Running CTC forced alignment on overlapping 30s Afrikaans chunks..."
      "${PY}" scripts/run_phase1_gpu_prep.py \
        --task align-afr30s \
        --input data/raw/afrikaans_30s_train.jsonl \
        --output-manifest data/raw/afrikaans_30s_aligned_train.jsonl
      mv data/raw/afrikaans_30s_train.jsonl data/raw/afrikaans_30s_train.raw30s.bak
    fi

    echo "Building protected 2,048 Click-Atomic SA tokenizer & auditing 0% OOV..."
    "${PY}" scripts/build_vocab_and_audit.py --output-dir artifacts/tokenizer

    echo "Building speaker-disjoint manifests, same-speaker afr concat, CS mining, MLF text, & Praat F0..."
    "${PY}" scripts/prepare_all_data.py \
      --input-manifests data/raw/*_train.jsonl data/raw/*_dev.jsonl data/raw/*_test.jsonl \
      --output-dir data/prepared \
      --num-synth-cs 3000 \
      --num-mlf-cs-text-lines 25000 \
      --f0-backend parselmouth \
      --num-workers 16
    echo "=== Phase 1 COMPLETE! Inspect data/prepared/data_summary.json before Step 1. ==="
    ;;

  step1)
    echo "=== [Phase 2 — Step 1] Frozen-Backbone Head Warmup (1,000 steps, ${NGPUS} GPU(s)) ==="
    run_ddp -m clickformer.train.trainer \
      --config configs/train_warmup_head.yaml \
      --init-from-omniasr hf-audio/omniasr-ctc-300m-v2 \
      --train-manifest data/prepared/train.jsonl \
      --dev-manifest data/prepared/dev.jsonl \
      --output-dir checkpoints/step1_head_warmup \
      --resume auto \
      --save-every-steps 500 \
      --num-workers 6
    ;;

  step2a)
    echo "=== [Phase 2 — Step 2a] 4,000-Step Diagnostic Gate (${NGPUS} GPU(s)) ==="
    run_ddp -m clickformer.train.trainer \
      --config configs/train_balanced_v1.yaml \
      --init-checkpoint checkpoints/step1_head_warmup/latest.pt \
      --train-manifest data/prepared/train.jsonl \
      --dev-manifest data/prepared/dev.jsonl \
      --musan-dir data/aug/musan_noise \
      --rir-dir data/aug/rirs_noises \
      --output-dir checkpoints/balanced_v1 \
      --resume auto \
      --save-every-steps 1000 \
      --num-workers 6
    echo "=== Diagnostic Telemetry ==="
    cat checkpoints/balanced_v1/telemetry_step_*.json
    echo "Verify click_alpha != 0, pitch_gate != 0, and non-collapsed Soft-MoE before running step2b!"
    ;;

  step2b)
    echo "=== [Phase 2 — Step 2b] Resuming Balanced v1.0 to 35,000 Steps (${NGPUS} GPU(s)) ==="
    run_ddp -m clickformer.train.trainer \
      --config configs/train_balanced_v1.yaml \
      --train-manifest data/prepared/train.jsonl \
      --dev-manifest data/prepared/dev.jsonl \
      --musan-dir data/aug/musan_noise \
      --rir-dir data/aug/rirs_noises \
      --output-dir checkpoints/balanced_v1 \
      --resume auto \
      --max-steps 35000 \
      --save-every-steps 1000 \
      --num-workers 6
    ;;

  step3)
    echo "=== [Phase 2 — Step 3] SWITCH-CORE Bayesian Diagonal-Fisher MLF CS Predictor Adapt (~3 min) ==="
    BASE_CKPT="checkpoints/balanced_v1/latest_ema.pt"
    if [ ! -f "${BASE_CKPT}" ]; then
      BASE_CKPT="checkpoints/balanced_v1/latest.pt"
    fi
    "${PY}" -m clickformer.train.trainer \
      --config configs/train_tdt_text_adapt.yaml \
      --init-checkpoint "${BASE_CKPT}" \
      --text-adapt-file data/prepared/cs_text_adapt.txt \
      --dev-manifest data/prepared/dev.jsonl \
      --output-dir checkpoints/step3_switch_core \
      --save-every-steps 500
    echo "=== Step 3 COMPLETE! Compare checkpoints/step3_switch_core/text_adapted.pt vs ${BASE_CKPT} on dev! ==="
    ;;

  phase3)
    echo "=== [Phase 3] Offline + 320 ms Streaming Eval, Aux-CTC Ablation, ONNX Export & CPU Bench ==="
    mkdir -p results artifacts/onnx
    CKPT="checkpoints/step3_switch_core/text_adapted.pt"
    if [ ! -f "${CKPT}" ]; then
      CKPT="checkpoints/balanced_v1/latest_ema.pt"
    fi
    if [ ! -f "${CKPT}" ]; then
      CKPT="checkpoints/balanced_v1/latest.pt"
    fi
    TOK="artifacts/tokenizer/sa2048.model"

    "${PY}" -m clickformer.eval.evaluate \
      --manifest data/prepared/test.jsonl --tokenizer "${TOK}" \
      --backend pytorch --mode full --head tdt --checkpoint "${CKPT}" \
      --output-json results/eval_offline_tdt.json --output-preds results/preds_offline_tdt.jsonl

    "${PY}" -m clickformer.eval.evaluate \
      --manifest data/prepared/test.jsonl --tokenizer "${TOK}" \
      --backend pytorch --mode 320ms --head tdt --checkpoint "${CKPT}" \
      --output-json results/eval_stream320_tdt.json --output-preds results/preds_stream320_tdt.jsonl

    "${PY}" -m clickformer.eval.evaluate \
      --manifest data/prepared/test.jsonl --tokenizer "${TOK}" \
      --backend pytorch --mode full --head ctc --checkpoint "${CKPT}" \
      --output-json results/eval_offline_aux_ctc.json

    if [ -f data/raw/fleurs_eval_test.jsonl ]; then
      "${PY}" -m clickformer.eval.evaluate \
        --manifest data/raw/fleurs_eval_test.jsonl --tokenizer "${TOK}" \
        --backend pytorch --mode full --head tdt --checkpoint "${CKPT}" \
        --output-json results/eval_fleurs_offline_tdt.json
    fi

    "${PY}" - "${CKPT}" <<'PY'
import sys
import torch
from pathlib import Path
from clickformer.export.to_onnx import export_clickformer_onnx
from clickformer.model.clickformer_mini import ClickFormerConfig, ClickFormerMini

ckpt = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
model = ClickFormerMini(ClickFormerConfig(**ckpt["model_config"]))
model.load_state_dict(ckpt["model_state_dict"])
report = export_clickformer_onnx(model, Path("artifacts/onnx"), quantize_int8=True, external_data=True)
print("Exported ONNX bundle:", report)
PY

    "${PY}" -m clickformer.export.bench_cpu \
      --onnx-dir artifacts/onnx --tokenizer "${TOK}" \
      --threads 4 --output-json results/cpu_bench.json
    echo "=== Phase 3 COMPLETE! Artifacts in artifacts/onnx/ and results/ ==="
    ;;

  *)
    echo "Usage: bash scripts/run_balanced_v1.sh {phase1|step1|step2a|step2b|step3|phase3}"
    exit 1
    ;;
esac
