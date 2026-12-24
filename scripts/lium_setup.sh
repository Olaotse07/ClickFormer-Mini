#!/usr/bin/env bash
# Fresh Lium 2x RTX 4090 GPU Pod Bootstrap for ClickFormer-Mini
set -euo pipefail

echo "============================================================"
echo "  ClickFormer-Mini — Lium GPU Pod Setup & Pre-Flight Check"
echo "============================================================"

# 1. System audio & git-lfs libraries (Ubuntu / Debian)
if command -v apt-get >/dev/null 2>&1; then
  echo "[1/5] Installing system audio libraries (ffmpeg, libsndfile1, sox, git-lfs)..."
  apt-get update -qq
  DEBIAN_FRONTEND=noninteractive apt-get install -y -qq ffmpeg libsndfile1 sox git-lfs >/dev/null
fi

# 2. Install uv if not present
if ! command -v uv >/dev/null 2>&1; then
  echo "[2/5] Installing uv..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

# 3. Sync Python 3.11 environment with full audio, Praat F0, export, dev, and tracking extras
echo "[3/5] Syncing virtual environment via uv..."
uv sync --extra dev --extra audio --extra pitch --extra export --extra tracking

# 4. Hardware, NVMe disk, and Hugging Face auth check
echo "[4/5] Verifying GPU, NVMe storage, and Hugging Face auth..."
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv
else
  echo "WARNING: nvidia-smi not found (running on CPU)."
fi
df -h .

.venv/bin/python - <<'PY'
import torch
print(f"PyTorch: {torch.__version__} | CUDA available: {torch.cuda.is_available()} | GPUs: {torch.cuda.device_count()}")
try:
    import parselmouth
    print(f"praat-parselmouth: {parselmouth.__version__} (ready for clean F0 caching)")
except ImportError:
    print("WARNING: praat-parselmouth not installed; F0 extractor will use autocorr fallback.")
try:
    from huggingface_hub import whoami
    info = whoami()
    print(f"Hugging Face logged in as: {info.get('name', 'unknown')}")
except Exception:
    print("NOTE: Run `huggingface-cli login` (or export HF_TOKEN=...) to access gated corpora like basis-click-speech, Swivuriso, Odyssey, and Sunbird.")
PY

# 5. Pre-flight verification suite
echo "[5/5] Running full pytest suite & CPU smoke check..."
.venv/bin/pytest -q
.venv/bin/python scripts/smoke_test_cpu.py

cat <<'EOF'

============================================================
  READY FOR PHASE 1 -> PHASE 3 EXECUTION ON 2x RTX 4090!
============================================================
Next commands:
  0. Download & ingest all cleared Apache-2.0 SA corpora (AfriSwitch omitted):
     .venv/bin/python scripts/download_and_ingest.py --list
     .venv/bin/python scripts/download_and_ingest.py \
       --datasets all --audio-dir data/audio --out-dir data/raw --aug-dir data/aug

  1. Build protected 2,048 Click-Atomic SA tokenizer & audit 0.0% OOV:
     .venv/bin/python scripts/build_vocab_and_audit.py --output-dir artifacts/tokenizer

  2. Prepare leak-proof Apache-2.0 manifests + clean F0 caches:
     .venv/bin/python scripts/prepare_all_data.py \
       --input-manifests data/raw/*.jsonl \
       --output-dir data/prepared \
       --num-synth-cs 5000 --f0-backend parselmouth --num-workers 16

  3. Phase 2 Step 1 (Frozen-encoder head warmup, 1k steps):
     .venv/bin/torchrun --nproc_per_node=2 -m clickformer.train.trainer \
       --config configs/train_warmup_head.yaml \
       --train-manifest data/prepared/train.jsonl \
       --dev-manifest data/prepared/dev.jsonl \
       --output-dir checkpoints/step1_head_warmup

  4. Phase 2 Step 2a/2b (Dual-mode MCR-TDT joint training; stops first at diagnostic_stop_step=4000):
     .venv/bin/torchrun --nproc_per_node=2 -m clickformer.train.trainer \
       --config configs/train_clickformer_mini.yaml \
       --init-checkpoint checkpoints/step1_head_warmup/latest.pt \
       --train-manifest data/prepared/train.jsonl \
       --dev-manifest data/prepared/dev.jsonl \
       --output-dir checkpoints/step2_dual_mode

  5. Phase 3 Export + CPU Offline & 320 ms Streaming Benchmark:
     .venv/bin/python -m clickformer.export.bench_cpu \
       --onnx-dir artifacts/onnx --tokenizer artifacts/tokenizer/sa2048.model
============================================================
EOF
