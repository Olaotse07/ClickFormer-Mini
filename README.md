# ClickFormer-Mini (`v1.0`)

**Open-source (`Apache-2.0`), zero-language-ID, dual-mode (offline + `320 ms` live streaming) CPU-native ASR for all 13 Southern African languages — packaged as a `343.5 MB` ONNX bundle running `23.6×` real-time offline and `28.45 ms` per live chunk on 4 CPU threads (zero GPU).**

- **Model weights & CPU ONNX artifacts:** [huggingface.co/Olaotse07/clickformer-mini-v1](https://huggingface.co/Olaotse07/clickformer-mini-v1)
- **Previous CTC release (`v1.1`):** [huggingface.co/Olaotse07/click-asr-omni-300m](https://huggingface.co/Olaotse07/click-asr-omni-300m)
- **Languages (13, zero-LID):** All 11 official South African languages (`afr`, `eng`, `nbl`, `nso`, `sot`, `ssw`, `tsn`, `tso`, `ven`, `xho`, `zul`) + **Khoekhoegowab (`naq`)** + **Northern/Zimbabwean Ndebele (`nde`, kept strictly separate from `nbl`)**.
- **License:** [Apache-2.0](LICENSE) (see [NOTICE](NOTICE) for full upstream dataset attributions and Swivuriso's non-TTS restriction).

---

## Headline Results (`v1.0` — `35,000` Steps, `345.5h` Speaker-Disjoint Train)

Evaluated on **`38,138` speaker-disjoint held-out test utterances (`60.8h`, `0.0%` speaker leakage)** plus zero-shot external benchmarks. Raw JSON reports live in [`results/`](results/).

| Evaluation / Ablation | Mode | Utterances | Macro WER | Macro CER | Notes |
|---|---|---:|---:|---:|---|
| **Held-Out 13-Lang Test (Flagship)** | **Offline TDT** | 38,138 | **`31.24%`** | **`9.37%`** | Micro `30.58%` WER / `9.25%` CER (`114×` RT GPU) |
| Held-Out 13-Lang — Clean 16 kHz | Offline TDT | 27,617 | `29.73%` *(micro)* | `8.92%` *(micro)* | — |
| Held-Out 13-Lang — **8 kHz Telephony** | Offline TDT | 10,521 | **`33.03%`** *(micro)* | **`10.26%`** *(micro)* | Real 8 kHz phone speech (`Lwazi`) |
| **TDT vs. CTC Ablation (Same Checkpoint)** | Offline Aux-CTC | 38,138 | `48.96%` | `15.16%` | **TDT beat CTC by `-17.72%` abs WER (`-36.2%` rel.)** |
| **Live `320 ms` Causal Streaming** | Streaming TDT | 38,138 | `47.90%` | `16.50%` | Functional end-to-end; closing gap in `v2.0` |
| External Zero-Shot — Sunbird SA (7 langs) | Offline TDT | 2,892 | `46.39%` | `16.72%` | Micro `42.73%` WER / `15.70%` CER (`tsn` `25.06%`) |
| External Zero-Shot — FLEURS SA (5 langs) | Offline TDT | 3,596 | `49.90%` | `17.92%` | Micro `50.45%` WER / `17.57%` CER (`zul` `13.16%` CER) |

### Per-Language Breakdown (`38,138` Held-Out Clips — Offline TDT)

| Lang | Language | Clips | WER | CER | Soft-MoE Family Routing | Click Metrics *(where applicable)* |
|---|---|---:|---:|---:|---|---|
| `tsn` | Setswana | 4,273 | **24.68%** | 8.79% | **98.2%** → Sotho-Venda-Tsonga | — |
| `afr` | Afrikaans | 2,332 | **24.74%** | 8.52% | **97.0%** → Germanic/CS | — |
| `ven` | Tshivenda | 3,130 | **27.56%** | 8.24% | **94.6%** → Sotho-Venda-Tsonga | — |
| `nso` | Sepedi | 2,674 | **28.55%** | 9.41% | **94.5%** → Sotho-Venda-Tsonga | — |
| `tso` | Xitsonga | 3,512 | **28.74%** | 9.82% | **91.6%** → Sotho-Venda-Tsonga | — |
| `sot` | Sesotho | 3,780 | **29.50%** | 10.65% | **92.2%** → Sotho-Venda-Tsonga | `69.9%` recall |
| `eng` | SA English | 1,787 | **30.44%** | 8.67% | **93.0%** → Germanic/CS | — |
| `ssw` | siSwati | 2,668 | **32.93%** | 7.90% | **93.3%** → Nguni | `16.7%` Place CER · `81.2%` recall |
| `nde` | N. Ndebele | 1,641 | **33.52%** | 8.22% | **97.9%** → Nguni | `13.7%` Place CER · `83.8%` recall |
| `xho` | isiXhosa | 4,752 | **34.11%** | 8.96% | **96.2%** → Nguni | `12.3%` Place CER · `82.6%` recall |
| `naq` | Khoekhoegowab | 265 | **35.17%** | 12.69% | **96.0%** → Khoe-Kwadi | **`10.9%` Place CER · `82.4%` recall** |
| `nbl` | SA isiNdebele | 3,452 | **37.29%** | 9.26% | **91.1%** → Nguni | `63.8%` recall |
| `zul` | isiZulu | 3,872 | **38.88%** | 10.70% | **97.1%** → Nguni | `17.9%` Place CER · `80.5%` recall |

*All 13 languages automatically routed **`91.1%–98.2%`** into their exact linguistic family with zero language-ID prompt (`mean_router_entropy = 0.1597`).*

---

## CPU ONNX Speed & Footprint (4 CPU Threads, Zero GPU)

Benchmarked via [`results/cpu_bench.json`](results/cpu_bench.json) (`onnxruntime`, x86_64 Linux, MatMul-only INT8 with FP32 Conv1d & TDT heads, verified character-for-character parity against PyTorch):

| Mode | Bundle Size | Latency (p50 / p95) | Speed | Peak RSS (Delta) |
|---|---:|---|---|---|
| **Offline (`5s` clip)** | **`343.53 MB`** | **`211.83 ms`** / `226.36 ms` | **`23.60×` real-time** | `1.47 GB` (`+811 MB`) |
| **Offline (`15s` clip)** | **`343.53 MB`** | **`654.77 ms`** / `739.58 ms` | **`22.91×` real-time** | `1.47 GB` (`+811 MB`) |
| **Live `320 ms` Streaming** | **`343.88 MB`** | **`28.45 ms`** / `28.73 ms` per chunk (`348.45 ms` e2e) | **`11.25×` real-time** | `1.18 GB` (`+380 MB`) |

---

## Architecture Highlights (~300M Params)

Initialized from [`hf-audio/omniasr-ctc-300m-v2`](https://huggingface.co/hf-audio/omniasr-ctc-300m-v2) with five Southern Africa-native upgrades:
1. **Click-Atomic `sa2048` Tokenizer:** `20/20` indivisible Khoekhoegowab click effluxes + `18/18` mergeable Nguni click clusters (`0.0%` OOV across all 13 languages).
2. **Causal Click-Burst (`M1`) & Distilled F0 Pitch (`M2`) Branches:** Parallel `5 ms` click-transient CNN and causal `50 Hz` pitch/voicing CNN (no Praat needed at inference).
3. **`13×4` Fused Low-Rank Soft-MoE (`M3`):** Output-level soft-routing across top 8 Transformer layers (`layers 16–23`) separating Nguni, Sotho-Venda-Tsonga, Khoe-Kwadi, and Germanic/CS at `50 Hz`.
4. **Chunked-T Checkpointed TDT Decoder (`M4`):** Custom bit-exact memory-efficient TDT loss (`~90×` lower VRAM) + factored additive joiner + dual-mode offline/cache-aware `320 ms` streaming encoder with Attention Sinks.
5. **`SWITCH-CORE`:** On-the-fly `50 Hz` `Latent-CutMix`, `13`-language `Frame-LAL`, CAMEL joiner bias, and Switch-Triggered Internal-LM Dampening (`ST-ILMD`) for mid-utterance code-switching.

---

## Quickstart (CPU ONNX — No GPU Required)

```bash
pip install git+https://github.com/Olaotse07/ClickFormer-Mini.git onnxruntime sentencepiece soundfile huggingface_hub
```

### Offline Transcription
```python
from pathlib import Path
import soundfile as sf
from huggingface_hub import snapshot_download
from clickformer.export.tdt_ort import ClickFormerOfflineORT

root = Path(snapshot_download(
    "Olaotse07/clickformer-mini-v1",
    allow_patterns=["onnx/*", "tokenizer/*"],
))

runner = ClickFormerOfflineORT(
    encoder_path=root / "onnx/encoder_offline.int8.onnx",
    predictor_path=root / "onnx/predictor.onnx",
    joiner_path=root / "onnx/joiner.onnx",
    tokenizer_model_path=root / "tokenizer/sa2048.model",
    num_threads=4,
)

wav, sr = sf.read("audio_16k_mono.wav", dtype="float32")
assert sr == 16000
out = runner.transcribe(wav)
print(out["text"], "| lang:", out["detected_lang"])
```

### Live `320 ms` Streaming (`5,120` samples / chunk)
```python
from clickformer.export.tdt_stream_ort import ClickFormerStreamingORT

stream_runner = ClickFormerStreamingORT(
    encoder_stream_path=root / "onnx/encoder_stream.int8.onnx",
    predictor_path=root / "onnx/predictor.onnx",
    joiner_path=root / "onnx/joiner.onnx",
    tokenizer_model_path=root / "tokenizer/sa2048.model",
    num_threads=4,
)

session = stream_runner.new_session()
for i in range(0, len(wav), 5120):
    res = session.push_chunk(wav[i : i + 5120])
    print(res["full_text"], "| lang:", res["detected_lang"])
```

---

## Honest Limitations (`v1.0`) & `v2.0` Roadmap

`v1.0` was trained solo on **`2× RTX 4090` for `35,000` steps (~$16.70)** on `345.5h` of clean speech to validate the architecture end-to-end:
- **Streaming accuracy gap:** `320 ms` live streaming (`47.9%` WER) currently lags offline TDT (`31.2%`) because `320 ms` chunks saw only `8,750` gradient steps with `0 ms` lookahead.
- **Early convergence:** `M1`/`M2` residual gates (`click_alpha = 0.0009`, `pitch_gate = -0.017`) barely woke up by `35k` steps, and decoding is currently greedy (`beam=1`).
- **`ClickFormer-Mini v2.0` (next):** Warm-start from `v1.0` for `120k` steps on `1,500–3,000h+` (full Swivuriso + spontaneous SA speech), `55%` streaming curriculum + `160 ms` lookahead, `M1`/`M2` gate wake-up, and CPU TDT `beam=4` + ILME biasing — targeting **16%–21% offline WER** and **22%–26% live streaming WER**.

---

## Reproducing Training & Tests

```bash
uv sync --extra dev
pytest -q
bash scripts/run_balanced_v1.sh {phase1|step1|step2a|step2b|phase3}
```

## License & Attribution

Released under **[Apache-2.0](LICENSE)**. No raw training audio or transcripts are redistributed. Developed using **OmniASR-CTC-300M-v2** (Meta FAIR, Apache-2.0), **Basis Click Speech** (published by Basis, `https://huggingface.co/datasets/basis-ai/basis-click-speech`), **Swivuriso / African Next Voices** (DSFSI/UP, CC-BY-4.0 — *strictly ASR only; non-TTS terms apply*), **NCHLT & Lwazi** (DAC/CSIR/NWU/SADiLaR), **Afrivoice V2** (Digital Umuganda), **Common Voice**, **LibriSpeech**, **Afrikaans-30s**, **MUSAN**, and **OpenSLR-28**. See **[NOTICE](NOTICE)** for complete attribution terms.
