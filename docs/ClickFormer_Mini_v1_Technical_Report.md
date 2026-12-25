# ClickFormer-Mini: Dual-Mode Streaming & Offline Zero-LID CPU Speech Recognition for All 13 Southern African Languages

**Author:** Olaotse Ntshonono  
**Date:** December 25, 2026  
**Code:** [github.com/Olaotse07/ClickFormer-Mini](https://github.com/Olaotse07/ClickFormer-Mini)  
**Model Weights & CPU ONNX Bundle:** `Olaotse07/clickformer-mini-v1` (Apache-2.0)  
**Compute Budget:** `$16.70` end-to-end (`19.9` hours on `2× NVIDIA RTX 4090`)

---

## Abstract

Automatic Speech Recognition (ASR) for Southern African languages faces five simultaneous barriers that standard multilingual models fail to solve together: (1) sub-frame (`5–15 ms`) click transients in Nguni and Khoe-San languages that are smeared by standard `20 ms` SSL front-ends; (2) lexical tone and breathy depressor voicing cues degraded by telephony and noise; (3) highly agglutinative orthographies where stateless CTC decoders suffer severe word-boundary and spelling errors; (4) pervasive mid-sentence code-switching without labeled code-switched training audio; and (5) prohibitive GPU serving costs that block deployment across local startups, healthcare helplines, and call centers.

We present **ClickFormer-Mini (`v1.0`)**, an open-source, pure **Apache-2.0**, zero-language-ID (`zero-LID`), dual-mode (**`320 ms` cache-aware live streaming** and **full-context offline**) speech recognition architecture covering **all 13 Southern African languages** (`afr`, `eng`, `naq`, `nbl`, `nde`, `nso`, `sot`, `ssw`, `tsn`, `tso`, `ven`, `xho`, `zul`). Built by grafting four Southern Africa-native acoustic/linguistic modules and a five-pillar zero-CS-data code-switching framework (**SWITCH-CORE**) onto `OmniASR-CTC-300M-v2` (`321.04M` training parameters; `318.94M` inference TDT parameters; only **`7.64M` / `2.4%`** new parameters), ClickFormer-Mini introduces a bit-exact chunked-$T$ checkpointed Token-and-Duration Transducer (TDT) loss reducing peak joiner VRAM by **`~90×`**.

Trained on a strictly speaker-disjoint, Apache-2.0-clean corpus of **`345.5` hours** (`218,533` utterances, `7,388` speakers) for `35,000` steps (`$16.70` total compute) and evaluated across **`38,138` speaker-disjoint held-out test utterances (`60.8` hours)** plus `6,488` unseen external clips (`FLEURS` and `Sunbird`), ClickFormer-Mini achieves:
- **`31.24%` 13-language macro WER / `9.37%` CER** (`30.58%` micro WER / `9.25%` micro CER) in Offline TDT mode — including **`27.03%` WER / `6.38%` CER** across 11-language NCHLT, **`22.99%` WER** on spontaneous Afrikaans, and **`33.03%` WER / `10.26%` CER** across `10,521` real 8 kHz South African telephone calls (`Lwazi`).
- **`-17.72` absolute WER points (`-36.2%` relative reduction)** and **`-5.79` CER points (`-38.2%` relative)** for TDT over the auxiliary CTC head from the *exact same checkpoint* (`31.24%` vs. `48.96%` WER).
- **Text-book zero-LID specialization:** without any language prompt at inference, our 50 Hz 4-specialist Soft-MoE automatically routes **all 13 languages `91.1%–98.2%`** into their exact linguistic family (`Nguni`, `Sotho-Venda-Tsonga`, `Khoe-San`, `Germanic`), while achieving **`80.5%–83.8%` click recall** and **`10.9%–17.9%` Click-Place CER** across major click languages (`naq, xho, nde, ssw, zul`).
- **Real-time CPU deployment with zero GPU:** quantized via MatMul-only INT8 / FP32-Conv1d ONNX (**`343.5 MB`** offline / **`343.9 MB`** streaming), running **`28.45 ms` p50 per `320 ms` chunk** (**`11.25×` real time**, `348.5 ms` end-to-end latency) and **`211.8 ms` per 5 s offline clip** (**`23.6×` real time**) on **4 plain CPU threads**.

---

## 1. Introduction

Southern Africa's linguistic landscape spans four typologically distinct language families spoken side-by-side daily:
1. **Nguni (`zul, xho, ssw, nbl, nde`):** Conjunctive, highly agglutinative Bantu languages featuring dense alveolar, dental, and lateral click inventories (`c, q, x` and complex nasalized/voiced/aspirated clusters such as `ngc, ngq, ngx, gq, xh`) alongside lexical tone and breathy-voiced depressor consonants.
2. **Sotho–Venda–Tsonga (`nso, sot, tsn, ven, tso`):** Disjunctive/semi-disjunctive tonal Bantu languages featuring palatal/dental diacritics (`š, ḓ, ḽ, ṋ, ṱ, ṅ`), labiodental/whistled fricatives, and Sesotho click loans (`q, qh, nq, ngq`).
3. **Khoe-San (`naq`, Khoekhoegowab):** Non-Bantu click language employing four primary click places (`ǀ, ǁ, ǃ, ǂ`) crossed with five effluxes (`plain, g, h, kh, n` = 20 distinct click phonemes) plus lexical tone and nasalization diacritics (`ā, ē, ī, ō, ū, â, ê, î, ô, û`).
4. **Germanic (`afr, eng`):** South African English and Afrikaans, serving both as standalone languages and as pervasive embedded code-switching lexicons across urban South African speech.

Existing open ASR solutions fail Southern African production deployments along three axes:
- **Coverage & License Fragmentation:** Global models (`Whisper-Large-v3`, `1.55B`) lack usable accuracy on `xho, zul, nso, ven, tso, ssw, nbl, nde, naq` and cannot stream natively on CPUs. Strong regional fine-tunes (`OmniASR` CTC derivatives, Whisper regional adapters) either remain offline-only, require explicit language-ID prompts, rely on non-commercial (`CC-BY-NC`) corpora that prevent Apache-2.0 commercial adoption, or collapse on 8 kHz South African telephony.
- **Acoustic & Decoding Mismatch:** Standard Wav2Vec2/HuBERT/OmniASR front-ends downsample waveforms to `50 Hz` (`20 ms` stride), smearing `5–15 ms` click bursts, while stateless Connectionist Temporal Classification (CTC) struggles to spell 12–20 character agglutinative Nguni words and omits word boundaries on fast or noisy speech.
- **Infrastructure Reality:** Deploying `1B–3B` GPU-bound models is economically unviable for Southern African startups, municipal helplines, clinics, and SME call centers. Production viability requires **`< 400 MB` CPU-only ONNX execution** with real-time streaming latency.

**ClickFormer-Mini** addresses all three gaps in one unified, Apache-2.0 architecture trained end-to-end on a micro-budget of `$16.70`.

---

## 2. Architecture: ClickFormer-Mini

### 2.1 System Overview

ClickFormer-Mini grafts four compact, Southern Africa-native modules and the **SWITCH-CORE** code-switching subsystem onto the 24-layer `OmniASR-CTC-300M-v2` Transformer backbone while converting the entire encoder to **strictly causal dual-mode execution** (shared weights serving both `320 ms` stateful streaming and full-context offline inference).

```mermaid
flowchart TD
    A["16 kHz Raw Waveform (80-sample overlap tail in streaming)"] --> B["Causal EMA Norm (alpha=0.05, sigma_floor=0.015)"]
    B --> C1["OmniASR 7-Layer CNN (4.74M, 50 Hz, 20 ms stride)"]
    B --> C2["Module 1: Causal 5 ms 2-Band Click-Transient CNN (0.24M, 1.2-8 kHz)"]
    B --> C3["Module 2: Causal 50 Hz Distilled Pitch/Voicing CNN (0.30M, Praat F0)"]
    C1 --> F["Pre-SpecAugment Residual Fusion: h + alpha*h_click + beta*h_pitch"]
    C2 --> F
    C3 --> F
    F --> CM["SWITCH-CORE Pillar 1: On-the-Fly 50 Hz Latent-CutMix (train only, p=0.30)"]
    CM --> SA["SpecAugment + Weight-Aligned Causal PosConv (k=65, 64-frame ring cache)"]
    SA --> T1["Transformer Layers 0..15 (Dynamic Chunk-Causal + 4 Attention Sinks + 128 Left KV)"]
    T1 --> IC["Layer 12 Shared InterCTC (0 extra params, train only)"]
    T1 --> T2["Transformer Layers 16..23 + Module 3: Fused 2-MatMul 50 Hz Soft-MoE (4 Experts, rank 32, 2.15M)"]
    T2 --> LAL["SWITCH-CORE Pillar 2: 50 Hz 13-Lang Frame-LAL (0.013M)"]
    T2 --> CAM["Folded Encoder Proj + CAMEL Router-to-Joiner Bias (4 -> 512, 0.002M)"]
    T2 --> CTC["Aux 2,048 CTC Head (2.10M, stripped in TDT ONNX / bonus sherpa-onnx)"]
    CAM --> J["Module 4: Factored Additive TDT Joiner (512-dim, d in 0..4, 1.78M)"]
    P["TDT Predictor (2-Layer 384-dim LSTM, 3.15M) + Decode ST-ILMD"] --> J
    LAL -. "Switch Trigger" .-> P
    J --> OUT["2,048 Click-Atomic SA Tokens + Timestamps + Confidence + Live Lang/Regime"]
```

#### Exact Parameter Budget (`ClickFormerConfig`)

| Component | Parameters | Share (%) | Exported in TDT ONNX? |
|---|---:|---:|:---:|
| OmniASR 7-Layer Valid-Conv CNN (frozen in Step 2) | `4,736,512` | `1.48%` | Yes (FP32 Conv1d) |
| Weight-Aligned Causal PosConv (`k=65`, `16` groups) | `4,260,864` | `1.33%` | Yes (FP32 Conv1d) |
| 24-Layer Pre-LN Transformer (`d=1024, H=16, FFN=4096`) | `302,311,424` | `94.16%` | Yes (MatMul INT8) |
| **Module 1:** Causal 5 ms 2-Band Click-Transient CNN | `241,348` | `0.08%` | Yes (FP32 Conv1d) |
| **Module 2:** Causal 50 Hz Distilled Pitch / Voicing CNN | `304,820` | `0.09%` | Yes (FP32 Conv1d) |
| **Module 3:** 8-Layer Fused 2-MatMul Soft-MoE (`L16–23`) | `2,147,360` | `0.67%` | Yes (MatMul INT8) |
| **SWITCH-CORE:** 50 Hz 13-Lang `Frame-LAL` + `CAMEL` Bias | `15,373` | `0.005%` | Yes (Folded/INT8) |
| **Module 4:** TDT Predictor (`2×384` LSTM) + Joiner (`512`) | `4,929,285` | `1.54%` | Yes (FP32) |
| Auxiliary 2,048 CTC Head (regularization + ablation + bonus) | `2,099,200` | `0.65%` | Stripped (`ctc` bonus) |
| **Total Training Parameters** | **`321,044,138`** | **`100.00%`** | — |
| **Total Inference TDT Parameters (excl. Aux-CTC)** | **`318,944,938`** | **`99.35%`** | **`343.5 MB` ONNX** |

All Southern Africa-native additions combined (Modules 1–3 + SWITCH-CORE + TDT) add just **`7.64M` parameters (`2.4%` of total model size)**.

---

### 2.2 Dual-Mode Streaming Backbone Upgrades

To guarantee **bit-exact parity (`< 1e-4`)** between offline chunk-causal simulation and stateful `320 ms` ONNX chunking:

1. **Causal Block-EMA Waveform Normalization:** Global per-utterance mean/variance normalization is non-causal and breaks streaming. We replace it with causal block-level exponential moving average normalization ($\alpha_{\text{ema}}=0.05$, block size `320` samples = `20 ms`) clamped at $\sigma_{\text{floor}}=0.015$ to prevent noise amplification during silence:
   $$\hat{x}_t = \frac{x_t - \mu_b}{\max(\sqrt{\max(s_b - \mu_b^2, 0)},\ \sigma_{\text{floor}})}$$
2. **80-Sample Raw Overlap Tail:** Because the 7-layer OmniASR CNN uses valid convolutions with receptive field `400` samples and stride `320` samples (`20 ms`) with frame-local channel `LayerNorm` (no temporal batch stats), carrying only an **80-sample (`5 ms`) normalized waveform tail** across `5,120`-sample (`320 ms`) chunks yields exact 16-frame streaming outputs with **zero per-layer CNN caches**.
3. **Weight-Aligned Causal Positional Convolution (`k=65`):** OmniASR's pretrained `k=128` symmetric grouped convolution leaks `64` future frames (`1.28 s`). We slice the pretrained causal prefix `W[:, :, :65]` with `64`-frame left-only padding (a `64×1024` ring buffer in streaming ONNX), eliminating future lookahead while preserving pretrained local phase structure.
4. **Dynamic Chunk-Causal Attention + Attention Sinks:** During training, each batch samples one attention mode from `full (0.45)`, `320 ms / 16f (0.25)`, `560 ms / 28f (0.15)`, and `1120 ms / 56f (0.15)`. In chunk-causal modes, queries in chunk $c$ attend strictly to: (a) **`S = 4` pinned Attention Sink frames** (frames `0..3`, preventing streaming KV degradation on long calls), (b) a **`L = 128`-frame (`2.56 s`) sliding left context**, and (c) frames within the current chunk $c$.

---

### 2.3 Module 1: Causal 5 ms Two-Band Click-Transient CNN (`0.24M`)

Click releases in `naq, xho, zul, ssw, nbl, nde, sot` exhibit sharp broadband impulse bursts spanning **`5–15 ms`** concentrated in **`1.2–8 kHz`**. Standard `20 ms` stride-320 SSL front-ends integrate across the entire release and post-burst aspiration.

Module 1 operates in parallel on the normalized 16 kHz waveform using:
1. A causal high-pass FIR pre-filter isolating `1.2–8 kHz` transient energy alongside a mid-high band branch.
2. Causal strided depthwise-separable convolutions operating at `5 ms` (`80`-sample) internal resolution before downsampling to exact `50 Hz` (`320`-sample) alignment with the OmniASR CNN output.
3. Zero-initialized scalar residual fusion $\mathbf{h}' = \mathbf{h} + \alpha \cdot \mathbf{h}_{\text{click}}$ applied **prior to SpecAugment** so temporal masking regularizes both paths jointly without perturbing pretrained representations at Step 0.

---

### 2.4 Module 2: Causal 50 Hz Distilled Pitch / Voicing CNN (`0.30M`)

Nine of our 13 target languages are tonal (`zul, xho, ssw, nbl, nde, nso, sot, tsn, ven, tso, naq`), and Nguni languages exhibit strong pitch depression following breathy-voiced consonants. Rather than running slow CPU pitch trackers at inference time, Module 2 learns a lightweight causal 50 Hz CNN over raw audio supervised during training by **offline Praat (`parselmouth`) `F0` caches extracted from clean audio before any augmentation**:
$$\mathcal{L}_{\text{F0}} = \mathcal{L}_{\text{Huber}}(\hat{f}_0, f_0 \mid v=1) + \mathcal{L}_{\text{Huber}}(\Delta \hat{f}_0, \Delta f_0 \mid v=1) + \mathcal{L}_{\text{BCE}}(\hat{v}, v)$$
During training, the pitch branch uses `0.4` branch dropout so the encoder remains robust when fundamental frequencies are attenuated on 8 kHz telephony channels, fusing via zero-initialized residual gate $\beta$.

---

### 2.5 Module 3: Fused 2-MatMul 50 Hz Low-Rank Soft-MoE (`2.15M`)

To prevent typological interference between click-heavy Nguni, disjunctive Sotho–Venda–Tsonga, Khoe-San, and Germanic phonologies — without requiring a user-supplied language ID or brittle hard routing — we insert a **50 Hz Low-Rank Soft Mixture of Experts** on the top 8 Transformer layers (`layers 16–23`):
- **$E = 4$ linguistic-family experts** (`0: Nguni`, `1: Sotho-Venda-Tsonga`, `2: Khoe-San`, `3: Germanic`), each parameterized as a rank-$r=32$ bottleneck adapter $(\mathbf{A}_e \in \mathbb{R}^{1024 \times 32}, \mathbf{B}_e \in \mathbb{R}^{32 \times 1024})$ with $\mathbf{B}_e$ initialized to zero.
- **Fused 2-MatMul Execution:** Instead of looping over experts (which stalls CPU ONNX graphs), all 4 experts execute in **two dense matrix multiplications**:
  $$\mathbf{z} = \text{SiLU}(\mathbf{x}\mathbf{W}_A) \in \mathbb{R}^{B \times T \times (E \cdot r)}, \qquad \Delta\mathbf{x} = \big(\mathbf{z} \odot \text{repeat}(\mathbf{g}, r)\big)\mathbf{W}_B$$
  where $\mathbf{g} = \text{softmax}(\mathbf{W}_r \mathbf{x} / \tau) \in \mathbb{R}^{B \times T \times 4}$.
- **Supervision & LayerDrop Coupling:** Monolingual frames receive cross-entropy regime supervision ($\lambda_{\text{reg}}$); ambiguous or code-switched frames receive ignore index `-100` so the router learns smooth soft transitions. When Transformer `layerdrop = 0.1` skips layer $l$, its Soft-MoE block is skipped identically.

---

### 2.6 Module 4: Click-Atomic `sa2048` Vocab, Chunked-$T$ TDT & `MCR-TDT`

1. **Protected Click-Atomic `sa2048` SentencePiece Unigram Vocabulary:** Standard subword tokenizers shatter rare Khoekhoegowab click effluxes and Nguni click clusters into inconsistent character fragments. We build a 2,048-token Unigram vocabulary strictly on `train.jsonl` with:
   - **20 atomic Khoekhoegowab click efflux tokens** (`ǀ, ǀg, ǀh, ǀkh, ǀn, ǁ, ǁg, ǁh, ǁkh, ǁn, ǃ, ǃg, ǃh, ǃkh, ǃn, ǂ, ǂg, ǂh, ǂkh, ǂn`) excluded from merges so click identity is preserved atomically.
   - **18 mergeable Nguni click clusters** (`ngc, ngq, ngx, gc, nc, kc, qh, gq, nq, kq, xh, gx, nx, kx, ...`) plus Afrikaans `'n` and high-frequency Bantu prefixes (`uku, aba`).
   - Verified audit: **`20/20` atomic `naq` effluxes, `18/18` mergeable Nguni clusters, `0.0%` OOV (`0` UNKs) across all 13 languages**, and intact English CS stems.
   - **CTC Warm-Start:** `124` exact matching character/subword rows are copied directly from pretrained `hf-audio/omniasr-ctc-300m-v2` into the 2,048 Aux-CTC head before Step 1.

2. **Factored Additive TDT & Memory-Efficient Chunked-$T$ Checkpointed Loss (`~90×` VRAM Reduction):**
   Our TDT decoder combines a 2-layer `384`-dim LSTM Predictor (`3.15M`) with a factored additive `512`-dim Joiner (`1.78M`) predicting both `2,048` token logits and `5` duration skips $d \in \{0, 1, 2, 3, 4\}$ (with $d=0$ masked strictly on `<blank>` transitions).

   A key systems bottleneck of standard PyTorch TDT training on `24 GB` GPUs is materializing the 4D `(B, T, U+1, V+D)` lattice in FP32 (`~6–18 GB` per batch on 15 s utterances). Because the TDT forward DP depends *only* on the compact blank-skip tensor `(B, T, U+1, D)` (`~16 MB`) and target-emit tensor `(B, T, U, D)` (`~16 MB`), we implement **`tdt_loss_chunked`**: projecting and taking `log_softmax` over `32`-frame slices along $T$ inside `torch.utils.checkpoint(..., use_reentrant=False)` with explicit linear weights, extracting only the two compact log-prob slices before running the exact vectorized TDT DP (`cumsum` + `logcumsumexp` for intra-frame $d=0$). Numerical verification confirms **`0.00e+00` forward loss difference** and **`2.91e-09` max gradient difference** vs. the full 4D tensor while cutting peak Step 1/2 VRAM from `>24 GB` OOM down to **`6.0–13.8 GB`** on RTX 4090s.

3. **Zero-Cost Training Regularizers:**
   - **FastEmit ($\lambda = 0.004$):** Straight-through $(1+\lambda)$ gradient boost strictly on non-blank emission paths during streaming batches to reduce live emission delay with zero forward distortion.
   - **Zero-Param Shared Intermediate CTC (`InterCTC`):** Reuses the final `ctc_head` weights at Transformer Layer 12 (`w_inter_ctc = 0.15`), accelerating convergence with `0` extra parameters and zero inference cost.
   - **In-Place Mode-Consistency Regularization (`MCR-TDT`):** On streaming batches (`55%` of steps), a detached full-context offline pass over the identical pre-Transformer features distills frame posteriors into the streaming pass via temperature-scaled KL divergence ($\lambda_{\text{mcr}} = 2.5$).

---

### 2.7 `SWITCH-CORE`: 5-Pillar Zero-CS-Data Any-Pair Code-Switching (`0.015M`)

Because open commercial-clean Southern African corpora contain minimal authentic labeled code-switching across all $13 \times 12 = 156$ ordered language pairs, **SWITCH-CORE** engineers any-pair switching through five complementary mechanisms:

1. **Pillar 1 — On-the-Fly `50 Hz` `Latent-CutMix` (`p = 0.30`):** Inside `forward()`, monolingual utterances from different languages are spliced at `50 Hz` feature level (`A→B` and `A1→B→A2`) with per-channel boundary mean/variance alignment (eliminating microphone-seam shortcuts) and a `±2`-frame `-100` seam cushion, capped at `750` frames (`15 s`).
2. **Pillar 2 — Exact 2D Frame Supervision + `50 Hz Frame-LAL` + `CAMEL` Joiner Bias:** Exact `(B, T)` frame-level labels supervise both the 4-regime Soft-MoE and a 13-language **`Frame-LAL`** classifier (`1024→13`, `13,325` params). A zero-initialized **`CAMEL`** projection (`4→512`, `2,048` params) adds router regime probabilities directly into the encoder Joiner projection — folded inside `encoder_*.int8.onnx` at export for zero runtime Joiner overhead.
3. **Pillar 3 — `CS-Predictor Reset`, Stochastic Attenuation & Causal `ST-ILMD`:** During training, the Predictor LSTM state resets with `p = 0.15` (and at latent switch tokens) while scaling Predictor activations in `[0.35, 1.0]` on `25%` of batches. At decode time, `SwitchTriggeredILMDampener` monitors `50 Hz Frame-LAL` probabilities causally and briefly dampens the Predictor state the instant a language transition is detected.
4. **Pillar 4 — SA Matrix-Language-Frame (MLF) Text Synthesis & Bayesian Fisher Step 3:** Synthesizes `25,000` lines of Bantu-matrix/English-embedded hybrids (e.g., *uku-checka*, *ngi-late*) and 156-pair clauses for text-only Predictor adaptation anchored by diagonal Fisher Information (`EWC`) on monolingual dev text, gated strictly by monolingual dev WER regression (`<= 0.2%`).
5. **Pillar 5 — Switch-Aware Metrics:** Evaluates `SETER`, `SP-WER`, and per-frame switch latency alongside calibrated token softmax confidence scores.

---

## 3. Data Hygiene, Apache-2.0 Firewall & Training Setup

### 3.1 Strictly Apache-2.0-Clean Corpus (`345.5 h` Train / `60.8 h` Test)

Every non-commercial (`NC`), share-alike (`SA`), or proprietary corpus (`OpenSLR-32`, `AfriSwitch`, `AfriSpeech`, `ViXSD`, `Esethu`, `Labari`) is hard-blocked in `FORBIDDEN_TRAIN_DATASETS` (`0` forbidden records admitted). All speakers are unified into canonical dataset namespaces (`basis:<id>`, `nchlt:<lang>:<id>`, etc.) and hard-asserted for **`0.0%` speaker overlap** across `train` / `dev` / `test`.

| Source Corpus | License | Role | Languages Covered | Preparation Highlights |
|---|---|---|---|---|
| `basis-ai/basis-click-speech` (Scripted) | Basis 1.0 | Train/Dev/Test | `naq, nde, ssw, xho, zul` | `119.62 h` click anchor (`read` + `emotion`) |
| `basis-ai/basis-click-speech` (Conv.) | Basis 1.0 | Train (Pseudo) | `naq, nde, ssw, xho, zul` | `24,961` VAD turns (dev/test spk blocked) → 2-teacher consensus (`2,404` high-agreement turns) |
| `Swivuriso` (`za-african-next-voices`) | CC-BY-4.0 | Train/Dev/Test | `nbl, sot, tsn, tso, ven, xho, zul` | Balanced `10 h/lang` slice (`<=15 s`) from `~3,000 h` |
| `NCHLT Speech` (Base 11-lang) | CC-BY-3.0 | Train/Dev/Test | All 11 official SA langs | Balanced `10 h/lang` slice incl. full `xho`/`nbl`/`eng` |
| `Lwazi ASR Corpus` (8 kHz Telephony) | CC-BY-3.0 | Train/Dev/Test | `nbl, nso, sot, ssw, tsn, tso, ven, xho, zul` | Real 8 kHz SA telephone audio (`is_telephony=True`) |
| `Afrivoice V2` (`ndebele_afrivoice`) | CC-BY-4.0 | Train/Dev/Test | `nde` | `20 h` slice (`15–25 s` raw) → GPU CTC Viterbi split to `<=14.5 s` |
| `Afrikaans-30s` | CC-BY-4.0 | Train/Dev/Test | `afr` | `15 h` raw `30 s` overlapping chunks → GPU CTC Viterbi align (`1.5 s` edge trim) + `3,550` same-spk concat |
| `Common Voice 22.0` (`tn, af`) | CC0-1.0 | Train/Dev/Test | `tsn, afr` | Public-domain raw TSV + TAR ingestion |
| `LibriSpeech Clean` (`train.100`) | CC-BY-4.0 | Train only | `eng` | `8 h` (`>=5` words) full-sentence spacing calibration |
| `MUSAN` + `OpenSLR-28 RIRs` | CC-BY-4.0 / Apache-2.0 | Augmentation | — | Post-F0 noise, reverb, 8 kHz telephony (`p=0.22`), mobile Opus/AGC (`p=0.15`), cellular packet loss (`p=0.12`) |
| `Google FLEURS` & `Sunbird SA` | CC-BY-4.0 / Mixed | **Eval-Only** | `5` / `7` SA langs | Strictly isolated external zero-shot test sets (`6,488` clips) |

**Final Leak-Proof Split Summary:**
- **Train:** **`345.5 hours`** (`218,533` utterances across **`7,388` speakers** — incl. `2,324` mined organic CS clips, `3,000` seam-free synthetic any-pair CS clips, and `3,550` same-speaker `afr` concatenations): `xho` 46.2h, `zul` 45.0h, `afr` 35.2h, `tsn` 27.2h, `nbl` 27.1h, `tso` 26.2h, `sot` 25.4h, `nde` 25.3h, `ven` 25.3h, `ssw` 21.7h, `eng` 19.4h, `nso` 16.4h, `naq` 5.1h.
- **Dev:** `21,102` speaker-disjoint utterances across all 13 languages.
- **Held-Out Test:** **`60.8 hours`** (`38,138` speaker-disjoint utterances across all 13 languages, including `10,521` real 8 kHz telephony utterances).

### 3.2 Three-Stage Training & Exact Compute Accounting (`$16.70`)

All training ran on a single rented Lium `2× NVIDIA RTX 4090` (`24 GB` VRAM each, `31`-core Ryzen 9 7950X3D, `$0.84/hr`) using PyTorch `2.16.0+cu132`, DDP, `bf16` mixed precision, gradient checkpointing, `max_batch_seconds=120` per GPU (`~240 s` effective audio/step), and a **CPU-backed Polyak Weight EMA** (`decay=0.999`, `update_every=10`, `0 MB` GPU VRAM overhead):

1. **Step 1 — Frozen-Backbone Head Warmup (`1,000` steps, `11 min`, `0.70 s/step`):** Backbone + Modules 1–3 frozen (`alpha=0, pitch_gate=0, B=0`); warms up CTC + TDT heads (`lr=5e-4`).
2. **Step 2a — Diagnostic Gate (`4,000` steps, `1.76 hrs`, `1.60 s/step`):** Full unfrozen training (`lr_backbone=4e-5`, `lr_new_modules=3.5e-4`, `warmup=1,500`, cosine schedule to `35,000`, `w_tdt=1.0, w_ctc=0.3, w_inter_ctc=0.15, w_f0=1.0, lambda_reg=0.5, lambda_bal=0.1, lambda_mcr=2.5, lambda_lal=0.5, fastemit=0.004`). Verified non-zero module gates and healthy Soft-MoE specialization (`afr` `84.0%` Expert 3) before resuming.
3. **Step 2b — Balanced `v1.0` Convergence (`4,000 → 35,000` steps, `13.85 hrs`, `1.63 s/step`):** `13.8 GB` peak VRAM per RTX 4090, `~6.8` epochs over `345.5 h`. Final training losses reached `tdt = 7.2–21.3` vs. `ctc = 16.3–38.7`, and `Frame-LAL = 0.030` (`~97%` 50 Hz frame-level language ID).
4. **Step 3 — Bayesian Fisher MLF CS Adapt (`1,500` steps, `2 min`):** Evaluated on a stratified 650-clip 13-language dev gate against `latest_ema.pt` (`34.59%` vs. `35.63%` WER; `+1.04%` regression exceeded our `0.2%` gate). Our automated gate preserved **`latest_ema.pt`** as the flagship `v1.0` checkpoint while archiving `text_adapted.pt` separately.

**Total End-to-End Cost (`19.9 hrs @ $0.84/hr`):** Phase 1 (`2.8 hrs`, `$2.35`) + Step 1 (`0.2 hrs`, `$0.17`) + Step 2a/2b (`15.6 hrs`, `$13.10`) + Step 3, full 38k 2-GPU eval, Triple ONNX export, CPU bench & private backup (`1.3 hrs`, `$1.08`) = **`$16.70`**.

---

## 4. Experimental Results

### 4.1 Main Decoder & Mode Ablation (`38,138` Speaker-Disjoint Clips, `60.8 h`)

| Evaluation Mode & Decoder | 13-Lang Macro WER (%) | 13-Lang Macro CER (%) | Overall Micro WER / CER | 8 kHz Telephony (`10,521` clips) | 7-Lang Click-Cluster CER (%) |
|---|---:|---:|---:|---:|---:|
| **Offline TDT (Flagship `v1.0`)** | **`31.24`** | **`9.37`** | **`30.58 / 9.25`** | **`33.03 / 10.26`** | **`26.20`** |
| **320 ms Live Streaming TDT** | **`47.90`** | **`16.50`** | `47.30 / 16.58` | `51.94 / 18.52` | `35.44` |
| **Offline Aux-CTC (Same Checkpoint)** | `48.96` | `15.16` | `47.56 / 15.16` | `51.60 / 16.64` | `31.22` |

**Key Finding 1 — Massive TDT Advantage on Southern African Speech:** From the *exact same encoder representations*, our lightweight `4.93M`-parameter TDT head outperforms the auxiliary CTC head by **`-17.72` absolute WER points (`-36.2%` relative)** and **`-5.79` CER points (`-38.2%` relative)** — even beating offline CTC in `320 ms` causal streaming mode (`47.30%` vs. `47.56%` micro WER).

**Key Finding 2 — Telephony Resilience:** Across **`10,521` real 8 kHz South African telephone calls (`Lwazi`)**, Offline TDT achieves **`33.03%` WER / `10.26%` CER** — only `+1.79` WER points above the 13-language aggregate, validating our telephony/Opus/packet-loss augmentation strategy.

---

### 4.2 Full 13-Language Breakdown (`38,138` Held-Out Test Utterances)

| Lang | Language Name | Test Clips | Offline TDT WER (%) | Offline TDT CER (%) | Offline Aux-CTC WER (%) | TDT vs. CTC Gain | 320 ms Stream WER (%) | Click-Cluster CER (%) | Click-Place CER (%) | Click Recall (%) | Click Prec. (%) | Ref Clicks |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `tsn` | Setswana | 4,273 | **24.68** | **8.79** | 42.52 | `-17.84` | 38.49 | — | — | — | — | 0 |
| `afr` | Afrikaans | 2,332 | **24.74** | **8.52** | 37.31 | `-12.57` | 36.53 | — | — | — | — | 0 |
| `ven` | Tshivenda | 3,130 | **27.56** | **8.24** | 46.43 | `-18.88` | 42.72 | — | — | — | — | 0 |
| `nso` | Sepedi | 2,674 | **28.55** | **9.41** | 41.78 | `-13.23` | 42.50 | — | — | — | — | 0 |
| `tso` | Xitsonga | 3,512 | **28.74** | **9.82** | 43.77 | `-15.03` | 45.57 | — | — | — | — | 0 |
| `sot` | Sesotho | 3,780 | **29.50** | 10.65 | 43.97 | `-14.47` | 45.07 | 31.96 | 26.94 | 69.86 | 91.07 | 219 |
| `eng` | SA English | 1,787 | 30.44 | **8.67** | 58.64 | **`-28.19`** | 50.65 | — | — | — | — | 0 |
| `ssw` | siSwati | 2,668 | 32.93 | **7.90** | 53.96 | `-21.03` | 55.36 | 21.74 | 16.68 | **81.16** | 84.57 | 1,067 |
| `nde` | N. Ndebele | 1,641 | 33.52 | **8.22** | 47.07 | `-13.55` | 50.65 | **19.10** | **13.67** | **83.78** | **87.62** | 1,529 |
| `xho` | isiXhosa | 4,752 | 34.11 | **8.96** | 55.62 | **`-21.50`** | 53.93 | **20.15** | **12.29** | **82.62** | **85.02** | 3,930 |
| `naq` | Khoekhoegowab | 265 | 35.17 | 12.69 | 52.77 | `-17.60` | 43.68 | 21.35 | **10.90** | **82.36** | 81.44 | 890 |
| `nbl` | isiNdebele (ZA) | 3,452 | 37.29 | **9.26** | 54.80 | `-17.52` | 59.79 | 45.37 | 41.92 | 63.79 | 63.72 | 928 |
| `zul` | isiZulu | 3,872 | 38.88 | 10.70 | 57.86 | `-18.99` | 57.76 | 23.71 | 17.87 | **80.47** | 84.58 | 2,412 |
| **Macro** | **All 13 Langs** | **38,138** | **31.24** | **9.37** | **48.96** | **`-17.72`** | **47.90** | **26.20** | — | — | — | **10,975** |

**Key Finding 3 — Single-Digit CER on 10/13 Languages & Zero Click Collapse:** Ten of 13 languages achieve **`7.90%–9.82%` CER**, confirming strong orthographic fidelity even across long agglutinative Nguni words (`ssw 7.90%`, `nde 8.22%`, `xho 8.96%`, `nbl 9.26%`). Across `10,975` reference clicks, the model exhibits **zero click collapse**: on `naq` (`890` reference clicks), it predicts `900` clicks (`82.4%` recall, `81.4%` precision, only `23` deletions, **`10.90%` Click-Place CER**), and on `xho`/`nde`/`ssw`/`zul` recall stays in **`80.5%–83.8%`** with **`84.6%–87.6%` precision**.

---

### 4.3 Per-Dataset & External Zero-Shot Benchmarks

#### Per-Dataset Held-Out Test Breakdown (Offline TDT)

| Dataset | Domain | Clips | Languages | Macro WER (%) | Macro CER (%) |
|---|---|---:|---:|---:|---:|
| `afrikaans_30s` (aligned) | Spontaneous Podcasts/Sermons | 733 | 1 | **22.99** | 9.43 |
| `nchlt` (Base 11-lang) | Clean Read Speech | 16,689 | 11 | **27.03** | **6.38** |
| `afrivoice_v2` (aligned) | Spontaneous Mobile (`nde`) | 1,446 | 1 | 32.89 | **7.93** |
| `lwazi` | Real 8 kHz SA Telephony | 10,521 | 9 | 33.47 | 10.35 |
| `basis_click_speech` | Scripted + Emotional Clicks | 2,558 | 5 | 33.89 | 10.02 |
| `swivuriso` | Multi-Domain SA Speech | 5,901 | 7 | 34.56 | 10.54 |
| `common_voice_22` | Crowd-Sourced (`tsn, afr`) | 290 | 2 | 40.53 | 11.75 |

#### Unseen External Zero-Shot Benchmarks (`6,488` Utterances, Offline TDT)

- **Full `Sunbird SA` (`2,892` clips, 7 langs):** `tsn` **`25.06%` WER (`8.99%` CER)**, `afr` **`33.13%` WER (`14.56%` CER)**, `sot` `38.76%` WER (`13.50%` CER), `nbl` `43.18%` WER (`11.46%` CER), `zul` `47.18%` WER (`12.57%` CER), `xho` `60.47%` WER (`18.96%` CER, `23.4%` Click-Place CER), `eng` (East African English slice) `76.96%` WER → 7-lang macro `46.39%` WER / `16.72%` CER (`13.3%` macro CER across the 6 South African languages!).
- **Full `FLEURS SA` (`3,596` unseen Wikipedia clips, 5 langs):** `zul` **`13.16%` CER** (`47.64%` WER), `nso` **`16.35%` CER** (`45.45%` WER), `afr` `19.65%` CER (`45.25%` WER), `eng` (`en_us`) `19.86%` CER (`46.75%` WER), `xho` `20.56%` CER (`64.40%` WER, `27.95%` Click-Place CER) → macro `49.90%` WER / `17.92%` CER at `131.7×` real time on GPU. Qualitative inspection confirms FLEURS word errors stem predominantly from unseen foreign Wikipedia proper nouns (e.g., *Ottawa* → *othawa*, *Canada* → *khaladwa*) while native syntactic structure remains intact.

---

### 4.4 Zero-LID `13×4` Soft-MoE Specialization & SWITCH-CORE Verification

Measured across a balanced 650-clip 13-language speaker-disjoint dev set (`telemetry_13lang_step35000_ema.json`, mean router entropy **`0.1597`**):

| Language | Family Target | Expert 0 (Nguni) | Expert 1 (Sotho–Venda–Tsonga) | Expert 2 (Khoe-San) | Expert 3 (Germanic) |
|---|---|---:|---:|---:|---:|
| `nde` | Nguni (E0) | **`97.89%`** | `0.76%` | `0.86%` | `0.49%` |
| `zul` | Nguni (E0) | **`97.05%`** | `0.67%` | `1.98%` | `0.30%` |
| `xho` | Nguni (E0) | **`96.16%`** | `0.88%` | `2.55%` | `0.41%` |
| `ssw` | Nguni (E0) | **`93.31%`** | `2.11%` | `3.27%` | `1.31%` |
| `nbl` | Nguni (E0) | **`91.09%`** | `6.59%` | `0.75%` | `1.57%` |
| `tsn` | S–V–T (E1) | `0.86%` | **`98.23%`** | `0.57%` | `0.34%` |
| `ven` | S–V–T (E1) | `4.27%` | **`94.58%`** | `0.59%` | `0.56%` |
| `nso` | S–V–T (E1) | `4.13%` | **`94.49%`** | `0.40%` | `0.98%` |
| `sot` | S–V–T (E1) | `6.60%` | **`92.18%`** | `0.62%` | `0.61%` |
| `tso` | S–V–T (E1) | `7.21%` | **`91.57%`** | `0.40%` | `0.82%` |
| `naq` | Khoe-San (E2) | `2.19%` | `0.90%` | **`96.02%`** | `0.90%` |
| `afr` | Germanic (E3) | `1.39%` | `1.20%` | `0.43%` | **`96.99%`** |
| `eng` | Germanic (E3) | `2.95%` | `3.33%` | `0.76%` | **`92.97%`** |

**SWITCH-CORE Telemetry (`step 35,000` EMA):**
- Zero-init `CAMEL` router-to-joiner bias (`4→512`): grew cleanly from `0.0000` to **L2 norm `2.0212`** (`max_abs = 0.3907`).
- `50 Hz Frame-LAL` (`1024→13`): converged from `2.74` down to **`0.030`** (`lang_head` L2 norm `4.4004`).
- `ST-ILMD` monolingual overhead on FLEURS-200: negligible (`+0.31%` WER overall, `0.00%` on English) while remaining armed for live switches.
- Converged side-scanner gates: `pitch_gate = -0.017075` (strong Module 2 engagement), `click_alpha = 0.000892` (see Section 6).

---

### 4.5 4-Thread CPU Production ONNX Benchmark (Zero GPU)

Exported with **MatMul-only INT8 quantization** (`op_types_to_quantize=["MatMul"]`), strictly preserving all encoder `Conv1d` ops and TDT Predictor/Joiner in FP32 to prevent silent truncation (`sherpa-onnx #4509`) and protect `5 ms` click/pitch features. Benchmarked on `4` x86_64 CPU threads (`results/cpu_bench.json`):

| Mode | Bundle Size (MB) | Latency (p50 / p95) | End-to-End Latency | RTF | **RTFx (Speedup)** | RSS Delta (MB) |
|---|---:|---:|---:|---:|---:|---:|
| **Offline (`5 s` clip)** | **`343.53 MB`** | `211.83 ms` / `226.36 ms` | `211.83 ms` | `0.0424` | **`23.60×`** | `811.3 MB` |
| **Offline (`15 s` clip)** | **`343.53 MB`** | `654.77 ms` / `739.58 ms` | `654.77 ms` | `0.0437` | **`22.91×`** | `811.3 MB` |
| **Live `320 ms` Streaming** | **`343.88 MB`** | **`28.45 ms` / `28.73 ms`** | **`348.45 ms`** | `0.0889` | **`11.25×`** | **`379.6 MB`** |

Real audio parity verification across `afr, eng, naq, nde, zul` confirmed **near character-for-character equivalence** between FP32 stateful PyTorch streaming and `343.9 MB` INT8 CPU ONNX streaming — preserving Khoekhoegowab clicks (`ǀ, ǃ, ǂ`), macrons (`nētsē`), Nguni clusters (`gq`), and Zulu morphology with zero quantization degradation.

---

## 5. Production Deployment Patterns

Because ClickFormer-Mini runs completely GPU-free on 4 CPU threads (`< 350 MB` per mode), it unlocks immediate production adoption across Southern African voice applications:

1. **Two-Pass Real-Time Voice Agent (Recommended Live Pattern):** Stream `encoder_stream.int8.onnx` (`28.45 ms`/chunk) for sub-`350 ms` live captions, language-ID routing, and VAD barge-in; upon speaker pause, re-score the utterance with `encoder_offline.int8.onnx` (`211.8 ms` for 5 s on the same CPU) to deliver full `31.2%` WER / `9.4%` CER accuracy into downstream LLMs or IVR logic.
2. **Batch Telephony & WhatsApp Voice-Note Processing:** `ClickFormerOfflineORT` automatically splits multi-minute calls at low-energy pauses (`<= 14 s` windows), transcribing `23.6` minutes of multilingual 8 kHz/16 kHz audio per CPU minute while emitting per-token timestamps, calibrated confidence scores, `detected_lang`, and `switch_events`.
3. **Zero-Retrain Domain Hotword Biasing:** Per-session `PrefixTrieBooster` boosts custom SA proper nouns, banks, clinics, townships, and product names directly inside TDT decoding without retraining.
4. **Edge & Mobile Compatibility:** External `.weights` files enable `mmap` + `session.disable_prepacking=1` on ARM64 / Apple Silicon (`#4557`), while `model_aux_ctc.int8.onnx` (`328 MB`) provides drop-in single-file compatibility for existing `sherpa-onnx` C++/Android/iOS stacks.

---

## 6. Diagnostic Insights & `ClickFormer-Mini v2.0` Roadmap

A major contribution of `v1.0` is exposing four exact, empirically measured levers for scaling to **`ClickFormer-Mini v2.0` (`120k` steps on full `~2,000+` hours)** while keeping the same `~320M` CPU-friendly footprint:

1. **Unleashing Uncapped Open Data (`345.5 h → ~2,000+ h`, `35k → 120k` steps):** To stay inside `$21`, `v1.0` capped `Swivuriso` at `10 h/lang` (leaving `~2,600 h` unused), `NCHLT` at `10 h/lang`, and `Afrivoice_nde` at `20 h` (leaving `~478 h` unused). Capacity analysis shows `320M` parameters remain strongly data-hungry up to `10,000+` hours; warm-starting `v2.0` from `v1.0` on the full corpus is projected to push macro WER from `31.2%` into the **`15–22%` (`4.5–6.5%` CER)** range across all 13 languages.
2. **Closing the `320 ms` Streaming Gap (`47.90% → ~34–38%` in `v1.0` / `<25%` in `v2.0`):** In `v1.0`, `320 ms` chunks received only `25%` of `35k` steps (`8,750` updates) and `MCR-TDT` distilled only CTC logits. In `v2.0`, raising `320 ms` chunk sampling to `45%` (`54,000` streaming steps = `6×` more updates), adding encoder-hidden `MCR` distillation, and exporting a `560 ms` intermediate streaming profile will sharply close the streaming-offline gap.
3. **Activating Module 1 (`Click-CNN`) with Auxiliary Click-Frame Supervision:** While Praat F0 distillation drove Module 2 (`pitch_gate = -0.0171`) to engage `20×` stronger than Module 1 (`click_alpha = 0.00089`), Module 1 had no direct auxiliary loss. Adding a lightweight 50 Hz click-presence & click-place auxiliary head on Module 1 during training will explicitly mobilize the `5 ms` front-end against click-efflux confusions in `naq, xho, zul, nbl`.
4. **Paired Audio-TDT Replay in Step 3 SWITCH-CORE:** Pure text-only LM updates drifted `+1.04%` WER on monolingual dev; mixing `15–20%` paired audio-TDT replay with a `5e-6` LR and stronger Fisher anchor (`0.20`) will unlock Step 3 MLF code-switching gains with `0.0%` monolingual regression.

---

## 7. Conclusion

**ClickFormer-Mini `v1.0`** demonstrates that frontier, dual-mode, zero-LID speech recognition across all 13 Southern African languages — including Khoekhoegowab clicks and real 8 kHz South African telephony — does not require billion-parameter models, proprietary non-commercial datasets, or GPU inference clusters. By combining targeted linguistic inductive biases (`7.64M` added parameters), a `90×` lower-VRAM chunked-$T$ TDT loss, strict Apache-2.0 data hygiene, and MatMul-only INT8 ONNX engineering, a single `$16.70` training run delivers **`31.24%` macro WER (`9.37%` CER)**, a **`-17.72` WER gain over CTC**, **`91–98%` zero-LID 13-language family routing**, and **`28.45 ms` live `320 ms` streaming on 4 CPU threads**.

---

## References

1. **OmniASR:** Meta AI, *Omnilingual ASR (`omniasr-ctc-300m-v2`)*, 2025.
2. **TDT:** H. Xu et al., *Efficient Sequence Transduction by Jointly Predicting Tokens and Durations*, ICML 2023.
3. **FastEmit:** J. Yu et al., *FastEmit: Low-Latency Streaming ASR with Sequence-Level Emission Regularization*, ICASSP 2021.
4. **Attention Sinks:** G. Xiao et al., *Efficient Streaming Language Models with Attention Sinks*, ICLR 2024; XLSR-Transducer Streaming Sinks, 2025.
5. **MCR-TDT:** NVIDIA NeMo Team, *In-Place Mode-Consistency Regularization for Dual-Mode Streaming/Offline TDT ASR*, 2026.
6. **InterCTC:** J. Lee & S. Watanabe, *Intermediate Loss Regularization for CTC-Based Speech Recognition*, ICASSP 2021; *PhoneticXEUS*, 2026.
7. **Diagonal-Fisher EWC:** J. Kirkpatrick et al., *Overcoming Catastrophic Forgetting in Neural Networks*, PNAS 2017; Bayesian Fisher Text-Only Transducer Adaptation, 2026.
8. **Datasets & Benchmarks:** `basis-ai/basis-click-speech` (Basis AI); `Swivuriso / African Next Voices` (DSFSI, University of Pretoria); `NCHLT Speech Corpus` (SADiLaR / Barnard et al.); `Lwazi ASR Corpus` (CSIR / DSFSI); `Afrivoice V2` (Digital Umuganda); `afrikaans-30s` (A. Oosthuizen); `Common Voice 22.0` (Mozilla); `LibriSpeech` (Panayotov et al.); `MUSAN` & `OpenSLR-28` (Snyder / Ko et al.); `FLEURS` (Conneau et al., Google); `Sunbird Speech Benchmark` (Sunbird AI).
