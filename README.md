# ClickFormer-Mini

**A Southern Africa-native, zero-language-ID, dual-mode (cache-aware live streaming + full-context offline) multilingual ASR architecture (`~325–335M` params, `~340–355 MB` CPU ONNX, Apache-2.0) built for all 13 Southern African languages, click consonants, lexical tone, 8 kHz telephony, and natural urban code-switching — with zero GPU required in production.**

> **Status:** Full local Phase 0–3 codebase + dataset ingestion adapters built and verified on CPU (`pytest` + CPU smoke test + `ruff` green) — ready for 2× RTX 4090 pod execution.
>
> **Direct upgrade over:** [`Olaotse07/click-asr-omni-300m` (`v1.1`)](https://huggingface.co/Olaotse07/click-asr-omni-300m) (`312 MB` INT8 CTC, `0.0296` RTF). Reuses the proven data hygiene, speaker-disjoint split discipline, and ONNX parity tooling from `../click-asr-omni-300m/`, while upgrading the model architecture itself to fix `v1.1`'s exact measured ceilings.

---

## 1. What We Are Fixing (Measured `v1.1` Bottlenecks → Target Bars)

`click-asr-omni-300m v1.1` proved a compact CPU model can cover all 13 Southern African languages (`3.1–7.8%` CER; `84.53%` Khoekhoegowab click recall), **but** exposed four architectural ceilings of vanilla global-vocab CTC:

1. **Click-efflux blurring:** On `Basis naq`, `v1.1` hit **`6.89%` Click-Place CER** yet **`17.95%` Click-Cluster CER** (`2.6×` worse — confusing voiced/aspirated/nasal click effluxes like `ǃa → ǃga`) under standard `20 ms` (`320×`) encoder frames.
2. **High word error despite strong character fidelity:** Frame-independent CTC + ~10,000 dead non-African vocabulary logits produced `~30–40%` raw WER on full Nguni sentences (`abagibele` vs. `abagibeli`, compound spacing errors).
3. **Cross-regime spacing & orthographic tension:** Southern Africa mixes conjunctive Nguni (`~11%` spaces), disjunctive Sotho-Venda-Tsonga (`~18%` spaces), 20-click tonal Khoekhoegowab (`naq`), and Germanic/code-switched speech (`afr`/`eng`); fixing long `afr`/`eng` sentences on `FLEURS` hurt short NCHLT `afr` fragments.
4. **Untested & unmodeled urban code-switching:** No native mechanism for mid-sentence / intra-word switches (*"ngi-late"*, *"uku-checka"*, *"i-account"*).

### Concrete Target Bars (Definition of Done for `ClickFormer-Mini` v1.0)

| Benchmark / Metric | `v1.1` Baseline | `ClickFormer-Mini` Target |
|---|---:|---:|
| **Basis Click Speech** (`n=3,482`, 5 langs) | `33.51%` WER / `7.08%` CER / `16.77%` Click-Cluster | **< 24% WER / < 5.5% CER / < 12% Click-Cluster** |
| **Basis `naq` Click-Cluster / Place CER** | `17.95%` Cluster / `6.89%` Place | **< 12.5% Cluster / < 5.5% Place** |
| **Lwazi-8k Telephony** (`n=10,647`, 9 langs) | `32.95%` WER / `7.48%` CER / `25.60%` Click-Cluster | **< 25% WER / < 6.0% CER / < 19% Click-Cluster** |
| **FLEURS Eval-Only** (`n=3,596`, 5 langs) | `40.17%` WER (`v1.1`) vs. `33.24%` (zero-shot base) | **Beat zero-shot base (`< 32%` macro WER)** |
| **Code-Switching & Multi-Source SA Eval (`Odyssey` 1h + `Sunbird` SA slice + mined CS dev)** | Untested in `v1.1` | **Beat `v1.1` & Whisper-v3-turbo cleanly on SA CS & multi-domain SA** |
| **Global African Leaderboard (`PazaBench` SA Slice, 52 models)** | Unbenchmarked in `v1.1` | **Top-tier `WER` / `CER` / CPU `RTFx` Pareto frontier** |
| **CPU ONNX Offline Speed & Footprint (4 threads)** | `312 MB` · `148 ms` (5s) · `1.25 GB` RSS | **`~340–355 MB` · `< 210 ms` (5s, >20× RT) · `< 1.6 GB` RSS** |
| **CPU ONNX Live Streaming (`320 ms` chunk, 4 threads)** | Offline-only (no open-source SA streaming ASR exists) | **`< 65 ms` compute / `320 ms` chunk (`~355–385 ms` live latency) · tight single-digit rel. WER gap vs. offline** |

---

## 2. Architecture Spec (`~325–335M` Params, Apache-2.0)

### Pretrained Base Backbone (`hf-audio/omniasr-ctc-300m-v2`, Dual-Mode Streaming + Offline)
Verified directly from live `config.json` and `transformers` `modeling_omniasr.py`:
- **Audio input & Causal Normalization:** 16 kHz mono PCM `float32`, shape `(B, 1, T)`. Because live `320 ms` chunks cannot see future utterance statistics (and per-chunk norm would amplify silent pauses `100×`), replace full-utterance norm with **causal EMA running mean/variance clamped at a noise floor (`sigma_floor ≈ 0.01–0.02`)**, carrying 2 tiny state scalars `(ema_mean, ema_var)` across streaming chunks so training matches live streaming and offline identically.
- **CNN frontend (`4.72M`, Natively Streaming-Safe!):** 7-layer valid (`padding = 0`) Conv1D, `conv_dim = [512]*7`, `conv_kernel = [10, 3, 3, 3, 3, 2, 2]`, `conv_stride = [5, 2, 2, 2, 2, 2, 2]` → exact **`320×` (`20 ms` / `50 Hz`)** stride with `400`-sample receptive field (`T_enc = floor((T - 400) / 320) + 1`, e.g., `49` frames for `16,000` samples — **not** `T // 320`). Crucially, `OmniASRLayerNormConvLayer` **already uses per-frame channel-only `LayerNorm`** (NOT Wav2Vec2-Base's time-pooled `GroupNorm`!), so prepending just **`80` saved raw audio samples (`5 ms` / `320 bytes`)** to each `320 ms` (`5,120`-sample) chunk yields **bit-for-bit identical `50 Hz` frames** (`16` frames/chunk) to offline mode with zero per-layer CNN ring buffers.
- **Causal Weight-Aligned Positional Conv (`OmniASRPositionalConvEmbedding`):** Live `OmniASR` uses `kernel_size = 128`, `groups = 16`, `padding = 64` (center tap `t` at index `64`, `1.26 s` right lookahead at `65..127`). **Never** naively switch `padding=64` to left-padding `127` (which shifts every weight by `1.28 s` and destroys pretrained representations!). Instead, apply **weight-aligned causal truncation** to `W_pretrained[:, :, 0:65]` (`kernel_size = 65`, strictly left-padded by `64`, `64`-frame ring buffer = `256 KB`, `wav2vec-S` ACL 2024).
- **Transformer encoder (`301.99M`, Dynamic Chunk-Causal Attention + Attention Sinks + `MCR-TDT`):** `24` layers, `hidden_size = 1024`, `intermediate_size = 4096`, `num_attention_heads = 16`, **`layerdrop = 0.1`** (verified from `config.json`; `bos_token_id = 0`, `pad_token_id = 1`, `eos_token_id = 2`; explicit SpecAugment added in `clickformer_mini.py` since `OmniASRAudioModel` has none built-in). Trained with **dynamic chunk-causal attention masks** (`U2++` / NVIDIA Cache-Aware `FastConformer` ICASSP 2024): sample **`full` offline (~40–50%)** and streaming chunks **`[320 ms, 560 ms, 1120 ms]` (~50–60%)**, using **Attention Sinks** (`4–8` permanently pinned initial frames + **`128`-frame sliding left window**, `~12–25 MB` KV cache — halving KV RAM while improving streaming WER `~12%` relative on 300M Wav2Vec2 backbones per `XLSR-Transducer`, ICASSP 2025) and **In-Place Mode-Consistency Regularization (`MCR-TDT`, NVIDIA Apr 2026 `arXiv:2604.19079`)** so the streaming pass self-distills directly from the full-context pass (`stop_grad`) inside the same model with zero extra teacher VRAM.
- **Vocab swap savings:** Replacing the pretrained `10,288`-token global CTC head (`10.53M`) with our **`2,048`-token SA head (`2.10M`) saves `8.44M` parameters**, leaving room for all 4 SA-native modules while staying right around **`~325–335M` total** (`~340–355 MB` CPU ONNX with FP32 `Conv1d` + FP32 TDT heads).

*(Backbone-agnostic design: keeping `model_id` configurable lets us optionally scale the finished `ClickFormer-Mini` recipe once to `hf-audio/omniasr-ctc-1b-v2` → `ClickFormer-1B` later without rewriting architecture code.)*

---

### The 4 Southern Africa-Native Modules (All Kept — Zero Corner-Cutting)

#### Module 1: Causal Parallel `5 ms` Click-Transient CNN (`~0.4–1.5M`)
- **Purpose:** Resolve `8–15 ms` ingressive click bursts and post-release voicing/aspiration/nasal effluxes (`ǀ ǁ ǂ ǃ`, `c q x`) without `20 ms` stride smearing — while still firing strongly on 8 kHz G.711 telephony (`300–3400 Hz`) and streaming cleanly with zero right lookahead.
- **Wiring:**
  - Strictly **causal** high-pass front (**`1.2–8 kHz`**, or 2-band **`1.2–3.8 kHz` + `3.8–8 kHz`**) on the raw 16 kHz waveform so lateral/alveolar click bursts (`ǁ`, `ǃ`, `1.2–3.4 kHz`) survive 8 kHz telephony cutoffs.
  - Strictly **left-padded causal** depthwise-separable 1D CNN operating at **`5 ms` stride (`80` samples at 16 kHz)** → `200 Hz` micro-frames, with an explicit tiny conv ring buffer / audio overlap in streaming mode.
  - **Learned peak-preserving attention pooling** (`4 → 1` micro-frames) aligned dynamically to `OmniASR`'s exact `T_enc = floor((T - 400) / 320) + 1` frame count for arbitrary input length `T` in offline ONNX and exact `16`-frame chunks (`320 ms`) in streaming ONNX (no phase-shifting `interpolate`).
  - Injected right after `OmniASR`'s `subsampling` projection — and **before** explicit SpecAugment time/channel masking (preventing unmasked raw-waveform shortcut leakage) — via a **zero-initialized residual gate** with Kaiming-initialized `W_g` and `weight_decay = 0.0` on `alpha`:
    ```text
    h' = h + alpha * tanh(W_g(z_click))    # alpha = 0.0 at step 0; non-zero dL/d(alpha) on step 1
    ```
    so step 0 starts at exact pretrained `OmniASR` representations with zero random-weight shock.

#### Module 2: Built-In Distilled Causal `50 Hz` Pitch / Voicing CNN (`~0.8–1.0M`)
- **Purpose:** Capture frame-level lexical tone (Khoekhoegowab 4 tones) and local **depressor-consonant pitch drops** immediately after voiced clicks (`gc`, `gq`, `gx`) — with **zero external Praat/DSP software at inference**, full survival on noisy 8 kHz calls, and identical causal weights across streaming and offline modes.
- **Wiring:**
  - Early strided downsampling (`16 kHz → 2–4 kHz`) into a compact **strictly causal left-padded 1D CNN (`-100..0 ms` left context, `0 ms` right lookahead)** with an explicit conv ring buffer for streaming ONNX and exact `T_enc` alignment at `50 Hz`. *(Inside each `320 ms` / `16`-frame streaming chunk, Transformer chunk-causal self-attention still connects each click burst to the `20–40 ms` post-release depressor vowel pitch drop!)*
  - **Speaker-relative, center-aligned offline distillation targets:** Precompute clean `(rel_log_f0, delta_f0, voicing)` once on clean training audio **before** applying 8 kHz G.711 telephony or MUSAN/RIR noise, using multi-core `praat-parselmouth` or `pyworld` (Harvest) sampled at the **exact valid-conv frame center timestamps** `t_k = (200 + 320 * k) / 16000` (`k = 0 .. T_enc - 1`), with `rel_log_f0` mean-centered/z-scored **per utterance over voiced frames** so lexical tone and depressor drops are speaker-pitch invariant. *(Do not apply speed or pitch perturbation after F0 caching; only timestamp/F0-preserving augmentations like 8 kHz G.711, MUSAN, and RIR.)*
  - Predicts `(rel_log_f0, delta_f0, voicing_prob)` via an auxiliary head trained with masked Huber/BCE loss (`w_f0 = 0.1–0.2`), while injecting the branch's **penultimate latent representation** right after `subsampling` projection (before SpecAugment masking) through a zero-initialized residual pitch gate (`weight_decay = 0.0`) with **`30–50%` pitch-branch dropout** so the gate never breaks when pitch is unvoiced or degraded.
  - Exports natively inside both `encoder_stream.int8.onnx` and `encoder_offline.int8.onnx`.

#### Module 3: `50 Hz` Output-Level Low-Rank Soft-MoE (`~4.2M` across top 8 layers)
- **Purpose:** Smooth `50 Hz` (every 20 ms, natively streaming with zero lookahead or cache) frame-level switching across Southern Africa's **4 conflicting linguistic regimes** with **zero `<|lang|>` prompt** and no low-resource expert collapse (`naq`, `nde`, `ven`):
  1. Conjunctive agglutinative Nguni (`zul`, `xho`, `ssw`, `nbl`, `nde` — ~11% spaces)
  2. Disjunctive agglutinative Sotho-Tswana / Venda / Tsonga (`nso`, `sot`, `tsn`, `tso`, `ven` — ~18% spaces)
  3. Khoe-Kwadi 20-click tonal (`naq`)
  4. Germanic + Urban SA Code-Switching (`afr`, SA `eng`, intra-word borrowings)
- **Wiring (CPU-ONNX Friendly — Fused 2-MatMul Implementation, NO 4D Weight Merging!):**
  - Attached to the top 8 Transformer layers (`layers 16..23`) using **output-level soft-merging over 4 low-rank bottleneck experts (`r = 32–64`)**, fused into **2 batched MatMuls instead of 8** (`A_all: 1024 → 4*r`, gate by `g.unsqueeze(-1)`, `B_all: 4*r → 1024`):
    ```text
    u      = LN(h_t)
    g(h_t) = softmax(W_router(u) / tau)                                  # (B, T, 4)
    z      = SiLU(A_all(u)).view(B, T, 4, r) * g(h_t).unsqueeze(-1)      # (B, T, 4, r)
    y_t    = h_t + B_all(z.reshape(B, T, 4 * r))                         # identical to sum_i g_i * B_i(SiLU(A_i(u)))
    ```
  - Clean INT8 ONNX quantization, Kaiming-initialized `A_all` / `W_router` with zero-initialized `B_all` at step 0 (and `weight_decay = 0.0` on LayerNorm/biases), **light auxiliary 4-regime router cross-entropy supervision (`lambda_reg = 0.05`) on monolingual training utterances only** (masked out on code-switched clips so the router blends freely frame-by-frame during CS — zero `<|lang|>` prompt at inference, backed by `LR-MoE`, `SC-MoE` Interspeech 2024, and `MoLGE` 2026) paired with light load-balancing (`lambda_bal = 0.01`), **explicitly tied into `OmniASR`'s `layerdrop = 0.1` skip guard** during training, monitored on dev via **router entropy + a `13 langs × 4 experts` mean gate matrix**, and optionally exposed at inference as a **zero-cost live `50 Hz` language-switch / regime telemetry output** for Pipecat/LiveKit LLMs and downstream Southern African TTS voices.

#### Module 4: Protected `2,048` Click-Atomic SA Vocab + Hybrid CTC-TDT Decoder (`~7–12M` total heads)
- **Tokenizer (`2,048` tokens, `SentencePiece` Unigram + split click protection):**
  - `<blank>=0` (also doubles as the TDT Predictor SOS input; never append `<eos>` to CTC/TDT targets since TDT terminates on `t >= T_enc`), `<pad>=1`, `<eos>=2` (reserved for optional Step-3 LM adaptation only), `<unk>=3`.
  - **Indivisible `user_defined_symbols` (longest-first, zero cross-language collision):** ONLY the **20 Khoekhoegowab click effluxes** (`ǀkh`, `ǀg`, `ǀh`, `ǀn`, `ǀ`, `ǁkh`, `ǁg`, `ǁh`, `ǁn`, `ǁ`, `ǃkh`, `ǃg`, `ǃh`, `ǃn`, `ǃ`, `ǂkh`, `ǂg`, `ǂh`, `ǂn`, `ǂ`) — keeping `naq` clicks strictly atomic with zero collision on Latin-script languages.
  - **Guaranteed 0% OOV via `required_chars` (`character_coverage = 1.0`, mergeable):** All SA + Khoekhoegowab diacritics (`ḓ`, `ḽ`, `ṋ`, `ṱ`, `ṅ`, `š`, `â`, `ê`, `î`, `ô`, `û`, `ä`, `ë`, `ï`, `ö`, `ü`, `á`, `é`, `í`, `ó`, `ú`, `è`) and single Latin characters (`a–z`, `'`, `-`) so productive diacritic morphemes (`tša`, `ǃgâi`, `ǀî`, `môre`, `'n`) still merge cleanly while guaranteeing **0% OOV**.
  - **Text normalization guardrails (`normalize.py`):** Apply Unicode NFC *before* lowercasing; canonicalize visually identical ASCII click lookalikes (`!`, `|`, `||` → `ǃ` `U+01C3`, `ǀ` `U+01C0`, `ǁ` `U+01C1`) **strictly on `naq` transcripts only** (never converting English/Zulu `!` punctuation); and enforce one consistent hyphen/apostrophe policy across train & eval (`ngi-late`, `i-account`, `'n`).
  - **Mergeable guaranteed click clusters (NOT `user_defined_symbols`!):** All **18 Latin-script Nguni click clusters** (`c`, `ch`, `gc`, `nc`, `ngc`, `q`, `qh`, `gq`, `nq`, `ngq`, `x`, `xh`, `gx`, `nx`, `ngx`, `kc`, `kq`, `kx`) and Afrikaans `'n` are seeded/retained as guaranteed atomic fallback pieces in the Unigram vocab **without** blocking subword merges — preventing English & code-switched words (`"uku-checka"`, `"i-account"`, `"function"`, `"next"`) from shattering around `c`/`ch`/`nc`/`q`/`x` while still decoding unseen Nguni click roots atomically.
  - **Low-hour `naq` protection:** Do **not** run aggressive multi-syllable merges on `naq` (keep `naq` at click-efflux + character/short-morpheme level so low hours don't overfit), while allocating the remaining ~1,900 slots to productive Nguni/Sotho/Venda/Tsonga/Afrikaans/English morphemes (`uku-`, `ngi-`, `aba-`, `si-`, `go`, `tša`, English stems).
  - **Warm-start + head warmup:** Copy matching single-character, click, `<blank>`, and word-boundary rows (translating `OmniASR`'s `|` delimiter to SentencePiece `▁` as needed) from `OmniASR-300M`'s pretrained `10,288` CTC head into the `2,048` head, and freeze the encoder **plus Modules 1–3 at identity (`alpha = 0`, `B_all = 0`)** for **`500–1,000` warmup steps** before unfreezing.
- **Hybrid CTC + Lightweight Morpheme TDT (`~5–10M` Predictor + Joiner):**
  - **Predictor:** 2-layer LSTM (`hidden = 320–512`, `embed = 320–512`) over previous non-blank tokens (seeded with `blank_id = 0` at `u = 0`).
  - **Factored Additive Joiner (no `(B, T, U)` concat bloat!):** `out(act(W_e(f_t).unsqueeze(2) + W_p(g_u).unsqueeze(1))) → (2048 tokens + 5 TDT durations {0, 1, 2, 3, 4})` (`W_e: 1024 → 512`, `W_p: hidden → 512`), cutting joiner activation VRAM ~3× at `50 Hz` (`T = 750` at 15 s) and folding `W_e` into the ONNX TDT encoder output so `joiner.onnx` never recomputes it on `d = 0` steps.
  - **TDT loop-safety & streaming chunk-boundary rules:** Mask out duration `d = 0` whenever `<blank>` is emitted (forcing `d >= 1` on `<blank>` in both TDT loss and ORT decoders), cap `max_symbols_per_step` (e.g., `5–10`) for non-blank `d = 0` emissions, and in streaming mode carry **`skip_frames_remaining = max(0, t + d - T_chunk)`** across `320 ms` chunk boundaries alongside Predictor LSTM `(h, c)` and `last_token` so duration skips spanning chunk edges never drop or duplicate tokens.
  - **TDT loss backend & 24 GB VRAM budget:** Stock PyTorch has no TDT loss and unpruned `(B, T, U, V+D)` fp32 joiner tensors would OOM 24 GB RTX 4090s. Maintain a **pure-PyTorch reference TDT forward-backward loss** (for Phase 0 CPU tests + `gradcheck`) paired with a **fused Triton / pruned TDT loss** on GPU, plus **length-bucketed dynamic batching** (`max_seconds` per batch, capping training utterances `≤ 15–18 s`).
  - **Joint training loss:** `L = L_tdt(fastemit=0.004) + 0.3 * L_ctc + 0.15 * L_inter_ctc + w_f0 * L_f0 + lambda_reg * L_reg + lambda_bal * L_bal + lambda_lal * L_lal + lambda_mcr * L_mcr` (where `L_mcr` is in-place offline→streaming KL consistency, `L_lal` is SWITCH-CORE's `50 Hz` 13-language Frame-LAL loss, `L_inter_ctc` reuses the exact same `ctc_head` at Layer 12 with `0` extra params & stripped at export, and `fastemit=0.004` shaves `~150–300 ms` off live streaming emission delay; combined with CPU-backed Polyak **Model Weight EMA** emitting `latest_ema.pt` with `0 MB` extra GPU VRAM).
  - **Why TDT over Whisper/AED:** Strictly monotonic (cannot hallucinate repeating text loops on 8 kHz phone static), faster greedy decoding via duration skips (`0..4` frames), native agglutinative concord/spacing + intra-word code-switching, and supports **anchored text-only Predictor adaptation** on SA code-switched text.

#### Module 3.5 — **SWITCH-CORE**: Zero-CS-Data Frontier Any-Pair Code-Switching Engine (`+0.015M` params / `~60 KB`)
Because no large Apache-2.0 paired Southern African code-switched audio corpus exists, `ClickFormer-Mini` embeds a 5-pillar, zero-CS-data mechanism directly into the streaming TDT + Soft-MoE architecture (`src/clickformer/model/switch_core.py`) covering **all `13 × 12 = 156` ordered language pairs** (`zul↔eng`, `xho↔afr`, `sot↔tsn`, `afr↔eng`, `naq↔afr`, `nde↔eng`, etc.) at `$0` extra GPU cost and `< 0.01 ms/chunk` CPU overhead:
1. **On-the-Fly Latent Frame Splicing (`Latent-CutMix`, `p = 0.30`):** Splices `50 Hz` Stage-A encoder features on GPU across any pair (`A → B` & `A1 → B → A2`) with per-channel boundary feature-statistic alignment + soft seam blending (killing raw-audio microphone/room-seam shortcuts; *Speech Collage* `arXiv:2309.15674`, *Phrase-Level Synthetic CS* `arXiv:2506.14177`) and zero extra disk storage.
2. **Exact `50 Hz` 13-Language `Frame-LAL` + CAMEL Joiner Bias (`+15,373` params):** Supervises Module 3's routers and a tiny `1024 → 13` `Frame-LAL` head (`IEEE TASLP 2025, arXiv:2403.05887`) with exact `2D` `(B, T)` frame-by-frame language targets on `Latent-CutMix` batches (`±2`-frame `-100` seam cushion), plus a zero-init `4 → 512` CAMEL router-to-joiner bias (`ICASSP 2025, 10890869`) folded directly into `encoder_*.int8.onnx` with zero extra joiner ops.
3. **Switch-Triggered Internal-LM Dampening (`ST-ILMD`) + `CS-Predictor Reset`:** During training, stochastically resets Predictor LSTM `(h, c)` at exact `Latent-CutMix` switch token boundaries (`p = 0.15`) and attenuates `W_p(g_u)` in `[0.35, 1.0]`. During live `320 ms` streaming & offline ONNX decoding (`tdt_stream_ort.py`, `tdt_ort.py`), tracks the `50 Hz` 13-language EMA and soft-decays `(h, c) ← (1 - γ)(h, c)` whenever Total-Variation shift `0.5 * ||p_t - p_ema||_1 >= 0.45` — wiping out monolingual Predictor lock-in right at the switch millisecond (*ILME* `arXiv:2207.04176`, *Beyond WER* `arXiv:2609.11786`).
4. **SA Matrix-Language-Frame (MLF) Intra-Word Text Synthesis + Bayesian Diagonal-Fisher Step 3 Adaptation:** Generates Apache-2.0 SA urban intra-word hybrids (`ngi-check-ile`, `ngicheckile`, `i-account`, `uku-confirm-a`, `ke tlo checka`) + stratified 156-pair clauses (`generate_sa_mlf_cs_text_corpus`) and adapts `TDTPredictor` under empirical Diagonal-Fisher anchoring (`sum_i (1 + beta * F_i) * (theta_i - theta_{0,i})^2`, *Bayesian Factorized CS Adaptation* `arXiv:2606.21990`, Jun 2026).
5. **Switch-Aware Evaluation (`SETER`, `SP-WER`, Directional Switch Matrix, & Switch Latency ms):** Measures exact error rates right at language-entry boundaries and directional pairs (`Bantu ↔ Germanic`, `Nguni ↔ Sotho/Venda/Tsonga`, `afr ↔ eng`, `naq ↔ any`) plus `Frame-LAL` switch detection latency in `src/clickformer/eval/metrics.py`.

---

## 3. Target Languages (13) & Strict Dataset / License Firewall

Covers all **11 official South African languages** (`afr`, `eng`, `nbl`, `nso`, `sot`, `ssw`, `tsn`, `tso`, `ven`, `xho`, `zul`) + **Khoekhoegowab (`naq`)** + **Northern/Zimbabwean Ndebele (`nde`, strictly separate from `nbl`)** + natural SA code-switching.

### Cleared Training Corpora (Zero `NC` / Zero `SA` — Apache-2.0 Weight-Clean)

| Dataset | Verified Upstream License | Role in `ClickFormer-Mini` |
|---|---|---|
| [`basis-ai/basis-click-speech`](https://huggingface.co/datasets/basis-ai/basis-click-speech) | `basis-data-license-1.0` *(commercial ASR training allowed; bars raw audio redistribution & voice impersonation — confirm gated HF terms)* | Scripted click anchor (`119.62h`: `zu, xh, ss, nd, naq` across `emotion-series` / `emotion-single` / `read`, incl. whispering/mumbling/laughing) + **consensus pseudo-labeled `181.08h` `conversation` split** (`1–112 min` channel-separated 48 kHz tracks, mean `18.7 min`; `naq` = `3.06h` conv + `15.42h` scripted — load with `Audio(decode=False)` + `soundfile` windowing + **VAD segmentation into `≤ 15 s` turns** before GPU consensus; strictly verified `0.0%` speaker-disjoint from the `n=3,482` Basis test set; downweight `naq` conv in Round 1 or refresh mid-Phase 2 with an intermediate `ClickFormer-Mini` checkpoint!) |
| [`DigitalUmuganda/Afrivoice_V2`](https://huggingface.co/datasets/DigitalUmuganda/Afrivoice_V2) *(non-gated Parquet mirror: [`Teleagents/zimbabwe-all-speech`](https://huggingface.co/datasets/Teleagents/zimbabwe-all-speech) `ndebele_afrivoice`)* | `CC-BY-4.0` | **Massive `498.87h` (`93,680` clips)** spontaneous image-prompted **Northern / Zimbabwean Ndebele (`nde`)** (Education `101.10h` + Health `397.77h`) — elevates `nde` from `~13h` to the `500h` tier! |
| [`dsfsi-anv/za-african-next-voices-compressed`](https://huggingface.co/datasets/dsfsi-anv/za-african-next-voices-compressed) (`Swivuriso`) | `CC-BY-4.0` + anti-TTS / no voice-cloning addendum *(ASR explicitly intended; cite in model card)* | Full **`~3,000h`** 7-lang SA backbone (`500h` each `zul, xho, sot, tsn, tso`; `250h` each `nbl, ven`, 32 kbps `.opus`) + **organic English-in-Bantu code-switching mining & upsampling** |
| [`danielshaps/nchlt_speech_<lang>`](https://huggingface.co/danielshaps) *(all 11 SA langs)* + [`dsfsi-anv/multilingual-nchlt-dataset`](https://huggingface.co/datasets/dsfsi-anv/multilingual-nchlt-dataset) *(Aux)* | `CC-BY-3.0` / `CC-BY-4.0` | Complete **11-lang Base NCHLT** (`39k–74k` utts/lang — fixes `~90%` missing `xho`/`nbl` in the Aux-only repo!) + NCHLT Aux (**strict `nchlt:<lang>:<id>` speaker canonicalization**) + **same-speaker multi-utterance `afr` concatenation** + **seam-free CS phrase stitching** |
| [`dsfsi/lwazi-asr-corpus-compressed`](https://huggingface.co/datasets/dsfsi/lwazi-asr-corpus-compressed) *(fallback: `rareRabbit/lwazi-asr-corpus-compressed`)* | CSIR / SADiLaR `CC-BY-3.0` (credit CSIR/SADiLaR) | Real 8 kHz telephone training (`is_telephony=True`, 9 SA langs) + held-out `Lwazi-8k` test set |
| [`andreoosthuizen/afrikaans-30s`](https://huggingface.co/datasets/andreoosthuizen/afrikaans-30s) *(CTC forced-aligned to `≤ 15 s`)* + [`fsicoli/common_voice_22_0`](https://huggingface.co/datasets/fsicoli/common_voice_22_0) (`tsn`, `afr`, SA-accent `eng`) + [`openslr/librispeech_asr`](https://huggingface.co/datasets/openslr/librispeech_asr) (`clean`) | `CC-BY-4.0` / `CC0-1.0` / `CC-BY-4.0` | Full-sentence spontaneous `afr` (`~46.6h`, CTC-aligned to `≤ 15 s` & overlap-deduped), `CC0-1.0` Public Domain Setswana (`3.5k` clips) + `afr` + SA-accent `eng`, and clean `eng` spacing calibration mixed **from Stage 1** |
| [`bilguun/musan-noise`](https://huggingface.co/datasets/bilguun/musan-noise) + [`EaseZh/rirs_noises`](https://huggingface.co/datasets/EaseZh/rirs_noises) + on-the-fly 8 kHz G.711 μ-law | `CC-BY-4.0` / `Apache-2.0` | Timestamp/F0-preserving telephony & street/call-center noise + real RIR augmentation (applied **after** clean `F0` target extraction; **no** speed/pitch perturbation after F0 caching) + **`~1–2%` pure silence / line-static / transient-pop clips (`""` empty transcript, all-`<blank>` path)** so Module 1 rejects non-speech line glitches |
| Curated SA code-switched text sentences | Open / synthetic | Anchored text-only TDT Predictor adaptation (`ngi-late`, `uku-checka`, `i-account`, SA banking/telecom phrasing) |

> **Explicitly Excluded from Apache-2.0 Training (License Firewall):** `openslr-32` (`CC-BY-SA-4.0`), `intronhealth/afrispeech-200` (`CC-BY-NC-SA-4.0`), `intronhealth/AfriSwitch` (`CC-BY-NC-SA-4.0`, gated — omitted), `lelapa/Vukuzenzele_isiXhosa_Speech_Dataset_ViXSD` (`Esethu License`, non-global restriction), Stellenbosch *South African Soap Opera CS* (research-only broadcast TV copyright), `labari-voice/*` (proprietary paid commercial), and `google/WaxalNLP` (does not cover our 13 SA languages; mixed `CC-BY-SA-4.0`).

### Strictly Evaluation-Only Corpora & External Baselines (NEVER in Training!)
- **`google/fleurs`** (`CC-BY-4.0`, non-gated) — `af_za`, `en_us`, `nso_za`, `xh_za`, `zu_za`.
- **`ODYSSEYAILABS/odyssey-sa-voice-corpus-v0.1`** (`CC-BY-4.0`, auto-gated) — `1-hour` (`139 MB`) South African code-switching eval sampler (`en/zu/af/xh`).
- **[`Sunbird/speech-benchmark`](https://huggingface.co/datasets/Sunbird/speech-benchmark)** (auto-gated, `test`-only) — multi-source African ASR test suite covering 7 SA languages (`afr, eng, nbl, sot, tsn, xho, zul`).
- **Held-out speaker-disjoint test splits** from `basis-click-speech` (`n=3,482`), `Lwazi-8k` (`n=10,647`), `NCHLT`, `Swivuriso`, and `Afrivoice_V2` (`nde` `dev_test`).
- **`PazaBench` Southern African Slice (`arXiv:2611.31578`, Nov 2026)** — harmonized global African ASR benchmark (52 SOTA models across 39 languages, evaluated on `WER`, `CER`, and CPU `RTFx` for direct global leaderboard positioning).
- **Baselines evaluated on identical splits:** `Olaotse07/click-asr-omni-300m` (`v1.1`), `hf-audio/omniasr-ctc-300m-v2` (zero-shot), `dsfsi-anv/za-anv-multilingual-whisper-v3-turbo` (MIT), `uctnlp/omniASR-CTC-300M-v2-Zulu-All-v2` (Apache-2.0).

---

## 4. ONNX Export & CPU Runtime Guardrails (Critical Engineering Rules)

1. **Precision Split & ARM64 Memory Guardrails (Prevents `sherpa-onnx #4509` Drop Bug & `#4557` RAM Inflation):**
   - **Quantize ONLY Transformer `MatMul` ops to INT8 (`op_types_to_quantize=["MatMul"]`):** Keep **ALL encoder `Conv1d` layers strictly in FP32** (7-layer raw-audio CNN, causal `k=65` `pos_conv`, Module 1 `5 ms` Click CNN, Module 2 `50 Hz` Pitch CNN — only `~15–20 MB` extra!), fold the Joiner's encoder projection `W_e` (`1024 → 512`) into the TDT encoder output, and **strip the `2.1M` auxiliary CTC head** from the TDT bundles (`encoder_stream.int8.onnx` / `encoder_offline.int8.onnx`, `~325–335 MB`). Keeping encoder `Conv1d` ops in FP32 directly prevents [`sherpa-onnx #4509`](https://github.com/k2-fsa/sherpa-onnx/issues/4509)'s silent INT8-Conv speech drop bug *and* protects fragile `5 ms` click-burst & `F0` pitch sensitivities from INT8 conv quantization noise.
   - **Keep Predictor & Joiner strictly in FP32** (`predictor.onnx`, `joiner.onnx`, `~16–25 MB` combined — shared by both streaming and offline encoders!), avoiding x86_64 FP16→FP32 cast overhead and keeping total bundle size around `~340–355 MB`.
   - **ARM64 / Edge RAM Guardrail ([`sherpa-onnx #4557`](https://github.com/k2-fsa/sherpa-onnx/issues/4557)):** Support exporting encoder weights as **external data (`.weights`)** so ORT `mmap`s clean file-backed pages, and pass `session.disable_prepacking=1` on ORT 1.28.x ARM64 (or require ORT `>= 1.32`) to avoid KleidiAI's `~3×` RAM blowup (`-83%` to `-91%` `phys_footprint` with byte-identical transcripts).
2. **Triple Export Strategy + Zero-Retrain Runtime Steering (1 Trained Checkpoint → Live Streaming, Offline & `sherpa-onnx`):**
   - **Live Streaming 3-file TDT bundle (`encoder_stream.int8.onnx` + shared FP32 `predictor/joiner`):** Stateful ONNX graph accepting one `320 ms` (`5,120`-sample) chunk + previous state `(audio_tail_80, ema_stats, pos_conv_cache_64, click_pitch_caches, kv_cache_sink4_left128)` and emitting structured **`(text, start_ms, end_ms, confidence, detected_lang, active_regime_probs, switch_events)`** + updated caches (carrying `skip_frames_remaining`, LSTM `(h, c)`, and causal `ST-ILMD` state) every `320 ms` (`src/clickformer/export/tdt_stream_ort.py`) — ready to drop straight into a **Pipecat `STTService`** or **LiveKit STT plugin** and drive downstream LLMs + Southern African TTS voices!
   - **Zero-Retrain Per-Stream Context Biasing & Dual-Head Keyword Boosting (`src/clickformer/export/context_bias.py`):** Per-caller case-insensitive Trie phrase boosting inside streaming/offline greedy TDT decoding (`TurboBias 2.0`, Aug 2026) + optional auxiliary-CTC verified keyword span rewriting (`Typhoon ASR Edge`, Nov 2026 — handling agglutinative prefixes like `e-Khayelitsha`, `nge-Capitec`, `i-eWallet` with zero retraining) + optional lightweight shallow-fusion n-gram rescoring (`Typhoon ASR Streaming`, Sept 2026) to stabilize code-switched spellings.
   - **Offline 3-file TDT bundle (`encoder_offline.int8.onnx` + shared FP32 `predictor/joiner`):** Stateless full-context export for maximum accuracy on recordings, shipped with `src/clickformer/export/tdt_ort.py` + a lightweight **long-call VAD / pause-chunking wrapper** (`~10–15 s` segments, preventing quadratic `O(T²)` `50 Hz` attention RAM blowups on 2–10 min phone calls or WhatsApp voice notes).
   - **Bonus 1-file CTC bundle:** Exports the auxiliary CTC head from the exact same encoder as a drop-in **`sherpa-onnx`** (`OfflineOmnilingualAsrCtcModelConfig`) INT8 ONNX file.
3. **Strict Parity & Telemetry Gate:** Verify (a) streaming stateful ONNX chunk-by-chunk equivalence against PyTorch chunk-causal mode (including Attention Sinks and `skip_frames_remaining` boundary carry-over), (b) PyTorch BF16 vs. ONNX WER/CER/Click-CER parity on 300 stratified test clips in **both** offline and `320 ms` streaming modes, (c) decode-time context biasing recall lift on SA entity/hotword test lists without harming general WER, and (d) 4-thread CPU latency (`< 65 ms` per `320 ms` streaming chunk; `< 210 ms` per `5 s` offline) & Peak RSS before release.

---

## 5. Planned Repository Structure

```text
ClickFormer-Mini/
├── README.md                              # This kickoff blueprint
├── pyproject.toml                         # uv env (Intel macOS x86_64 dev + Linux CUDA pod)
├── configs/
│   ├── tokenizer_sa2048.yaml              # Protected click-atomic 2,048 SentencePiece config
│   ├── train_warmup_head.yaml             # 500–1,000-step frozen-encoder warm-start
│   ├── train_clickformer_mini.yaml        # Full 4-module joint CTC-TDT + F0 distillation run
│   └── train_tdt_text_adapt.yaml          # Text-only TDT Predictor code-switching adaptation
├── src/clickformer/
│   ├── data/
│   │   ├── normalize.py                   # NFC-before-lower, naq-only click canonicalization, SA/naq diacritics, hyphen policy
│   │   ├── splits.py                      # Speaker-disjoint splits + NCHLT canonicalization + 0.0% leak assert
│   │   ├── f0_extract.py                  # Multi-core clean Parselmouth/Harvest F0 at exact (200+320k)/16000 centers
│   │   ├── cs_synthesis.py                # Organic Swivuriso CS miner + pitch/RMS-matched seam-free stitching
│   │   ├── pseudo_label.py                # VAD windowing (1–112 min Basis tracks) + GPU consensus filter + naq efflux guard
│   │   └── augment.py                     # Post-F0 timestamp/F0-preserving 8 kHz G.711 + MUSAN + RIR + 1–2% empty-target noise clips
│   ├── tokenizer/
│   │   └── build_sa_vocab.py              # Builds 2,048 Click-Atomic SA vocab (split naq/Nguni protection) + | -> ▁ warm-start mapper
│   ├── model/
│   │   ├── click_cnn.py                   # Module 1: Causal 5 ms 1.2–8 kHz Click-Transient CNN + cache + exact T_enc peak pool + zero-init gate
│   │   ├── pitch_branch.py                # Module 2: Causal early-downsampled ~0.8M 50 Hz distilled F0/voicing CNN + ring-buffer cache + dropout
│   │   ├── soft_moe.py                    # Module 3: 50 Hz fused 2-MatMul Soft-MoE (layerdrop=0.1 safe + 2D frame-level regime CE + Frame-LAL)
│   │   ├── switch_core.py                 # SWITCH-CORE: Latent-CutMix, 50 Hz ST-ILMD dampener, & Diagonal-Fisher Predictor anchoring
│   │   ├── tdt_head.py                    # Module 4: LSTM Predictor (CS reset) + CAMEL factored Joiner + batched/ref TDT + ST-ILMD greedy decode
│   │   └── clickformer_mini.py            # Dual-mode OmniASR-300M (causal EMA norm, k=65 pos_conv, Attention Sinks + 128 left KV, MCR-TDT + 4 modules)
│   ├── train/
│   │   └── trainer.py                     # Multi-GPU bf16, dynamic chunk sampling + in-place MCR-TDT, diff LRs, alpha=0.5, router logging
│   ├── eval/
│   │   ├── metrics.py                     # WER, CER, Click-Cluster/Place CER, Click Recall, CS & entity-bias recall, PazaBench RTFx
│   │   └── evaluate.py                    # PyTorch & ONNX (offline + 320/560/1120 ms streaming + hotwords), Whisper, UCT & PazaBench runners
│   └── export/
│       ├── to_onnx.py                     # Export MatMul-only INT8 (FP32 Conv1d + mmap .weights) stream/offline encoders + FP32 pred/joiner + aux CTC
│       ├── context_bias.py                # Zero-retrain per-stream Trie phrase biasing (TurboBias 2.0) + dual-head CTC keyword boost + n-gram SF
│       ├── tdt_ort.py                     # ~50-line zero-dep ORT offline greedy TDT decoder + disable_prepacking + long-call VAD chunking
│       ├── tdt_stream_ort.py              # Stateful 320 ms streaming ORT TDT runner (sinks+KV, timestamps, 50 Hz regime telemetry, Pipecat/LiveKit)
│       └── bench_cpu.py                   # 4-thread CPU streaming (320 ms chunk) & offline (5s/15s) p50/p95 latency, RTF, and Peak RSS
├── scripts/
│   ├── build_vocab_and_audit.py           # Build 2,048 vocab & verify 0% OOV (incl. â/î/û) + intact CS/English stems across all 13 langs
│   ├── prepare_all_data.py                # Manifests, speaker-disjoint check, afr-30s CTC forced-align split, CS mining/stitching, F0 cache
│   ├── smoke_test_cpu.py                  # Full 4-module dual-mode forward/backward + TDT gradcheck + streaming/offline ONNX trace on CPU
│   └── lium_setup.sh                      # Fresh Linux CUDA pod bootstrap
├── tests/
│   ├── test_click_cnn_shapes.py           # Exact dynamic T_enc=floor((T-400)/320)+1 alignment, causal streaming parity & alpha=0 identity
│   ├── test_pitch_branch.py               # Causal 50 Hz T_enc alignment, center-timestamp F0, speaker-relative F0, latent gate & cache parity
│   ├── test_soft_moe.py                   # Fused 2-MatMul equivalence, layerdrop=0.1, masked monolingual router CE loss, zero-init identity
│   ├── test_tdt_and_vocab.py              # 20 naq efflux + 18 Nguni fallback, intact CS stems, 0% OOV, U=0 empty-target, d>=1, gradcheck & context bias
│   ├── test_streaming_equivalence.py      # 80-sample CNN tail, causal k=65 pos_conv, causal EMA norm, Attention Sinks+128 KV & skip_frames_remaining
│   └── test_onnx_parity.py                # PyTorch vs MatMul-only INT8 (FP32 Conv1d) ONNX parity (streaming TDT, offline TDT, and 1-file CTC)
└── results/                               # JSON/Markdown benchmarks vs v1.1, Whisper, and UCT Zulu
```

---

## 6. Phased Execution Plan & Compute Budget

### Phase 0 — Local Scaffolding, Tokenizer & Module Verification (Mac, \$0, Days 1–2)
1. Initialize `pyproject.toml` (`uv sync --extra dev` — mirror the `click-asr-omni-300m` Intel macOS `x86_64` + Linux CUDA markers).
2. Accept auto-gated HF terms for `intronhealth/AfriSwitch` (eval-only) and `Swivuriso`, request manual HF access for `basis-click-speech` (review gated license terms), and confirm whether to include CTC-forced-aligned `andreoosthuizen/afrikaans-30s` or rely solely on concatenated NCHLT `afr` + Lwazi `afr`.
3. Build the **`2,048` Click-Atomic SA tokenizer** (`scripts/build_vocab_and_audit.py`) and verify **0% `<unk>`** across all 13 orthographies (including `â`, `î`, `û`, Venda/Sepedi/Afrikaans diacritics, and `naq`-only click canonicalization), **intact English/CS stems** (`"uku-checka"`, `"i-account"`, `"function"`, `"next"` not shattered by Nguni click clusters), atomic `20` `naq` effluxes, + exact warm-start mapping (`|` → `▁` and `blank_id`) from `hf-audio/omniasr-ctc-300m-v2`.
4. Implement and **individually unit-test + ONNX-trace all 4 modules + dual-mode streaming caches** (`click_cnn`, `pitch_branch`, `soft_moe`, `tdt_head`, `clickformer_mini`, `context_bias`) on local CPU: assert exact `alpha=0` step-0 identity, exact dynamic `T_enc = floor((T - 400)/320) + 1` alignment, bit-exact `80`-sample CNN tail streaming parity, causal weight-aligned `k=65` `pos_conv`, causal EMA norm parity, **Attention Sinks (`4–8` pinned) + `128`-frame sliding left KV-cache equivalence**, pre-SpecAugment fusion hook, fused 2-MatMul Soft-MoE equivalence, `layerdrop = 0.1` safety, factored Joiner equivalence, `d >= 1` on `<blank>` + `max_symbols_per_step` + `skip_frames_remaining` cross-chunk carry-over, pure-PyTorch TDT loss `gradcheck`, `MCR-TDT` consistency loss step, per-stream Trie context biasing, and clean `pytest -v && ruff check` pass **before renting a GPU**.

### Phase 1 — Multi-Core Data Prep, Consensus Pseudo-Labeling & Clean `F0` Cache (Lium Pod, ~3–5 hrs, ~\$3–\$5)
1. Pull all license-verified training datasets + `MUSAN`/RIR onto local NVMe (budget NVMe space for `~3,000h` `.opus` `Swivuriso`); verify `0.0%` speaker overlap across train/dev/test (including NCHLT canonicalization **and** `basis-click-speech` conversational vs. `n=3,482` eval splits), and run **CTC forced alignment** on `afrikaans-30s` 30 s chunks to split cleanly on pauses into `≤ 15 s` utterances with overlapping 3 s edges deduplicated.
2. Run **multi-core Parselmouth/Harvest `F0` extraction** across clean training audio (~15–20 min on 30+ CPU cores) sampled at exact frame centers `t_k = (200 + 320 * k) / 16000` and cache compact float16 speaker-relative `(rel_log_f0, delta_f0, voicing)` arrays.
3. Run **VAD turn segmentation (`Audio(decode=False)` + `soundfile` windowing into `≤ 15 s` turns) + GPU consensus pseudo-labeling** on the `181.08h` `basis-click-speech` conversation tracks (`1–112 min` each) using `Olaotse07/click-asr-omni-300m` (`v1.1`) + a second fine-tuned seed/checkpoint, keeping only high-agreement turns (and keeping the `3.06h` `naq` conv slice strictly downweighted in Round 1 or regenerating it mid-Phase 2 with an intermediate `ClickFormer-Mini` checkpoint so `v1.1`'s `20 ms` click-efflux errors are not reinforced).
4. Mine organic English-in-Bantu switches from `Swivuriso` and generate seam-free pitch/RMS-matched CS stitched utterances.

### Phase 2 — Dual-Mode 4-Module Training (2× RTX 4090 on Lium @ ~\$0.90/hr, ~40–55 hrs, ~\$36–\$50)
1. **Step 1 (Head Warmup — `500–1,000` steps):** Freeze `OmniASR-300M` encoder **plus Modules 1–3 at identity (`alpha = 0`, `B_all = 0`)**; warm up only the `2,048` warm-started CTC head + TDT Predictor/Joiner (`L_tdt + 0.3 * L_ctc`) using fused/pruned TDT loss and length-bucketed dynamic batching (`≤ 15–18 s` clips).
2. **Step 2a (2-Hour Diagnostic Milestone — `~3k–5k` steps):** Unfreeze all 4 modules + Transformer backbone with **dynamic chunk-causal masks** (`40–50%` full offline, `50–60%` `[320, 560, 1120 ms]` with **Attention Sinks (`4–8` pinned) + `128`-frame left KV context**), **In-Place Mode-Consistency Regularization (`MCR-TDT`)**, and **differential LRs** (`~3e-5–5e-5` pretrained Transformer, frozen or `0.1×` LR 7-layer Wav2Vec2 CNN frontend, `~3e-4–5e-4` new SA modules + TDT heads; `weight_decay = 0.0` on scalar gates/biases/LayerNorms). Stop to verify audio throughput, VRAM headroom on 24 GB 4090s, `alpha` & pitch gate moving off zero with improving dev Click-Cluster CER, Soft-MoE router entropy / `13×4` gate matrix specialization, and clean greedy decode in **both** offline and `320 ms` streaming modes **before** committing the full run.
3. **Step 2b (Full Dual-Mode Joint Training):** Continue joint training (`bf16`, gradient checkpointing, dynamic chunk-causal sampling + `MCR-TDT`, differential LRs, length-bucketed dynamic batching, `alpha = 0.5` temperature language balancing, 20–25% on-the-fly timestamp/F0-preserving 8 kHz telephony + MUSAN/RIR aug + `1–2%` empty-target noise/dead-air clips, `30–50%` pitch-branch dropout), optimizing `L_tdt + 0.3 * L_ctc + w_f0 * L_f0 + lambda_reg * L_reg + lambda_bal * L_bal + lambda_mcr * L_mcr` (with optional Round-2 `naq` conversation pseudo-label refresh from the mid-run checkpoint).
4. **Step 3 (Anchored Text-Only Predictor Pass — Dev-Gated):** Lightly adapt the ~5M TDT Predictor on curated SA code-switched text (keeping encoder & CTC frozen) with an **L2 weight anchor** toward the Step-2b Predictor (`lambda * ||theta - theta_0||^2`), tiny LR (or mixed paired audio-TDT replay), and strict dev-WER gating on both offline and `320 ms` streaming to prevent Predictor hidden-state drift against the frozen Joiner's blank/duration boundary.

### Phase 3 — Full Head-to-Head Eval (Offline & Streaming), ONNX Export & Hugging Face Release (Lium Pod, ~4–6 hrs, ~\$4–\$6)
1. Evaluate **both full-context offline AND `320 ms` / `560 ms` live streaming** (plus zero-retrain context biasing on SA named entities) on **all 7 held-out speaker-disjoint suites** (`Basis Click Speech`, `Lwazi-8k`, `NCHLT`, `NCHLT-eng`, `FLEURS`, `AfriSwitch` + `Odyssey` CS, and the **`PazaBench` SA slice**) side-by-side against `v1.1`, zero-shot `OmniASR-300M`, `dsfsi-anv/za-anv-multilingual-whisper-v3-turbo`, and `uctnlp/omniASR-CTC-300M-v2-Zulu-All-v2`.
2. Export **MatMul-only INT8 (FP32 `Conv1d`, folded `W_e`, aux CTC stripped, optional external `.weights` for `mmap`) `encoder_stream.int8.onnx` + `encoder_offline.int8.onnx` + shared `predictor/joiner.fp32.onnx`** + **1-file auxiliary CTC INT8 ONNX**, verify numerical + streaming cache + 300-clip WER/Click-CER parity, and benchmark 4-thread CPU streaming (`320 ms` chunk) & offline (`5s`/`15s`) latency & RSS (including ARM64 `disable_prepacking=1`).
3. Ship Apache-2.0 weights, `tdt_stream_ort.py` (+ live `50 Hz` regime-switch / word-timestamp telemetry & Pipecat/LiveKit snippet), `context_bias.py` (per-stream SA hotwords), `tdt_ort.py` (+ long-call VAD/pause-chunking example), honest model card (including Known Failure Modes), and an interactive Hugging Face mic demo!
