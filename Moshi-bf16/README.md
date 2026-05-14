# Moshi-bf16: Emotion Steering via Contrastive Activation Addition (CAA)

Activation-steering experiments on [Kyutai's Moshi](https://huggingface.co/kyutai/moshika-pytorch-bf16) — a 7B-parameter full-duplex speech-language model — to control the emotional tone of its generated speech at inference time using **Contrastive Activation Addition (CAA)**. The project spans 7 experimental phases, covering linear probing, dual-subspace analysis, coherence-constrained sweeps, automated emotion evaluation, and deep neuron-level interpretability.

---

## Table of Contents

- [Overview](#overview)
- [Model](#model)
- [Repository Structure](#repository-structure)
- [Experimental Phases](#experimental-phases)
  - [Phase 0 — Environment & Setup](#phase-0--environment--setup)
  - [Phase 1 — Linear Probing: Where Does Emotion Live?](#phase-1--linear-probing-where-does-emotion-live)
  - [Phase 2 — Two Independent Emotion Subspaces](#phase-2--two-independent-emotion-subspaces)
  - [Phase 3 — ESS Sweep: Layer and Coefficient Selection](#phase-3--ess-sweep-layer-and-coefficient-selection)
  - [Phase 4 — Text Vector Extraction (All 6 Emotions)](#phase-4--text-vector-extraction-all-6-emotions)
  - [Phase 5 — Dual Steering Evaluation](#phase-5--dual-steering-evaluation)
  - [Phase 6 — Coherence Filtering, Baselines & Emotion2vec](#phase-6--coherence-filtering-baselines--emotion2vec)
  - [Phase 7 — Conversational CAA & Neuron-Level Analysis](#phase-7--conversational-caa--neuron-level-analysis)
- [Key Results](#key-results)
- [Running the Code](#running-the-code)
- [Dependencies](#dependencies)
- [Notes](#notes)

---

## Overview

CAA is a mechanistic interpretability technique: extract a "difference-in-means" vector between emotional and neutral hidden states, then inject it back into the model during generation to steer output. This project applies CAA to Moshi — a model that jointly generates text tokens and audio codec tokens through a shared transformer — which introduces unique challenges not present in text-only LLMs.

**The central finding is a three-layer dissociation:** emotion is perfectly linearly encoded in Moshi's residual stream (Probe AUC = 1.000), CAA measurably shifts internal activations (ESS > 0.90 for T1 emotions), but the Mimi audio codec acts as a bottleneck that absorbs most perturbation before it reaches the acoustic surface (emotion2vec P(emotion) ≈ 0 for CAA conditions in most cases). The gap between representation, generation, and perception is the paper's core empirical contribution.

**Emotions covered:** angry, happy, sad, fearful, disgust, surprised.

---

## Model

| Property | Value |
|---|---|
| Model | `kyutai/moshika-pytorch-bf16` |
| Parameters | 7B |
| Precision | bfloat16 |
| Architecture | 32-layer transformer, hidden dim 4096 |
| Audio codec | Mimi (17 codebooks, 12.5 fps, 24 kHz) |
| Hardware | A100 40 GB / L4 High RAM 24 GB |

Moshi is a real-time full-duplex speech model that simultaneously listens and speaks. The shared transformer processes both text tokens and audio codec tokens, meaning steering vectors affect both the textual and acoustic generation pathways at once.

**Critical quirk:** `mimi.set_num_codebooks(17)` must be called explicitly after `get_mimi()` — the LM expects 17 codebooks but Mimi defaults to 8. Moshi's internal CUDA graph compiler must also be disabled before activation extraction to allow hooks to intercept layer outputs cleanly.

---

## Repository Structure

```
Moshi-bf16/
├── scripts/
│   ├── new_moshi_revised.ipynb         # Phase 7 — conversational prompts, neuron analysis, PCA
│   └── moshi_labeled.ipynb             # Phases 1–6 — RAVDESS + text pairs, steering evaluation
│
├── moshi_emotion_analysis/
│   └── conv_prompts/                   # 240 Kokoro TTS prompt WAVs (Phase 7)
│       ├── angry/emotional/            # angry_emo_00.wav … angry_emo_19.wav (af_heart voice)
│       ├── angry/neutral/              # angry_neu_00.wav … angry_neu_19.wav (af_bella voice)
│       └── [happy/ sad/ fearful/ disgust/ surprised/]  (same structure)
│
└── moshi_caa_results/
    ├── run_steered.py                  # Standalone CLI script — hook-based steering at inference time
    ├── ravdess_pairs.csv               # RAVDESS pair metadata (emotion code vs neutral code 01)
    ├── text_contrastive_pairs.json     # 50 text prompt pairs (angry-system vs calm-system)
    ├── vectors/
    │   ├── audio_steering/             # Vectors from RAVDESS audio pairs (.pt, dim=4096)
    │   ├── text_steering/              # Vectors from text contrastive pairs (.pt, dim=4096)
    │   ├── vector_metadata.json
    │   └── text_vector_metadata.json
    └── results/
        ├── probe_results.json                  # Per-layer AUC/accuracy, all 6 emotions × 32 layers
        ├── experiment_metadata.json
        ├── final_eval_results.json             # Coherence + acoustic features on steered outputs
        ├── dual_steering_eval_results.json     # All-emotion dual-condition evaluation
        ├── coherence_whisper_sbert.json        # Whisper ASR + SBERT semantic coherence scores
        ├── coherence_constrained_sweep.json    # Best c per emotion under coherence constraint
        ├── asymmetric_sweep.json               # Independent c_text / c_audio sweep results
        ├── asymmetric_best_configs.json
        ├── prompting_baselines.json            # Zero-shot and few-shot prompt outputs
        ├── emotion2vec_results.json            # emotion2vec on asymmetric CAA clips
        ├── emotion2vec_coh_sweep.json          # emotion2vec on coherence-constrained sweep
        ├── emotion2vec_baselines.json          # emotion2vec on prompting baselines
        ├── sweep_results_angry_text.json       # Coefficient sweep data (text vector, angry)
        └── sweep_audio_text_vector/            # WAV files from coefficient sweep experiments
```

---

## Experimental Phases

### Phase 0 — Environment & Setup

**Notebook:** `moshi_labeled.ipynb` (Cells 1–4)

Established the working environment: cloned the Kyutai moshi repo, loaded `moshika-pytorch-bf16` (~15 GB) from HuggingFace onto an A100 GPU (15.77 GB VRAM post-load), and confirmed autoregressive inference worked via the `LMGen` streaming API. Downloaded RAVDESS (208 MB, 24 actors, 2880 clips) and built contrastive pairs for all 6 emotions against neutral anchor (emotion code `01`).

The critical discovery here was the `set_num_codebooks(17)` requirement — without it, Moshi fails silently with wrong output shapes.

---

### Phase 1 — Linear Probing: Where Does Emotion Live?

**Notebook:** `moshi_labeled.ipynb` (Cells 11–14)

Extracted mean residual stream activations at all 32 layers for 50 RAVDESS contrastive pairs per emotion. Trained a logistic regression probe (`C=1.0`, `max_iter=1000`) per layer per emotion to classify emotional vs neutral. Gate threshold: AUC ≥ 0.75 and accuracy ≥ 0.70.

**Results — all 6 emotions, all layers passed:**

| Emotion | Top Layers | AUC at peak |
|---|---|---|
| Angry | 26, 27 | 1.000 |
| Happy | 26, 27 | 1.000 |
| Sad | 28, 29 | 1.000 |
| Fearful | 26, 27 | 1.000 |
| Disgust | 27, 28 | 1.000 |
| Surprised | 28, 29 | 1.000 |

**Key finding:** Emotion is perfectly linearly separable in the last quarter of the network (layers 26–29) for all six emotions. This is architecturally consistent — emotion emerges late, close to the output head.

---

### Phase 2 — Two Independent Emotion Subspaces

**Notebook:** `moshi_labeled.ipynb` (Cells 22–24)

Built two separate sets of contrastive pairs to probe the text and audio pathways independently:
- **Text pairs:** 50 angry/neutral system prompt pairs synthesised with gTTS
- **Audio pairs:** 50 RAVDESS angry/neutral clip pairs

Computed steering vectors `v = mean(emotion) − mean(neutral)` and measured cosine similarity between the text-derived and audio-derived vectors at layers 26–29.

| Layer | Text Norm | Audio Norm | Cosine Similarity |
|---|---|---|---|
| 26 | 3.241 | 2.289 | −0.017 |
| 27 | 3.618 | 2.652 | −0.001 |
| 28 | 4.490 | 3.101 | −0.004 |
| 29 | 5.383 | 3.544 | −0.011 |

**Key finding:** Text and audio emotion vectors are completely orthogonal (cosine ≈ 0) across all layers despite both achieving AUC = 1.000. Moshi maintains two independent emotion subspaces within the same shared transformer — one conditioned on text input, one conditioned on audio input. This is the first documentation of this architectural property in a full-duplex speech LLM.

Based on this, text-contrastive vectors were selected for the final evaluation because they target the generation pathway directly.

---

### Phase 3 — ESS Sweep: Layer and Coefficient Selection

**Notebook:** `moshi_labeled.ipynb` (Cells 16–19, 25–26)

Swept 15 coefficients (`c` ∈ {0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.3, 1.5, 1.7, 2.0, 2.3, 2.5, 2.7, 3.0}) at top-2 layers for all 6 emotions. The Emotion Similarity Score (ESS) = mean(steered probe score) − mean(unsteered probe score) on 5 neutral test prompts. Tiers: T1 > 0.41, T2 > 0.05, T3 best available, T4 not steerable.

| Emotion | Layer | Coeff | ESS | Tier |
|---|---|---|---|---|
| Angry | 27 | 3.0 | 0.903 | T1 ✅ |
| Happy | 26 | 3.0 | 0.182 | T2 ⚠️ |
| Sad | 28 | 3.0 | 0.910 | T1 ✅ |
| Fearful | — | — | 0.039 | T4 ❌ |
| Disgust | 28 | 3.0 | 0.983 | T1 ✅ |
| Surprised | 29 | 3.0 | 0.227 | T2 ⚠️ |

**Key findings:**
- T1 emotions (angry, sad, disgust): strong linear steerability, ESS > 0.90
- T2 emotions (happy, surprised): ESS plateaus regardless of coefficient — the steering effect saturates early for high-arousal positive emotions
- T4 fearful: ESS never exceeds 0.039 across all 15 coefficients — fear is encoded but decoupled from the generation mechanism, a publishable negative result
- All emotions selected c = 3.0 universally, suggesting the steering effect at layers 26–29 keeps growing without saturation

---

### Phase 4 — Text Vector Extraction (All 6 Emotions)

**Notebook:** `moshi_labeled.ipynb` (Cells 22–24 extended)

Extended the text vector extraction from angry-only (Phase 2) to all 6 emotions. Each emotion used a fixed emotion-descriptor system prompt versus a neutral anchor, synthesised with gTTS. Vectors saved to `vectors/text_steering/` with norms ranging from 3.6 (sad) to 6.2 (disgust).

---

### Phase 5 — Dual Steering Evaluation

**Notebook:** `moshi_labeled.ipynb` (Cells 27–28)

Injected both the text steering vector (targeting the linguistic generation pathway) and the audio steering vector (targeting the acoustic generation pathway) simultaneously at the selected layer. Evaluated on 10 neutral conversational prompts with 10 seconds of output per prompt. Scored with RMS energy, spectral centroid, zero-crossing rate (ZCR), and energy variance.

**Confirmed acoustic signatures:**
- Angry: ZCR 0.064 → 0.150 (+134%)
- Sad: RMS 3.4× higher than unsteered
- Surprised: Spectral centroid 1433 → 2653 Hz (+85%)

All five steered conditions maintained 100% coherence at c = 3.0 in this initial evaluation.

---

### Phase 6 — Coherence Filtering, Baselines & Emotion2vec

**Notebook:** `moshi_labeled.ipynb` (Cells 29–39)

#### Coherence evaluation (Cells 29, 31)
Scored all steered outputs with Whisper ASR transcription + SBERT semantic similarity against the original prompt (coherence = intelligible speech with maintained meaning).

| Condition | Coherence % | Mean SBERT |
|---|---|---|
| Unsteered | 100% | 0.587 |
| Angry | 20% | 0.092 |
| Happy | 10% | 0.069 |
| Sad | 60% | 0.265 |
| Disgust | 10% | 0.052 |
| Surprised | 50% | 0.234 |

Symmetric c = 3.0 collapsed coherence for most emotions. A coherence-constrained re-sweep (Cell 31) identified emotion-specific c-values that balanced expressiveness against intelligibility.

#### Asymmetric c-value sweep (Cell 34)
Swept c_text and c_audio independently per emotion. Found that setting c_text < c_audio recovers coherence substantially while maintaining steerability.

| Emotion | Layer | c_text | c_audio | Coherence % |
|---|---|---|---|---|
| Angry | 27 | 2.00 | 3.00 | 70% |
| Happy | 26 | 1.50 | 3.00 | 60% |
| Sad | 28 | 2.00 | 3.00 | 90% |
| Disgust | 28 | 1.00 | 2.50 | 70% |
| Surprised | 29 | 2.00 | 3.00 | 90% |

Average coherence improved from 30% (symmetric c=3.0) to 76% (asymmetric). This is a publishable method contribution.

#### Prompting baselines (Cell 33)
Zero-shot and few-shot roleplay prompts (*"You are furious and on edge. [question]"*) synthesised with gTTS and fed to the unsteered model. Provides a direct comparison: does CAA outperform prompt-level instruction?

#### Emotion2vec evaluation (Cells 35–39)
Ran `iic/emotion2vec_plus_base` (zero-shot, utterance-level) on all five conditions: symmetric c=3.0, asymmetric CAA, audio-only CAA, zero-shot prompting, few-shot prompting, and unsteered.

**Full comparison — P(target emotion):**

| Emotion | Audio-only | Sym c=3.0 | Asym CAA | Zero-shot | Few-shot | Unsteered |
|---|---|---|---|---|---|---|
| Angry | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| Happy | **0.083** | 0.000 | 0.000 | 0.079 | 0.005 | 0.003 |
| Sad | 0.014 | 0.379 | 0.098 | **0.905** | 0.612 | 0.169 |
| Disgust | 0.000 | 0.000 | **0.095** | 0.000 | 0.000 | 0.000 |
| Surprised | 0.000 | 0.000 | 0.000 | 0.100 | **0.203** | 0.000 |

**Key finding — emotions live at different pipeline depths:**
- **Sad and surprised** live in the linguistic/prosodic layer — zero-shot and few-shot prompting reaches them (sad 0.905, surprised 0.203) but CAA audio vectors do not
- **Disgust** lives in the audio representation subspace — asymmetric CAA uniquely produces detectable disgust (0.095) while all prompting methods score literally 0.000
- **Angry** is not reachable by any method (all conditions 0.000) — a hard architectural ceiling on Moshi's acoustic expressiveness for high-arousal negative valence
- **The codec bottleneck** — symmetric c=3.0 destroys coherence (avg 30%) but does not improve emotion2vec scores; the Mimi codec absorbs the perturbation and normalises output toward neutral

---

### Phase 7 — Conversational CAA & Neuron-Level Analysis

**Notebook:** `new_moshi_revised.ipynb`

Phases 1–6 revealed that RAVDESS-derived vectors don't transfer well to Moshi's own generation because **perception ≠ expression**: feeding Moshi someone else's emotional audio is fundamentally different from Moshi generating emotional speech itself. Phase 7 corrects this by eliciting emotion from Moshi via roleplay prompts and extracting activations during Moshi's own response.

#### Cell 1 — Prompt generation

Generated 240 matched audio prompt WAVs using Kokoro TTS (`kokoro-onnx`):
- 20 emotional + 20 neutral prompts per emotion × 6 emotions
- Emotional: first-person roleplay (*"Pretend you are furious because your boss stole credit…"*)
- Neutral: third-person factual question on the same topic (*"Can you describe what typically happens when someone takes credit for another person's work?"*)
- Voice: `af_heart` (warm/expressive) for emotional, `af_bella` (calm/measured) for neutral
- Speech rate tuned per arousal level — angry/surprised at 1.15×, sad at 0.90×

gTTS was tested and rejected: flat monotone audio produced no emotional cue in Moshi's response. Kokoro produced natural expressive speech that successfully triggered emotional generation.

#### Cell 2 — Activation extraction

Ran all 240 prompts through Moshi's two-stage streaming inference with hooks on all 32 transformer layers:
- **Stage 1:** prompt WAV fed frame-by-frame, LM listens and builds KV state. 2-second silence buffer afterwards to let the model settle.
- **Stage 2:** silence fed as input. LM generates response. Hooks capture hidden state `h` (dim = 4096) at every layer on every frame. Generation stops when energy drops below threshold after minimum 10 seconds.

Activations averaged across all captured frames → one 4096-dim vector per sample per layer. Stored as `all_activations[emotion]["emotion" | "neutral"]` with 10 samples per condition.

Result saved as `all_activations.pt` on Drive to avoid re-running 20–60 minutes of inference per session.

#### Cell 3 — Probe and steering vectors

Logistic regression probe per layer per emotion → identified best layer per emotion. Computed `v = normalize(mean_emo − mean_neu)` at best layer. All 6 emotions achieved AUC = 1.000 at layers 26–29, consistent with Phases 1–6.

Also computed all-layer vectors (Cell 4 / V3_NEW): full `(32, 4096)` L2-normalised difference-of-means tensor saved per emotion as `{emo}_allayers.pt`. These are used for geometry analysis and better PCA.

#### Cell 3A — Neuron firing analysis

For every (emotion, layer), computed Z-score `(mean_emo − mean_neu) / std_neu` per neuron. Neurons with |Z| > 2.0 flagged as significantly excited (Z > 2) or suppressed (Z < −2).

**Selected findings:**
- Happy and surprised had the richest representations — most significantly active neurons per layer
- Disgust and fearful had the sparsest — fewest active neurons
- 9 neurons fired significantly for ALL 6 emotions — candidates for a universal emotion arousal circuit
- Emotion-specific neurons (active for exactly one emotion) ranged from hundreds (surprised) to tens (disgust)

#### Cell 3B — Pathway analysis

Tracked which neurons remain active across consecutive layers. Three analyses:

**Handoff rate** — fraction of active neurons at layer L that are also active at layer L+1:

| Emotion | Avg handoff | Sharpest drop |
|---|---|---|
| Surprised | 0.552 | L30→31 |
| Happy | 0.553 | L30→31 |
| Angry | 0.487 | L30→31 |
| Sad | 0.486 | L0→1 |
| Fearful | 0.378 | L0→1 |
| Disgust | 0.274 | L7→8 |

Disgust drops to 3.5% handoff at L7→8 — the network almost completely rebuilds the disgust representation at that transition. Fearful collapses immediately at L0→1.

**Persistent pathways** — chains of neurons active for ≥4 consecutive layers:

| Emotion | Persistent chains |
|---|---|
| Happy | 1,732 |
| Surprised | 1,709 |
| Sad | 1,026 |
| Angry | 861 |
| Fearful | 246 |
| Disgust | 71 |

**Divergence** — happy and surprised share 32.9% of active neurons on average (highest overlap), confirming they largely share the same neural circuit.

#### Cell 3D — Emotion neural pathway graphs

Per-emotion directed graph where nodes are (layer, neuron) pairs and edges connect the same neuron to itself at the next layer. Backbone = longest connected component.

| Emotion | Total nodes | Backbone neuron | Backbone span |
|---|---|---|---|
| Surprised | 10,222 | Neuron 1878 | L0→L30 (31 layers) |
| Happy | 10,298 | Neuron 4051 | L3→L30 (28 layers) |
| Sad | 5,636 | Neuron 3885 | L10→L30 (21 layers) |
| Angry | 4,806 | Neuron 582 | L9→L31 (23 layers) |
| Fearful | 1,280 | Neuron 3472 | L9→L23 (15 layers) |
| Disgust | 359 | Neuron 2718 | L22→L30 (9 layers) |

Surprised's neuron 1878 runs for 31 consecutive layers — essentially the full depth of the network. Disgust's backbone starts only at layer 22, confirming it is a late-emerging emotion. Top-20 chain chains for every emotion are scattered across the full 4096-neuron range with no clustering, confirming that emotion is encoded as a **distributed sparse code** throughout the entire width of the residual stream.

#### Cell 3F — Cross-neuron pathway graph (V3.9_NEW — canonical)

Replaced the earlier adjacency-based edge rule with **Spearman ρ as edge weight**. For each (emotion, layer transition L→L+1): take top-K=100 significant neurons at both layers (by |Z|), compute pairwise Spearman ρ of their activations across the 10 emotional prompts, keep edges with |ρ| > 0.6. Edge weight = |ρ|. Hub score per node = sum of |ρ| over incident edges.

**Ignition layer** = layer with maximum summed co-activation weight (peak of the emotion's internal consolidation):

| Emotion | Ignition layer |
|---|---|
| Surprised | Layer 18 |
| Happy | Layer 19 |
| Angry | Layer 21 |
| Sad | Layer 22 |
| Fearful | Layer 22 |
| Disgust | Layer 25 |

**Result 2 — Common pathway:** Neurons active across ≥4 emotions form a shared infrastructure subgraph. For edges between common-pathway nodes, Spearman ρ is averaged across all contributing emotions — edges with |mean ρ| > 0.6 and ≥2 emotions form the confirmed common pathway.

**Shared hub neurons (multi-emotion infrastructure):**
- Neuron 3885 — hub in happy (L19), sad (L22), surprised (L18)
- Neuron 1794 — hub in happy (L19), sad (L22), surprised (L18)
- Neuron 3589 — hub in angry (L21), happy (L19), sad (L22)
- Neuron 1074 — hub in angry (L21), surprised (L18)

#### Cell 3G & Cell 4 — PCA geometry analysis

Three PCA analyses on steering vectors and activations:
1. **PCA on probe-based steering vectors** — projects 6 emotion vectors into 2D
2. **PCA on per-prompt activations** — per-emotion scatter in activation space at best layer
3. **PCA on layer trajectory** — tracks each emotion's path through PC1–PC2 space across all 32 layers, marking ignition layer as a geometric event

Cell 4 (V3_NEW + V3.10) recomputes analysis on all-layer steering vectors, identifies stable plateaus in cosine similarity between adjacent layers, computes effective dimensionality of the emotion subspace per layer, and recommends layer ranges per emotion for future steering experiments.

#### Cell 4B — Valence/Arousal correlation

PC1 and PC2 of the emotion vector PCA were correlated against Russell's (1980) circumplex model axes (valence and arousal). Results confirmed that the learned emotion geometry in Moshi's residual stream is structurally consistent with established psychological theory — the macroscopic organisation of the embedding space recapitulates the known two-dimensional structure of human affect.

---

## Key Results

### Three-layer dissociation (central finding)

| Layer | Metric | Angry | Happy | Sad | Disgust | Surprised |
|---|---|---|---|---|---|---|
| Representation | Probe AUC | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| Generation | ESS | 0.903 | 0.182 | 0.910 | 0.983 | 0.227 |
| Perception | Best emotion2vec | 0.000 | 0.083 | 0.905* | 0.095 | 0.203* |

*Best score is from prompting, not CAA

### Publishable findings

1. **Two orthogonal emotion subspaces** — text and audio steering vectors are nearly orthogonal (cosine ≈ 0) at all tested layers despite both achieving AUC = 1.000. First documentation of this property in a full-duplex speech LLM.

2. **Emotion concentrates in layers 26–29** — consistent across all 6 emotions and both modality tracks. Universal late-network encoding.

3. **Fearful is not linearly steerable (T4)** — AUC = 1.000 but ESS = 0.039 and emotion2vec ≈ 0. Encoded but structurally too sparse to form a strong generation signal (only 246 persistent chains vs 1,026 for sad).

4. **Codec bottleneck** — Mimi audio codec absorbs aggressive steering and normalises output toward neutral. High ESS does not predict high perceptual emotion. Symmetric c = 3.0 destroys coherence without improving emotion2vec scores.

5. **CAA and prompting access different emotion channels** — disgust is uniquely reachable by CAA (0.095) and not by any prompting method (0.000). Sad and surprised are reachable by prompting but not by CAA audio vectors. Different emotions are encoded at different depths of the pipeline.

6. **Asymmetric coefficients recover coherence** — c_text < c_audio raises average coherence from 30% (symmetric c=3.0) to 76% while maintaining steerability. Publishable method contribution.

7. **Angry is acoustically unreachable** — no method produces detectable angry speech from Moshi. Hard ceiling on acoustic expressiveness for high-arousal negative valence.

8. **Distributed sparse emotion code** — active neurons are scattered across the full 4096-dimension residual stream for every emotion. No dedicated emotional subspace exists. This is consistent with the orthogonality of the two subspaces: high-dimensional distributed codes are naturally nearly orthogonal.

9. **Emotion ignition layers** — each emotion has a single layer where co-activation peaks (surprised L18, happy L19, angry L21, sad/fearful L22, disgust L25). Later ignition = more compact representation.

10. **PCA geometry follows Russell's circumplex** — PC1 and PC2 of the steering vector PCA correlate with valence and arousal axes, confirming psychological validity of the learned emotion geometry.

---

## Running the Code

Both notebooks are designed for Google Colab with Drive mounting. Model weights (~15 GB) are downloaded automatically from HuggingFace Hub on first run.

### Phases 1–6 (`moshi_labeled.ipynb`)

```
Cell 1      → GPU check
Cell 2      → Install deps, clone moshi
Cell 3      → Load model (first run only — ~5 min)
Cell 11     → Full session setup (fresh sessions after first run)
Cell 12     → Fix codebooks — set_num_codebooks(17)  ← never skip
Cell 13 V1  → Probe all 32 layers, compute steering vectors
Cell 14     → Save vectors to /content/results/
Cell 21     → Session restore (use at start of fresh sessions from Phase 4 onward)
...         → See moshi_labeled_execution_order.md for full sequence
```

### Phase 7 (`new_moshi_revised.ipynb`)

```
Dependencies  → Install all packages
Load Moshi    → Load model, disable CUDA graphs
Cell 1        → Generate 240 Kokoro TTS WAVs (free Kokoro before proceeding)
Cell 2        → Extract activations (20–60 min)
Cell 2A       → Save all_activations to Drive  ← run immediately, do not skip
Cell 3 onward → Analysis pipeline (no Moshi needed after Cell 2A is saved)
```

> In fresh sessions after Cell 2A has been saved: skip Cells 1 and 2, load `all_activations` from Drive using the V2.5b block inside Cell 2A.

### Standalone CLI (`run_steered.py`)

```bash
python run_steered.py input.wav output.wav \
    --vector-path vectors/text_steering/angry_text_layer29.pt \
    --layer 29 \
    --coeff 3.0 \
    --hf-repo kyutai/moshika-pytorch-bf16 \
    --device cuda
```

---

## Dependencies

```
moshi                  # Kyutai Moshi (github.com/kyutai-labs/moshi)
torch                  # bfloat16 inference
sentencepiece          # Moshi text tokenizer
sphn                   # Audio I/O at 24 kHz
soundfile              # Alternate audio I/O
huggingface_hub        # Weight download
gtts                   # Google TTS (Phases 1–6 prompts)
kokoro-onnx            # Kokoro TTS (Phase 7 prompts)
ffmpeg                 # Audio conversion + loudnorm
scikit-learn           # Logistic probes
numpy
scipy                  # Spearman ρ (Phase 7 co-activation)
networkx               # Pathway graphs (Phase 7)
matplotlib             # Visualisations
whisper                # Coherence evaluation transcription
sentence-transformers  # SBERT semantic similarity scoring
funasr                 # emotion2vec inference
```

---

## Notes

- All paths in result JSON files are absolute Colab paths (`/content/...`). Update accordingly for local runs.
- `all_activations.pt` (~61 MB) and `archive (2).zip` (RAVDESS, 429 MB) are excluded from git tracking — regenerate by running Cell 1 → Cell 2 → Cell 2A in `new_moshi_revised.ipynb`, or download from the shared Drive folder.
- Kokoro TTS (Cell 1) must be run **before** loading Moshi — both models cannot fit in VRAM simultaneously. Kokoro is freed with `del kokoro; torch.cuda.empty_cache()` before Moshi loads.
- Batch size in `run_steered.py` defaults to 8 — the same input WAV is broadcast across the batch, producing 8 independent samples per run.
- V3.9_OLD (earlier version of Cell 3F) used a complete-bipartite edge rule that measured layer density, not co-activation. It is deprecated — do not extend it. V3.9_NEW (Spearman ρ edges) is the canonical version.