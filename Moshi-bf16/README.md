# Moshi-bf16: Emotion Steering via Contrastive Activation Addition (CAA)

Activation-steering experiments on [Kyutai's Moshi](https://huggingface.co/kyutai/moshika-pytorch-bf16) — a 7B-parameter speech-language model — to control the emotional tone of its generated speech at inference time. The technique is Contrastive Activation Addition (CAA): compute a "difference-in-means" vector between emotional and neutral hidden states, then add it back during generation to steer the output.

---

## Overview

The pipeline has three stages:

1. **Activation extraction** — Run the model on paired emotional/neutral inputs and record hidden states at each transformer layer.
2. **Probe + vector selection** — Train linear probes per layer to find where emotion is linearly separable; compute the mean-difference steering vectors.
3. **Steered inference** — Inject a steering vector into a chosen layer via a `register_forward_hook` and generate audio.

---

## Repository Structure

```
Moshi-bf16/
├── scripts/
│   ├── new_moshi_revised.ipynb    # Main experiment notebook (activation extraction, probing, steering)
│   └── moshi_labeled.ipynb        # Labeling / dataset preparation notebook
│
├── moshi_emotion_analysis/
│   └── conv_prompts/              # Paired audio prompts used for activation extraction
│       ├── angry/
│       │   ├── emotional/         # angry_emo_00.wav … angry_emo_19.wav
│       │   └── neutral/           # angry_neu_00.wav … angry_neu_19.wav
│       ├── happy/ disgust/ fearful/ sad/ surprised/  (same structure)
│       └── probe_summary_conv.json
│
└── moshi_caa_results/
    ├── run_steered.py             # Standalone inference script with steering hook
    ├── ravdess_pairs.csv          # RAVDESS audio-pair metadata (emotion vs. neutral)
    ├── text_contrastive_pairs.json# Text prompt pairs (angry-system vs. calm-system prompts)
    ├── vectors/
    │   ├── audio_steering/        # Per-emotion, per-layer audio steering vectors (.pt)
    │   ├── text_steering/         # Per-emotion, per-layer text steering vectors (.pt)
    │   ├── vector_metadata.json   # Norms, shapes, top-2 layers for each vector
    │   └── text_vector_metadata.json
    └── results/
        ├── probe_results.json         # Per-layer AUC/accuracy for all 6 emotions
        ├── experiment_metadata.json   # Full experiment config and key findings
        ├── final_eval_results.json    # Audio coherence evaluation of steered outputs
        ├── emotion2vec_results.json   # emotion2vec classifier scores on steered audio
        ├── coherence_whisper_sbert.json
        ├── sweep_results_angry_text.json
        └── sweep_audio_text_vector/   # .wav files from coefficient sweep experiments
```

---

## Model

| Property | Value |
|---|---|
| Model | `kyutai/moshika-pytorch-bf16` |
| Parameters | 7B |
| Precision | bfloat16 |
| Architecture | 32-layer transformer, hidden dim 4096 |
| Hardware used | A100 40 GB | L4 High Ram 24 GB

Moshi is a real-time speech model that jointly generates text tokens and audio codec tokens. The steering vectors operate on the shared transformer hidden states, so they affect both the textual and acoustic generation pathways simultaneously.

---

## Dataset

**Audio pairs (RAVDESS):** 50 emotional/neutral pairs per emotion, sourced from the RAVDESS dataset. The neutral anchor is always emotion code `01`.

**Text pairs:** 50 contrastive prompt pairs. Each pair has an "angry-system" instruction (e.g., *"You are furious and on edge."*) and a "calm-system" instruction alongside the same user turn, used to elicit emotional vs. neutral activations from the text pathway.

**Emotions covered:** angry, happy, sad, fearful, disgust, surprised.

---

## Method

### 1. Activation Extraction

For each emotion, the model processes both the emotional input and its neutral counterpart. Hidden states from transformer layers 26–29 are captured (shape: `[50, 4096]` per class per layer). Two modalities are extracted separately:

- **Audio pathway:** RAVDESS audio pairs encoded via Moshi's Mimi codec.
- **Text pathway:** Text contrastive pairs fed as system-prompt conditions.

### 2. Linear Probing (Layer Selection Gate)

A logistic probe is trained on each layer's activations to classify emotional vs. neutral. Layers must pass a gate (AUC ≥ 0.75, accuracy ≥ 0.70) to be considered. Probe results across all 32 layers:

| Emotion | Best Layers | AUC at peak |
|---|---|---|
| angry | 26, 27 | 1.00 |
| happy | 26, 27 | 1.00 |
| sad | 28, 29 | 1.00 |
| fearful | 26, 27 | 1.00 |
| disgust | 27, 28 | 1.00 |
| surprised | 28, 29 | 1.00 |

All emotions are perfectly linearly separable at layers 26–29.

### 3. Steering Vector Construction

The steering vector for emotion `e` at layer `l` is the mean-difference vector:

```
v = mean(hidden_states[emotional]) - mean(hidden_states[neutral])
```

Vectors are normalized and stored as `.pt` files (dim = 4096).

**Key finding:** Text-derived and audio-derived steering vectors are nearly orthogonal (cosine similarity ≈ 0.0 across layers 26–29), indicating that text and audio emotion representations occupy two independent subspaces within the shared transformer.

### 4. Steered Inference (`run_steered.py`)

At inference time, a `register_forward_hook` is attached to the target transformer layer. On each forward pass the hook adds the scaled vector to the layer output:

```python
h = h + coeff * vector  # broadcast over batch and time dimensions
```

All other layers receive a dtype-cast hook (`bfloat16`) to prevent precision drift. The vector type used for generation is **text-contrastive** — it targets the generation pathway rather than the perception pathway.

```bash
python run_steered.py input.wav output.wav \
    --vector-path vectors/text_steering/angry_text_layer29.pt \
    --layer 29 \
    --coeff 3.0 \
    --hf-repo kyutai/moshika-pytorch-bf16 \
    --device cuda
```

---

## Results

### Coefficient Sweep

Coefficients from 0.5 to 5.0 were swept on the "angry" vector at layer 27 (audio) and layer 29 (text). Representative WAV outputs are in `moshi_caa_results/sweep_audio_text_vector/`. Naming convention: `{input}_{emotion}_L{layer}_c{coeff}.wav`.

- Steering effect becomes audible at coeff ≈ 1.0–2.0.
- Speech distortion increases noticeably above coeff ≈ 4.0–5.0.
- Selected coefficient for final evaluation: **3.0** across all emotions.

### Final Evaluation

Each emotion condition was evaluated on 10 neutral conversational prompts (e.g., "How do you feel today?", "What is the capital of France?"). All steered outputs remained fully coherent (100% coherence rate). Audio features measured: RMS energy, spectral centroid, zero-crossing rate, energy variance, and Emotion Similarity Score (ESS).

| Condition | Layer | Coeff | Coherence | Mean ESS |
|---|---|---|---|---|
| unsteered | — | 0.0 | 100% | — |
| angry | 27 | 3.0 | 100% | 0.035 |
| happy | 26 | 3.0 | 100% | 0.044 |
| sad | 28 | 3.0 | 100% | 0.025 |
| disgust | 28 | 3.0 | 100% | 0.042 |
| surprised | 29 | 3.0 | 100% | 0.045 |

---

## Dependencies

```
moshi          # Kyutai Moshi Python package
torch          # bfloat16 inference
sentencepiece  # Moshi text tokenizer
sphn           # Audio I/O (read/write WAV at Moshi's sample rate)
numpy
```

The model weights are downloaded automatically from HuggingFace Hub on first run via `loaders.CheckpointInfo.from_hf_repo("kyutai/moshika-pytorch-bf16")`.

---

## Notes

- All paths in result JSON files are absolute Colab paths (`/content/...`). When running locally, update paths accordingly or use `run_steered.py` directly.
- Batch size defaults to 8 in `run_steered.py`; the same audio input is broadcast across the batch, producing 8 independent samples per run.
- The `moshi_emotion_analysis/conv_prompts/` audio files were generated by prompting Moshi itself with emotional/neutral system prompts, then used as activation extraction inputs for the audio-pathway vectors.
