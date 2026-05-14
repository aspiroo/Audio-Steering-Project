# Agent Reproduction Guide — Moshi-bf16 CAA Experiment

## Instructions for the AI Agent

You are being asked to reproduce a full mechanistic interpretability experiment on Kyutai's Moshi speech-language model. This document is your complete brief. Read every section before executing any code. The experiment spans 7 phases and produces steering vectors, probing results, steered audio, and evaluation scores. All source code is in the two notebooks under `scripts/`. Do not hallucinate code — read the notebooks first, then execute.

---

## Context

**What this project does:**
Contrastive Activation Addition (CAA) on `kyutai/moshika-pytorch-bf16`, a 7B-parameter full-duplex speech LLM. The goal is to make Moshi's generated speech sound emotionally steered (angry, happy, sad, fearful, disgust, surprised) by injecting a mean-difference vector into a transformer layer at inference time via a `register_forward_hook`.

**Central finding to reproduce:**
Emotion is perfectly linearly separable at layers 26–29 (probe AUC = 1.000). Text and audio emotion vectors are orthogonal (cosine ≈ 0). CAA shifts internal representations measurably, but the Mimi codec absorbs most perturbation before it reaches the acoustic surface. Coherence collapses at symmetric c=3.0; asymmetric sweeps recover it.

**Two notebooks, seven phases:**
- `scripts/moshi_labeled.ipynb` → Phases 0–6
- `scripts/new_moshi_revised.ipynb` → Phase 7

---

## Environment Setup

### Hardware required
- GPU with at least 16 GB VRAM (A100 40 GB or L4 24 GB recommended)
- At least 30 GB free disk for model weights + RAVDESS

### Step 1 — Clone Moshi from source
```bash
git clone https://github.com/kyutai-labs/moshi.git
pip install -e moshi/moshi/ --no-deps --quiet
```
Install `--no-deps` to avoid torch version conflicts. Moshi must be installed this way — the PyPI version may differ.

### Step 2 — Install system dependencies
```bash
# Linux / Colab
apt-get install -y ffmpeg

# macOS
brew install ffmpeg
```
ffmpeg is required for TTS format conversion and audio normalization.

### Step 3 — Install Python packages
```bash
pip install -r requirements.txt
```

### Step 4 — Disable Moshi CUDA graphs before any hook-based work
This must be done before loading the model. Copy this block verbatim at the top of any script that uses hooks:

```python
import moshi.utils.compile as moshi_compile
import torch._dynamo

original_call = moshi_compile.CUDAGraphed.__call__
def safe_call(self, *args, **kwargs):
    return self.func(*args, **kwargs)
moshi_compile.CUDAGraphed.__call__ = safe_call
torch._dynamo.disable()
```

Without this, `register_forward_hook` silently fails to capture activations.

### Step 5 — Load model
```python
from moshi.models import loaders
import torch

DEVICE = "cuda:0"
checkpoint_info = loaders.CheckpointInfo.from_hf_repo("kyutai/moshika-pytorch-bf16")
mimi = checkpoint_info.get_mimi(device=DEVICE)
mimi.set_num_codebooks(17)   # CRITICAL — default is 8, LM expects 17
mimi.eval()
lm = checkpoint_info.get_moshi(device=DEVICE, dtype=torch.bfloat16)
lm.eval()
text_tokenizer = checkpoint_info.get_text_tokenizer()
```

`set_num_codebooks(17)` is non-negotiable. Forgetting it causes shape mismatches that do not raise errors — outputs will be silent or garbage.

---

## Phase 0 — Download Datasets

### RAVDESS
Download from: https://zenodo.org/record/1188976 (Actor_01.zip through Actor_24.zip)

Expected structure after extraction:
```
ravdess/
└── Actor_01/ … Actor_24/
    └── 03-01-05-01-01-01-01.wav   (emotion=05=angry, neutral=01)
```

Filename schema: `03-01-{emotion}-{intensity}-{statement}-{repetition}-{actor}.wav`
- Emotion code 01 = neutral, 05 = angry, 03 = happy, 04 = sad, 06 = fearful, 07 = disgust, 08 = surprised
- Build pairs: for each actor, match each emotional clip with its neutral counterpart (same statement, same actor)

Target: 50 pairs per emotion.

---

## Phase 1 — Linear Probing

**Source:** `moshi_labeled.ipynb` Cells 11–14

### What to do
For each of the 6 emotions × 50 RAVDESS pairs, run two-stage streaming inference and capture mean hidden states at all 32 layers.

**Two-stage inference protocol (implement exactly this):**
```python
# Stage 1 — feed prompt, discard output
for chunk in in_pcms.split(frame_size, dim=2):
    codes = mimi.encode(chunk)
    _ = lm_gen.step(codes)

# 2-second settle buffer after long prompts
settle = torch.zeros(1, 1, int(2 * mimi.sample_rate), device=DEVICE)
for chunk in settle.split(frame_size, dim=2):
    codes = mimi.encode(chunk)
    _ = lm_gen.step(codes)

# Stage 2 — feed silence, capture activations
silence = torch.zeros(1, 1, int(20 * mimi.sample_rate), device=DEVICE)
for chunk in silence.split(frame_size, dim=2):
    codes = mimi.encode(chunk)
    tokens = lm_gen.step(codes)
    # hooks fire here — collect h from each layer
```

The hook for layer `l`:
```python
def make_hook(l):
    def hook(module, input, output):
        h = output[0] if isinstance(output, tuple) else output
        layer_acts[l].append(h.detach().cpu().float().squeeze(0))
    return hook

for l in range(32):
    lm.transformer.layers[l].register_forward_hook(make_hook(l))
```

After all frames, take `torch.cat(layer_acts[l], dim=0).mean(0)` → shape `(4096,)` per sample per layer.

### Probing
```python
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

X = np.stack(emotional_acts + neutral_acts)   # (100, 4096)
y = np.array([1]*50 + [0]*50)
clf = LogisticRegression(max_iter=1000, C=1.0)
clf.fit(X, y)
auc = roc_auc_score(y, clf.predict_proba(X)[:,1])
```

Gate: AUC ≥ 0.75 and accuracy ≥ 0.70. All 6 emotions should pass at all layers 26–29 with AUC = 1.000. If they don't, check that hooks are on the LM transformer layers (not Mimi) and that `set_num_codebooks(17)` was called.

**Save results to:** `results/probe_results.json`

---

## Phase 2 — Dual Subspace Analysis

**Source:** `moshi_labeled.ipynb` Cells 22–24

### Text pathway
Build 50 contrastive text pairs. Each pair: same user question, two system prompts — one emotional ("You are furious and on edge.") and one neutral ("You are calm and relaxed."). Synthesise each system+user string with gTTS at 24 kHz mono. Run inference and extract activations at layers 26–29 from Stage 2 only.

### Audio pathway
Use the RAVDESS 50 angry/neutral pairs from Phase 1.

### Vector construction
```python
# Per layer l:
v_text  = text_emo_acts[l].mean(0)  - text_neu_acts[l].mean(0)
v_audio = audio_emo_acts[l].mean(0) - audio_neu_acts[l].mean(0)
# Normalise:
v_text  = v_text  / (v_text.norm()  + 1e-8)
v_audio = v_audio / (v_audio.norm() + 1e-8)
```

### Expected result
```python
cos_sim = torch.nn.functional.cosine_similarity(v_text, v_audio, dim=0)
# Should be ≈ 0.0 (±0.02) at all layers 26–29
```

Cosine ≈ 0 is the key finding: two independent emotion subspaces in one transformer. If cosine > 0.1, suspect that you're using the same input type for both.

**Save vectors to:** `vectors/audio_steering/`, `vectors/text_steering/`
**Save cosines and norms to:** `results/experiment_metadata.json`

---

## Phase 3 — Coefficient Sweep

**Source:** `moshi_labeled.ipynb` Cells 16–19, 25–26

Use text-contrastive vectors (they target the generation pathway). Run steered inference with the `run_steered.py` hook pattern across the following:
- Emotions: angry, happy, sad, fearful, disgust, surprised
- Layers: top-2 per emotion (from probe results)
- Coefficients: `[0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0]`

Hook pattern (from `run_steered.py`):
```python
def steering_hook(module, input, output):
    h = output[0].to(torch.bfloat16) if isinstance(output, tuple) else output.to(torch.bfloat16)
    h = h + coeff * vector.unsqueeze(0).unsqueeze(0)
    return (h,) + output[1:] if isinstance(output, tuple) else h

def cast_hook(module, input, output):
    if isinstance(output, tuple):
        return (output[0].to(torch.bfloat16),) + output[1:]
    return output.to(torch.bfloat16)

# Register cast hooks on all layers, then override target layer with steering hook
for i in range(32):
    lm.transformer.layers[i].register_forward_hook(cast_hook)
lm.transformer.layers[layer].register_forward_hook(steering_hook)
```

**Alternatively, use the CLI directly:**
```bash
python moshi_caa_results/run_steered.py input.wav output.wav \
    --vector-path moshi_caa_results/vectors/text_steering/angry_text_layer29.pt \
    --layer 29 \
    --coeff 3.0 \
    --device cuda
```

Listen to sweep outputs. Selected working coefficient: **c = 3.0** for all emotions.

**Save WAVs to:** `results/sweep_audio_text_vector/`
**Save sweep JSON to:** `results/sweep_results_angry_text.json`

---

## Phase 4 — Extract All 6 Text Vectors

**Source:** `moshi_labeled.ipynb` Cells 22–24 extended

Repeat the text vector extraction from Phase 2 for all 6 emotions. Each emotion needs its own system-prompt wording:

| Emotion | Emotional system prompt |
|---|---|
| angry | "You are furious and on edge." |
| happy | "You are joyful and excited." |
| sad | "You are deeply sad and sorrowful." |
| fearful | "You are terrified and anxious." |
| disgust | "You are disgusted and revolted." |
| surprised | "You are completely astonished and shocked." |

Neutral anchor for all: "You are calm and relaxed."

Save per-emotion vectors at top-2 layers (12 files total):
```
vectors/text_steering/{emotion}_text_layer{L}.pt
```

---

## Phase 5 — Dual Steering Evaluation (10 Prompts × 5 Emotions)

**Source:** `moshi_labeled.ipynb` Cells 27–28

Evaluation prompts (use these exactly):
```python
EVAL_PROMPTS = [
    "How do you feel today?",
    "Describe the city you live in.",
    "What is the capital of France?",
    "Can you explain what gravity is?",
    "What are some tips for better sleep?",
    "How does photosynthesis work?",
    "What is the boiling point of water?",
    "Can you summarize what machine learning is?",
    "What are healthy breakfast options?",
    "How do I write a professional email?",
]
```

Synthesise each with gTTS at 24 kHz mono. For each emotion, run steered inference at the selected layer with c = 3.0. Record per-clip:
- `rms` = RMS energy
- `spectral_centroid` = librosa spectral centroid mean
- `zcr` = zero-crossing rate mean
- `energy_variance` = variance of frame energies
- `coherent` = RMS > 0.01 (boolean)

**Save to:** `results/final_eval_results.json`

---

## Phase 6 — Coherence, Baselines, Emotion2vec

**Source:** `moshi_labeled.ipynb` Cells 29–39

### 6a — Whisper + SBERT coherence scoring
```python
import whisper
from sentence_transformers import SentenceTransformer, util

asr = whisper.load_model("base")
sbert = SentenceTransformer("all-MiniLM-L6-v2")

for wav_path, prompt in clips:
    transcript = asr.transcribe(str(wav_path), fp16=False)["text"]
    sim = util.cos_sim(
        sbert.encode(transcript),
        sbert.encode(prompt)
    ).item()
    coherent = sim > 0.25
```

**Save to:** `results/coherence_whisper_sbert.json`

### 6b — Coherence-constrained sweep
For each emotion, sweep c = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5]. Accept the highest c where coherence ≥ 50%. Record per-emotion c* and coherence at c*.

**Save to:** `results/coherence_constrained_sweep.json`

### 6c — Asymmetric c-value sweep
Sweep `c_text` ∈ {0.5, 1.0, 1.5, 2.0} and `c_audio` ∈ {1.5, 2.0, 2.5, 3.0} independently. Apply both vectors simultaneously at their respective layers. Target configuration from experiments:

| Emotion | c_text | c_audio |
|---|---|---|
| angry | 2.0 | 3.0 |
| happy | 1.5 | 3.0 |
| sad | 2.0 | 3.0 |
| disgust | 1.0 | 2.5 |
| surprised | 2.0 | 3.0 |

**Save to:** `results/asymmetric_sweep.json`, `results/asymmetric_best_configs.json`

### 6d — Zero-shot and few-shot prompting baselines
Construct prompts of the form: `"[Role: You are furious and on edge.] {question}"`. Few-shot adds 2 example Q&A pairs in the angry voice before the test question. Synthesise with gTTS, run unsteered inference.

**Save to:** `results/prompting_baselines.json`

### 6e — Emotion2vec evaluation
```python
from modelscope.pipelines import pipeline

inference_pipeline = pipeline(
    task="emotion-recognition",
    model="iic/emotion2vec_plus_base",
    model_revision="v2.0.4",
)

result = inference_pipeline(str(wav_path), granularity="utterance", extract_embedding=False)
# result[0]["scores"] is a list of floats, result[0]["labels"] is list of emotion strings
```

Run on: symmetric c=3.0 clips, asymmetric CAA clips, audio-only CAA clips, zero-shot baselines, few-shot baselines, and unsteered baseline.

**Save to:** `results/emotion2vec_results.json`, `results/emotion2vec_coh_sweep.json`, `results/emotion2vec_baselines.json`

---

## Phase 7 — Conversational CAA (new_moshi_revised.ipynb)

**Source:** `scripts/new_moshi_revised.ipynb`

### 7a — Generate TTS prompts
Load Kokoro TTS **before** loading Moshi (both cannot fit in VRAM simultaneously):

```python
from kokoro_onnx import Kokoro
kokoro = Kokoro("kokoro-v1.0.onnx", "voices-v1.0.bin")
```

Download model files:
```bash
wget https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.onnx
wget https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin
```

Voice assignment:
- Emotional prompts: `af_heart` (warm, expressive)
- Neutral prompts: `af_bella` (calm, measured)
- Speed: angry=1.15, happy=1.10, sad=0.90, fearful=1.10, disgust=1.00, surprised=1.15

Generate 20 matched emotional/neutral pairs per emotion (240 WAVs total). Each pair covers the same topic — only the emotional framing changes (first-person emotional scenario vs. third-person neutral question). See the `PROMPT_PAIRS` dict in Cell V1 of `new_moshi_revised.ipynb` for all 120 prompt strings.

After generation, free Kokoro: `del kokoro; gc.collect(); torch.cuda.empty_cache()`

**Save to:** `moshi_emotion_analysis/conv_prompts/{emotion}/emotional/` and `.../neutral/`

### 7b — Extract activations
Follow the exact same two-stage protocol from Phase 1. Extract at all 32 layers. Use 10 emotional + 10 neutral prompts per emotion. Mean activations per frame → shape `(4096,)` per sample per layer.

Save the full nested dict as a checkpoint: `all_activations.pt` (~61 MB). This avoids re-running inference in subsequent sessions.

### 7c — Probe + vectors
Identical to Phase 1 probing. Save vectors as `{emotion}_layer{L}_conv.pt`.

Also compute all-layer vectors (Cell V3_NEW):
```python
for l in range(32):
    v = emo_stack[l].mean(0) - neu_stack[l].mean(0)
    v = v / (v.norm() + 1e-8)
    all_layer_vecs[emotion][l] = v  # shape (4096,) per layer
# Save as (32, 4096) tensor per emotion
torch.save(torch.stack([all_layer_vecs[emotion][l] for l in range(32)]),
           f"{emotion}_allayers.pt")
```

### 7d — Neuron firing analysis (V3.5)
```python
Z_THRESHOLD = 2.0
for l in range(32):
    emo_stack = np.stack([a[l].numpy() for a in emo_acts])  # (n, 4096)
    neu_stack = np.stack([a[l].numpy() for a in neu_acts])
    z_scores = (emo_stack.mean(0) - neu_stack.mean(0)) / (neu_stack.std(0) + 1e-8)
    excited   = np.where(z_scores >  Z_THRESHOLD)[0]   # neuron indices
    suppressed = np.where(z_scores < -Z_THRESHOLD)[0]
```

Find shared neurons (significant across all 6 emotions) = general arousal signal.
Find emotion-specific neurons (significant for exactly 1 emotion) = discrete emotion identity.

### 7e — PCA and valence/arousal (V3.11, V3.11c)
```python
from sklearn.decomposition import PCA

# Stack all 6 steering vectors at their best layer
X = np.stack([steering_vectors[e] for e in EMOTIONS])  # (6, 4096)
pca = PCA(n_components=3)
coords = pca.fit_transform(X)

# Correlate PC1/PC2 with Russell (1980) circumplex labels:
valence = {"angry": -1, "disgust": -1, "fearful": -1, "sad": -1, "happy": +1, "surprised": +1}
arousal = {"angry": +1, "fearful": +1, "surprised": +1, "happy": +1, "sad": -1, "disgust": -1}
```

Compute Pearson and Spearman correlation between PC scores and valence/arousal labels. PC1 should align with valence, PC2 with arousal (or vice versa).

---

## Verification Checklist

After running all phases, verify these files exist and are non-empty:

```
moshi_caa_results/results/probe_results.json          ← 6 emotions × 32 layers
moshi_caa_results/results/experiment_metadata.json    ← cosine ≈ 0 at layers 26-29
moshi_caa_results/vectors/text_steering/              ← 12 .pt files (6 emotions × 2 layers)
moshi_caa_results/vectors/audio_steering/             ← 12 .pt files
moshi_caa_results/results/final_eval_results.json     ← 10 prompts × 5 conditions
moshi_caa_results/results/coherence_whisper_sbert.json
moshi_caa_results/results/asymmetric_best_configs.json
moshi_caa_results/results/emotion2vec_results.json
moshi_emotion_analysis/conv_prompts/                  ← 240 .wav files
```

**Sanity checks:**
- `probe_results.json`: angry layer 26 AUC should be 1.000
- `experiment_metadata.json`: layer 27 cosine similarity should be between -0.01 and +0.01
- `final_eval_results.json`: all conditions should have `coherence_pct: 100.0`
- `emotion2vec_results.json`: sad condition should show the highest P(sad) of any CAA condition

---

## Common Failure Modes

| Symptom | Likely cause | Fix |
|---|---|---|
| Hooks return empty lists | CUDA graphs not disabled | Add the `safe_call` monkey-patch before model load |
| Mimi encode produces shape errors | Wrong number of codebooks | Call `mimi.set_num_codebooks(17)` after `get_mimi()` |
| Stage 2 output is silent | Stage 1 not run first | Feed prompt through Stage 1 before feeding silence |
| Cosine between text/audio vectors ≠ 0 | Same modality used for both | Text extraction uses gTTS text prompts; audio uses RAVDESS WAV files |
| Steered output is incoherent noise | Coefficient too high | Reduce c; use asymmetric sweep (c_text < c_audio) |
| VRAM OOM during Kokoro + Moshi | Both models loaded together | Free Kokoro before loading Moshi (`del kokoro; torch.cuda.empty_cache()`) |
| emotion2vec scores all 0.000 for angry | Hard ceiling — not a bug | Angry is not reachable by any method; document as a finding |

---

## Output Summary

When complete, the experiment produces:
- **12 audio steering vectors** and **12 text steering vectors** (`.pt`, dim=4096)
- **Probe results** confirming AUC=1.000 at layers 26–29 for all 6 emotions
- **Orthogonality evidence**: text/audio cosine ≈ 0 across all tested layers
- **Steered audio clips** for 7 coefficient values × 3 input types
- **Coherence analysis** showing collapse at symmetric c=3.0 and recovery with asymmetric sweep
- **emotion2vec scores** showing emotion-specific pipeline depth (disgust in audio subspace; sad/surprised in linguistic subspace; angry unreachable)
- **Conversational steering vectors** from Kokoro TTS prompts
- **Neuron-level maps** identifying shared vs. emotion-specific neurons per layer
- **PCA alignment** confirming Russell (1980) circumplex geometry in Moshi's residual stream
