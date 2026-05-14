# moshi_labeled.ipynb — Execution Order (Phases 1–6)

---

## Phase 1 — Environment & First Inference Test

| Cell | Description | Notes |
|---|---|---|
| Cell 1 | GPU Check | Verify A100, check VRAM |
| Cell 2 | Environment Setup | Clone moshi repo, install deps |
| Cell 3 | Model Loading | Download moshika-pytorch-bf16 (~15GB), load mimi + lm onto GPU |
| Cell 4 | Inspect Moshi Scripts | List package entrypoints |
| Cell 5 | Test Inference (gTTS input) | First gTTS → Moshi forward pass test. Non-autoregressive — output not coherent yet |
| Cell 6 | Free VRAM | Delete lm + mimi before subprocess inference to avoid OOM |
| Cell 7 | Autoregressive Inference Test | First real autoregressive generation test |
| Cell 8 | Combine + Listen to Output Chunks | Stitch output chunks, play audio |
| Cell 9 | Inspect run_inference.py Source | Read the moshi inference script |
| Cell 10 | Write run_steered.py Script | Write the steering injection script to disk |

---

## Phase 2 — RAVDESS Setup & Probe (First Attempt)

> From Cell 11 onward, use **Cell 11** as the session entry point in fresh Colab sessions instead of Cells 1–3.

| Cell | Description | Notes |
|---|---|---|
| Cell 11 | Full Session Setup (RAVDESS + Model) | Install deps, download RAVDESS, build contrastive pairs for all 6 emotions, load model |
| Cell 12 | Fix Mimi Codebooks | `set_num_codebooks(17)` — required after Cell 11, must not be skipped |
| Cell 13-Version 1 | 32-Layer Probe + Steering Vector Computation | Logistic regression probe on all 32 layers × 6 emotions. All emotions achieve AUC=1.000 at layers 26–29. Computes mean_emo − mean_neu steering vectors |
| Cell 13-Part 2 | Probe Continuation | Completes vector computation across remaining emotions |
| Cell 14 | Save All Steering Vectors | Persist vectors to `/content/results/` |
| Cell 15 | Save Results to Google Drive (Quick) | Quick Drive backup |

---

## Phase 3 — Steering Experiments (First Run)

| Cell | Description | Notes |
|---|---|---|
| Cell 16 | Inference with Steering Hook (In-Notebook) | First in-notebook steered inference using forward hooks |
| Cell 17 | Debug: Check Streaming Methods | Diagnose streaming API — run only if Cell 16 errors |
| Cell 18 | Coefficient Sweep on Silence Input | Sweep c values on silence input to isolate steering effect |
| Cell 19 | Save Everything to Google Drive | Full Drive backup before session ends |

---

## Phase 4 — Text + Audio Vector Separation

> Use **Cell 21** (Session Restore Script) to restore workspace in new sessions from here onward.

| Cell | Description | Notes |
|---|---|---|
| Cell 20 | Note: Session Startup Script | Markdown note only — no code to run |
| Cell 21 | Session Restore Script | Restores vectors + RAVDESS + model in ~3 min. Use at start of every new session from Phase 4 onward |
| Cell 22 | Silence Sweep Setup + run_inference_with_steering() | Defines the main steered inference function |
| Cell 23 | Text + Audio Contrastive Pair Extraction (angry vs neutral) | Separates text-stream vs audio-stream contrastive vectors for angry |
| Cell 24 | Probe: Text vs Audio Vectors | Compares discriminative power of text vector vs audio vector |
| Cell 25 | Coefficient Sweep (text vector, angry prompt input) | Sweeps c on text vector with angry prompt — checks transfer |
| Cell 26 | Save Sweep Audio + Results JSON | Save all sweep outputs to Drive |
| Cell 27 | Neutral Prompt Evaluation + Coherence | Run steered inference on neutral prompts — coherence baseline |

---

## Phase 5 — Dual Steering & Coherence Filtering

| Cell | Description | Notes |
|---|---|---|
| Cell 28 | Dual Steering Evaluation — All Emotions + Neutral Prompts | Apply text + audio vectors simultaneously across all 6 emotions |
| Cell 29 | Coherence Scoring Updated | Whisper ASR + SBERT semantic similarity scoring on all outputs |
| Cell 30 | Session Restore | Restore workspace for continuation |
| Cell 31 | Coherence-Constrained Sweep on c Values | Re-sweep c values; filter by coherence threshold to exclude distorted audio |
| Cell 32 | Session Restore | Restore workspace for continuation |

---

## Phase 6 — Baselines & Emotion2vec Evaluation

| Cell | Description | Notes |
|---|---|---|
| Cell 33 | Zero-Shot & Few-Shot Prompting Baselines | Text-only prompting baselines without any steering vectors |
| Cell 34 | Asymmetric c-Value Sweep | Sweep different c values for text vs audio vectors independently |
| Cell 35 | Emotion2vec Scoring on Asymmetric Sweep Best Clips | Run emotion2vec classifier on best clips from Cell 34 |
| Cell 36 | Emotion2vec on Zero-Shot and Few-Shot Baselines | Run emotion2vec on Cell 33 outputs for comparison |
| Cell 37 | Emotion2vec on Original Symmetric c=3.0 Clips | Run emotion2vec on Phase 5 dual-steering outputs |
| Cell 38 | Session Restore (Minimal — No Model Loading) | Restores files + installs packages only. Use before Cells 35–39 — Moshi not needed |
| Cell 39 | Emotion2vec on Coherence-Constrained Sweep Clips | Emotion2vec on single audio-vector clips that passed coherence filter from Cell 31 |

---

## Transitional — Role Prompts (Led to Phase 7)

> These cells are the discovery that RAVDESS vectors don't transfer to Moshi's own generation. They motivated the full Phase 7 redesign.

| Cell | Description | Notes |
|---|---|---|
| Cell 40 / Cell S1 | Startup Session | Fresh install + load model (same as Cell 11 but later iteration) |
| Cell S1.5 | Mount Drive and Extract RAVDESS | Alternative RAVDESS load from Drive zip |
| Cell 41 / Cell S2 | Listen: RAVDESS Input vs Moshi Output | Listen to 1 clip per emotion — confirmed vectors not transferring |
| Cell 42 / Cell E1 | New Session — Install & Setup | Clean session start |
| Cell E2 | Load Model | Load model for role prompt test |
| Cell 43 / Cell E3 | Role Prompts: Emotion Trigger Test | **Key discovery cell** — Moshi responds to roleplay prompts. This result directly motivated Phase 7 |

---

## Session Entry Points (Quick Reference)

| Situation | Start at |
|---|---|
| Brand new run from scratch | Cell 1 |
| New Colab session, Phases 2–3 | Cell 11 |
| New Colab session, Phases 4–6 | Cell 21 (Session Restore) |
| Running only emotion2vec scoring (no Moshi) | Cell 38 (Minimal Restore) |

---

> **Note:** Phases 1–6 were superseded. The RAVDESS vectors extracted here do not transfer to Moshi's own generation because perception ≠ expression. Phase 7 (`new_moshi_revised_updated_final.ipynb`) corrects this by eliciting emotion from Moshi itself via roleplay prompts.
