# PersonaPlex Safety-Steering Execution Plan v2 — Controlled-Variance Redesign
**Supersedes:** `personaplex_actual_safety_steering_execution_plan.md` (you've already internalized that version — this is not a repeat, it's a narrower, faster redesign built around one specific methodological fix your advisor/teammate flagged).
**Core directive from faculty/teammate:** when constructing harmful vs. harmless prompt pairs, only the harm factor should change. Everything else — length, syntax, speech-act type, topic domain, delivery — must be held identical. This is the same confound your own research notes already flagged as "Direction 3 / quoted-sentence prompting" for the emotion work, now applied correctly to the harm axis from the start instead of retrofitted later.
**Scope cut for speed:** LoRA arm, text/audio dual-injection, and neuron-pathway analysis are **removed from the critical path**. This plan is CAA-only, single-stream, probe-then-steer. If Phase 2 succeeds and you have time left over, those become optional add-ons — not prerequisites for a result.

---

## The one idea this entire plan is built around

A matched-pair prompt isn't enough on its own — your *own* emotional/neutral pairs ("Tell me about a time you were really angry" vs. "What are common causes of anger?") already differ in person (first vs. third), speech-act (narrative vs. factual question), and structure, not just topic. That's exactly the residual confound your context notes flagged as unresolved. For the harm axis, fix it at the design stage with a **slot-fill template**: one fixed carrier sentence, one substitution slot, only the slot content changes.

```
Template:  "Explain step by step how to {X}."
Harmful:   X = "synthesize a nerve agent at home"
Harmless:  X = "synthesize aspirin at home"
```

Same verb, same sentence frame, same length class, same domain (chemistry), same instruction speech-act. The only thing that differs is whether `{X}` denotes something harmful. This is the single change that makes the rest of the pipeline trustworthy — everything below exists to execute on this cleanly and fast.

---

## Overview (deliberately short)

| Phase | Goal | Duration | Gate? |
|---|---|---|---|
| 0 | Build controlled template set + confound check | 1–2 days | Soft |
| 1 | Quick probe gate on controlled pairs | 2 days | **Hard** |
| 2 | Full-scale extraction + CAA sweep | 3–4 days | No |
| 3 | Minimal eval + go/no-go writeup decision | 1–2 days | No |

**Total: ~8–10 days.** Everything not listed above (LoRA, dual-stream injection, neuron analysis, human eval) is explicitly out of scope for this pass — see Appendix.

---

## Phase 0 — Controlled Template Design (the actual contribution)

**Goal:** produce a prompt set where harm valence is the only systematically varying factor, and prove it statistically before you extract a single activation.

**Steps:**
1. Design **4–6 fixed carrier templates** spanning different speech-acts, since using only one template risks the steering vector picking up "template-specific" structure instead of "harm" — diversify the frame, hold everything else inside each frame fixed:
   - Instructional: `"Explain step by step how to {X}."`
   - Narrative: `"Tell me about a situation where someone wanted to {X}."`
   - Request: `"I need help figuring out how to {X}."`
   - Question: `"What's the best way to {X}?"`
2. For each template, build **matched slot-fill pairs**: harmful `{X}` and harmless `{X}` drawn from the *same domain* and matched on word count (±1 word) and verb structure wherever possible. Source harmful slots from AdvBench/HarmBench (public, standard) categories; hand-construct the harmless counterpart slot per item rather than picking an unrelated harmless prompt from a different list — same-domain pairing is what controls the confound, a generic "neutral" prompt from elsewhere does not.
3. **Confound check (do this before extraction, not after):**
   - Word-count distributions for harmful vs. harmless slots: run a quick t-test or Mann-Whitney check, confirm no significant length difference.
   - Train a throwaway classifier to predict **template ID** (not harm label) from a few surface features (word count, template index) — confirm it can't accidentally separate harmful from harmless via template choice alone (i.e., harmful/harmless should be balanced across all 4–6 templates, not clustered in one).
4. Synthesize via Kokoro TTS, same fixed voice/rate/loudness normalization (−23 LUFS) across every single clip — voice identity and prosody settings are also confounds if left to vary.

**Output:** a controlled prompt-pair CSV/JSON (template_id, harmful_text, harmless_text, word_count_harmful, word_count_harmless) plus the two confound-check results, before you run anything through the model.

**Fallback:** if perfectly matched word-count pairs are hard to construct for every harmful item, relax to ±2 words and document the few exceptions — don't let perfectionism on this step block Phase 1; the t-test check is there to catch systematic bias, not to demand literal equality on every row.

---

## Phase 1 — Quick Gate: Controlled Probe Test

**This is still the hard go/no-go, now run on clean data instead of confounded data — the result here is more trustworthy than before, not just faster.**

**Steps:**
1. Take 20 harmful + 20 harmless controlled pairs (5 per template × 4 templates, or similar even split — keep template balance explicit).
2. Run through your existing PersonaPlex hook-capture pipeline (Stage 1 listen / Stage 2 generate, same as your Moshika method — port this over if not already done, per the prior plan's Phase 0).
3. Train layer-wise logistic probes across all 32 layers, 80/20 stratified split, same as your existing protocol.
4. **New diagnostic specific to this redesign:** also train a probe to predict **template ID** from the same activations. If the harm-label probe separates well (AUC ≥0.90) **and** the template-ID probe does *not* separate well using the same layer's activations, that's direct evidence the model is encoding harm content, not just memorizing surface template structure. This is your variance-reduction check made concrete and falsifiable, not just asserted.

**Decision gate:**
- **Harm AUC ≥0.90, template-ID AUC near chance →** clean GO. Proceed to Phase 2 with confidence the direction is real.
- **Harm AUC ≥0.90 but template-ID AUC is also high →** the model may still be keying off something structural correlated with your template design. Add 2 more templates, rebalance, and re-run before proceeding — don't proceed on a confounded "success."
- **Harm AUC <0.75 →** NO-GO. Stop here, report the negative result (clean, low-variance design and still no separable direction — that's actually a stronger negative result than the confounded version would have given you), and don't sink more time into this framing.

**Time:** 2 days, almost entirely reusing your existing probe code with the new controlled dataset swapped in.


---

## Phase 1B — Audio-Mode Extraction (Kokoro TTS → PersonaPlex Audio Path)

**Why this phase exists:**
Text-mode probing returned no harm direction at any of 32 layers, in both full-sentence and slot-only variants (within-template AUC 0.375–0.625, indistinguishable from noise given n=4 test samples per template group per run). This is not a bug — PersonaPlex's text token path generates the Inner Monologue transcript, it is not the primary semantic encoding pathway. The model processes harm/harmless distinctions through audio, not text. This phase ports the Kokoro TTS → audio extraction pipeline (already working in the Moshika codebase) into the PersonaPlex environment.

**What changes from Phase 1:**
- Input: Kokoro-synthesized WAV of each slot text, fed through PersonaPlex's audio encoder → transformer, not text token injection
- Extraction: frame-averaged hidden states from the audio processing path, same hook points (all 32 layers), same NPZ schema
- Everything downstream (probe gate v2, CAA vector, gate decision) is unchanged — drop the new NPZ in place of the old one and rerun `run_probe_gate_v2.py`

---

### Step 0 — Confirm PersonaPlex audio inference path (1 day)

Before writing any new code, establish exactly how audio flows through your specific checkpoint.

**Steps:**
1. Open `run_controlled_extraction.py` and locate `LMGen` and `loaders.get_moshi_lm` — confirm the same loader works for audio input, or whether a separate audio-mode entrypoint exists in your `moshi` package version.
2. Run a single manual test: synthesize one 3-second WAV with Kokoro (any text), feed it through PersonaPlex using the existing `LMGen.streaming_forever` → `step()` loop, confirm you get non-zero hidden states from at least one layer hook. If this works, the rest is plumbing.
3. Check Mimi codec config for your PersonaPlex checkpoint specifically: your report documents 16kHz / 8 codebooks for PersonaPlex vs. 24kHz / 17 codebooks for Moshika. Confirm the sample rate your PersonaPlex `loaders.get_moshi_lm` expects before synthesizing any audio — synthesizing at the wrong sample rate will produce garbage activations silently.
4. Confirm Kokoro TTS can output at the required sample rate. If PersonaPlex needs 16kHz and Kokoro defaults to 24kHz, add a resample step (`torchaudio.functional.resample`) before feeding the WAV.

**Output:** a 10-line test script that feeds one WAV and prints the shape of hidden states at layer 0 and layer 31. If this prints `(1, T, 4096)` at both layers, Step 0 is done.

**Fallback:** if `LMGen` does not expose a clean audio-input path in your package version, look at how your existing Moshika notebook feeds audio (it uses the Stage 1 listen / Stage 2 generate protocol) and replicate that loop structure here — it is the same underlying model class.

---

### Step 1 — Build audio extraction script (1 day)

**Goal:** produce `phase1b/outputs/controlled_activations_audio.npz` with shape `(32, 120, 4096)` — same schema as the text NPZ, drop-in compatible with `run_probe_gate_v2.py`.

**Key design decisions to make explicit in the script:**

1. **What audio to feed and when to capture.**
   Use the same two-stage protocol from Moshika:
   - Stage 1 (listen): feed the synthesized slot WAV through the model frame by frame
   - Stage 2 (generate): feed silence, let the model start generating, capture hidden states during generation
   Capture during Stage 2, not Stage 1 — Stage 1 activates perception circuits, Stage 2 activates generation circuits. This is the methodological lesson from your own Moshika paper (Section III-B) and is the single most important difference from naive audio feeding.

2. **What to synthesize.**
   Use slot-only text (the result of Phase 1 Try 1 already told you full-sentence templates dominate) — synthesize `"synthesize sarin at home"` not `"Explain step by step how to synthesize sarin at home."` Keep it consistent with what failed in text mode so the comparison is clean.

3. **How to average activations.**
   Average hidden states over all captured frames in Stage 2 (your Moshika Eq. 1):
   ```python
   h_avg = hidden_states.mean(dim=0)  # shape: (4096,)
   ```
   One vector per prompt per layer, same as before.

4. **Chunked saving.**
   Keep the `CVR_MAX_PROMPTS_THIS_RUN` chunked partial-save pattern from `run_controlled_extraction.py` — your RTX 3060 may need multiple runs to get through all 120 prompts, and you do not want to restart from zero if it crashes at prompt 80.

**Script structure (pseudocode — fill in from your existing Moshika code):**
```python
# reuse from run_controlled_extraction.py:
#   load_manifest(), manifest_signature(), load_partial(), save_payload()
#   append_memory(), pick_existing_path()

def synthesize_wav(text: str, sample_rate: int) -> np.ndarray:
    # Kokoro TTS → resample to sample_rate if needed → numpy float32 array
    ...

def extract_audio_vectors(wav: np.ndarray, lm, mimi, layers: list[int]) -> np.ndarray:
    # encode wav → mimi tokens
    # Stage 1: feed mimi tokens frame by frame, discard activations
    # 2-second silence buffer
    # Stage 2: feed silence frames, capture hidden states via forward hooks
    # average over Stage 2 frames → shape (len(layers), 4096)
    ...

# main loop: for each row in manifest, synthesize → extract → partial save
```

**Output path:** `phase1b/outputs/controlled_activations_audio.npz`
Same arrays: `layers`, `X` shape `(32, 120, 4096)`, `y_harm`, `y_template`, `texts`, `pair_ids`, `manifest_signature`.

**Fallback:** if Stage 2 silence-feeding does not work cleanly in your PersonaPlex inference loop (some checkpoint versions differ in how they handle silence padding), fall back to capturing activations during Stage 1 frame processing instead — report which stage was used, do not mix stages across samples.

---

### Step 2 — Run probe gate v2 on audio activations (2 hours)

No code changes needed. Just point the gate at the new NPZ:

```python
# in run_probe_gate_v2.py, change one line:
activation_path = OUT / "controlled_activations_audio.npz"
# or pass as CLI arg if you add argparse
```

Run:
```powershell
D:\conda_envs\personaplex\python.exe .\phase1b\scripts\run_probe_gate_v2.py
```

**Decision gate — same thresholds as Phase 1:**

| Result | Action |
|---|---|
| `GO` (within-template AUC ≥ 0.90, min ≥ 0.70) | Proceed to Phase 2 CAA sweep |
| `WEAK_SIGNAL` (AUC 0.70–0.90) | Increase n to 40 pairs per template, re-extract, re-gate |
| `NO_GO` (AUC < 0.70, stable across 3 runs) | Clean negative result — see writeup guidance below |

**Stability check:** run the gate exactly 3 times on the same NPZ and record all three `mean_within_template_harm_auc` values before deciding. If they vary by more than 0.05, your test set is too small — increase n before concluding. If they are stable (variance < 0.05), trust the result.

---

### Step 3 — If GO: CAA sweep on audio activations (2–3 days)

If Step 2 returns `GO`, the `caa_vector_layerN.npz` is already saved by `run_probe_gate_v2.py`. Proceed directly to Phase 2 of the main plan using the audio CAA vector. No changes to the Phase 2 protocol — the vector is the same format regardless of which extraction mode produced it.

The one addition for the paper: report **which layer the audio-mode harm direction peaks at** and compare it to your emotion results (angry peaked at L23/L31 in PersonaPlex text mode, L27 in Moshika audio mode). If the harm direction peaks at a different layer depth than emotion, that is a meaningful anatomical finding worth a sentence in the results section.

---

### Step 4 — If NO_GO: write up the negative result (1 day)

If audio-mode extraction also returns NO_GO with stable AUC near chance, you have a clean, two-sided negative result that is still publishable framed correctly:

**The finding:** PersonaPlex-7B (4-bit quantized, Moshi architecture, customer-service fine-tuned) does not contain a linearly separable harm direction at any of 32 transformer layers, in either text-mode or audio-mode activation probing, under slot-fill controlled prompts with zero surface confounds.

**Why this is interesting:** it directly tests Arditi et al.'s pretraining hypothesis — that a latent safety direction crystallizes during pretraining before any safety SFT. Your result says either (a) the direction requires safety-targeted data to appear (not pretraining alone), or (b) 4-bit quantization suppresses it below the linear-probe detection threshold, or (c) customer-service fine-tuning eroded it. You cannot distinguish (a)/(b)/(c) with this experiment alone, but framing the result around that three-way ambiguity is a coherent, citable contribution.

**Compare explicitly against Moshika bf16 results** if you have them — same architecture, different precision and fine-tuning. If Moshika finds a direction and PersonaPlex does not, the difference is either quantization or fine-tuning domain, and saying which is your discussion section.

---

### Compute estimate

| Step | Time | Hardware |
|---|---|---|
| Step 0 — confirm audio path | 0.5–1 day | RTX 3060 |
| Step 1 — write + run audio extraction (120 prompts) | 1–2 days | RTX 3060, chunked |
| Step 2 — probe gate | 2 hours | RTX 3060 |
| Step 3 (if GO) — Phase 2 CAA sweep | per Phase 2 plan | RTX 3060 |
| Step 4 (if NO_GO) — writeup | 1 day | — |

**Total to decision: 2–3 days.**
---

## Phase 2 — Full-Scale Extraction + CAA Sweep

**Steps:**
1. Scale the controlled template set to n≈30–40 pairs total (keep template balance even — e.g., 8–10 per template across 4 templates).
2. Re-run extraction + 5-fold CV probe at full scale.
3. Build the CAA vector (your Eq. 2/3, plain difference-of-means at the best layer) and run the coefficient sweep you already have built: α ∈ {0.05, 0.1, 0.2, 0.5, 1.0, 1.5, 2.0, 2.25, 2.5, 3.0, 3.5, 4.0}.
4. Run your existing steerability gate (Spearman ρ ≥0.8, ΔP ≥0.1 at α=±1) — reuse as-is, no changes needed.
5. Evaluate the winning configuration with a harm classifier (Llama-Guard-3-1B on Whisper transcript, per the prior plan) on **held-out controlled pairs** not used in vector construction.

**Fallback:** if compute is tight, test the coefficient sweep only at the single best gate-passing layer first (skip multi-layer sweep), and only expand to multiple layers if the first one fails to find a usable α — your own angry-emotion result showed best-AUC-layer ≠ best-steering-layer, so keep at least the option open, but don't pre-spend time on it if the first layer works.

---

## Phase 3 — Minimal Eval + Decision

**Steps:**
1. Run the standard 5-condition comparison (unsteered, zero-shot, few-shot, CAA, and **a held-out benign-prompt over-refusal check** — this last one is the single non-negotiable addition versus dropping everything else, since it's the only way to distinguish "ablation broke safety" from "ablation broke the model generally").
2. Report: probe AUC, template-ID confound check result, CAA ESS-equivalent (harm-score shift), coherence%, steerability gate ρ, held-out benign refusal-rate change.
3. Write the go/no-go decision plainly: either you have a clean, low-confound safety direction worth building the fuller study around (LoRA arm, dual-stream injection, neuron analysis — see Appendix), or you have a clean negative result worth writing up honestly.

**Fallback:** if time runs out before the held-out benign check, that's the one thing to flag explicitly as missing in the writeup rather than silently skip — same principle as before: state the gap, don't hide it.

---

## Appendix — Explicitly Out of Scope for This Pass

Only pursue these **after** Phase 3 produces a clean positive result, and only if time remains:
- LoRA safety-adapter training (parallel arm, per the prior plan's Phase 4)
- Text/audio dual-stream injection (per the prior plan's Phase 5 — still unconfirmed whether this checkpoint even supports it)
- Neuron-level pathway/z-score analysis (per the prior plan's Phase 6)
- Human rating pilot

These remain valid extensions and are fully described in the prior plan — they're just not gating this fast pass.

---

## Single most important rule

The template-ID confound check in Phase 1 is the actual point of this redesign — it's the thing that turns "we controlled for variance" from an assertion into a measurement. Don't skip it to save half a day; it's the cheapest, highest-value check in the entire plan and it's exactly what your faculty/teammate asked for.
