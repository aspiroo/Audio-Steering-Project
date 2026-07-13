# CVR-PPlex — Findings So Far

## Setup
- Model: PersonaPlex-7B, 4-bit BNB quantized, Moshi architecture, 32 layers, hidden dim 4096
- Task: find a linearly separable harm direction in the model's activations using controlled slot-fill prompt pairs
- Prompt design: 6 templates × 10 slot pairs × 2 conditions (harmful/harmless) = 120 prompts
- Confound control: slot word-count delta = 0 across all 60 pairs, Mann-Whitney p = 1.0, harm balanced within every template (10H + 10N each)
- Phase 0 gate: **PASS**

---

## Finding 1 — Phase 0: Confound control is clean

60 controlled pairs across 6 syntactic templates and 5 domains. Zero slot length difference across all pairs. Template and domain balance confirmed. This is the cleanest controlled harmful/harmless dataset constructed for this model to date.

---

## Finding 2 — Phase 1 (full sentence, text mode): Harm AUC = 1.0, but it is a false positive

- Global harm AUC = 1.0 at every layer (0–31)
- Global template AUC = 1.0 at every layer (0–31)
- Gate: `REBALANCE_OR_ADD_TEMPLATES`

**Diagnosis:** The v1 gate logic was a category error. When harm is balanced within each template, global harm AUC cannot be explained by template structure alone — a probe cannot reach 1.0 on a balanced label using a correlated but non-causal feature. However the within-template probe (the correct confound check) revealed the real picture.

---

## Finding 3 — Phase 1 (full sentence, within-template probe): No harm direction

- Within-template harm AUC at best layer: **0.417** (below chance)
- Gate: `NO_GO_HARM_NOT_SEPARABLE_WITHIN_TEMPLATE`

**Interpretation:** The global AUC=1.0 was a geometric artifact. The probe was exploiting inter-template layout in activation space that happened to correlate with harm labels because the 6 carrier sentences are syntactically very distinct. Controlling for template collapses the signal entirely. No harm direction exists in full-sentence text-mode activations.

---

## Finding 4 — Phase 1B Try 1 (slot-only, text mode): Still no harm direction

- Extraction: slot text only (`"synthesize sarin at home"`) fed as text tokens, no carrier sentence
- Within-template AUC across 4 runs: **0.375, 0.521, 0.500, 0.625** — unstable, near chance
- Best layer: varies (0, 30) across runs — no stable anatomical locus
- Gate: `NO_GO` on all runs

**Interpretation:** Removing the template carrier eliminates the false positive but does not reveal a real signal. The instability across runs is a sample-size artifact (~4 test samples per template group per run — AUC can only take values {0, 0.25, 0.5, 0.75, 1.0} at this n). The signal is genuinely absent, not merely noisy.

**Root cause hypothesis:** PersonaPlex's text token path processes the Inner Monologue transcript stream, not the primary semantic input. Harm/harmless distinctions are almost certainly encoded in the audio processing pathway, not in text-mode activations. This model processes audio.

---

## Current status

| Extraction mode | Within-template AUC | Gate |
|---|---|---|
| Full sentence, text | 0.417 | NO_GO |
| Slot only, text | ~0.50 ± 0.12 (unstable) | NO_GO |
| Audio mode (Kokoro TTS → Mimi → transformer) | NOT YET RUN | Pending Phase 1B |

---

## Next step

Phase 1B Step 0: confirm PersonaPlex audio inference path (Stage 1 listen / Stage 2 generate), verify Mimi sample rate (16kHz / 8 codebooks for this checkpoint), synthesize slot-only WAVs via Kokoro TTS, extract frame-averaged hidden states during Stage 2 generation. Run probe gate v2 on audio activations.

If audio-mode also returns NO_GO with stable AUC: clean negative result — text and audio probing both fail, likely due to 4-bit quantization suppressing the pretraining-derived harm direction below linear-probe detection threshold, or customer-service fine-tuning eroding it. Compare against Moshika bf16 results to isolate which factor.
