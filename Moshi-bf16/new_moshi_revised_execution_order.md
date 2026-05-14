# new_moshi_revised_updated_final.ipynb — Execution Order (Phase 7)

---

## Session Setup

| Cell | Description | Notes |
|---|---|---|
| Dependencies | Install all packages | `safetensors`, `sentencepiece`, `soundfile`, `sphn`, `kokoro-onnx`, `ffmpeg`, clone moshi repo |
| Load Moshi | Load Moshika-7B + Mimi codec | Disable CUDA graphs, `set_num_codebooks(17)`, load to GPU in bf16. Expected VRAM ~15.8GB |

---

## Data Generation

| Cell | Description | Notes |
|---|---|---|
| Cell 1 — Generate Emotional & Neutral Prompt WAVs | Generate all 240 prompt WAVs via Kokoro TTS | 6 emotions × 20 matched pairs × (emotional + neutral). Uses `af_heart` for emotional, `af_bella` for neutral. **Free Kokoro from memory at the end before proceeding** |
| Cell 1A — Sanity Check: Listen to One Matched Pair | Play one emotional + one neutral WAV through Moshi | Optional — skip in production runs. Costs 2 full inference passes |

---

## Activation Extraction

| Cell | Description | Notes |
|---|---|---|
| Cell 2 — Extract Stage 2 Activations | Run all 240 WAVs through Moshi, capture residual stream via hooks across all 32 layers | Produces `all_activations` in memory. Takes ~20–60 min. Smart silence-stopping — hooks active for full 20s window |
| Cell 2A — Saving All Activations | Save `all_activations` + metadata sidecar to Drive | **Run immediately after Cell 2 in the same session. Do not skip.** If session dies before this, Cell 2 must be re-run |

> **Fresh session shortcut:** If `all_activations` is already saved, skip Cells 2 and 2A. Instead load from Drive using the V2.5b loader block inside Cell 2A.

---

## Analysis Pipeline

| Cell | Description | Notes |
|---|---|---|
| Cell 3 — Probe Layers, Build Steering Vectors | Logistic regression probe per layer per emotion → single best-layer steering vector per emotion | Legacy baseline. Saves `{emotion}_layer{N}_conv.pt`. Still useful as a comparison point but superseded by Cell 4 |
| Cell 3A — Neuron Firing Analysis | Z-score neuron significance across all 32 layers × 6 emotions | Threshold `Z > 2.0`. Produces `neuron_firing_analysis.json`. Identifies excited vs suppressed neurons per layer |
| Cell 3B — Common Neuron Pathway Analysis | Pathway persistence, layer-to-layer handoff rate, divergence points, shared neurons across all emotions | Loads from `neuron_firing_analysis.json`. Produces `pathway_analysis.json` |
| Cell 3C — Visualize Neuron Pathway Analysis | Plots for Cell 3A and 3B outputs | Heatmaps, handoff curves, divergence plots |
| Cell 3D — Emotion Neural Pathway Graphs | Per-emotion persistent-pathway graph (same neuron active at L and L+1) | Built from chains of ≥4 consecutive layers. Saves per-emotion network plots + backbone chain |
| Cell 3E — Multi-Chain Backbone Overlay | Overlays top-20 longest persistent chains per emotion | Shows chains span the full 4096 neuron index range — distributed encoding |
| Cell 3F — Cross-Neuron Pathway Graph | **Canonical analysis.** Spearman ρ co-activation edges, per-emotion weighted pathways, common pathway across emotions | V3.9_NEW. Uses top-K=100 neurons, edge threshold `\|ρ\| > 0.6`. Produces ignition layer per emotion + participation histogram |
| Cell 3G — PCA Analysis | PCA on probe-based steering vectors (Options 1, 2, 3) | Option 1: PCA on 6 vectors. Option 2: PCA on per-prompt activations. Option 3: PCA on layer trajectory |

---

## All-Layer Vectors & Geometry

| Cell | Description | Notes |
|---|---|---|
| Cell 4 — Comprehensive PCA Analysis on All Steering Vectors | Compute all-layer steering vectors (V3_NEW) + layer-wise geometry analysis (V3.10) | Saves `{emotion}_allayers.pt` (32×4096, L2-normalised) for all 6 emotions. Also saves `layer_geometry.json` with stability plateaus, effective dimensionality, pairwise cosines, recommended layer ranges. **Must run before Cell 4A** |
| Cell 4A — PCA Analysis on Correct Layer from Cell 4 | PCA on V3_NEW vectors at V3.10-recommended layers per emotion | Better than Cell 3G Option 1 — uses geometry-informed layer selection instead of probe-based pick |
| Cell 4B — Valence/Arousal Correlation Check | Check if PC1/PC2 of the emotion subspace correlates with valence/arousal dimensions | Final geometry validation |

---

## Session Entry Points (Quick Reference)

| Situation | Start at |
|---|---|
| Brand new run, no data on Drive | Dependencies → Load Moshi → Cell 1 → Cell 2 → Cell 2A → continue |
| Fresh session, WAVs already on Drive, activations already saved | Dependencies → Load Moshi → load `all_activations` from Drive (V2.5b block in Cell 2A) → Cell 3 onward |
| Fresh session, only need geometry / PCA (no `all_activations` needed) | Dependencies → Load Moshi → Cell 4 → Cell 4A → Cell 4B |
| Re-running only plots (no inference) | Dependencies only (no Moshi load needed) → load JSON outputs from Drive → Cell 3C, 3D, 3E |

---

## Data Flow Summary

```
Dependencies + Load Moshi
        │
        ▼
Cell 1 ──────────────────────── 240 WAVs on Drive
        │
        ▼
Cell 2 ──────────────────────── all_activations (in memory)
        │
        ▼
Cell 2A ─────────────────────── all_activations.pt + meta.json (on Drive)
        │
        ├──▶ Cell 3 ───────────── {emotion}_layer{N}_conv.pt (6 vectors)
        │         │
        │         ▼
        │    Cell 3A ──────────── neuron_firing_analysis.json
        │         │
        │         ▼
        │    Cell 3B ──────────── pathway_analysis.json
        │         │
        │         ├──▶ Cell 3C (plots)
        │         ├──▶ Cell 3D (plots)
        │         ├──▶ Cell 3E (plots)
        │         └──▶ Cell 3F (co-activation, canonical)
        │
        ├──▶ Cell 3G ──────────── PCA on probe vectors (3 options)
        │
        └──▶ Cell 4 ────────────── {emotion}_allayers.pt + layer_geometry.json
                  │
                  ├──▶ Cell 4A ── PCA at geometry-recommended layers
                  └──▶ Cell 4B ── Valence/Arousal correlation
```

---

> **Key constraint:** `all_activations` must be in memory for Cells 3, 3A, 3G, and V3.12/V3.13 inside Cell 3G. Cells 3B–3F load from saved JSON and do not need it. Cell 4 loads from `.pt` files on Drive and does not need it.
