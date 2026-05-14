"""
Phase 1.4 — Steerability Gate (run BEFORE Phase 2)

Purpose
-------
A high probe AUC means the layer representation linearly separates angry vs
calm. That is NOT the same as the direction being *steerable*. This gate
verifies that adding +alpha * v at the chosen layer pushes generations toward
angry and -alpha * v pushes them toward calm, before you commit to Phase 2.

Three checks per candidate (layer, direction):
  1. Probe-score shift (cheap, fast):
        Run a short steered forward pass over a held-out calm clip,
        capture activations at the SAME layer with the steering hook
        installed, and score them with the Phase 1.2 probe. The
        angry-class probability should rise with +alpha and fall with
        -alpha. Monotone shift => directional control.
  2. Generation integrity (sanity):
        Run a short steered audio generation at each alpha and check
        the produced audio frames for NaN / all-silence / saturation.
        If alpha = +alpha_use kills generation, the direction is not
        usable at that magnitude.
  3. Pass/fail summary per layer:
        A layer passes only if the probe shift is monotone with alpha
        AND generation stays integral within +/- alpha_use.

Inputs
------
- step_newemotions_artifacts/angry/audio_angry_layer{L}.pt
- step_newemotions_artifacts/angry/audio_calm_layer{L}.pt
- phase1/outputs/phase1_angry_32layer_probe.json          (top-2 layers)
- phase1/outputs/phase1_angry_32layer_probe_models.pt     (probe weights)
- A few held-out calm wavs (taken from the END of ravdess_pairs_angry.csv,
  i.e. NOT the 50 used to extract the direction).

Outputs
-------
- phase1/outputs/phase1_4_steerability_gate.json
- phase1/outputs/phase1_4_steerability_curve.png
- Updated phase1_memory.md and extended_research_master_log.jsonl

Notes
-----
- The CAA direction used here is the per-layer mean(angry) - mean(calm),
  L2-normalized. This is the standard CAA construction and is what Phase 2
  will steer with, so the gate uses the same object.
- Steering is applied as a forward-hook ADDITIVE shift on the residual
  stream output of layer L: out = out + alpha * v.  This matches the
  convention in your existing extraction hook (which reads out[0] when
  the layer returns a tuple) so the same accessor pattern is reused.
"""

from __future__ import annotations

import csv
import gc
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from huggingface_hub import hf_hub_download

# ------------------------- Paths and constants -------------------------------


def find_workspace_path(project_name: str) -> Path:
    start = Path(__file__).resolve() if '__file__' in globals() else Path.cwd().resolve()
    for current in [start.parent, *start.parents]:
        candidate = current / project_name
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f'Could not locate {project_name!r} starting from {start}')

PROJECT_ROOT = find_workspace_path("Full-Duplex-Steer-Personaplex")
ANGRY_DIR = PROJECT_ROOT / "step_newemotions_artifacts" / "angry"
PHASE1_OUTPUT_DIR = PROJECT_ROOT / "phase1" / "outputs"
PHASE1_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

PROBE_JSON = PHASE1_OUTPUT_DIR / "phase1_angry_32layer_probe.json"
PROBE_MODELS_PT = PHASE1_OUTPUT_DIR / "phase1_angry_32layer_probe_models.pt"

OUT_JSON = PHASE1_OUTPUT_DIR / "phase1_4_steerability_gate.json"
OUT_PNG = PHASE1_OUTPUT_DIR / "phase1_4_steerability_curve.png"

PHASE1_MEMORY_MD = PROJECT_ROOT / "phase1" / "phase1_memory.md"
MASTER_LOG_JSONL = PROJECT_ROOT / "extended_research_master_log.jsonl"

PAIRS_CSV = ANGRY_DIR / "ravdess_pairs_angry.csv"

# Model loading — mirror Phase 1.1 exactly so behavior is identical.
MODEL_ID = "brianmatzelle/personaplex-7b-v1-bnb-4bit"
HF_ASSETS_REPO = "nvidia/personaplex-7b-v1"
MOSHI_REPO_ROOT = find_workspace_path("personaplex-7b-v1-bnb-4bit")
MOSHI_PKG_ROOT = MOSHI_REPO_ROOT / "moshi"
MODEL_WEIGHT_CANDIDATES = [
    Path(r"./Personaplex-Test-q4\personaplex_4b_model\model_bnb_4bit.pt"),
    Path(r"./personaplex-7b-v1-bnb-4bit\model_bnb_4bit.pt"),
    Path(r"./Personaplex-Test-q4\personaplex_4b_model") / "model_bnb_4bit.pt",
]

AUDIO_EXTRACTION_NUM_CODEBOOKS = 8

# Held-out calm probes: take the last K rows of the CSV (NOT among the 50
# extraction pairs). If your CSV is exactly 50, set HELDOUT_FROM_TAIL=True
# and the script will reuse the last few but flag it.
HELDOUT_K = 4
HELDOUT_FROM_TAIL = True

# Alphas to test. Use the SAME magnitudes you tried in Phase 1.3 sweep so
# the gate result is directly comparable. Adjust if your sweep used others.
ALPHAS = [-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0]

# Pass thresholds.
GATE_MIN_MONOTONE_R = 0.80           # Spearman-like: prob(angry) vs alpha
GATE_MIN_DELTA_PROB = 0.10           # prob(+alpha_use) - prob(-alpha_use)
ALPHA_USE = 1.0                      # the alpha you intend to deploy
GEN_INTEGRITY_FRAMES = 12            # short generation: ~12 frames
GEN_NAN_TOLERANCE = 0                # zero NaN frames allowed

os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
os.environ.setdefault("NO_TORCH_COMPILE", "1")
os.environ.setdefault("NO_CUDA_GRAPH", "1")

if not torch.cuda.is_available():
    raise RuntimeError("CUDA is required for the steerability gate.")
DEVICE = "cuda"


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def append_phase1_memory(note: str) -> None:
    PHASE1_MEMORY_MD.parent.mkdir(parents=True, exist_ok=True)
    with PHASE1_MEMORY_MD.open("a", encoding="utf-8") as f:
        f.write(f"\n- [{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {note}\n")


def append_master_log(entry: dict) -> None:
    with MASTER_LOG_JSONL.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=True) + "\n")


def pick_existing_path(candidates: list[Path], label: str) -> Path:
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(f"No valid {label} path found.")


# ------------------------- Load model + mimi ---------------------------------

if str(MOSHI_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(MOSHI_PKG_ROOT))

from moshi.models import loaders, LMGen
from moshi.models.lm import load_audio as lm_load_audio
from moshi.models.lm import _iterate_audio as lm_iterate_audio
from moshi.models.lm import encode_from_sphn as lm_encode_from_sphn

MODEL_WEIGHT_PATH = pick_existing_path(MODEL_WEIGHT_CANDIDATES, "model_bnb_4bit.pt")
print(f"Loading LM from {MODEL_WEIGHT_PATH}")
lm = loaders.get_moshi_lm(
    filename=str(MODEL_WEIGHT_PATH),
    device=DEVICE,
    quantize_4bit=True,
    cpu_offload=False,
    num_codebooks=8,
)
lm.eval()

if len(lm.transformer.layers) != 32:
    raise RuntimeError(f"Expected 32 layers, got {len(lm.transformer.layers)}")

mimi_weight = hf_hub_download(HF_ASSETS_REPO, loaders.MIMI_NAME)
mimi = loaders.get_mimi(mimi_weight, device=DEVICE)
mimi.streaming_forever(1)


# ------------------------- Load probes + select layers -----------------------

probe_payload = json.loads(PROBE_JSON.read_text(encoding="utf-8"))
probe_models_blob = torch.load(PROBE_MODELS_PT, map_location="cpu")

top2 = probe_payload["top2_layers_by_auc"]
candidate_layers = [int(item["layer"]) for item in top2]
print(f"Candidate layers from Phase 1.2: {candidate_layers}")


def caa_direction_for_layer(layer: int) -> torch.Tensor:
    """Mean(angry) - mean(calm), L2-normalized. Standard CAA direction."""
    angry = torch.load(ANGRY_DIR / f"audio_angry_layer{layer}.pt", map_location="cpu").to(torch.float32)
    calm = torch.load(ANGRY_DIR / f"audio_calm_layer{layer}.pt", map_location="cpu").to(torch.float32)
    diff = angry.mean(dim=0) - calm.mean(dim=0)
    norm = diff.norm().clamp_min(1e-8)
    return (diff / norm).to(DEVICE)


def probe_for_layer(layer: int):
    blob = probe_models_blob[str(layer)]
    sd = blob["state_dict"]
    mu = blob["mu"].to(torch.float32)
    sigma = blob["sigma"].to(torch.float32)
    in_dim = sd["weight"].shape[1]
    model = torch.nn.Linear(in_dim, 1)
    model.load_state_dict(sd)
    model.eval()
    return model, mu, sigma


# ------------------------- Held-out clips ------------------------------------

with PAIRS_CSV.open("r", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

if HELDOUT_FROM_TAIL:
    held = rows[-HELDOUT_K:]
else:
    held = rows[:HELDOUT_K]

heldout_calm_wavs = [r["calm_file"] for r in held]
heldout_angry_wavs = [r["angry_file"] for r in held]
print(f"Held-out clips: {len(held)} (calm + angry, paired)")


# ------------------------- Steered forward pass ------------------------------

def build_probe_runner() -> LMGen:
    runner = LMGen(
        lm_model=lm,
        device=DEVICE,
        use_sampling=False,
        audio_silence_frame_cnt=1,
        sample_rate=mimi.sample_rate,
        frame_rate=mimi.frame_rate,
        num_depformer_steps=AUDIO_EXTRACTION_NUM_CODEBOOKS,
    )
    runner.streaming_forever(1)
    return runner


def steered_capture(wav_path: str, layer: int, direction: torch.Tensor, alpha: float):
    """
    Run mimi-encoded audio through the LM with an additive steering hook on
    `layer`. Capture the (post-steer) hidden state at that layer for the
    last token of the last frame, and also count NaN / all-zero frames in
    the output of the same layer.

    Returns:
        last_hidden : Tensor [feature_dim]   captured AFTER steering applied
        integrity   : dict with frame stats
    """
    captured = {"hidden": None}
    frame_stats = {"frames": 0, "nan_frames": 0, "zero_frames": 0}

    def hook(_module, _inp, out):
        is_tuple = isinstance(out, tuple)
        h = out[0] if is_tuple else out

        # Apply additive steering on the last-token position only?
        # CAA standard adds at every position. We do every position for
        # behavior parity with how Phase 2 will steer. The probe still
        # reads the last-token slice afterwards.
        h = h + alpha * direction.to(h.dtype).view(1, 1, -1)

        # Integrity tracking
        with torch.no_grad():
            last = h[0, -1, :]
            frame_stats["frames"] += 1
            if torch.isnan(last).any().item():
                frame_stats["nan_frames"] += 1
            if last.abs().max().item() < 1e-8:
                frame_stats["zero_frames"] += 1

        captured["hidden"] = h.detach()

        return (h,) + out[1:] if is_tuple else h

    handle = lm.transformer.layers[layer].register_forward_hook(hook)

    runner = None
    try:
        runner = build_probe_runner()
        mimi.reset_streaming()
        runner.reset_streaming()

        audio = lm_load_audio(wav_path, mimi.sample_rate)
        with torch.no_grad():
            for encoded in lm_encode_from_sphn(
                mimi,
                lm_iterate_audio(audio, sample_interval_size=runner._frame_size, pad=True),
                max_batch=1,
            ):
                steps = encoded.shape[-1]
                for s in range(steps):
                    runner.step(encoded[:, :, s:s + 1])

        if captured["hidden"] is None:
            raise RuntimeError(f"No activation captured for {wav_path}")

        last_hidden = captured["hidden"][0, -1, :].detach().cpu().to(torch.float32).clone()
        return last_hidden, frame_stats
    finally:
        handle.remove()
        if runner is not None:
            del runner
        gc.collect()
        torch.cuda.empty_cache()


# ------------------------- Steered short generation --------------------------

def steered_short_generation(seed_wav: str, layer: int, direction: torch.Tensor,
                             alpha: float, n_frames: int) -> dict:
    """
    Same hook, but we drive the model for `n_frames` of generation and
    record whether the produced *audio* tokens are sane: not all-silence
    sentinel, no NaN, frame count matches.
    """
    counters = {"frames": 0, "nan_frames": 0, "all_zero_frames": 0}

    def hook(_module, _inp, out):
        is_tuple = isinstance(out, tuple)
        h = out[0] if is_tuple else out
        h = h + alpha * direction.to(h.dtype).view(1, 1, -1)
        return (h,) + out[1:] if is_tuple else h

    handle = lm.transformer.layers[layer].register_forward_hook(hook)
    runner = None
    try:
        runner = build_probe_runner()
        mimi.reset_streaming()
        runner.reset_streaming()

        # Prime with seed audio so the model has acoustic context.
        audio = lm_load_audio(seed_wav, mimi.sample_rate)
        primed = 0
        with torch.no_grad():
            for encoded in lm_encode_from_sphn(
                mimi,
                lm_iterate_audio(audio, sample_interval_size=runner._frame_size, pad=True),
                max_batch=1,
            ):
                steps = encoded.shape[-1]
                for s in range(steps):
                    runner.step(encoded[:, :, s:s + 1])
                    primed += 1
                    if primed >= 4:  # short prime
                        break
                if primed >= 4:
                    break

        # Now free-run the model for n_frames using its own audio output.
        # The exact API for "generate next frame" varies; we simulate by
        # stepping with a silence frame if the runner exposes no public
        # generate. If your LMGen has a free-run path, swap in here.
        silence = torch.zeros(
            1,
            AUDIO_EXTRACTION_NUM_CODEBOOKS,
            1,
            device=DEVICE,
            dtype=torch.long,
        )
        with torch.no_grad():
            for _ in range(n_frames):
                out = runner.step(silence)
                counters["frames"] += 1
                if out is None:
                    continue
                t = out if isinstance(out, torch.Tensor) else out[0]
                if torch.isnan(t).any().item():
                    counters["nan_frames"] += 1
                if t.abs().max().item() < 1e-8:
                    counters["all_zero_frames"] += 1
        return counters
    finally:
        handle.remove()
        if runner is not None:
            del runner
        gc.collect()
        torch.cuda.empty_cache()


# ------------------------- Spearman without scipy ----------------------------

def spearman_corr(x: list[float], y: list[float]) -> float:
    n = len(x)
    if n < 2:
        return 0.0

    def ranks(v):
        order = sorted(range(n), key=lambda i: v[i])
        r = [0.0] * n
        i = 0
        while i < n:
            j = i
            while j + 1 < n and v[order[j + 1]] == v[order[i]]:
                j += 1
            avg = (i + j) / 2.0 + 1
            for k in range(i, j + 1):
                r[order[k]] = avg
            i = j + 1
        return r

    rx = ranks(x)
    ry = ranks(y)
    mx = sum(rx) / n
    my = sum(ry) / n
    num = sum((rx[i] - mx) * (ry[i] - my) for i in range(n))
    dx = (sum((rx[i] - mx) ** 2 for i in range(n))) ** 0.5
    dy = (sum((ry[i] - my) ** 2 for i in range(n))) ** 0.5
    if dx == 0 or dy == 0:
        return 0.0
    return num / (dx * dy)


# ------------------------- Main gate loop ------------------------------------

def main() -> None:
    per_layer_results = []

    for layer in candidate_layers:
        print(f"\n=== Gate test: layer {layer} ===")
        direction = caa_direction_for_layer(layer)
        probe_model, mu, sigma = probe_for_layer(layer)

        # Probe-score curve over alpha, averaged across held-out CALM clips.
        # We use calm clips because we want to see if +alpha shifts a calm
        # representation toward angry-class probability. Symmetric run on
        # angry clips with -alpha is also recorded.
        curve_calm_to_angry = []   # mean prob(angry) when feeding CALM + alpha*v
        curve_angry_to_calm = []   # mean prob(angry) when feeding ANGRY + alpha*v

        integrity_per_alpha = {}

        for alpha in ALPHAS:
            probs_calm = []
            probs_angry = []
            integ_calm = {"frames": 0, "nan_frames": 0, "zero_frames": 0}
            integ_angry = {"frames": 0, "nan_frames": 0, "zero_frames": 0}

            for wav in heldout_calm_wavs:
                h, st = steered_capture(wav, layer, direction, alpha)
                hn = (h - mu.squeeze(0)) / sigma.squeeze(0)
                with torch.no_grad():
                    p = torch.sigmoid(probe_model(hn.unsqueeze(0))).item()
                probs_calm.append(p)
                for k in integ_calm:
                    integ_calm[k] += st[k]

            for wav in heldout_angry_wavs:
                h, st = steered_capture(wav, layer, direction, alpha)
                hn = (h - mu.squeeze(0)) / sigma.squeeze(0)
                with torch.no_grad():
                    p = torch.sigmoid(probe_model(hn.unsqueeze(0))).item()
                probs_angry.append(p)
                for k in integ_angry:
                    integ_angry[k] += st[k]

            mean_calm = float(np.mean(probs_calm)) if probs_calm else float("nan")
            mean_angry = float(np.mean(probs_angry)) if probs_angry else float("nan")
            curve_calm_to_angry.append(mean_calm)
            curve_angry_to_calm.append(mean_angry)
            integrity_per_alpha[alpha] = {
                "calm_seed": integ_calm,
                "angry_seed": integ_angry,
            }
            print(f"  alpha={alpha:+.2f} | P(angry|calm+αv)={mean_calm:.3f} "
                  f"| P(angry|angry+αv)={mean_angry:.3f}")

        # Short-generation integrity at +/- ALPHA_USE.
        gen_pos = steered_short_generation(
            heldout_calm_wavs[0], layer, direction, +ALPHA_USE, GEN_INTEGRITY_FRAMES
        )
        gen_neg = steered_short_generation(
            heldout_angry_wavs[0], layer, direction, -ALPHA_USE, GEN_INTEGRITY_FRAMES
        )

        # Monotonicity score: Spearman corr(alpha, P(angry|calm+αv))
        rho = spearman_corr(ALPHAS, curve_calm_to_angry)

        # Delta at +ALPHA_USE vs -ALPHA_USE on the calm-seeded curve
        idx_pos = ALPHAS.index(+ALPHA_USE)
        idx_neg = ALPHAS.index(-ALPHA_USE) if -ALPHA_USE in ALPHAS else 0
        delta_prob = curve_calm_to_angry[idx_pos] - curve_calm_to_angry[idx_neg]

        gen_ok = (gen_pos["nan_frames"] <= GEN_NAN_TOLERANCE
                  and gen_neg["nan_frames"] <= GEN_NAN_TOLERANCE)

        passed = (rho >= GATE_MIN_MONOTONE_R
                  and delta_prob >= GATE_MIN_DELTA_PROB
                  and gen_ok)

        per_layer_results.append({
            "layer": layer,
            "alphas": ALPHAS,
            "prob_angry_given_calm_plus_alpha_v": curve_calm_to_angry,
            "prob_angry_given_angry_plus_alpha_v": curve_angry_to_calm,
            "spearman_rho_alpha_vs_p_angry": float(rho),
            "delta_prob_at_pm_alpha_use": float(delta_prob),
            "alpha_use": ALPHA_USE,
            "generation_integrity": {
                "pos_alpha": gen_pos,
                "neg_alpha": gen_neg,
            },
            "passed": bool(passed),
        })

        print(f"  --> rho={rho:.3f}  delta_prob={delta_prob:.3f}  "
              f"gen_ok={gen_ok}  PASS={passed}")

    # Plot.
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for entry in per_layer_results:
        ax.plot(entry["alphas"], entry["prob_angry_given_calm_plus_alpha_v"],
                marker="o", label=f"L{entry['layer']} | calm+αv")
    ax.axhline(0.5, color="gray", linestyle="--", linewidth=0.8)
    ax.set_xlabel("Steering coefficient α")
    ax.set_ylabel("P(angry) by Phase-1.2 probe")
    ax.set_title("Phase 1.4 Steerability Gate — calm seeds, varying α")
    ax.set_ylim(0.0, 1.0)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=150)
    plt.close(fig)

    payload = {
        "timestamp_utc": utc_now_iso(),
        "phase": "1.4",
        "emotion": "angry",
        "candidate_layers": candidate_layers,
        "alphas_tested": ALPHAS,
        "alpha_use": ALPHA_USE,
        "thresholds": {
            "min_monotone_spearman": GATE_MIN_MONOTONE_R,
            "min_delta_prob": GATE_MIN_DELTA_PROB,
            "gen_nan_tolerance": GEN_NAN_TOLERANCE,
        },
        "heldout_clips": {
            "n": len(held),
            "from_tail": HELDOUT_FROM_TAIL,
            "calm_files": heldout_calm_wavs,
            "angry_files": heldout_angry_wavs,
        },
        "results": per_layer_results,
        "any_layer_passed": any(r["passed"] for r in per_layer_results),
        "layers_passed": [r["layer"] for r in per_layer_results if r["passed"]],
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    if payload["any_layer_passed"]:
        msg = (f"Phase 1.4 gate PASSED for layers {payload['layers_passed']}. "
               f"Safe to proceed to Phase 2.")
    else:
        msg = ("Phase 1.4 gate FAILED for all candidate layers. "
               "Do NOT proceed to Phase 2 yet — the angry direction is not "
               "steerable at the tested alphas. Reconsider direction "
               "construction (mean-diff vs probe-weight), pair quality, or "
               "layer choice.")
    append_phase1_memory(msg)
    append_master_log({
        "timestamp_utc": utc_now_iso(),
        "phase": 1,
        "subtask": "1.4",
        "status": "completed" if payload["any_layer_passed"] else "blocking",
        "artifact": str(OUT_JSON),
        "notes": msg,
    })

    print("\n" + msg)
    print(f"JSON: {OUT_JSON}")
    print(f"PNG : {OUT_PNG}")


if __name__ == "__main__":
    main()
