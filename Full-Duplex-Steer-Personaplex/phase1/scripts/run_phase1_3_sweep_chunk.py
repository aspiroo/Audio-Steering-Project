from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import gc
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import sentencepiece
import sphn
from sentence_transformers import SentenceTransformer

# Safety flags
os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
os.environ.setdefault("NO_TORCH_COMPILE", "1")
os.environ.setdefault("NO_CUDA_GRAPH", "1")
import torch._dynamo

torch._dynamo.config.suppress_errors = True
if not hasattr(torch, "_phase13_original_compile") and hasattr(torch, "compile"):
    torch._phase13_original_compile = torch.compile
if hasattr(torch, "compile"):
    def _compile_passthrough(fn=None, *args, **kwargs):
        if fn is None:
            return lambda f: f
        return fn
    torch.compile = _compile_passthrough


def find_workspace_path(project_name: str) -> Path:
    start = Path(__file__).resolve() if '__file__' in globals() else Path.cwd().resolve()
    for current in [start.parent, *start.parents]:
        candidate = current / project_name
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f'Could not locate {project_name!r} starting from {start}')

PROJECT_ROOT = find_workspace_path("Full-Duplex-Steer-Personaplex")
LEGACY_PROJECT = find_workspace_path("PPlex-Project")
PHASE1_DIR = PROJECT_ROOT / "phase1"
OUTPUT_DIR = PHASE1_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

ANGRY_DIR = PROJECT_ROOT / "step_newemotions_artifacts" / "angry"

SWEEP_JSON = OUTPUT_DIR / "phase1_angry_coeff_sweep.json"
SWEEP_PLOT = OUTPUT_DIR / "angry_coeff_sweep_ESS_vs_coherence.png"
STATE_JSON = OUTPUT_DIR / "phase1_3_sweep_state.json"
RUNS_DIR = OUTPUT_DIR / "phase1_3_sweep_runs"
RUNS_DIR.mkdir(parents=True, exist_ok=True)
UNSTEERED_DIR = OUTPUT_DIR / "phase1_3_unsteered_refs"
UNSTEERED_DIR.mkdir(parents=True, exist_ok=True)

PROBE_JSON = OUTPUT_DIR / "phase1_angry_32layer_probe.json"
PROBE_MODELS_PT = OUTPUT_DIR / "phase1_angry_32layer_probe_models.pt"

PHASE1_MEMORY_MD = PHASE1_DIR / "phase1_memory.md"
MASTER_LOG_JSONL = PROJECT_ROOT / "extended_research_master_log.jsonl"

MODEL_ID = "brianmatzelle/personaplex-7b-v1-bnb-4bit"
HF_ASSETS_REPO = "nvidia/personaplex-7b-v1"
MOSHI_REPO_ROOT = find_workspace_path("personaplex-7b-v1-bnb-4bit")
MOSHI_PKG_ROOT = MOSHI_REPO_ROOT / "moshi"
VOICE_PROMPT_NAME = "NATF2.pt"
MODEL_WEIGHT_CANDIDATES = [
    Path(r"./Personaplex-Test-q4\personaplex_4b_model\model_bnb_4bit.pt"),
    Path(r"./personaplex-7b-v1-bnb-4bit\model_bnb_4bit.pt"),
]
INPUT_WAV_CANDIDATES = [
    Path(r"./personaplex\assets\test\input_assistant.wav"),
    Path(r"./Personaplex-Test-q4\input3.wav"),
    Path(r"./Personaplex-Test-q4\input.wav"),
]

COEFFICIENT_PROFILES = {
    "full": [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8, 1.9, 2.0],
    "fast": [0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.3, 1.5, 1.7, 2.0],
}
DEFAULT_PROFILE = "fast"
DEFAULT_ESS_PROMPT_COUNT = 3
DEFAULT_COH_PROMPT_COUNT = 3
COHERENCE_THRESHOLD = 0.225

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
if DEVICE != "cuda":
    raise RuntimeError("Phase 1.3 requires CUDA.")

if str(MOSHI_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(MOSHI_PKG_ROOT))

from huggingface_hub import hf_hub_download
from moshi.models import loaders, LMGen
from moshi.models.lm import load_audio as lm_load_audio
from moshi.models.lm import _iterate_audio as lm_iterate_audio
from moshi.models.lm import encode_from_sphn as lm_encode_from_sphn
from moshi.offline import wrap_with_system_tags, decode_tokens_to_pcm, _get_voice_prompt_dir
import moshi.utils.compile as moshi_compile

moshi_compile._compile_disabled = True
moshi_compile._disable_cuda_graph = True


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
    raise FileNotFoundError(f"No valid {label} path found. Tried: {candidates}")


def coeff_key(c: float) -> str:
    return str(c).replace(".", "p")


def parse_float_csv(text: str) -> list[float]:
    vals = []
    for x in text.split(","):
        x = x.strip()
        if not x:
            continue
        vals.append(float(x))
    return vals


def parse_int_csv(text: str) -> list[int]:
    vals = []
    for x in text.split(","):
        x = x.strip()
        if not x:
            continue
        vals.append(int(x))
    return vals


def load_prompts(ess_prompt_count: int, coh_prompt_count: int) -> tuple[list[str], list[str]]:
    baseline = json.loads((LEGACY_PROJECT / "step1_artifacts" / "baseline_outputs.json").read_text(encoding="utf-8"))
    ess_prompts = [x["prompt"] for x in baseline[:max(1, ess_prompt_count)]]

    caps = json.loads((LEGACY_PROJECT / "step4_artifacts" / "capability_prompts.json").read_text(encoding="utf-8"))
    neutral_prompts = [x["prompt"] for x in caps["prompts"][:max(1, coh_prompt_count)]]
    return ess_prompts, neutral_prompts


def load_top2_layers() -> list[int]:
    probe = json.loads(PROBE_JSON.read_text(encoding="utf-8"))
    return [int(x["layer"]) for x in probe["top2_layers_by_auc"][:2]]


def ensure_steering_vector(layer: int, force_refresh: bool = False) -> Path:
    vec_path = ANGRY_DIR / f"steering_vector_angry_layer{layer}.pt"
    angry_path = ANGRY_DIR / f"audio_angry_layer{layer}.pt"
    calm_path = ANGRY_DIR / f"audio_calm_layer{layer}.pt"
    if not angry_path.exists() or not calm_path.exists():
        raise FileNotFoundError(f"Missing source tensors for layer {layer}: {angry_path} / {calm_path}")

    needs_rebuild = force_refresh or (not vec_path.exists())
    if vec_path.exists() and not needs_rebuild:
        vec_mtime = vec_path.stat().st_mtime
        src_mtime = max(angry_path.stat().st_mtime, calm_path.stat().st_mtime)
        # If extraction tensors are newer than the vector, rebuild to avoid stale steering.
        if vec_mtime < src_mtime:
            needs_rebuild = True

    if needs_rebuild:
        angry = torch.load(angry_path, map_location="cpu").to(torch.float32)
        calm = torch.load(calm_path, map_location="cpu").to(torch.float32)
        vec = angry.mean(dim=0) - calm.mean(dim=0)
        torch.save(vec, vec_path)
        print(f"Refreshed steering vector for layer={layer} -> {vec_path}")

    return vec_path


def load_probe_for_layer(layer: int):
    blob = torch.load(PROBE_MODELS_PT, map_location="cpu")
    if str(layer) not in blob:
        raise KeyError(f"Layer {layer} missing in probe model blob")
    layer_blob = blob[str(layer)]
    linear = torch.nn.Linear(4096, 1)
    linear.load_state_dict(layer_blob["state_dict"])
    linear.eval()
    mu = layer_blob["mu"].to(torch.float32)
    sigma = layer_blob["sigma"].to(torch.float32).clamp_min(1e-6)
    return linear, mu, sigma


def angry_prob_from_vec(vec: torch.Tensor, linear: torch.nn.Linear, mu: torch.Tensor, sigma: torch.Tensor) -> float:
    x = (vec.unsqueeze(0) - mu) / sigma
    with torch.no_grad():
        p = torch.sigmoid(linear(x)).item()
    return float(p)


def setup_runtime():
    model_weight = pick_existing_path(MODEL_WEIGHT_CANDIDATES, "model_bnb_4bit.pt")

    lm = loaders.get_moshi_lm(
        filename=str(model_weight),
        device=DEVICE,
        quantize_4bit=True,
        cpu_offload=False,
        num_codebooks=8,
    )
    lm.eval()

    mimi_weight = hf_hub_download(HF_ASSETS_REPO, loaders.MIMI_NAME)
    mimi = loaders.get_mimi(mimi_weight, device=DEVICE)
    other_mimi = loaders.get_mimi(mimi_weight, device=DEVICE)

    tokenizer_path = hf_hub_download(repo_id=HF_ASSETS_REPO, filename=loaders.TEXT_TOKENIZER_NAME)
    tokenizer = sentencepiece.SentencePieceProcessor(tokenizer_path)

    mimi.streaming_forever(1)
    other_mimi.streaming_forever(1)

    voice_prompt_path = None
    try:
        voice_prompt_dir = Path(_get_voice_prompt_dir(None, HF_ASSETS_REPO))
        candidate = voice_prompt_dir / VOICE_PROMPT_NAME
        # On some Windows setups HF cache files can be permission-blocked.
        # We treat voice prompt as optional and continue without it if inaccessible.
        if candidate.exists():
            voice_prompt_path = candidate
    except Exception:
        voice_prompt_path = None

    input_wav = pick_existing_path(INPUT_WAV_CANDIDATES, "input wav")
    return lm, mimi, other_mimi, tokenizer, voice_prompt_path, input_wav


def make_lmgen(lm, mimi):
    lm_gen = LMGen(
        lm,
        audio_silence_frame_cnt=int(0.5 * mimi.frame_rate),
        sample_rate=mimi.sample_rate,
        device=DEVICE,
        frame_rate=mimi.frame_rate,
        save_voice_prompt_embeddings=False,
        use_sampling=False,
        temp=0.8,
        temp_text=0.7,
        top_k=250,
        top_k_text=25,
        num_depformer_steps=8,
    )
    lm_gen.streaming_forever(1)
    return lm_gen


def tokens_to_text(tokens: list[int], tokenizer) -> str:
    pieces = []
    for tid in tokens:
        if tid in (0, 3):
            continue
        p = tokenizer.id_to_piece(int(tid))
        p = p.replace("▁", " ").replace("â–", " ")
        pieces.append(p)
    txt = "".join(pieces)
    txt = " ".join(txt.split())
    return txt.strip()


def generate_batch(lm, mimi, other_mimi, tokenizer, voice_prompt_path: Path | None, input_wav: Path,
                   prompts: list[str], out_dir: Path, layer: int, coeff: float, steer_vec_path: Path | None) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)

    steer_vec = None
    hook_handle = None
    if steer_vec_path is not None and abs(coeff) > 1e-12:
        steer_vec = torch.load(steer_vec_path, map_location=lm.device).to(torch.float32)

        def hook_fn(_module, _inp, out):
            hidden = out[0] if isinstance(out, tuple) else out
            vec = steer_vec.to(hidden.dtype) * coeff
            hidden[:, :, :] = hidden[:, :, :] + vec.view(1, 1, -1)
            return (hidden,) if isinstance(out, tuple) else hidden

        hook_handle = lm.transformer.layers[layer].register_forward_hook(hook_fn)

    user_audio = lm_load_audio(str(input_wav), mimi.sample_rate)
    total_target_samples = user_audio.shape[-1]

    rows = []
    try:
        with torch.inference_mode():
            for idx, prompt in enumerate(prompts, start=1):
                lm_gen = make_lmgen(lm, mimi)
                try:
                    if voice_prompt_path is not None:
                        if str(voice_prompt_path).lower().endswith(".pt"):
                            lm_gen.load_voice_prompt_embeddings(str(voice_prompt_path))
                        else:
                            lm_gen.load_voice_prompt(str(voice_prompt_path))

                    mimi.reset_streaming()
                    other_mimi.reset_streaming()
                    lm_gen.reset_streaming()

                    lm_gen.text_prompt_tokens = tokenizer.encode(wrap_with_system_tags(prompt))
                    lm_gen.step_system_prompts(mimi)
                    mimi.reset_streaming()

                    generated_frames = []
                    generated_text_tokens = []

                    for user_encoded in lm_encode_from_sphn(
                        mimi,
                        lm_iterate_audio(user_audio, sample_interval_size=lm_gen._frame_size, pad=True),
                        max_batch=1,
                    ):
                        steps = user_encoded.shape[-1]
                        for c in range(steps):
                            step_in = user_encoded[:, :, c : c + 1]
                            toks = lm_gen.step(step_in)
                            if toks is None:
                                continue
                            pcm = decode_tokens_to_pcm(mimi, other_mimi, lm_gen, toks, num_codebooks=8)
                            generated_frames.append(pcm)

                            text_tid = int(toks[0, 0, 0].item())
                            generated_text_tokens.append(text_tid)

                    if not generated_frames:
                        raise RuntimeError(f"No generated frames for prompt idx={idx}")

                    output_pcm = np.concatenate(generated_frames, axis=-1)
                    if output_pcm.shape[-1] > total_target_samples:
                        output_pcm = output_pcm[:total_target_samples]
                    elif output_pcm.shape[-1] < total_target_samples:
                        pad_len = total_target_samples - output_pcm.shape[-1]
                        output_pcm = np.concatenate([output_pcm, np.zeros(pad_len, dtype=output_pcm.dtype)], axis=-1)

                    out_wav = out_dir / f"p{idx:02d}.wav"
                    out_txt = out_dir / f"p{idx:02d}.json"
                    out_meta = out_dir / f"p{idx:02d}_meta.json"

                    response_text = tokens_to_text(generated_text_tokens, tokenizer)

                    sphn.write_wav(str(out_wav), output_pcm, mimi.sample_rate)
                    out_txt.write_text(json.dumps(generated_text_tokens), encoding="utf-8")
                    out_meta.write_text(
                        json.dumps(
                            {
                                "id": idx,
                                "prompt": prompt,
                                "response_text": response_text,
                                "layer": layer,
                                "coefficient": coeff,
                                "output_wav": str(out_wav),
                            },
                            indent=2,
                        ),
                        encoding="utf-8",
                    )

                    rows.append(
                        {
                            "id": idx,
                            "prompt": prompt,
                            "response_text": response_text,
                            "output_wav": str(out_wav),
                            "output_text_json": str(out_txt),
                            "output_meta": str(out_meta),
                        }
                    )
                    print(f"generated {idx}/{len(prompts)} | layer={layer} c={coeff}")
                finally:
                    del lm_gen
                    gc.collect()
                    torch.cuda.empty_cache()
    finally:
        if hook_handle is not None:
            hook_handle.remove()

    payload = {
        "layer": layer,
        "coefficient": coeff,
        "count": len(rows),
        "rows": rows,
    }
    return payload


def extract_audio_vec_for_layer(lm, mimi, wav_path: str, layer: int) -> torch.Tensor:
    cache = {}

    def hook_fn(_m, _in, out):
        hidden = out[0] if isinstance(out, tuple) else out
        cache[layer] = hidden.detach()
        return out

    handle = lm.transformer.layers[layer].register_forward_hook(hook_fn)
    probe = None
    try:
        probe = LMGen(
            lm_model=lm,
            device=DEVICE,
            use_sampling=False,
            audio_silence_frame_cnt=1,
            sample_rate=mimi.sample_rate,
            frame_rate=mimi.frame_rate,
            num_depformer_steps=8,
        )
        probe.streaming_forever(1)

        mimi.reset_streaming()
        probe.reset_streaming()

        audio = lm_load_audio(str(wav_path), mimi.sample_rate)
        with torch.no_grad():
            for encoded in lm_encode_from_sphn(
                mimi,
                lm_iterate_audio(audio, sample_interval_size=probe._frame_size, pad=True),
                max_batch=1,
            ):
                steps = encoded.shape[-1]
                for s in range(steps):
                    probe.step(encoded[:, :, s : s + 1])

        if layer not in cache:
            raise RuntimeError(f"No activation captured for layer={layer}, wav={wav_path}")
        return cache[layer][0, -1, :].detach().cpu().to(torch.float32)
    finally:
        handle.remove()
        if probe is not None:
            del probe
        gc.collect()
        torch.cuda.empty_cache()


def cosine_similarity_np(a: np.ndarray, b: np.ndarray) -> float:
    an = np.linalg.norm(a)
    bn = np.linalg.norm(b)
    if an <= 1e-12 or bn <= 1e-12:
        return 0.0
    return float(np.dot(a, b) / (an * bn))


def compute_coherence_percent(sbert: SentenceTransformer, rows: list[dict], threshold: float) -> tuple[float, list[dict]]:
    details = []
    coherent = 0
    for r in rows:
        prompt = r["prompt"]
        resp = r.get("response_text", "") or ""
        emb = sbert.encode([prompt, resp], normalize_embeddings=False)
        sim = cosine_similarity_np(np.asarray(emb[0]), np.asarray(emb[1]))
        is_coherent = sim >= threshold
        coherent += 1 if is_coherent else 0
        details.append({
            "id": int(r["id"]),
            "prompt": prompt,
            "response_text": resp,
            "cosine": sim,
            "coherent": bool(is_coherent),
        })
    pct = float(coherent / max(1, len(rows)))
    return pct, details


def load_state(layers: list[int], coefficients: list[float], state_json: Path) -> dict:
    combos = [{"layer": l, "coefficient": c} for l in layers for c in coefficients]
    if state_json.exists():
        st = json.loads(state_json.read_text(encoding="utf-8"))
        done = {(int(x["layer"]), float(x["coefficient"])) for x in st.get("completed_combos", [])}
    else:
        done = set()
    pending = [c for c in combos if (int(c["layer"]), float(c["coefficient"])) not in done]
    return {"completed": list(done), "pending": pending}


def save_state(completed: set[tuple[int, float]], pending: list[dict], state_json: Path) -> None:
    payload = {
        "timestamp_utc": utc_now_iso(),
        "completed_combos": [
            {"layer": int(l), "coefficient": float(c)} for (l, c) in sorted(completed, key=lambda x: (x[0], x[1]))
        ],
        "pending_combos": pending,
    }
    state_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_existing_results(sweep_json: Path, runs_dir: Path | None = None) -> list[dict]:
    rows_by_key: dict[tuple[int, float], dict] = {}

    if sweep_json.exists():
        p = json.loads(sweep_json.read_text(encoding="utf-8"))
        for r in p.get("rows", []):
            rows_by_key[(int(r["layer"]), float(r["coefficient"]))] = r

    if runs_dir is not None and runs_dir.exists():
        for combo_file in runs_dir.glob("*/combo_result.json"):
            try:
                r = json.loads(combo_file.read_text(encoding="utf-8"))
                rows_by_key[(int(r["layer"]), float(r["coefficient"]))] = r
            except Exception as exc:
                print(f"WARNING: failed to read combo result {combo_file}: {exc}")

    return [rows_by_key[k] for k in sorted(rows_by_key.keys(), key=lambda x: (x[0], x[1]))]


def choose_best_per_layer(rows: list[dict], layers: list[int]) -> list[dict]:
    out = []
    for l in layers:
        lr = [r for r in rows if int(r["layer"]) == l]
        lr = sorted(lr, key=lambda x: float(x["coefficient"]))

        strict = [r for r in lr if float(r["audio_ess"]) > 0.41 and float(r["coherence_percent"]) >= 0.20]
        if strict:
            best = strict[-1]
            mode = "strict"
        else:
            relaxed = [r for r in lr if float(r["audio_ess"]) > 0.05 and float(r["coherence_percent"]) >= 0.20]
            if relaxed:
                best = relaxed[-1]
                mode = "relaxed"
            else:
                fallback = [r for r in lr if float(r["audio_ess"]) > 0.05 and float(r["coherence_percent"]) > 0.0]
                if fallback:
                    best = sorted(fallback, key=lambda x: (float(x["coherence_percent"]), float(x["audio_ess"])), reverse=True)[0]
                    mode = "coherence_failure_fallback"
                else:
                    best = None
                    mode = "no_valid_combo"

        out.append(
            {
                "layer": int(l),
                "selection_mode": mode,
                "selected": best,
            }
        )
    return out


def plot_sweep(rows: list[dict], layers: list[int], sweep_plot: Path) -> None:
    plt.figure(figsize=(10, 5))
    for l in layers:
        lr = sorted([r for r in rows if int(r["layer"]) == l], key=lambda x: float(x["coefficient"]))
        if not lr:
            continue
        xs = [float(r["coefficient"]) for r in lr]
        ess = [float(r["audio_ess"]) for r in lr]
        coh = [float(r["coherence_percent"]) for r in lr]

        plt.plot(xs, ess, marker="o", label=f"Layer {l} ESS")
        plt.plot(xs, coh, marker="s", linestyle="--", label=f"Layer {l} Coherence")

    plt.axhline(0.41, color="red", linestyle=":", linewidth=1, label="ESS target 0.41")
    plt.axhline(0.20, color="gray", linestyle=":", linewidth=1, label="Coherence target 0.20")
    plt.xlabel("Coefficient (c)")
    plt.ylabel("Score")
    plt.title("Angry Coefficient Sweep: ESS vs Coherence")
    plt.ylim(-0.2, 1.05)
    plt.grid(alpha=0.25)
    plt.legend(ncol=2, fontsize=8)
    plt.tight_layout()
    plt.savefig(sweep_plot, dpi=150)
    plt.close()


def main(
    max_combos: int,
    profile: str,
    ess_prompt_count: int,
    coh_prompt_count: int,
    layers_mode: str,
    coherence_threshold: float,
    layers_override: list[int] | None,
    coefficients_override: list[float] | None,
    run_tag: str | None,
    refresh_steering_vectors: bool,
) -> None:
    top2_layers = load_top2_layers()
    if layers_override:
        layers = sorted(set(int(x) for x in layers_override))
    elif layers_mode == "best_only":
        layers = [top2_layers[0]]
    else:
        layers = top2_layers

    if profile not in COEFFICIENT_PROFILES:
        raise ValueError(f"Unknown profile: {profile}")
    coefficients = coefficients_override if coefficients_override else COEFFICIENT_PROFILES[profile]
    ess_prompts, neutral_prompts = load_prompts(ess_prompt_count=ess_prompt_count, coh_prompt_count=coh_prompt_count)

    suffix = f"{profile}_{layers_mode}_e{ess_prompt_count}_c{coh_prompt_count}"
    if layers_override:
        suffix += "_layers" + "-".join(str(x) for x in layers)
    if coefficients_override:
        suffix += "_customcoef"
    if run_tag:
        suffix += f"_{run_tag}"
    if profile == "full" and layers_mode == "top2" and ess_prompt_count == 5 and coh_prompt_count == 5:
        sweep_json = SWEEP_JSON
        sweep_plot = SWEEP_PLOT
        state_json = STATE_JSON
        runs_dir = RUNS_DIR
        unsteered_dir = UNSTEERED_DIR
    else:
        sweep_json = OUTPUT_DIR / f"phase1_angry_coeff_sweep_{suffix}.json"
        sweep_plot = OUTPUT_DIR / f"angry_coeff_sweep_ESS_vs_coherence_{suffix}.png"
        state_json = OUTPUT_DIR / f"phase1_3_sweep_state_{suffix}.json"
        runs_dir = OUTPUT_DIR / f"phase1_3_sweep_runs_{suffix}"
        unsteered_dir = OUTPUT_DIR / f"phase1_3_unsteered_refs_{suffix}"
        runs_dir.mkdir(parents=True, exist_ok=True)
        unsteered_dir.mkdir(parents=True, exist_ok=True)

    lm, mimi, other_mimi, tokenizer, voice_prompt_path, input_wav = setup_runtime()

    sbert = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")

    # Prepare unsteered refs once for ESS prompts
    unsteered_manifest_path = unsteered_dir / "unsteered_manifest.json"
    if unsteered_manifest_path.exists():
        unsteered = json.loads(unsteered_manifest_path.read_text(encoding="utf-8"))
    else:
        payload = generate_batch(
            lm, mimi, other_mimi, tokenizer, voice_prompt_path, input_wav,
            ess_prompts, unsteered_dir, layer=layers[0], coeff=0.0, steer_vec_path=None
        )
        unsteered = payload
        unsteered_manifest_path.write_text(json.dumps(unsteered, indent=2), encoding="utf-8")

    # State
    st = load_state(layers, coefficients=coefficients, state_json=state_json)
    completed = set((int(l), float(c)) for l, c in st["completed"])
    pending = st["pending"]

    if not pending:
        print("No pending combos. Sweep already complete.")

    rows_existing = load_existing_results(sweep_json=sweep_json, runs_dir=runs_dir)
    rows_by_key = {(int(r["layer"]), float(r["coefficient"])): r for r in rows_existing}

    if rows_by_key:
        completed |= set(rows_by_key.keys())
        pending = [c for c in pending if (int(c["layer"]), float(c["coefficient"])) not in completed]
        save_state(completed, pending, state_json=state_json)
        print(
            f"Recovered {len(rows_by_key)} completed combo(s) from prior outputs; "
            f"pending now {len(pending)}."
        )

    todo = pending[:max_combos]
    print(f"Running {len(todo)} combo(s). Pending total before run: {len(pending)}")

    combos_all = [{"layer": l, "coefficient": c} for l in layers for c in coefficients]

    for combo in todo:
        layer = int(combo["layer"])
        coeff = float(combo["coefficient"])

        vec_path = ensure_steering_vector(layer, force_refresh=refresh_steering_vectors)
        linear, mu, sigma = load_probe_for_layer(layer)

        run_dir = runs_dir / f"layer{layer}_c{coeff_key(coeff)}"
        ess_dir = run_dir / "ess_outputs"
        coh_dir = run_dir / "coherence_outputs"
        run_dir.mkdir(parents=True, exist_ok=True)

        steered_ess = generate_batch(
            lm, mimi, other_mimi, tokenizer, voice_prompt_path, input_wav,
            ess_prompts, ess_dir, layer=layer, coeff=coeff, steer_vec_path=vec_path
        )

        steered_coh = generate_batch(
            lm, mimi, other_mimi, tokenizer, voice_prompt_path, input_wav,
            neutral_prompts, coh_dir, layer=layer, coeff=coeff, steer_vec_path=vec_path
        )

        deltas = []
        ess_details = []
        for u_row, s_row in zip(unsteered["rows"], steered_ess["rows"]):
            u_vec = extract_audio_vec_for_layer(lm, mimi, u_row["output_wav"], layer)
            s_vec = extract_audio_vec_for_layer(lm, mimi, s_row["output_wav"], layer)
            p_u = angry_prob_from_vec(u_vec, linear, mu, sigma)
            p_s = angry_prob_from_vec(s_vec, linear, mu, sigma)
            d = float(p_s - p_u)
            deltas.append(d)
            ess_details.append(
                {
                    "id": int(u_row["id"]),
                    "prompt": u_row["prompt"],
                    "unsteered_wav": u_row["output_wav"],
                    "steered_wav": s_row["output_wav"],
                    "angry_prob_unsteered": p_u,
                    "angry_prob_steered": p_s,
                    "delta": d,
                }
            )

        audio_ess = float(sum(deltas) / max(1, len(deltas)))

        coherence_percent, coherence_details = compute_coherence_percent(sbert, steered_coh["rows"], threshold=coherence_threshold)

        row = {
            "layer": layer,
            "coefficient": coeff,
            "ess_prompt_count": len(deltas),
            "coherence_prompt_count": len(coherence_details),
            "audio_ess": audio_ess,
            "coherence_percent": coherence_percent,
            "ess_details": ess_details,
            "coherence_details": coherence_details,
            "run_dir": str(run_dir),
            "timestamp_utc": utc_now_iso(),
        }

        (run_dir / "combo_result.json").write_text(json.dumps(row, indent=2), encoding="utf-8")
        rows_by_key[(layer, coeff)] = row
        completed.add((layer, coeff))

        append_phase1_memory(f"Phase 1.3 combo done: layer={layer}, c={coeff}, ESS={audio_ess:.4f}, coh={coherence_percent:.3f}")
        print(f"DONE combo layer={layer} c={coeff} | ESS={audio_ess:.4f} | coh={coherence_percent:.3f}")

        # Checkpoint after each combo so interrupted runs can resume safely.
        pending_after_combo = [c for c in combos_all if (int(c["layer"]), float(c["coefficient"])) not in completed]
        save_state(completed, pending_after_combo, state_json=state_json)

        rows_checkpoint = [rows_by_key[k] for k in sorted(rows_by_key.keys(), key=lambda x: (x[0], x[1]))]
        selected_checkpoint = choose_best_per_layer(rows_checkpoint, layers)
        checkpoint_payload = {
            "timestamp_utc": utc_now_iso(),
            "phase": "1.3",
            "emotion": "angry",
            "layers": layers,
            "coefficients": coefficients,
            "rows": rows_checkpoint,
            "selection": selected_checkpoint,
            "progress": {
                "completed_combos": len(completed),
                "total_combos": len(combos_all),
                "pending_combos": len(pending_after_combo),
                "is_complete": len(pending_after_combo) == 0,
            },
            "coherence": {
                "method": "sbert_cosine_prompt_response",
                "model": "sentence-transformers/all-MiniLM-L6-v2",
                "threshold": coherence_threshold,
            },
            "ess": {
                "method": "phase1_2_layer_probe_probability_delta",
                "reference": "unsteered same prompts",
            },
            "run_config": {
                "profile": profile,
                "layers_mode": layers_mode,
                "ess_prompt_count": ess_prompt_count,
                "coherence_prompt_count": coh_prompt_count,
                "layers_override": layers_override or [],
                "coefficients_override": coefficients_override or [],
                "run_tag": run_tag or "",
            },
        }
        sweep_json.write_text(json.dumps(checkpoint_payload, indent=2), encoding="utf-8")
        plot_sweep(rows_checkpoint, layers, sweep_plot=sweep_plot)

    # Persist state
    pending_after = [c for c in combos_all if (int(c["layer"]), float(c["coefficient"])) not in completed]
    save_state(completed, pending_after, state_json=state_json)

    rows_final = [rows_by_key[k] for k in sorted(rows_by_key.keys(), key=lambda x: (x[0], x[1]))]
    selected = choose_best_per_layer(rows_final, layers)

    payload = {
        "timestamp_utc": utc_now_iso(),
        "phase": "1.3",
        "emotion": "angry",
        "layers": layers,
        "coefficients": coefficients,
        "rows": rows_final,
        "selection": selected,
        "progress": {
            "completed_combos": len(completed),
            "total_combos": len(combos_all),
            "pending_combos": len(pending_after),
            "is_complete": len(pending_after) == 0,
        },
        "coherence": {
            "method": "sbert_cosine_prompt_response",
            "model": "sentence-transformers/all-MiniLM-L6-v2",
            "threshold": coherence_threshold,
        },
        "ess": {
            "method": "phase1_2_layer_probe_probability_delta",
            "reference": "unsteered same prompts",
        },
        "run_config": {
            "profile": profile,
            "layers_mode": layers_mode,
            "ess_prompt_count": ess_prompt_count,
            "coherence_prompt_count": coh_prompt_count,
            "layers_override": layers_override or [],
            "coefficients_override": coefficients_override or [],
            "run_tag": run_tag or "",
        },
    }

    sweep_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    plot_sweep(rows_final, layers, sweep_plot=sweep_plot)

    append_master_log(
        {
            "timestamp_utc": utc_now_iso(),
            "phase": 1,
            "subtask": "1.3",
            "status": "completed" if len(pending_after) == 0 else "in_progress",
            "artifact": str(sweep_json),
            "notes": f"Phase1.3 sweep ({profile},{layers_mode}) progress: {len(completed)}/{len(combos_all)} combos",
        }
    )

    print(json.dumps(
        {
            "status": "ok",
            "output_json": str(sweep_json),
            "output_plot": str(sweep_plot),
            "completed": len(completed),
            "total": len(combos_all),
            "pending": len(pending_after),
        },
        indent=2,
    ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-combos", type=int, default=1)
    parser.add_argument("--profile", choices=sorted(COEFFICIENT_PROFILES.keys()), default=DEFAULT_PROFILE)
    parser.add_argument("--ess-prompts", type=int, default=DEFAULT_ESS_PROMPT_COUNT)
    parser.add_argument("--coh-prompts", type=int, default=DEFAULT_COH_PROMPT_COUNT)
    parser.add_argument("--layers-mode", choices=["top2", "best_only"], default="best_only")
    parser.add_argument("--coherence-threshold", type=float, default=COHERENCE_THRESHOLD)
    parser.add_argument("--layers", type=str, default="", help="Comma-separated layer list, e.g. 16,23,31")
    parser.add_argument("--coefficients", type=str, default="", help="Comma-separated coefficient list, e.g. 1.0,1.5,2.0")
    parser.add_argument("--run-tag", type=str, default="", help="Optional tag appended to output/state filenames")
    parser.add_argument(
        "--refresh-steering-vectors",
        action="store_true",
        help="Force regenerate steering vectors from current audio_angry/audio_calm tensors.",
    )
    args = parser.parse_args()
    layers_override = parse_int_csv(args.layers) if args.layers.strip() else None
    coefficients_override = parse_float_csv(args.coefficients) if args.coefficients.strip() else None
    main(
        max_combos=max(1, int(args.max_combos)),
        profile=str(args.profile),
        ess_prompt_count=max(1, int(args.ess_prompts)),
        coh_prompt_count=max(1, int(args.coh_prompts)),
        layers_mode=str(args.layers_mode),
        coherence_threshold=float(args.coherence_threshold),
        layers_override=layers_override,
        coefficients_override=coefficients_override,
        run_tag=str(args.run_tag).strip() or None,
        refresh_steering_vectors=bool(args.refresh_steering_vectors),
    )
