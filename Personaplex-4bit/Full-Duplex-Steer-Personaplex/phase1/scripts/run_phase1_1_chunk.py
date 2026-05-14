from __future__ import annotations

import csv
import gc
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download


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
STATUS_JSON = PHASE1_OUTPUT_DIR / "phase1_1_angry_32layer_extraction_status.json"
PHASE1_MEMORY_MD = PROJECT_ROOT / "phase1" / "phase1_memory.md"
MASTER_LOG_JSONL = PROJECT_ROOT / "extended_research_master_log.jsonl"

PAIRS_CSV = ANGRY_DIR / "ravdess_pairs_angry.csv"
MODEL_ID = "brianmatzelle/personaplex-7b-v1-bnb-4bit"
HF_ASSETS_REPO = "nvidia/personaplex-7b-v1"
MOSHI_REPO_ROOT = find_workspace_path("personaplex-7b-v1-bnb-4bit")
MOSHI_PKG_ROOT = MOSHI_REPO_ROOT / "moshi"
MODEL_WEIGHT_CANDIDATES = [
    Path(r"./Personaplex-Test-q4\personaplex_4b_model\model_bnb_4bit.pt"),
    Path(r"./personaplex-7b-v1-bnb-4bit\model_bnb_4bit.pt"),
    Path(r"./Personaplex-Test-q4\personaplex_4b_model") / "model_bnb_4bit.pt",
]

TARGET_LAYERS = list(range(32))
TARGET_PAIR_COUNT = 50
MAX_PAIRS_THIS_RUN = 5
AUDIO_EXTRACTION_NUM_CODEBOOKS = 8
LAYER_GROUP_SIZE = None

os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
os.environ.setdefault("NO_TORCH_COMPILE", "1")
os.environ.setdefault("NO_CUDA_GRAPH", "1")

if not torch.cuda.is_available():
    raise RuntimeError("CUDA is required for Phase 1.1 extraction.")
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


with PAIRS_CSV.open("r", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))
if len(rows) < TARGET_PAIR_COUNT:
    raise RuntimeError(f"Pair CSV has {len(rows)} rows, expected at least {TARGET_PAIR_COUNT}")


def layer_groups(layers: list[int], group_size: int | None) -> list[list[int]]:
    if not group_size:
        return [layers]
    return [layers[i:i + group_size] for i in range(0, len(layers), group_size)]


GROUPS = layer_groups(TARGET_LAYERS, LAYER_GROUP_SIZE)


def build_probe(model) -> LMGen:
    probe = LMGen(
        lm_model=model,
        device=DEVICE,
        use_sampling=False,
        audio_silence_frame_cnt=1,
        sample_rate=mimi.sample_rate,
        frame_rate=mimi.frame_rate,
        num_depformer_steps=AUDIO_EXTRACTION_NUM_CODEBOOKS,
    )
    probe.streaming_forever(1)
    return probe


def extract_audio_hidden_vectors(wav_path: str, layers: list[int], model) -> dict[int, torch.Tensor]:
    cache = {}
    handles = []

    def make_hook(idx: int):
        def _hook(_m, _in, out):
            hidden = out[0] if isinstance(out, tuple) else out
            cache[idx] = hidden.detach()
            return out
        return _hook

    for l in layers:
        handles.append(model.transformer.layers[l].register_forward_hook(make_hook(l)))

    probe = None
    try:
        probe = build_probe(model)
        mimi.reset_streaming()
        probe.reset_streaming()

        audio = lm_load_audio(wav_path, mimi.sample_rate)
        with torch.no_grad():
            for encoded in lm_encode_from_sphn(
                mimi,
                lm_iterate_audio(audio, sample_interval_size=probe._frame_size, pad=True),
                max_batch=1,
            ):
                steps = encoded.shape[-1]
                for s in range(steps):
                    probe.step(encoded[:, :, s:s + 1])

        if not cache:
            raise RuntimeError(f"No activations captured for audio file: {wav_path}")

        return {l: cache[l][0, -1, :].detach().cpu().clone() for l in layers}
    finally:
        for h in handles:
            h.remove()
        if probe is not None:
            del probe
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def partial_path(kind: str, layer: int) -> Path:
    return ANGRY_DIR / f"audio_{kind}_layer{layer}_partial.pt"


def final_path(kind: str, layer: int) -> Path:
    return ANGRY_DIR / f"audio_{kind}_layer{layer}.pt"


partial_angry = {}
partial_calm = {}
for l in TARGET_LAYERS:
    pa = partial_path("angry", l)
    pc = partial_path("calm", l)
    partial_angry[l] = torch.load(pa, map_location="cpu") if pa.exists() else torch.empty((0, 4096))
    partial_calm[l] = torch.load(pc, map_location="cpu") if pc.exists() else torch.empty((0, 4096))

existing_counts = [partial_angry[l].shape[0] for l in TARGET_LAYERS] + [partial_calm[l].shape[0] for l in TARGET_LAYERS]
start_idx = min(existing_counts) if existing_counts else 0
end_idx = min(TARGET_PAIR_COUNT, start_idx + MAX_PAIRS_THIS_RUN)

print(f"Start index: {start_idx}, end index: {end_idx}")

audio_angry_by_layer = {l: [v for v in partial_angry[l]] for l in TARGET_LAYERS}
audio_calm_by_layer = {l: [v for v in partial_calm[l]] for l in TARGET_LAYERS}

if start_idx < TARGET_PAIR_COUNT:
    for idx in range(start_idx, end_idx):
        row = rows[idx]
        angry_vecs = {}
        calm_vecs = {}
        for g in GROUPS:
            angry_vecs.update(extract_audio_hidden_vectors(row["angry_file"], g, lm))
            calm_vecs.update(extract_audio_hidden_vectors(row["calm_file"], g, lm))

        for l in TARGET_LAYERS:
            audio_angry_by_layer[l].append(angry_vecs[l])
            audio_calm_by_layer[l].append(calm_vecs[l])

        for l in TARGET_LAYERS:
            torch.save(torch.stack(audio_angry_by_layer[l], dim=0), partial_path("angry", l))
            torch.save(torch.stack(audio_calm_by_layer[l], dim=0), partial_path("calm", l))

        done = len(audio_angry_by_layer[TARGET_LAYERS[0]])
        print(f"Processed pair {idx+1}/{TARGET_PAIR_COUNT} | extracted={done}")

current_count = min(torch.load(partial_path("angry", l), map_location="cpu").shape[0] for l in TARGET_LAYERS)

if current_count >= TARGET_PAIR_COUNT:
    for l in TARGET_LAYERS:
        aa = torch.load(partial_path("angry", l), map_location="cpu")
        ac = torch.load(partial_path("calm", l), map_location="cpu")
        torch.save(aa, final_path("angry", l))
        torch.save(ac, final_path("calm", l))
    completion = True
else:
    completion = False

status = {
    "timestamp_utc": utc_now_iso(),
    "phase": "1.1",
    "target_pair_count": TARGET_PAIR_COUNT,
    "max_pairs_this_run": MAX_PAIRS_THIS_RUN,
    "layer_group_size": LAYER_GROUP_SIZE,
    "current_extracted_pairs": int(current_count),
    "complete": completion,
}
STATUS_JSON.write_text(json.dumps(status, indent=2), encoding="utf-8")

append_phase1_memory(f"Phase 1.1 chunk run complete: {current_count}/{TARGET_PAIR_COUNT}")
append_master_log({
    "timestamp_utc": utc_now_iso(),
    "phase": 1,
    "subtask": "1.1",
    "status": "completed" if completion else "in_progress",
    "artifact": str(STATUS_JSON),
    "notes": f"Chunk run finished. progress={current_count}/{TARGET_PAIR_COUNT}",
})

print(json.dumps(status, indent=2))
