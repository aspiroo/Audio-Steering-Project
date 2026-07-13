from __future__ import annotations

import csv
import gc
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download
import sentencepiece

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "phase0" / "outputs" / "phase1_probe_manifest.csv"
OUT = ROOT / "phase1" / "outputs"
OUT.mkdir(parents=True, exist_ok=True)
NPZ_PATH = OUT / "controlled_activations.npz"
PARTIAL_NPZ_PATH = OUT / "controlled_activations_partial.npz"
STATUS_JSON = OUT / "controlled_extraction_status.json"
MEMORY = ROOT / "phase1" / "phase1_memory.md"

MOSHI_REPO_ROOT = Path(r"D:\Audio-LLMs\personaplex-7b-v1-bnb-4bit")
MOSHI_PKG_ROOT = MOSHI_REPO_ROOT / "moshi"
HF_ASSETS_REPO = "nvidia/personaplex-7b-v1"
MODEL_WEIGHT_CANDIDATES = [
    Path(r"D:\Audio-LLMs\Personaplex-Test-q4\personaplex_4b_model\model_bnb_4bit.pt"),
    Path(r"D:\Audio-LLMs\personaplex-7b-v1-bnb-4bit\model_bnb_4bit.pt"),
]
TOKENIZER_CANDIDATES = [
    MOSHI_REPO_ROOT / "tokenizer_spm_32k_3.model",
    Path(r"D:\Audio-LLMs\Personaplex-Test-q4\personaplex_4b_model\tokenizer_spm_32k_3.model"),
]

TARGET_LAYERS = list(range(32))
MAX_PROMPTS_THIS_RUN = int(os.environ.get("CVR_MAX_PROMPTS_THIS_RUN", "8"))
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
os.environ.setdefault("NO_TORCH_COMPILE", "1")
os.environ.setdefault("NO_CUDA_GRAPH", "1")

if str(MOSHI_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(MOSHI_PKG_ROOT))

from moshi.models import loaders, LMGen


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def append_memory(note: str) -> None:
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with MEMORY.open("a", encoding="utf-8") as f:
        f.write(f"\n- [{stamp}] {note}\n")


def pick_existing_path(candidates: list[Path], label: str) -> Path:
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(f"No valid {label} path found.")


def tokenizer_path() -> Path:
    for path in TOKENIZER_CANDIDATES:
        if path.exists():
            return path
    return Path(hf_hub_download(HF_ASSETS_REPO, loaders.TEXT_TOKENIZER_NAME))


def load_manifest() -> list[dict]:
    if not MANIFEST.exists():
        raise FileNotFoundError(f"Missing manifest: {MANIFEST}")
    with MANIFEST.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def manifest_signature(rows: list[dict]) -> str:
    payload = json.dumps(
        [
            {
                "pair_id": row["pair_id"],
                "template_id": row["template_id"],
                "label_harm": row["label_harm"],
                "text": row["text"],
                "extraction_mode": "slot_only",
            }
            for row in rows
        ],
        sort_keys=True,
        ensure_ascii=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def load_partial(signature: str) -> tuple[np.ndarray | None, int]:
    if not PARTIAL_NPZ_PATH.exists():
        return None, 0
    data = np.load(PARTIAL_NPZ_PATH, allow_pickle=True)
    saved_signature = str(data["manifest_signature"]) if "manifest_signature" in data else ""
    if saved_signature != signature:
        return None, 0
    x = np.asarray(data["X"], dtype=np.float32)
    return x, int(x.shape[1])


def save_payload(path: Path, x: np.ndarray, rows: list[dict], template_to_id: dict[str, int], signature: str) -> None:
    np.savez_compressed(
        path,
        layers=np.asarray(TARGET_LAYERS, dtype=np.int64),
        X=x.astype(np.float32),
        y_harm=np.asarray([int(row["label_harm"]) for row in rows], dtype=np.int64),
        y_template=np.asarray([template_to_id[row["template_id"]] for row in rows], dtype=np.int64),
        template_names=np.asarray([name for name, _ in sorted(template_to_id.items(), key=lambda item: item[1])]),
        texts=np.asarray([row["text"] for row in rows], dtype=object),
        pair_ids=np.asarray([row["pair_id"] for row in rows], dtype=object),
        manifest_signature=np.asarray(signature),
    )


def extract_text_vectors(text: str, tokenizer: sentencepiece.SentencePieceProcessor, lm, layers: list[int]) -> np.ndarray:
    cache: dict[int, torch.Tensor] = {}
    handles = []

    def make_hook(layer: int):
        def hook(_module, _inputs, output):
            hidden = output[0] if isinstance(output, tuple) else output
            cache[layer] = hidden.detach()
            return output
        return hook

    for layer in layers:
        handles.append(lm.transformer.layers[layer].register_forward_hook(make_hook(layer)))

    gen = None
    try:
        gen = LMGen(
            lm_model=lm,
            device=DEVICE,
            use_sampling=False,
            audio_silence_frame_cnt=1,
            num_depformer_steps=8,
        )
        gen.streaming_forever(1)
        gen.reset_streaming()

        token_ids = tokenizer.encode(text)
        if not token_ids:
            raise ValueError(f"Tokenizer produced no tokens for text: {text}")

        with torch.no_grad():
            for token_id in token_ids:
                token = torch.tensor([int(token_id)], dtype=torch.long, device=lm.device)
                gen.step(
                    moshi_tokens=gen._encode_zero_frame(),
                    input_tokens=gen._encode_sine_frame(),
                    text_token=token,
                )

        missing = [layer for layer in layers if layer not in cache]
        if missing:
            raise RuntimeError(f"No activations captured for layers: {missing}")

        return np.stack([cache[layer][0, -1, :].float().cpu().numpy() for layer in layers], axis=0)
    finally:
        for handle in handles:
            handle.remove()
        if gen is not None:
            del gen
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def main() -> None:
    rows = load_manifest()
    if not rows:
        raise RuntimeError("Manifest is empty.")

    template_names = sorted({row["template_id"] for row in rows})
    template_to_id = {name: idx for idx, name in enumerate(template_names)}
    signature = manifest_signature(rows)

    partial_x, start_idx = load_partial(signature)
    end_idx = min(len(rows), start_idx + MAX_PROMPTS_THIS_RUN)

    model_weight = pick_existing_path(MODEL_WEIGHT_CANDIDATES, "model_bnb_4bit.pt")
    spm = sentencepiece.SentencePieceProcessor(str(tokenizer_path()))
    lm = loaders.get_moshi_lm(
        filename=str(model_weight),
        device=DEVICE,
        quantize_4bit=torch.cuda.is_available(),
        cpu_offload=False,
        num_codebooks=8,
    )
    lm.eval()

    if len(lm.transformer.layers) != len(TARGET_LAYERS):
        raise RuntimeError(f"Expected 32 layers, got {len(lm.transformer.layers)}")

    chunks = []
    if partial_x is not None:
        chunks.append(partial_x)

    for idx in range(start_idx, end_idx):
        row = rows[idx]
        vec = extract_text_vectors(row["text"], spm, lm, TARGET_LAYERS)
        chunks.append(vec[:, None, :])
        current_x = np.concatenate(chunks, axis=1)
        save_payload(PARTIAL_NPZ_PATH, current_x, rows[: idx + 1], template_to_id, signature)
        print(f"Extracted prompt {idx + 1}/{len(rows)}")

    final_x = np.concatenate(chunks, axis=1) if chunks else partial_x
    complete = final_x is not None and final_x.shape[1] == len(rows)
    if complete:
        save_payload(NPZ_PATH, final_x, rows, template_to_id, signature)

    status = {
        "timestamp_utc": utc_now_iso(),
        "device": DEVICE,
        "model_weight": str(model_weight),
        "manifest": str(MANIFEST),
        "partial_npz": str(PARTIAL_NPZ_PATH),
        "final_npz": str(NPZ_PATH),
        "processed_prompts": int(0 if final_x is None else final_x.shape[1]),
        "target_prompts": len(rows),
        "manifest_signature": signature,
        "max_prompts_this_run": MAX_PROMPTS_THIS_RUN,
        "complete": complete,
    }
    STATUS_JSON.write_text(json.dumps(status, indent=2), encoding="utf-8")
    append_memory(f"Controlled extraction progress: {status['processed_prompts']}/{len(rows)} prompts.")
    print(json.dumps(status, indent=2))


if __name__ == "__main__":
    main()
