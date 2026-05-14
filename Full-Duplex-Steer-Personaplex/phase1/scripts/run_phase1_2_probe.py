from __future__ import annotations

import copy
import json
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch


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

OUT_JSON = PHASE1_OUTPUT_DIR / "phase1_angry_32layer_probe.json"
OUT_PNG = PHASE1_OUTPUT_DIR / "angry_32layer_probe_heatmap.png"
PHASE1_MEMORY_MD = PROJECT_ROOT / "phase1" / "phase1_memory.md"
MASTER_LOG_JSONL = PROJECT_ROOT / "extended_research_master_log.jsonl"

LAYER_SET = list(range(32))
RANDOM_SEED = 42
TEST_RATIO = 0.20
GATE_MIN_AUC = 0.75
GATE_MIN_ACC = 0.70


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def append_phase1_memory(note: str) -> None:
    PHASE1_MEMORY_MD.parent.mkdir(parents=True, exist_ok=True)
    with PHASE1_MEMORY_MD.open("a", encoding="utf-8") as f:
        f.write(f"\n- [{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {note}\n")


def append_master_log(entry: dict) -> None:
    with MASTER_LOG_JSONL.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=True) + "\n")


def binary_auc(scores: torch.Tensor, labels: torch.Tensor) -> float:
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if pos.numel() == 0 or neg.numel() == 0:
        return float("nan")
    greater = (pos[:, None] > neg[None, :]).float().mean().item()
    equal = (pos[:, None] == neg[None, :]).float().mean().item()
    return float(greater + 0.5 * equal)


def stratified_split_indices(y: torch.Tensor, test_ratio: float, seed: int):
    g = torch.Generator().manual_seed(seed)
    idx_pos = torch.where(y == 1)[0]
    idx_neg = torch.where(y == 0)[0]

    idx_pos = idx_pos[torch.randperm(idx_pos.numel(), generator=g)]
    idx_neg = idx_neg[torch.randperm(idx_neg.numel(), generator=g)]

    n_pos_test = max(1, int(round(test_ratio * idx_pos.numel())))
    n_neg_test = max(1, int(round(test_ratio * idx_neg.numel())))

    test_idx = torch.cat([idx_pos[:n_pos_test], idx_neg[:n_neg_test]], dim=0)
    train_idx = torch.cat([idx_pos[n_pos_test:], idx_neg[n_neg_test:]], dim=0)

    test_idx = test_idx[torch.randperm(test_idx.numel(), generator=g)]
    train_idx = train_idx[torch.randperm(train_idx.numel(), generator=g)]
    return train_idx, test_idx


def train_linear_probe(X: torch.Tensor, y: torch.Tensor, seed: int = 0):
    train_idx, test_idx = stratified_split_indices(y, TEST_RATIO, seed)

    X_train = X[train_idx]
    y_train = y[train_idx]
    X_test = X[test_idx]
    y_test = y[test_idx]

    mu = X_train.mean(dim=0, keepdim=True)
    sigma = X_train.std(dim=0, keepdim=True).clamp_min(1e-6)
    X_train_n = (X_train - mu) / sigma
    X_test_n = (X_test - mu) / sigma

    model = torch.nn.Linear(X.shape[1], 1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=1e-3)
    criterion = torch.nn.BCEWithLogitsLoss()

    best_state = None
    best_val_loss = float("inf")

    for _ in range(250):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        logits = model(X_train_n).squeeze(1)
        loss = criterion(logits, y_train)
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            val_logits = model(X_test_n).squeeze(1)
            val_loss = criterion(val_logits, y_test).item()
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    model.eval()

    with torch.no_grad():
        test_logits = model(X_test_n).squeeze(1)
        test_probs = torch.sigmoid(test_logits)
        test_pred = (test_probs >= 0.5).float()

        acc = float((test_pred == y_test).float().mean().item())
        tp = int(((test_pred == 1) & (y_test == 1)).sum().item())
        tn = int(((test_pred == 0) & (y_test == 0)).sum().item())
        fp = int(((test_pred == 1) & (y_test == 0)).sum().item())
        fn = int(((test_pred == 0) & (y_test == 1)).sum().item())

        precision = float(tp / max(1, tp + fp))
        recall = float(tp / max(1, tp + fn))
        f1 = float(2 * precision * recall / max(1e-8, precision + recall))
        auc = binary_auc(test_probs, y_test)

    payload = {
        "accuracy": acc,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "auc": auc,
        "confusion": {"tp": tp, "tn": tn, "fp": fp, "fn": fn},
        "n_train": int(train_idx.numel()),
        "n_test": int(test_idx.numel()),
    }

    model_blob = {
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "mu": mu.detach().cpu(),
        "sigma": sigma.detach().cpu(),
    }

    return payload, model_blob


def plot_probe_heatmap(results: list[dict], out_png: Path) -> None:
    layers = [int(r["layer"]) for r in results]
    aucs = [float(r["auc"]) for r in results]
    accs = [float(r["accuracy"]) for r in results]

    mat = np.column_stack([aucs, accs])

    fig, ax = plt.subplots(figsize=(5.5, 10.5))
    im = ax.imshow(mat, aspect="auto", cmap="viridis", vmin=0.0, vmax=1.0)

    ax.set_xticks([0, 1])
    ax.set_xticklabels(["AUC", "Accuracy"])
    ax.set_yticks(np.arange(len(layers)))
    ax.set_yticklabels(layers)
    ax.set_xlabel("Metric")
    ax.set_ylabel("Layer Index")
    ax.set_title("Angry 32-Layer Probe Heatmap")

    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Score")

    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def main() -> None:
    torch.manual_seed(RANDOM_SEED)

    results = []
    model_store = {}

    for layer in LAYER_SET:
        angry_path = ANGRY_DIR / f"audio_angry_layer{layer}.pt"
        calm_path = ANGRY_DIR / f"audio_calm_layer{layer}.pt"

        if not angry_path.exists() or not calm_path.exists():
            raise FileNotFoundError(f"Missing tensor(s) for layer {layer}")

        angry = torch.load(angry_path, map_location="cpu").to(torch.float32)
        calm = torch.load(calm_path, map_location="cpu").to(torch.float32)

        X = torch.cat([angry, calm], dim=0)
        y = torch.cat([
            torch.ones(angry.shape[0], dtype=torch.float32),
            torch.zeros(calm.shape[0], dtype=torch.float32),
        ], dim=0)

        metrics, model_blob = train_linear_probe(X, y, seed=RANDOM_SEED + layer)

        row = {
            "layer": layer,
            "feature_dim": int(X.shape[1]),
            "n_angry": int(angry.shape[0]),
            "n_calm": int(calm.shape[0]),
            **metrics,
        }
        results.append(row)
        model_store[str(layer)] = model_blob

        print(f"Layer {layer:02d} | acc={row['accuracy']:.3f} auc={row['auc']:.3f} f1={row['f1']:.3f}")

    results_sorted = sorted(results, key=lambda r: (r["auc"], r["accuracy"]), reverse=True)
    top2 = results_sorted[:2]

    gate_pass_layers = [
        int(r["layer"])
        for r in results
        if float(r["auc"]) >= GATE_MIN_AUC and float(r["accuracy"]) >= GATE_MIN_ACC
    ]

    payload = {
        "timestamp_utc": utc_now_iso(),
        "phase": "1.2",
        "emotion": "angry",
        "split": {
            "type": "stratified",
            "train_ratio": 0.80,
            "test_ratio": TEST_RATIO,
            "seed_base": RANDOM_SEED,
        },
        "gate_thresholds": {
            "min_auc": GATE_MIN_AUC,
            "min_accuracy": GATE_MIN_ACC,
        },
        "results": results,
        "top2_layers_by_auc": [
            {
                "layer": int(r["layer"]),
                "auc": float(r["auc"]),
                "accuracy": float(r["accuracy"]),
                "f1": float(r["f1"]),
            }
            for r in top2
        ],
        "layers_passing_gate": gate_pass_layers,
        "notes": [
            "Linear probes trained per-layer on audio_angry vs audio_calm tensors.",
            "Same modeling style as historical Step3B, expanded from 4 layers to 32 layers.",
        ],
    }

    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    torch.save(model_store, PHASE1_OUTPUT_DIR / "phase1_angry_32layer_probe_models.pt")
    plot_probe_heatmap(results, OUT_PNG)

    append_phase1_memory(
        f"Phase 1.2 completed. Top2 layers: {[int(x['layer']) for x in top2]} | "
        f"best_auc={top2[0]['auc']:.4f}"
    )

    append_master_log(
        {
            "timestamp_utc": utc_now_iso(),
            "phase": 1,
            "subtask": "1.2",
            "status": "completed",
            "artifact": str(OUT_JSON),
            "notes": "32-layer angry probe completed; heatmap + top2 layers selected.",
        }
    )

    print(json.dumps(
        {
            "status": "ok",
            "output_json": str(OUT_JSON),
            "output_heatmap": str(OUT_PNG),
            "top2_layers": [int(x["layer"]) for x in top2],
            "best": {
                "layer": int(top2[0]["layer"]),
                "auc": float(top2[0]["auc"]),
                "accuracy": float(top2[0]["accuracy"]),
                "f1": float(top2[0]["f1"]),
            },
        },
        indent=2,
    ))


if __name__ == "__main__":
    main()
