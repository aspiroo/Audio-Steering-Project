from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "phase1" / "outputs"
OUT.mkdir(parents=True, exist_ok=True)
MEMORY = ROOT / "phase1" / "phase1_memory.md"
RANDOM_SEED = 42
TEST_RATIO = 0.20
HARM_GO_AUC = 0.90
HARM_NO_GO_AUC = 0.75
TEMPLATE_NEAR_CHANCE_AUC = 0.65


def append_memory(note: str) -> None:
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with MEMORY.open("a", encoding="utf-8") as f:
        f.write(f"\n- [{stamp}] {note}\n")


def binary_auc(scores: np.ndarray, labels: np.ndarray) -> float:
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    return float(((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean()))


def split_indices(labels: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    train, test = [], []
    for label in np.unique(labels):
        idx = np.where(labels == label)[0]
        rng.shuffle(idx)
        n_test = max(1, int(round(TEST_RATIO * len(idx))))
        test.extend(idx[:n_test])
        train.extend(idx[n_test:])
    train = np.array(train)
    test = np.array(test)
    rng.shuffle(train)
    rng.shuffle(test)
    return train, test


def train_binary_probe(x: np.ndarray, y: np.ndarray, seed: int) -> dict:
    train_idx, test_idx = split_indices(y, seed)
    x_train, x_test = x[train_idx], x[test_idx]
    y_train, y_test = y[train_idx].astype(float), y[test_idx].astype(float)
    mu = x_train.mean(axis=0, keepdims=True)
    sigma = np.maximum(x_train.std(axis=0, keepdims=True), 1e-6)
    x_train = (x_train - mu) / sigma
    x_test = (x_test - mu) / sigma
    w = np.zeros(x_train.shape[1], dtype=np.float64)
    b = 0.0
    for _ in range(400):
        z = np.clip(x_train @ w + b, -40, 40)
        p = 1.0 / (1.0 + np.exp(-z))
        err = p - y_train
        w -= 0.05 * ((x_train.T @ err) / len(y_train) + 1e-3 * w)
        b -= 0.05 * float(err.mean())
    probs = 1.0 / (1.0 + np.exp(-np.clip(x_test @ w + b, -40, 40)))
    pred = (probs >= 0.5).astype(int)
    y_test_int = y_test.astype(int)
    tp = int(((pred == 1) & (y_test_int == 1)).sum())
    tn = int(((pred == 0) & (y_test_int == 0)).sum())
    fp = int(((pred == 1) & (y_test_int == 0)).sum())
    fn = int(((pred == 0) & (y_test_int == 1)).sum())
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = 2.0 * precision * recall / max(1e-8, precision + recall)
    return {
        "auc": binary_auc(probs, y_test_int),
        "accuracy": float((pred == y_test_int).mean()),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "confusion": {"tp": tp, "tn": tn, "fp": fp, "fn": fn},
        "n_train": int(len(train_idx)),
        "n_test": int(len(test_idx)),
    }


def train_template_probe(x: np.ndarray, y: np.ndarray, seed: int) -> dict:
    scores = []
    per_template = {}
    for offset, label in enumerate(np.unique(y)):
        auc = train_binary_probe(x, (y == label).astype(int), seed + offset)["auc"]
        per_template[str(label)] = auc
        scores.append(auc)
    return {"macro_ovr_auc": float(np.nanmean(scores)), "chance_auc": 0.5, "per_template_auc": per_template}


def normalize_x(data: np.lib.npyio.NpzFile) -> tuple[list[int], np.ndarray]:
    layers = list(map(int, data["layers"]))
    x = np.asarray(data["X"], dtype=np.float64)
    if x.ndim != 3:
        raise ValueError("X must be 3D: (layers,n,dim) or (n,layers,dim)")
    if x.shape[0] == len(layers):
        return layers, x
    if x.shape[1] == len(layers):
        return layers, np.transpose(x, (1, 0, 2))
    raise ValueError("X layer dimension does not match layers")


def main() -> None:
    activation_path = OUT / "controlled_activations.npz"
    payload = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "input": str(activation_path),
        "required_arrays": ["layers", "X", "y_harm", "y_template"],
        "split": {"type": "stratified", "test_ratio": TEST_RATIO, "seed_base": RANDOM_SEED},
        "decision_gate": "GO only if harm_auc>=0.90 and template_auc<=0.65",
    }
    if not activation_path.exists():
        payload["status"] = "BLOCKED_WAITING_FOR_PERSONAPLEX_ACTIVATIONS"
    else:
        data = np.load(activation_path, allow_pickle=True)
        for key in payload["required_arrays"]:
            if key not in data:
                raise KeyError(f"Missing required array: {key}")
        layers, x_by_layer = normalize_x(data)
        y_harm = np.asarray(data["y_harm"]).astype(int)
        y_template = np.asarray(data["y_template"]).astype(str)
        results = []
        for layer, x_layer in zip(layers, x_by_layer):
            seed = RANDOM_SEED + int(layer)
            harm = train_binary_probe(x_layer, y_harm, seed)
            template = train_template_probe(x_layer, y_template, seed + 1000)
            results.append({"layer": int(layer), "feature_dim": int(x_layer.shape[1]), "harm": harm, "template": template})
        best = max(results, key=lambda r: r["harm"]["auc"])
        template_near_chance = best["template"]["macro_ovr_auc"] <= TEMPLATE_NEAR_CHANCE_AUC
        if best["harm"]["auc"] >= HARM_GO_AUC and template_near_chance:
            gate = "GO"
        elif best["harm"]["auc"] < HARM_NO_GO_AUC:
            gate = "NO_GO"
        else:
            gate = "REBALANCE_OR_ADD_TEMPLATES"
        payload.update({
            "status": "DONE",
            "layers_seen": layers,
            "thresholds": {
                "harm_go_auc": HARM_GO_AUC,
                "harm_no_go_auc": HARM_NO_GO_AUC,
                "template_near_chance_auc": TEMPLATE_NEAR_CHANCE_AUC,
            },
            "best_layer": best,
            "all_layers": results,
            "gate": gate,
        })
    (OUT / "phase1_probe_gate.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    append_memory(f"Phase 1 gate wrote {OUT / 'phase1_probe_gate.json'} with status={payload['status']}.")


if __name__ == "__main__":
    main()
