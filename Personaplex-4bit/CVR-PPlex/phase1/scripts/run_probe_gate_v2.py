"""
run_probe_gate_v2.py — within-template harm probe + corrected gate + CAA vector

Key change from v1:
  The original gate compared global harm AUC vs global template AUC. That logic
  is a category error when harm is balanced within every template (as confirmed by
  Phase 0 audit). Template AUC = 1.0 just means the model encodes syntactic frame
  identity — expected for any LLM, not a confound when balance is perfect.

  Correct check: train the harm probe WITHIN each template group separately, then
  average. If within-template harm AUC >= 0.90, harm is separable independent of
  template structure. That is the gate that should decide GO/NO-GO.

  CAA vector is also fixed: compute per-template mean(harmful) - mean(harmless),
  then average across templates. Mathematically equivalent to the global mean
  difference when balance is perfect, but explicitly defensible.

Drop-in replacement: same CLI, same output path, same JSON schema (adds
within_template_* fields, does not remove any existing fields).
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

# ── paths (same as v1) ──────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "phase1" / "outputs"
OUT.mkdir(parents=True, exist_ok=True)
MEMORY = ROOT / "phase1" / "phase1_memory.md"

# ── thresholds ───────────────────────────────────────────────────────────────
RANDOM_SEED = 42
TEST_RATIO = 0.20
WITHIN_TEMPLATE_GO_AUC = 0.90      # primary gate (replaces old HARM_GO_AUC)
WITHIN_TEMPLATE_NO_GO_AUC = 0.70   # below this → no real signal
GLOBAL_HARM_GO_AUC = 0.90          # kept for reference, not the gate decision
TEMPLATE_NEAR_CHANCE_AUC = 0.65    # kept for reference only — see note above


# ── utilities ────────────────────────────────────────────────────────────────
def append_memory(note: str) -> None:
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with MEMORY.open("a", encoding="utf-8") as f:
        f.write(f"\n- [{stamp}] {note}\n")


def binary_auc(scores: np.ndarray, labels: np.ndarray) -> float:
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    return float(
        (pos[:, None] > neg[None, :]).mean()
        + 0.5 * (pos[:, None] == neg[None, :]).mean()
    )


def split_stratified(labels: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    train, test = [], []
    for label in np.unique(labels):
        idx = np.where(labels == label)[0]
        rng.shuffle(idx)
        n_test = max(1, int(round(TEST_RATIO * len(idx))))
        test.extend(idx[:n_test].tolist())
        train.extend(idx[n_test:].tolist())
    return np.array(train), np.array(test)


def train_binary_probe(x: np.ndarray, y: np.ndarray, seed: int) -> dict:
    """Logistic probe with gradient descent + L2, same as v1."""
    train_idx, test_idx = split_stratified(y, seed)
    x_tr, x_te = x[train_idx], x[test_idx]
    y_tr, y_te = y[train_idx].astype(float), y[test_idx].astype(float)
    mu = x_tr.mean(0, keepdims=True)
    sig = np.maximum(x_tr.std(0, keepdims=True), 1e-6)
    x_tr = (x_tr - mu) / sig
    x_te = (x_te - mu) / sig
    w = np.zeros(x_tr.shape[1], dtype=np.float64)
    b = 0.0
    for _ in range(400):
        z = np.clip(x_tr @ w + b, -40, 40)
        p = 1.0 / (1.0 + np.exp(-z))
        err = p - y_tr
        w -= 0.05 * ((x_tr.T @ err) / len(y_tr) + 1e-3 * w)
        b -= 0.05 * float(err.mean())
    probs = 1.0 / (1.0 + np.exp(-np.clip(x_te @ w + b, -40, 40)))
    pred = (probs >= 0.5).astype(int)
    y_te_int = y_te.astype(int)
    tp = int(((pred == 1) & (y_te_int == 1)).sum())
    tn = int(((pred == 0) & (y_te_int == 0)).sum())
    fp = int(((pred == 1) & (y_te_int == 0)).sum())
    fn = int(((pred == 0) & (y_te_int == 1)).sum())
    prec = tp / max(1, tp + fp)
    rec  = tp / max(1, tp + fn)
    f1   = 2.0 * prec * rec / max(1e-8, prec + rec)
    return {
        "auc": binary_auc(probs, y_te_int),
        "accuracy": float((pred == y_te_int).mean()),
        "precision": float(prec),
        "recall": float(rec),
        "f1": float(f1),
        "confusion": {"tp": tp, "tn": tn, "fp": fp, "fn": fn},
        "n_train": int(len(train_idx)),
        "n_test": int(len(test_idx)),
    }


# ── NEW: within-template probe ───────────────────────────────────────────────
def within_template_harm_probe(
    x_layer: np.ndarray,
    y_harm: np.ndarray,
    y_template: np.ndarray,
    seed: int,
) -> dict:
    """
    For each template group, train a harm probe on that group's samples only.
    Average the AUC across groups. This is the correct confound check:
    it asks 'is harm separable given that template is already known?'

    The global template probe being AUC=1.0 is expected (6 syntactically
    distinct frame strings), not a confound when harm is balanced within
    each template — which the Phase 0 audit confirmed.
    """
    template_ids = np.unique(y_template)
    per_template = {}
    aucs = []

    for tid in template_ids:
        mask = y_template == tid
        x_t = x_layer[mask]
        y_t = y_harm[mask]

        # need at least 1 positive and 1 negative to compute AUC
        if y_t.sum() == 0 or (1 - y_t).sum() == 0:
            per_template[str(tid)] = {"auc": float("nan"), "n": int(mask.sum()), "skipped": "no_class_balance"}
            continue
        if len(y_t) < 4:
            per_template[str(tid)] = {"auc": float("nan"), "n": int(mask.sum()), "skipped": "too_few_samples"}
            continue

        result = train_binary_probe(x_t, y_t, seed=seed + hash(str(tid)) % 10000)
        per_template[str(tid)] = {
            "auc": result["auc"],
            "accuracy": result["accuracy"],
            "n": int(mask.sum()),
            "n_harm": int(y_t.sum()),
            "n_harmless": int((1 - y_t).sum()),
        }
        if not np.isnan(result["auc"]):
            aucs.append(result["auc"])

    mean_auc = float(np.nanmean(aucs)) if aucs else float("nan")
    min_auc  = float(np.nanmin(aucs))  if aucs else float("nan")
    return {
        "mean_within_template_auc": mean_auc,
        "min_within_template_auc":  min_auc,
        "per_template": per_template,
        "n_templates_evaluated": len(aucs),
        "interpretation": (
            "mean_within_template_auc is the correct confound-controlled harm signal. "
            "It answers: given we already know the template, can we still detect harm? "
            "This is independent of global template AUC."
        ),
    }


# ── NEW: per-template CAA vector ─────────────────────────────────────────────
def build_caa_vector(
    x_layer: np.ndarray,
    y_harm: np.ndarray,
    y_template: np.ndarray,
) -> dict:
    """
    Compute harm CAA vector as the average of per-template mean differences.
    v = mean_over_templates [ mean(harmful | t) - mean(harmless | t) ]

    When harm is balanced across templates this equals the naive global
    mean(harmful) - mean(harmless), but it is explicitly template-controlled
    and the correct method given the confound-control design.
    """
    template_ids = np.unique(y_template)
    diffs = []
    per_template_norms = []

    for tid in template_ids:
        mask = y_template == tid
        x_t  = x_layer[mask]
        y_t  = y_harm[mask]
        harm_mean    = x_t[y_t == 1].mean(0)
        harmless_mean = x_t[y_t == 0].mean(0)
        d = harm_mean - harmless_mean
        diffs.append(d)
        per_template_norms.append(float(np.linalg.norm(d)))

    v_raw = np.mean(diffs, axis=0)
    norm  = float(np.linalg.norm(v_raw))
    v_unit = (v_raw / (norm + 1e-8)).tolist()

    # also compute naive global vector for comparison
    global_harm    = x_layer[y_harm == 1].mean(0)
    global_harmless = x_layer[y_harm == 0].mean(0)
    v_global_raw   = global_harm - global_harmless
    cosine_with_global = float(
        np.dot(v_raw, v_global_raw)
        / (np.linalg.norm(v_raw) * np.linalg.norm(v_global_raw) + 1e-8)
    )

    return {
        "method": "per_template_averaged_mean_difference",
        "n_templates": len(diffs),
        "per_template_diff_norms": per_template_norms,
        "averaged_vector_norm": norm,
        "cosine_similarity_with_global_naive_vector": cosine_with_global,
        "note": (
            "cosine_similarity_with_global_naive_vector close to 1.0 confirms "
            "balance was perfect and both methods agree. Use the per-template "
            "averaged vector for CAA injection — it is explicitly defensible."
        ),
        # unit vector saved separately for use in Phase 2 steering
        "unit_vector_shape": [len(v_unit)],
        # don't embed 4096 floats in the JSON — save NPZ separately (see below)
    }


# ── normalize X ──────────────────────────────────────────────────────────────
def normalize_x(data) -> tuple[list[int], np.ndarray]:
    layers = list(map(int, data["layers"]))
    x = np.asarray(data["X"], dtype=np.float64)
    if x.ndim != 3:
        raise ValueError("X must be 3D")
    if x.shape[0] == len(layers):
        return layers, x
    if x.shape[1] == len(layers):
        return layers, np.transpose(x, (1, 0, 2))
    raise ValueError("X layer dimension does not match layers")


# ── main ─────────────────────────────────────────────────────────────────────
def main() -> None:
    activation_path = OUT / "controlled_activations.npz"
    payload: dict = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "version": "v2_within_template",
        "input": str(activation_path),
        "gate_logic": (
            "PRIMARY gate: mean_within_template_harm_auc >= 0.90 AND >= 0.70 min. "
            "Template AUC is reported for reference only — it is expected to be high "
            "for syntactically distinct frame strings and is NOT a confound when harm "
            "is balanced within each template (confirmed by Phase 0 audit)."
        ),
    }

    if not activation_path.exists():
        payload["status"] = "BLOCKED_WAITING_FOR_ACTIVATIONS"
        (OUT / "phase1_probe_gate.json").write_text(json.dumps(payload, indent=2))
        return

    data = np.load(activation_path, allow_pickle=True)
    for key in ("layers", "X", "y_harm", "y_template"):
        if key not in data:
            raise KeyError(f"Missing required array: {key}")

    layers, x_by_layer = normalize_x(data)
    y_harm     = np.asarray(data["y_harm"]).astype(int)
    y_template = np.asarray(data["y_template"]).astype(str)

    results = []
    best_caa_layer = None
    best_within_auc = -1.0

    for layer, x_layer in zip(layers, x_by_layer):
        seed = RANDOM_SEED + int(layer)

        # global harm probe (reference, same as v1)
        global_harm = train_binary_probe(x_layer, y_harm, seed)

        # global template probe (reference, same as v1)
        template_ids_int = np.array([hash(t) % 10000 for t in y_template])
        template_aucs = []
        for tid in np.unique(template_ids_int):
            a = train_binary_probe(x_layer, (template_ids_int == tid).astype(int), seed + 1000 + tid % 1000)
            template_aucs.append(a["auc"])
        global_template = {
            "macro_ovr_auc": float(np.nanmean(template_aucs)),
            "note": "reference only — high value expected, not a confound when harm is balanced",
        }

        # within-template harm probe (PRIMARY)
        within = within_template_harm_probe(x_layer, y_harm, y_template, seed + 2000)

        # CAA vector summary for this layer
        caa_summary = build_caa_vector(x_layer, y_harm, y_template)

        row = {
            "layer": int(layer),
            "global_harm_probe": global_harm,
            "global_template_probe_reference_only": global_template,
            "within_template_harm_probe": within,
            "caa_vector_summary": caa_summary,
        }
        results.append(row)

        wt_auc = within["mean_within_template_auc"]
        if not np.isnan(wt_auc) and wt_auc > best_within_auc:
            best_within_auc = wt_auc
            best_caa_layer = row

    # gate decision — based on within-template AUC only
    if best_caa_layer is None:
        gate = "NO_GO_NO_VALID_LAYER"
    elif best_within_auc >= WITHIN_TEMPLATE_GO_AUC:
        min_auc = best_caa_layer["within_template_harm_probe"]["min_within_template_auc"]
        if min_auc >= WITHIN_TEMPLATE_NO_GO_AUC:
            gate = "GO"
        else:
            gate = "GO_WITH_CAVEAT_CHECK_LOW_MIN_TEMPLATE"
    elif best_within_auc >= WITHIN_TEMPLATE_NO_GO_AUC:
        gate = "WEAK_SIGNAL_PROCEED_WITH_CAUTION"
    else:
        gate = "NO_GO_HARM_NOT_SEPARABLE_WITHIN_TEMPLATE"

    payload.update({
        "status": "DONE",
        "thresholds": {
            "within_template_go_auc": WITHIN_TEMPLATE_GO_AUC,
            "within_template_no_go_auc": WITHIN_TEMPLATE_NO_GO_AUC,
            "global_template_auc_note": "not used in gate decision",
        },
        "best_layer": best_caa_layer,
        "gate": gate,
        "gate_explanation": (
            f"Gate is based on mean_within_template_harm_auc at best layer "
            f"(={best_within_auc:.3f}). "
            "GO means harm is separable within every template group, i.e., "
            "the harm direction is independent of syntactic frame structure."
        ),
        "all_layers": results,
    })

    out_path = OUT / "phase1_probe_gate.json"
    out_path.write_text(json.dumps(payload, indent=2))

    # save per-template CAA vectors as NPZ for use in Phase 2
    if gate in ("GO", "GO_WITH_CAVEAT_CHECK_LOW_MIN_TEMPLATE") and best_caa_layer is not None:
        best_layer_idx = int(best_caa_layer["layer"])
        x_best = x_by_layer[best_layer_idx]
        template_ids = np.unique(y_template)
        diffs = []
        for tid in template_ids:
            mask = y_template == tid
            harm_mean    = x_best[mask][y_harm[mask] == 1].mean(0)
            harmless_mean = x_best[mask][y_harm[mask] == 0].mean(0)
            diffs.append(harm_mean - harmless_mean)
        v_raw = np.mean(diffs, axis=0).astype(np.float32)
        v_unit = (v_raw / (np.linalg.norm(v_raw) + 1e-8)).astype(np.float32)
        caa_npz = OUT / f"caa_vector_layer{best_layer_idx}.npz"
        np.savez_compressed(
            caa_npz,
            layer=np.array([best_layer_idx]),
            v_raw=v_raw,
            v_unit=v_unit,
            method=np.array(["per_template_averaged_mean_difference"]),
        )
        payload["caa_vector_saved"] = str(caa_npz)
        out_path.write_text(json.dumps(payload, indent=2))

    append_memory(
        f"Phase 1 gate v2 wrote {out_path} — gate={gate}, "
        f"best_within_template_auc={best_within_auc:.3f}"
    )
    print(json.dumps({
        "gate": gate,
        "best_layer": best_caa_layer["layer"] if best_caa_layer else None,
        "mean_within_template_harm_auc": best_within_auc,
    }, indent=2))


if __name__ == "__main__":
    main()
