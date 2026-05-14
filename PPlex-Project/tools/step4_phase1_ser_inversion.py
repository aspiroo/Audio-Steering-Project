from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Dict

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix


PROJECT_DIR = find_workspace_path("PPlex-Project")
STEP4_DIR = PROJECT_DIR / "step4_artifacts"
SER_DIR = STEP4_DIR / "ser_classifier"


def now_stamp() -> str:
    return datetime.now().strftime("%Y-%m-%dT%H:%M:%S")


def read_json(path: Path) -> Dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Dict) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=True), encoding="utf-8")


def build_classifier(input_dim: int) -> nn.Module:
    # Reconstruct the architecture used during Step F training.
    model = nn.Sequential(
        nn.LayerNorm(input_dim),
        nn.Linear(input_dim, 128),
        nn.ReLU(),
        nn.Dropout(0.2),
        nn.Linear(128, 2),
    )
    return model


def evaluate_inversion() -> Dict:
    ckpt_path = SER_DIR / "ser_classifier_checkpoint.pt"
    x_path = SER_DIR / "X_test.npy"
    y_path = SER_DIR / "y_test.npy"

    if not ckpt_path.exists() or not x_path.exists() or not y_path.exists():
        raise FileNotFoundError("Missing checkpoint or cached test tensors in step4_artifacts/ser_classifier")

    ckpt = torch.load(ckpt_path, map_location="cpu")
    input_dim = int(ckpt["input_dim"])
    class_names = ckpt.get("class_names", ["calm", "angry"])

    model = build_classifier(input_dim)
    model.load_state_dict(ckpt["classifier_state_dict"], strict=True)
    model.eval()

    x_test = np.load(x_path).astype(np.float32)
    y_test = np.load(y_path).astype(np.int64)

    with torch.no_grad():
        logits = model(torch.from_numpy(x_test))
        preds = torch.argmax(logits, dim=1).cpu().numpy().astype(np.int64)

    swapped_preds = 1 - preds

    acc = float((preds == y_test).mean())
    swapped_acc = float((swapped_preds == y_test).mean())

    cm = confusion_matrix(y_test, preds, labels=[0, 1])
    cm_swapped = confusion_matrix(y_test, swapped_preds, labels=[0, 1])

    tn, fp, fn, tp = [int(v) for v in cm.ravel()]
    stn, sfp, sfn, stp = [int(v) for v in cm_swapped.ravel()]

    # Sanity subset requested in triage protocol: 10 calm + 10 angry from test split.
    calm_idx = np.where(y_test == 0)[0][:10]
    angry_idx = np.where(y_test == 1)[0][:10]
    subset_idx = np.concatenate([calm_idx, angry_idx])
    subset_y = y_test[subset_idx]
    subset_pred = preds[subset_idx]
    subset_swapped = swapped_preds[subset_idx]

    subset_acc = float((subset_pred == subset_y).mean()) if subset_idx.size else None
    subset_swapped_acc = float((subset_swapped == subset_y).mean()) if subset_idx.size else None

    human_summary = read_json(STEP4_DIR / "human_eval" / "human_summary.json")
    cond_eca = read_json(SER_DIR / "condition_eca.json")

    human_un = human_summary.get("condition_summary", {}).get("unsteered", {}).get("mean_anger")
    human_caa = human_summary.get("condition_summary", {}).get("caa_steered", {}).get("mean_anger")
    eca_un = cond_eca.get("conditions", {}).get("unsteered", {}).get("eca_percent")
    eca_caa = cond_eca.get("conditions", {}).get("caa_steered", {}).get("eca_percent")

    contradiction = False
    if None not in (human_un, human_caa, eca_un, eca_caa):
        contradiction = (human_caa > human_un) and (eca_caa < eca_un)

    inversion_likely = swapped_acc > acc

    report = {
        "timestamp": now_stamp(),
        "class_names": class_names,
        "test_set": {
            "size": int(y_test.shape[0]),
            "class_counts": {
                "calm_label_0": int((y_test == 0).sum()),
                "angry_label_1": int((y_test == 1).sum()),
            },
        },
        "full_test_eval": {
            "accuracy": acc,
            "swapped_accuracy": swapped_acc,
            "inversion_likely": bool(inversion_likely),
            "confusion_matrix": {
                "tn_calm_as_calm": tn,
                "fp_calm_as_angry": fp,
                "fn_angry_as_calm": fn,
                "tp_angry_as_angry": tp,
            },
            "swapped_confusion_matrix": {
                "tn_calm_as_calm": stn,
                "fp_calm_as_angry": sfp,
                "fn_angry_as_calm": sfn,
                "tp_angry_as_angry": stp,
            },
        },
        "subset_20_eval": {
            "n": int(subset_idx.size),
            "accuracy": subset_acc,
            "swapped_accuracy": subset_swapped_acc,
        },
        "human_vs_ser_signal": {
            "human_unsteered_mean_anger": human_un,
            "human_caa_mean_anger": human_caa,
            "ser_unsteered_eca_percent": eca_un,
            "ser_caa_eca_percent": eca_caa,
            "contradiction": bool(contradiction),
        },
        "decision": (
            "no_label_inversion_detected_drop_or_replace_ser_metric"
            if (not inversion_likely and contradiction)
            else "label_inversion_detected_apply_prediction_flip"
            if inversion_likely
            else "no_label_inversion_detected"
        ),
    }

    write_json(SER_DIR / "inversion_check.json", report)
    write_json(SER_DIR / "inversion_check_phase1.json", report)
    return report


def main() -> None:
    report = evaluate_inversion()
    print(json.dumps(report, indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()
