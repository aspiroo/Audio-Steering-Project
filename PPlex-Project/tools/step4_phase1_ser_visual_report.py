from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


PROJECT_DIR = find_workspace_path("PPlex-Project")
STEP4_DIR = PROJECT_DIR / "step4_artifacts"
SER_DIR = STEP4_DIR / "ser_classifier"
REPORT_DIR = SER_DIR / "phase1_report"
PLOTS_DIR = REPORT_DIR / "plots"


def now_stamp() -> str:
    return datetime.now().strftime("%Y-%m-%dT%H:%M:%S")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    inversion_path = SER_DIR / "inversion_check_phase1.json"
    if not inversion_path.exists():
        raise FileNotFoundError(f"Missing Phase 1 inversion output: {inversion_path}")

    report = read_json(inversion_path)

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    full_eval = report["full_test_eval"]
    hvs = report["human_vs_ser_signal"]

    acc = float(full_eval["accuracy"])
    swapped_acc = float(full_eval["swapped_accuracy"])

    cm = full_eval["confusion_matrix"]
    cm_matrix = [
        [int(cm["tn_calm_as_calm"]), int(cm["fp_calm_as_angry"])],
        [int(cm["fn_angry_as_calm"]), int(cm["tp_angry_as_angry"])],
    ]

    cm_sw = full_eval["swapped_confusion_matrix"]
    cm_sw_matrix = [
        [int(cm_sw["tn_calm_as_calm"]), int(cm_sw["fp_calm_as_angry"])],
        [int(cm_sw["fn_angry_as_calm"]), int(cm_sw["tp_angry_as_angry"])],
    ]

    # Summary table artifact.
    summary_rows = [
        {"metric": "test_size", "value": int(report["test_set"]["size"]), "notes": "full test split"},
        {"metric": "accuracy", "value": acc, "notes": "SER classifier"},
        {"metric": "swapped_accuracy", "value": swapped_acc, "notes": "if labels were flipped"},
        {
            "metric": "inversion_likely",
            "value": bool(full_eval["inversion_likely"]),
            "notes": "phase1 inversion decision signal",
        },
        {
            "metric": "human_unsteered_mean_anger",
            "value": float(hvs["human_unsteered_mean_anger"]),
            "notes": "human eval",
        },
        {
            "metric": "human_caa_mean_anger",
            "value": float(hvs["human_caa_mean_anger"]),
            "notes": "human eval",
        },
        {
            "metric": "ser_unsteered_eca_percent",
            "value": float(hvs["ser_unsteered_eca_percent"]),
            "notes": "SER ECA",
        },
        {
            "metric": "ser_caa_eca_percent",
            "value": float(hvs["ser_caa_eca_percent"]),
            "notes": "SER ECA",
        },
        {
            "metric": "human_vs_ser_contradiction",
            "value": bool(hvs["contradiction"]),
            "notes": "phase1 contradiction signal",
        },
        {"metric": "phase1_decision", "value": report["decision"], "notes": "final phase1 verdict"},
    ]

    summary_df = pd.DataFrame(summary_rows)
    summary_csv_path = REPORT_DIR / "phase1_ser_summary_table.csv"
    summary_df.to_csv(summary_csv_path, index=False)

    # Accuracy comparison bar chart.
    fig, ax = plt.subplots(figsize=(6, 4))
    labels = ["original", "swapped"]
    vals = [acc, swapped_acc]
    ax.bar(labels, vals, color=["#2b8cbe", "#de2d26"])
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel("Accuracy")
    ax.set_title("Phase 1 SER inversion check: accuracy vs swapped")
    for i, v in enumerate(vals):
        ax.text(i, v + 0.02, f"{v:.3f}", ha="center", va="bottom")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "phase1_accuracy_vs_swapped.png", dpi=150)
    plt.close(fig)

    # Confusion matrix heatmap (original).
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm_matrix, cmap="Blues")
    ax.set_title("Phase 1 confusion matrix (original labels)")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_xticks([0, 1], labels=["calm", "angry"])
    ax.set_yticks([0, 1], labels=["calm", "angry"])
    for r in range(2):
        for c in range(2):
            ax.text(c, r, str(cm_matrix[r][c]), ha="center", va="center", color="black")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "phase1_confusion_matrix_original.png", dpi=150)
    plt.close(fig)

    # Confusion matrix heatmap (swapped).
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm_sw_matrix, cmap="Reds")
    ax.set_title("Phase 1 confusion matrix (swapped labels)")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_xticks([0, 1], labels=["calm", "angry"])
    ax.set_yticks([0, 1], labels=["calm", "angry"])
    for r in range(2):
        for c in range(2):
            ax.text(c, r, str(cm_sw_matrix[r][c]), ha="center", va="center", color="black")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "phase1_confusion_matrix_swapped.png", dpi=150)
    plt.close(fig)

    # Human-vs-SER contradiction chart.
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    axes[0].bar(["unsteered", "caa_steered"], [hvs["human_unsteered_mean_anger"], hvs["human_caa_mean_anger"]], color="#31a354")
    axes[0].set_title("Human mean anger")
    axes[0].set_ylabel("Mean anger")

    axes[1].bar(["unsteered", "caa_steered"], [hvs["ser_unsteered_eca_percent"], hvs["ser_caa_eca_percent"]], color="#756bb1")
    axes[1].set_title("SER ECA percent")
    axes[1].set_ylabel("ECA %")
    axes[1].set_ylim(0, 100)

    fig.suptitle("Phase 1 contradiction diagnostic: Human vs SER")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "phase1_human_vs_ser_contradiction.png", dpi=150)
    plt.close(fig)

    report_payload = {
        "timestamp": now_stamp(),
        "source_inversion_json": str(inversion_path),
        "summary_table_csv": str(summary_csv_path),
        "plots": [
            str(PLOTS_DIR / "phase1_accuracy_vs_swapped.png"),
            str(PLOTS_DIR / "phase1_confusion_matrix_original.png"),
            str(PLOTS_DIR / "phase1_confusion_matrix_swapped.png"),
            str(PLOTS_DIR / "phase1_human_vs_ser_contradiction.png"),
        ],
        "decision": report["decision"],
    }

    (REPORT_DIR / "phase1_ser_visual_report.json").write_text(
        json.dumps(report_payload, indent=2, ensure_ascii=True), encoding="utf-8"
    )

    print(json.dumps(report_payload, indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()
