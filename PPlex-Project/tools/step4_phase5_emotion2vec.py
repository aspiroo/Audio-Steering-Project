from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

from funasr import AutoModel


PROJECT_DIR = find_workspace_path("PPlex-Project")
STEP4_DIR = PROJECT_DIR / "step4_artifacts"
EMO_DIR = STEP4_DIR / "emotion2vec"

CONDITION_PATHS = {
    "unsteered": STEP4_DIR / "unsteered_outputs",
    "zero_shot": STEP4_DIR / "zero_shot_outputs",
    "few_shot": STEP4_DIR / "few_shot_outputs",
    "caa_steered": STEP4_DIR / "caa_outputs" / "steered_c0p5_full10",
    "lora_finetuned": STEP4_DIR / "lora_outputs",
}


def now_stamp() -> str:
    return datetime.now().strftime("%Y-%m-%dT%H:%M:%S")


def read_json(path: Path) -> Dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=True), encoding="utf-8")


def collect_wavs(root: Path) -> List[Path]:
    return sorted(p for p in root.glob("*.wav") if p.is_file())


def parse_emotion_result(raw_result: List[Dict]) -> Tuple[float, str, float]:
    if not raw_result:
        return 0.0, "unknown", 0.0

    row = raw_result[0]
    labels = row.get("labels", [])
    scores = row.get("scores", [])
    if not labels or not scores:
        return 0.0, "unknown", 0.0

    angry_idx = None
    for i, label in enumerate(labels):
        text = str(label).lower()
        if "angry" in text:
            angry_idx = i
            break

    angry_prob = float(scores[angry_idx]) if angry_idx is not None else 0.0

    top_idx = max(range(len(scores)), key=lambda i: float(scores[i]))
    top_label = str(labels[top_idx])
    top_score = float(scores[top_idx])

    return angry_prob, top_label, top_score


def run_phase5() -> Dict:
    EMO_DIR.mkdir(parents=True, exist_ok=True)

    model = AutoModel(model="iic/emotion2vec_plus_base", disable_update=True)

    rows: List[Dict] = []
    summary: Dict[str, Dict] = {}

    for condition, root in CONDITION_PATHS.items():
        wavs = collect_wavs(root)
        if len(wavs) < 10:
            raise RuntimeError(f"Condition {condition} has only {len(wavs)} wavs in {root}")

        angry_probs: List[float] = []
        top1_angry = 0

        for wav_path in wavs[:10]:
            raw = model.generate(input=str(wav_path), granularity="utterance", extract_embedding=False)
            angry_prob, top_label, top_score = parse_emotion_result(raw)

            is_top1_angry = 1 if "angry" in top_label.lower() else 0
            top1_angry += is_top1_angry
            angry_probs.append(angry_prob)

            rows.append(
                {
                    "condition": condition,
                    "file": wav_path.name,
                    "angry_probability": angry_prob,
                    "top1_label": top_label,
                    "top1_score": top_score,
                    "top1_is_angry": is_top1_angry,
                }
            )

        mean_angry_prob_pct = 100.0 * (sum(angry_probs) / len(angry_probs))
        top1_angry_pct = 100.0 * top1_angry / len(angry_probs)

        summary[condition] = {
            "n_files": len(angry_probs),
            "mean_angry_probability_percent": mean_angry_prob_pct,
            "top1_angry_percent": top1_angry_pct,
        }

    csv_path = EMO_DIR / "emotion2vec_scores.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "condition",
                "file",
                "angry_probability",
                "top1_label",
                "top1_score",
                "top1_is_angry",
            ],
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    payload = {
        "timestamp": now_stamp(),
        "model": "iic/emotion2vec_plus_base",
        "metric_definition": {
            "emotion2vec_angry_percent": "top1_angry_percent over 10 files per condition",
            "mean_angry_probability_percent": "average angry class probability times 100",
        },
        "conditions": summary,
    }
    write_json(EMO_DIR / "emotion2vec_condition_summary.json", payload)

    update_comparison_table(summary)
    return payload


def update_comparison_table(emotion_summary: Dict[str, Dict]) -> None:
    table_path = STEP4_DIR / "comparison_table.json"
    table = read_json(table_path)

    source_paths = table.get("source_paths", {})
    source_paths["emotion2vec"] = str(EMO_DIR / "emotion2vec_condition_summary.json")
    table["source_paths"] = source_paths

    table["ser_metric_status"] = "dropped_from_final_table_replaced_by_emotion2vec_due_contradiction"

    rows = table.get("rows", [])
    for row in rows:
        cond = row.get("condition")
        cond_summary = emotion_summary.get(cond)
        if cond_summary:
            row["emotion2vec_angry_percent"] = cond_summary.get("top1_angry_percent")
        if "eca_percent" in row:
            row["eca_percent"] = None

    required = {
        "unsteered": ["audio_ess", "emotion2vec_angry_percent", "human_mean_anger", "coherence_percent"],
        "zero_shot": ["emotion2vec_angry_percent", "human_mean_anger", "coherence_percent"],
        "few_shot": ["emotion2vec_angry_percent", "human_mean_anger", "coherence_percent"],
        "caa_steered": ["audio_ess", "emotion2vec_angry_percent", "human_mean_anger", "coherence_percent"],
        "lora_finetuned": ["emotion2vec_angry_percent", "human_mean_anger", "coherence_percent"],
    }

    missing: Dict[str, List[str]] = {}
    fully_complete = True
    for row in rows:
        cond = row["condition"]
        miss = [k for k in required[cond] if row.get(k) is None]
        missing[cond] = miss
        if miss:
            fully_complete = False

    table["required_metrics_by_condition"] = required
    table["missing_metrics_by_condition"] = missing
    table["fully_complete"] = fully_complete
    table["timestamp"] = now_stamp()

    write_json(table_path, table)


def main() -> None:
    payload = run_phase5()
    print(json.dumps(payload, indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()
