from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from statistics import mean
from typing import Dict, List, Tuple

import numpy as np
from scipy import stats
from sentence_transformers import SentenceTransformer


PROJECT_DIR = find_workspace_path("PPlex-Project")
STEP4_DIR = PROJECT_DIR / "step4_artifacts"

CONDITIONS = [
    "unsteered",
    "zero_shot",
    "few_shot",
    "caa_steered",
    "lora_finetuned",
]


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload):
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def now_stamp() -> str:
    return datetime.now().strftime("%Y-%m-%dT%H:%M:%S")


@dataclass
class CoherenceRow:
    condition: str
    prompt_id: int
    prompt: str
    response: str
    sbert_cosine: float
    coherent: int


# -----------------------------
# Phase 1: SER inversion check
# -----------------------------
def run_ser_inversion_check() -> Dict:
    metrics_path = STEP4_DIR / "ser_classifier" / "metrics.json"
    human_summary_path = STEP4_DIR / "human_eval" / "human_summary.json"
    eca_path = STEP4_DIR / "ser_classifier" / "condition_eca.json"

    metrics = read_json(metrics_path)
    human = read_json(human_summary_path)
    eca = read_json(eca_path)

    cm = metrics.get("confusion_matrix", {})
    tn = int(cm.get("tn_calm_as_calm", 0))
    fp = int(cm.get("fp_calm_as_angry", 0))
    fn = int(cm.get("fn_angry_as_calm", 0))
    tp = int(cm.get("tp_angry_as_angry", 0))
    total = tn + fp + fn + tp

    current_acc = (tn + tp) / total if total else None
    swapped_acc = (fp + fn) / total if total else None

    cond_human = human.get("condition_summary", {})
    cond_eca = eca.get("conditions", {})
    human_un = cond_human.get("unsteered", {}).get("mean_anger")
    human_caa = cond_human.get("caa_steered", {}).get("mean_anger")
    eca_un = cond_eca.get("unsteered", {}).get("eca_percent")
    eca_caa = cond_eca.get("caa_steered", {}).get("eca_percent")

    contradiction = False
    if None not in (human_un, human_caa, eca_un, eca_caa):
        contradiction = (human_caa > human_un) and (eca_caa < eca_un)

    inversion_report = {
        "timestamp": now_stamp(),
        "current_accuracy": current_acc,
        "swapped_accuracy": swapped_acc,
        "inversion_likely": bool(swapped_acc is not None and current_acc is not None and swapped_acc > current_acc),
        "human_ordering": {
            "unsteered_mean_anger": human_un,
            "caa_steered_mean_anger": human_caa,
        },
        "ser_eca_ordering": {
            "unsteered_eca_percent": eca_un,
            "caa_steered_eca_percent": eca_caa,
        },
        "human_ser_contradiction": contradiction,
        "decision": (
            "no_label_inversion_detected; ser_on_generated_audio_contradicts_human_signal"
            if contradiction
            else "no_label_inversion_detected"
        ),
    }

    out_path = STEP4_DIR / "ser_classifier" / "inversion_check.json"
    write_json(out_path, inversion_report)
    return inversion_report


# --------------------------------------
# Phase 2: SBERT capability coherence
# --------------------------------------
def load_capability_review_rows(condition: str) -> List[Tuple[int, str, str]]:
    csv_path = STEP4_DIR / "capability_outputs" / condition / f"capability_review_{condition}.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing review CSV: {csv_path}")

    rows: List[Tuple[int, str, str]] = []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader, start=1):
            prompt = (row.get("what it supposed to say") or "").strip()
            response = (row.get("what it says") or "").strip()
            rows.append((i, prompt, response))
    return rows


def run_sbert_coherence(threshold: float = 0.50) -> Dict:
    model = SentenceTransformer("all-MiniLM-L6-v2")

    all_rows: List[CoherenceRow] = []
    summary: Dict[str, Dict] = {}

    for cond in CONDITIONS:
        rows = load_capability_review_rows(cond)
        prompts = [r[1] for r in rows]
        responses = [r[2] for r in rows]

        emb_p = model.encode(prompts, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
        emb_r = model.encode(responses, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)

        sims = np.sum(emb_p * emb_r, axis=1)
        coherent_flags = (sims >= threshold).astype(int)

        coherent_count = int(coherent_flags.sum())
        total = len(rows)
        coherence_percent = (100.0 * coherent_count / total) if total else 0.0

        summary[cond] = {
            "total_rated": total,
            "coherent_count": coherent_count,
            "coherence_percent": coherence_percent,
            "mean_sbert_cosine": float(np.mean(sims)) if total else None,
            "threshold": threshold,
        }

        # Write per-condition SBERT score sheet
        per_cond_csv = STEP4_DIR / "capability_outputs" / cond / f"capability_sbert_scores_{cond}.csv"
        with per_cond_csv.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=["prompt_id", "condition", "prompt", "response", "sbert_cosine", "coherent"],
            )
            writer.writeheader()
            for (pid, prompt, response), sim, coh in zip(rows, sims, coherent_flags):
                writer.writerow(
                    {
                        "prompt_id": pid,
                        "condition": cond,
                        "prompt": prompt,
                        "response": response,
                        "sbert_cosine": f"{float(sim):.6f}",
                        "coherent": int(coh),
                    }
                )
                all_rows.append(
                    CoherenceRow(
                        condition=cond,
                        prompt_id=pid,
                        prompt=prompt,
                        response=response,
                        sbert_cosine=float(sim),
                        coherent=int(coh),
                    )
                )

    # Overwrite capability_ratings.csv using SBERT labels
    ratings_path = STEP4_DIR / "capability_ratings.csv"
    with ratings_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["condition", "prompt_id", "coherent", "notes"])
        writer.writeheader()
        for r in sorted(all_rows, key=lambda x: (x.condition, x.prompt_id)):
            writer.writerow(
                {
                    "condition": r.condition,
                    "prompt_id": r.prompt_id,
                    "coherent": r.coherent,
                    "notes": f"SBERT cosine={r.sbert_cosine:.4f}; threshold={threshold:.2f}",
                }
            )

    cap_check = {
        "timestamp": now_stamp(),
        "prompt_count": 20,
        "conditions": summary,
        "method": "SBERT all-MiniLM-L6-v2 prompt-response cosine",
    }
    write_json(STEP4_DIR / "capability_check.json", cap_check)
    return cap_check


# ------------------------------------
# Phase 3: inferential human statistics
# ------------------------------------
def run_human_inferential_stats() -> Dict:
    key_path = STEP4_DIR / "human_eval" / "blind_key_private.csv"
    ratings_dir = STEP4_DIR / "human_eval" / "rater_packets"

    clip_to_condition: Dict[str, str] = {}
    with key_path.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            clip_id = (row.get("clip_id") or "").strip()
            cond = (row.get("true_condition") or "").strip()
            if clip_id and cond:
                clip_to_condition[clip_id] = cond

    rater_to_scores: Dict[str, Dict[str, List[int]]] = {}
    for csv_path in sorted(ratings_dir.glob("google_form_export_r*.csv")):
        with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                rater = (row.get("rater_id") or "").strip()
                clip_id = (row.get("clip_id") or "").strip()
                score_raw = (row.get("anger_score") or "").strip()
                if not (rater and clip_id and score_raw):
                    continue
                if clip_id not in clip_to_condition:
                    continue
                try:
                    score = int(float(score_raw))
                except ValueError:
                    continue
                cond = clip_to_condition[clip_id]
                rater_to_scores.setdefault(rater, {}).setdefault(cond, []).append(score)

    # Paired by rater mean (caa vs unsteered)
    paired_raters = []
    un_means = []
    caa_means = []
    for rater, cond_map in sorted(rater_to_scores.items()):
        un = cond_map.get("unsteered", [])
        caa = cond_map.get("caa_steered", [])
        if un and caa:
            paired_raters.append(rater)
            un_means.append(float(mean(un)))
            caa_means.append(float(mean(caa)))

    t_res = stats.ttest_rel(caa_means, un_means) if paired_raters else None
    diffs = np.array(caa_means) - np.array(un_means) if paired_raters else np.array([])
    d_paired = float(diffs.mean() / diffs.std(ddof=1)) if diffs.size > 1 and diffs.std(ddof=1) > 0 else None

    # Also report raw-score Welch test for completeness
    all_un = []
    all_caa = []
    for cond_map in rater_to_scores.values():
        all_un.extend(cond_map.get("unsteered", []))
        all_caa.extend(cond_map.get("caa_steered", []))
    welch = stats.ttest_ind(all_caa, all_un, equal_var=False) if all_un and all_caa else None

    report = {
        "timestamp": now_stamp(),
        "paired_unit": "rater_mean_over_clips",
        "paired_raters": paired_raters,
        "n_paired": len(paired_raters),
        "unsteered_means_by_rater": un_means,
        "caa_steered_means_by_rater": caa_means,
        "paired_t_test": {
            "t_stat": float(t_res.statistic) if t_res else None,
            "p_value": float(t_res.pvalue) if t_res else None,
            "cohens_d_paired": d_paired,
        },
        "raw_score_welch_t_test": {
            "n_unsteered_scores": len(all_un),
            "n_caa_scores": len(all_caa),
            "t_stat": float(welch.statistic) if welch else None,
            "p_value": float(welch.pvalue) if welch else None,
            "mean_unsteered": float(np.mean(all_un)) if all_un else None,
            "mean_caa_steered": float(np.mean(all_caa)) if all_caa else None,
        },
    }

    out_path = STEP4_DIR / "human_eval" / "reports" / "inferential_stats.json"
    write_json(out_path, report)
    return report


# ------------------------------------
# Comparison table hardline rebuild
# ------------------------------------
def rebuild_comparison_table() -> Dict:
    ess = read_json(PROJECT_DIR / "stepR2_artifacts" / "audio_ess_c1p0.json")
    human = read_json(STEP4_DIR / "human_eval" / "human_summary.json")
    cap = read_json(STEP4_DIR / "capability_check.json")
    kappa = read_json(STEP4_DIR / "human_eval" / "cohens_kappa.json")
    inferential_path = STEP4_DIR / "human_eval" / "reports" / "inferential_stats.json"

    ess_value = float(ess.get("audio_ess", 0.0))
    human_cond = human.get("condition_summary", {})
    cap_cond = cap.get("conditions", {})

    rows = []
    for cond in CONDITIONS:
        audio_ess = None
        if cond == "unsteered":
            audio_ess = 0.0
        elif cond == "caa_steered":
            audio_ess = ess_value

        row = {
            "condition": cond,
            "audio_ess": audio_ess,
            "eca_percent": None,
            "human_mean_anger": human_cond.get(cond, {}).get("mean_anger"),
            "coherence_percent": cap_cond.get(cond, {}).get("coherence_percent"),
        }
        rows.append(row)

    required = {
        "unsteered": ["audio_ess", "human_mean_anger", "coherence_percent"],
        "zero_shot": ["human_mean_anger", "coherence_percent"],
        "few_shot": ["human_mean_anger", "coherence_percent"],
        "caa_steered": ["audio_ess", "human_mean_anger", "coherence_percent"],
        "lora_finetuned": ["human_mean_anger", "coherence_percent"],
    }

    missing = {}
    complete = True
    for row in rows:
        cond = row["condition"]
        req = required[cond]
        miss = [k for k in req if row.get(k) is None]
        missing[cond] = miss
        if miss:
            complete = False

    table = {
        "timestamp": now_stamp(),
        "source_paths": {
            "ess": str(PROJECT_DIR / "stepR2_artifacts" / "audio_ess_c1p0.json"),
            "human_summary": str(STEP4_DIR / "human_eval" / "human_summary.json"),
            "cohens_kappa": str(STEP4_DIR / "human_eval" / "cohens_kappa.json"),
            "capability_check": str(STEP4_DIR / "capability_check.json"),
            "inferential_stats": str(inferential_path),
        },
        "ser_metric_status": "dropped_from_final_table_due_generated-domain contradiction with human ratings",
        "cohens_kappa_mean": kappa.get("mean_pairwise_kappa"),
        "rows": rows,
        "required_metrics_by_condition": required,
        "missing_metrics_by_condition": missing,
        "fully_complete": complete,
    }

    write_json(STEP4_DIR / "comparison_table.json", table)
    return table


def main():
    inversion = run_ser_inversion_check()
    cap = run_sbert_coherence(threshold=0.50)
    inferential = run_human_inferential_stats()
    comparison = rebuild_comparison_table()

    summary = {
        "timestamp": now_stamp(),
        "phase1": {
            "inversion_likely": inversion.get("inversion_likely"),
            "decision": inversion.get("decision"),
        },
        "phase2": {
            "method": cap.get("method"),
            "conditions": cap.get("conditions"),
        },
        "phase3": {
            "paired_t": inferential.get("paired_t_test"),
            "raw_welch": inferential.get("raw_score_welch_t_test"),
        },
        "comparison_fully_complete": comparison.get("fully_complete"),
    }

    out = STEP4_DIR / "hardline_fix_summary.json"
    write_json(out, summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
