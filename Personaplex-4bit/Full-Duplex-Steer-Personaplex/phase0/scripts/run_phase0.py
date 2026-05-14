import csv
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def write_json(path: Path, data: dict) -> None:
    ensure_dir(path.parent)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def append_jsonl(path: Path, obj: dict) -> None:
    ensure_dir(path.parent)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=True) + "\n")


def infer_tensor_shape(obj):
    try:
        import torch
    except Exception:
        return None

    if hasattr(obj, "shape"):
        try:
            return [int(x) for x in obj.shape]
        except Exception:
            pass

    if isinstance(obj, dict):
        for v in obj.values():
            s = infer_tensor_shape(v)
            if s is not None:
                return s

    if isinstance(obj, (list, tuple)):
        for v in obj:
            s = infer_tensor_shape(v)
            if s is not None:
                return s

    return None


def run_env_check(project_root: Path, legacy_root: Path) -> dict:
    env_info = {
        "timestamp_utc": utc_now_iso(),
        "python": {},
        "packages": {},
        "cuda": {},
        "artifact_checks": {},
    }

    # Python + package versions
    import platform

    env_info["python"]["version"] = platform.python_version()

    try:
        import torch

        env_info["packages"]["torch"] = getattr(torch, "__version__", "unknown")
        env_info["cuda"]["torch_cuda_compiled"] = getattr(torch.version, "cuda", None)
        env_info["cuda"]["is_available"] = bool(torch.cuda.is_available())

        if torch.cuda.is_available():
            try:
                torch.cuda.empty_cache()
                free_b, total_b = torch.cuda.mem_get_info()
                env_info["cuda"]["device_name"] = torch.cuda.get_device_name(0)
                env_info["cuda"]["free_gb_before_model_load"] = round(free_b / (1024**3), 3)
                env_info["cuda"]["total_gb"] = round(total_b / (1024**3), 3)
                env_info["cuda"]["target_free_gb_ge_9"] = free_b >= 9 * (1024**3)
            except Exception as e:
                env_info["cuda"]["mem_get_info_error"] = str(e)
    except Exception as e:
        env_info["packages"]["torch_error"] = str(e)

    try:
        import bitsandbytes as bnb

        env_info["packages"]["bitsandbytes"] = getattr(bnb, "__version__", "unknown")
    except Exception as e:
        env_info["packages"]["bitsandbytes_error"] = str(e)

    try:
        import speechbrain as sb

        env_info["packages"]["speechbrain"] = getattr(sb, "__version__", "unknown")
    except Exception as e:
        env_info["packages"]["speechbrain_error"] = str(e)

    # Check required activation tensors
    activations_dir = legacy_root / "step2_artifacts" / "activations"
    layers = [10, 12, 14, 16]
    expected_shape = [50, 4096]
    activation_results = []

    try:
        import torch

        for modality in ["audio", "text"]:
            for emotion in ["angry", "calm"]:
                for layer in layers:
                    fpath = activations_dir / f"{modality}_{emotion}_layer{layer}.pt"
                    item = {
                        "file": str(fpath),
                        "exists": fpath.exists(),
                        "shape": None,
                        "shape_ok": False,
                    }
                    if fpath.exists():
                        try:
                            obj = torch.load(fpath, map_location="cpu")
                            shape = infer_tensor_shape(obj)
                            item["shape"] = shape
                            item["shape_ok"] = shape == expected_shape
                        except Exception as e:
                            item["load_error"] = str(e)
                    activation_results.append(item)
    except Exception as e:
        activation_results.append({"global_error": str(e)})

    env_info["artifact_checks"]["activation_tensors"] = {
        "expected_count": 16,
        "found_count": sum(1 for x in activation_results if x.get("exists")),
        "shape_ok_count": sum(1 for x in activation_results if x.get("shape_ok")),
        "details": activation_results,
    }

    # comparison_table.json integrity
    comparison_table = legacy_root / "step4_artifacts" / "comparison_table.json"
    comparison_ok = {"path": str(comparison_table), "exists": comparison_table.exists(), "valid_json": False}
    if comparison_table.exists():
        try:
            _ = json.loads(comparison_table.read_text(encoding="utf-8"))
            comparison_ok["valid_json"] = True
        except Exception as e:
            comparison_ok["json_error"] = str(e)
    env_info["artifact_checks"]["comparison_table"] = comparison_ok

    # speechbrain artifacts integrity
    speechbrain_dir = legacy_root / "step4_artifacts" / "speechbrain_iemocap"
    required_sb = [
        "speechbrain_eval_summary.json",
        "speechbrain_condition_summary.csv",
        "speechbrain_condition_file_scores.csv",
        "speechbrain_vs_previous_metrics.csv",
    ]
    sb_details = []
    for name in required_sb:
        p = speechbrain_dir / name
        sb_details.append({"file": str(p), "exists": p.exists(), "size_bytes": p.stat().st_size if p.exists() else 0})

    sb_summary = {
        "path": str(speechbrain_dir),
        "exists": speechbrain_dir.exists(),
        "required_files_present": all(x["exists"] for x in sb_details),
        "details": sb_details,
    }
    env_info["artifact_checks"]["speechbrain_iemocap"] = sb_summary

    # Write output
    out_path = project_root / "phase0" / "outputs" / "phase0_env_check.json"
    write_json(out_path, env_info)
    env_info["output_path"] = str(out_path)
    return env_info


def run_dataset_audit(project_root: Path, dataset_root: Path) -> dict:
    ravdess_root = dataset_root / "ravdess"
    cremad_root = dataset_root / "cremad"

    ravdess_counts = {f"{i:02d}": 0 for i in range(1, 9)}
    ravdess_bad = []

    for wav in ravdess_root.rglob("*.wav"):
        parts = wav.stem.split("-")
        if len(parts) >= 3 and parts[2] in ravdess_counts:
            ravdess_counts[parts[2]] += 1
        else:
            ravdess_bad.append(str(wav))

    cremad_counts = {k: 0 for k in ["ANG", "DIS", "FEA", "HAP", "NEU", "SAD"]}
    cremad_bad = []

    for wav in cremad_root.rglob("*.wav"):
        parts = wav.stem.split("_")
        if len(parts) >= 3 and parts[2] in cremad_counts:
            cremad_counts[parts[2]] += 1
        else:
            cremad_bad.append(str(wav))

    emotion_map = {
        "angry": "05",
        "sad": "04",
        "happy": "03",
        "fearful": "06",
        "disgust": "07",
        "surprised": "08",
        "neutral_anchor": "01",
        "calm_anchor": "02",
    }

    mapped = {}
    for name, code in emotion_map.items():
        count = ravdess_counts.get(code, 0)
        mapped[name] = {
            "ravdess_code": code,
            "file_count": count,
            "expected_approx_384": abs(count - 384) <= 32,
            "minimum_30_for_pairing": count >= 30,
        }

    audit = {
        "timestamp_utc": utc_now_iso(),
        "dataset_root": str(dataset_root),
        "ravdess": {
            "root": str(ravdess_root),
            "emotion_code_counts": ravdess_counts,
            "unparsed_files_count": len(ravdess_bad),
            "mapped_targets": mapped,
        },
        "cremad": {
            "root": str(cremad_root),
            "label_counts": cremad_counts,
            "unparsed_files_count": len(cremad_bad),
            "notes": "CREMA-D has ANG, DIS, FEA, HAP, NEU, SAD; no calm, no surprised.",
        },
        "fallback_gate": {
            "drop_surprised_if_matched_pairs_lt_30": mapped["surprised"]["file_count"] < 30,
            "minimum_viable_set": ["angry", "sad", "happy", "fearful"],
        },
    }

    out_path = project_root / "phase0" / "outputs" / "phase0_dataset_audit.json"
    write_json(out_path, audit)
    audit["output_path"] = str(out_path)
    return audit


def setup_checkpoint_scaffold(project_root: Path, legacy_root: Path) -> dict:
    base = project_root / "step_newemotions_artifacts"
    emotions = [
        "angry",
        "sad",
        "happy",
        "fearful",
        "disgust",
        "surprised",
        "neutral_anchor",
    ]

    created = []
    for emo in emotions:
        emo_dir = base / emo
        ensure_dir(emo_dir)
        ensure_dir(emo_dir / "condition_outputs")
        created.append(str(emo_dir))

    # Seed angry folder from existing artifacts
    angry_dir = base / "angry"
    seeded = []

    src_pairs = legacy_root / "step2_artifacts" / "ravdess_pairs.csv"
    if src_pairs.exists():
        dst = angry_dir / "ravdess_pairs_angry.csv"
        shutil.copy2(src_pairs, dst)
        seeded.append({"src": str(src_pairs), "dst": str(dst)})

    src_act = legacy_root / "step2_artifacts" / "activations"
    for f in sorted(src_act.glob("audio_angry_layer*.pt")):
        if "partial" in f.name:
            continue
        dst = angry_dir / f.name
        shutil.copy2(f, dst)
        seeded.append({"src": str(f), "dst": str(dst)})

    for f in sorted(src_act.glob("audio_calm_layer*.pt")):
        if "partial" in f.name:
            continue
        dst = angry_dir / f.name
        shutil.copy2(f, dst)
        seeded.append({"src": str(f), "dst": str(dst)})

    src_vec = legacy_root / "step3a_artifacts" / "steering_vectors"
    for f in sorted(src_vec.glob("steering_vector_layer*.pt")):
        layer = f.stem.replace("steering_vector_layer", "")
        dst = angry_dir / f"steering_vector_angry_layer{layer}.pt"
        shutil.copy2(f, dst)
        seeded.append({"src": str(f), "dst": str(dst)})

    src_probe = legacy_root / "step3b_artifacts" / "audio_probe_results.json"
    if src_probe.exists():
        dst = angry_dir / "probe_results_angry.json"
        shutil.copy2(src_probe, dst)
        seeded.append({"src": str(src_probe), "dst": str(dst)})

    src_sweep = legacy_root / "stepR2_artifacts" / "audio_coeff_sweep.json"
    if src_sweep.exists():
        dst = angry_dir / "coeff_sweep_angry.json"
        shutil.copy2(src_sweep, dst)
        seeded.append({"src": str(src_sweep), "dst": str(dst)})

    sb_src = legacy_root / "step4_artifacts" / "speechbrain_iemocap" / "speechbrain_eval_summary.json"
    if sb_src.exists():
        dst = angry_dir / "evaluation_angry.json"
        shutil.copy2(sb_src, dst)
        seeded.append({"src": str(sb_src), "dst": str(dst)})

    # CUDA safety env file for all future runs
    env_file = project_root / "phase0" / "cuda_safety_flags.ps1"
    env_file.write_text(
        "# Source this before generation/extraction runs\n"
        "$env:TORCHDYNAMO_DISABLE='1'\n"
        "$env:NO_TORCH_COMPILE='1'\n"
        "$env:NO_CUDA_GRAPH='1'\n"
        "Write-Host 'CUDA safety flags set for PersonaPlex runs.'\n",
        encoding="utf-8",
    )

    # Master log bootstrap
    master_log = project_root / "extended_research_master_log.jsonl"
    if not master_log.exists():
        master_log.write_text("", encoding="utf-8")

    result = {
        "timestamp_utc": utc_now_iso(),
        "base_dir": str(base),
        "emotion_dirs_created": created,
        "angry_seeded_files": seeded,
        "cuda_flags_file": str(env_file),
        "master_log": str(master_log),
    }

    out_path = project_root / "phase0" / "outputs" / "phase0_checkpoint_setup.json"
    write_json(out_path, result)
    result["output_path"] = str(out_path)
    return result


def main() -> None:
    script_path = Path(__file__).resolve()
    project_root = script_path.parents[2]
    legacy_root = project_root.parent / "PPlex-Project"
    dataset_root = Path(r"./Dataset")

    env = run_env_check(project_root, legacy_root)
    ds = run_dataset_audit(project_root, dataset_root)
    ckpt = setup_checkpoint_scaffold(project_root, legacy_root)

    master_log = project_root / "extended_research_master_log.jsonl"
    append_jsonl(
        master_log,
        {
            "timestamp_utc": utc_now_iso(),
            "phase": 0,
            "subtask": "0.1",
            "status": "completed",
            "artifact": env.get("output_path"),
        },
    )
    append_jsonl(
        master_log,
        {
            "timestamp_utc": utc_now_iso(),
            "phase": 0,
            "subtask": "0.2",
            "status": "completed",
            "artifact": ds.get("output_path"),
        },
    )
    append_jsonl(
        master_log,
        {
            "timestamp_utc": utc_now_iso(),
            "phase": 0,
            "subtask": "0.3",
            "status": "completed",
            "artifact": ckpt.get("output_path"),
        },
    )
    append_jsonl(
        master_log,
        {
            "timestamp_utc": utc_now_iso(),
            "phase": 0,
            "subtask": "0.4",
            "status": "completed",
            "artifact": str(project_root / "phase0" / "cuda_safety_flags.ps1"),
            "notes": "Environment flags prepared; source this file before long GPU runs.",
        },
    )

    print(json.dumps(
        {
            "status": "ok",
            "phase0_outputs": [
                env.get("output_path"),
                ds.get("output_path"),
                ckpt.get("output_path"),
                str(project_root / "extended_research_master_log.jsonl"),
            ],
        },
        indent=2,
    ))


if __name__ == "__main__":
    main()
