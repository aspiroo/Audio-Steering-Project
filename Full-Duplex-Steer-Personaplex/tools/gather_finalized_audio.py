from pathlib import Path
import shutil
import json
import sys


def find_workspace_path(project_name: str) -> Path:
    start = Path(__file__).resolve() if '__file__' in globals() else Path.cwd().resolve()
    for current in [start.parent, *start.parents]:
        candidate = current / project_name
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f'Could not locate {project_name!r} starting from {start}')

PROJECT_ROOT = find_workspace_path("Full-Duplex-Steer-Personaplex")
TARGET_ROOT = Path(r"./Audio-Outputs")
TARGET_ROOT.mkdir(parents=True, exist_ok=True)

TARGET_EMOTIONS = ["Fearful", "Sad", "Angry"]
PER_CONDITION = 5

manifests = list(PROJECT_ROOT.rglob('phase2_4_condition_manifest_*.json'))
if not manifests:
    print('No phase2_4 condition manifests found under', PROJECT_ROOT)

# map emotion->manifest
by_emotion = {}
for m in manifests:
    try:
        data = json.loads(m.read_text(encoding='utf-8'))
        emo = data.get('emotion') or m.stem
        by_emotion[str(emo).lower()] = (m, data)
    except Exception as e:
        print('Failed to read manifest', m, e)

copied_index = {}
readme_lines = []

for emo in TARGET_EMOTIONS:
    key = emo.lower()
    if key not in by_emotion:
        print(f'No finalized manifest found for {emo}')
        readme_lines.append(f'{emo}: NO finalized manifest found')
        continue

    mpath, mdata = by_emotion[key]
    cond_root = Path(mdata.get('condition_root', ''))
    if not cond_root.exists():
        print(f'Condition root missing for {emo}:', cond_root)
        readme_lines.append(f'{emo}: manifest present but condition_root missing: {cond_root}')
        continue

    tgt_emo_dir = TARGET_ROOT / emo
    tgt_emo_dir.mkdir(parents=True, exist_ok=True)
    copied = []

    conditions = ['caa_steered', 'unsteered', 'zero_shot', 'few_shot', 'lora_finetuned']
    for cond in conditions:
        src_dir = cond_root / cond
        if not src_dir.exists():
            print(f'  condition dir not found for {emo}/{cond}: {src_dir}')
            continue
        wavs = sorted([p for p in src_dir.glob('*.wav')])
        if not wavs:
            print(f'  no wavs found in {src_dir}')
            continue
        pick = wavs[:PER_CONDITION]
        out_cond_dir = tgt_emo_dir / cond
        out_cond_dir.mkdir(parents=True, exist_ok=True)
        for i, w in enumerate(pick, start=1):
            dst = out_cond_dir / w.name
            try:
                shutil.copy2(w, dst)
                copied.append({'condition': cond, 'src': str(w), 'dst': str(dst)})
            except Exception as e:
                print('Failed to copy', w, '->', dst, e)

    copied_index[emo] = copied
    readme_lines.append(f'{emo}: copied {len(copied)} files from {cond_root}')
    for c in copied:
        readme_lines.append(f"  {c['condition']}: {c['dst']} <= {c['src']}")

# Save README
readme_path = TARGET_ROOT / 'README_copied_paths.txt'
readme_path.write_text('\n'.join(readme_lines), encoding='utf-8')
print('Done. README written to', readme_path)
print('Summary:')
for emo, items in copied_index.items():
    print(f' {emo}: {len(items)} files')

if not copied_index:
    print('No files copied.')
