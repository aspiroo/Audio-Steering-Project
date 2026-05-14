# Quickstart

This repo does not include a packaged `environment.yml`, `requirements.txt`, or `cleanup.sh`. A Windows cleanup helper does exist at [cleanup.ps1](Full-Duplex-Steer-Personaplex/cleanup.ps1).

## Available entry points

### Phase 0
- [run_phase0.py](Full-Duplex-Steer-Personaplex/phase0/scripts/run_phase0.py)

### Phase 1
- [run_phase1_1_chunk.py](Full-Duplex-Steer-Personaplex/phase1/scripts/run_phase1_1_chunk.py)
- [run_phase1_2_probe.py](Full-Duplex-Steer-Personaplex/phase1/scripts/run_phase1_2_probe.py)
- [run_phase1_3_sweep_chunk.py](Full-Duplex-Steer-Personaplex/phase1/scripts/run_phase1_3_sweep_chunk.py)
- [run_phase1_4_steerability_gate.py](Full-Duplex-Steer-Personaplex/phase1/scripts/run_phase1_4_steerability_gate.py)

### Step 4 / PPlex-Project
- [step4_execution.ipynb](PPlex-Project/Step4_Codebase/step4_execution.ipynb)
- [step4_stepE_synthetic_dataset.ipynb](PPlex-Project/Step4_Codebase/step4_stepE_synthetic_dataset.ipynb)
- [step4_stepF_ser_scoring.ipynb](PPlex-Project/Step4_Codebase/step4_stepF_ser_scoring.ipynb)
- [step4_stepG_human_eval.ipynb](PPlex-Project/Step4_Codebase/step4_stepG_human_eval.ipynb)
- [step4_stepH_capability_and_comparison.ipynb](PPlex-Project/Step4_Codebase/step4_stepH_capability_and_comparison.ipynb)

### Phase 2e
- [phase2E_emotion_speechbrain_eval.ipynb](Full-Duplex-Steer-Personaplex/phase2e/phase2E_emotion_speechbrain_eval.ipynb)

### Conv-CAA
- [nf.ipynb](Full-Duplex-Steer-Personaplex/conv_caa/Neuron%20firing%20analysis/nf.ipynb)

## What exists in this repo

- `cleanup.ps1` is not present at the workspace root.
- `environment.yml` is not present.
- `requirements.txt` is not present.
- `FACULTY_SETUP_README.md` is not present.
- `Phase2/notebooks/01_analysis.ipynb` is not present.

## Minimal reproduction flow

1. Start from the repo root at `d:/Personaplex-4bit`.
2. Run [run_phase0.py](Full-Duplex-Steer-Personaplex/phase0/scripts/run_phase0.py).
3. Run the four Phase 1 scripts in order.
4. Open the Step 4 notebooks in [PPlex-Project/Step4_Codebase](PPlex-Project/Step4_Codebase).
5. Run [phase2E_emotion_speechbrain_eval.ipynb](Full-Duplex-Steer-Personaplex/phase2e/phase2E_emotion_speechbrain_eval.ipynb).
6. Open [nf.ipynb](Full-Duplex-Steer-Personaplex/conv_caa/Neuron%20firing%20analysis/nf.ipynb) for the neuron analysis section.

## Notes

- The project is organized around rerunnable scripts and notebooks, not a single installer.
- Outputs are written into phase-specific `outputs/` directories.
- If you want an automated clean-up helper for GitHub, create one from the current outputs directories before publishing.
