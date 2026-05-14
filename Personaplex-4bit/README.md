# Personaplex-4bit

Personaplex-4bit is a research workspace for reproducing and analyzing the Full-Duplex Steer Personaplex project. The repository is organized around rerunnable scripts, notebooks, and phase-specific output folders rather than a single packaged installer.

![Project overview](PPlex-Project/Report_Paper_Helpers/images/phase4_ess_comparison.png)

## Project Summary

The work in this repository follows a phased pipeline:

- Phase 0 prepares the environment, checks the dataset, and validates the checkpoint layout.
- Phase 1 extracts hidden activations, trains probes, sweeps steering coefficients, and validates steerability gates for angry speech.
- Phase 2 extends the same analysis to additional emotions.
- Phase 2e evaluates a LoRA-based alternative to direct activation steering.
- Phase 3 expands LoRA training and compares outcomes across emotions.
- Conv-CAA contains neuron firing and activation analysis notebooks.
- PPlex-Project contains the Step 4 notebooks, evaluation code, and report helpers.

## Recommended Reading Order

If you want the shortest path through the project, start here:

1. [QUICKSTART.md](QUICKSTART.md)
2. [AI_AGENT_REPRODUCTION_GUIDE.md](AI_AGENT_REPRODUCTION_GUIDE.md)
3. [Full-Duplex-Steer-Personaplex/phase0/README.md](Full-Duplex-Steer-Personaplex/phase0/README.md)
4. [Full-Duplex-Steer-Personaplex/Results-repo/Phase_1_Detailed_Technical_Report.md](Full-Duplex-Steer-Personaplex/Results-repo/Phase_1_Detailed_Technical_Report.md)
5. [Full-Duplex-Steer-Personaplex/Results-repo/Phase_2_and_2e_Detailed_Technical_Report.md](Full-Duplex-Steer-Personaplex/Results-repo/Phase_2_and_2e_Detailed_Technical_Report.md)
6. [Full-Duplex-Steer-Personaplex/Results-repo/Phase_3_Detailed_Technical_Report.md](Full-Duplex-Steer-Personaplex/Results-repo/Phase_3_Detailed_Technical_Report.md)

## Main Entry Points

These are the concrete files used to reproduce the project from checked-in source:

- [Full-Duplex-Steer-Personaplex/phase0/scripts/run_phase0.py](Full-Duplex-Steer-Personaplex/phase0/scripts/run_phase0.py)
- [Full-Duplex-Steer-Personaplex/phase1/scripts/run_phase1_1_chunk.py](Full-Duplex-Steer-Personaplex/phase1/scripts/run_phase1_1_chunk.py)
- [Full-Duplex-Steer-Personaplex/phase1/scripts/run_phase1_2_probe.py](Full-Duplex-Steer-Personaplex/phase1/scripts/run_phase1_2_probe.py)
- [Full-Duplex-Steer-Personaplex/phase1/scripts/run_phase1_3_sweep_chunk.py](Full-Duplex-Steer-Personaplex/phase1/scripts/run_phase1_3_sweep_chunk.py)
- [Full-Duplex-Steer-Personaplex/phase1/scripts/run_phase1_4_steerability_gate.py](Full-Duplex-Steer-Personaplex/phase1/scripts/run_phase1_4_steerability_gate.py)
- [PPlex-Project/Step4_Codebase/step4_execution.ipynb](PPlex-Project/Step4_Codebase/step4_execution.ipynb)
- [PPlex-Project/Step4_Codebase/step4_stepE_synthetic_dataset.ipynb](PPlex-Project/Step4_Codebase/step4_stepE_synthetic_dataset.ipynb)
- [PPlex-Project/Step4_Codebase/step4_stepF_ser_scoring.ipynb](PPlex-Project/Step4_Codebase/step4_stepF_ser_scoring.ipynb)
- [PPlex-Project/Step4_Codebase/step4_stepG_human_eval.ipynb](PPlex-Project/Step4_Codebase/step4_stepG_human_eval.ipynb)
- [PPlex-Project/Step4_Codebase/step4_stepH_capability_and_comparison.ipynb](PPlex-Project/Step4_Codebase/step4_stepH_capability_and_comparison.ipynb)
- [Full-Duplex-Steer-Personaplex/phase2e/phase2E_emotion_speechbrain_eval.ipynb](Full-Duplex-Steer-Personaplex/phase2e/phase2E_emotion_speechbrain_eval.ipynb)
- [Full-Duplex-Steer-Personaplex/conv_caa/Neuron%20firing%20analysis/nf.ipynb](Full-Duplex-Steer-Personaplex/conv_caa/Neuron%20firing%20analysis/nf.ipynb)

## Repository Layout

### Full-Duplex-Steer-Personaplex

This folder holds the phase-based reproduction pipeline and its results.

- `phase0/` contains the environment checks and setup scripts.
- `phase1/` contains the angry emotion extraction, probing, sweep, and gate validation workflow.
- `Phase2/` contains per-emotion results for the expanded emotion steering experiments.
- `phase2e/` contains the emotion evaluation notebook and comparison outputs.
- `phase3/` contains the extended LoRA training, generation, and evaluation notebooks.
- `Results-repo/` contains detailed technical reports for the major phases.
- `conv_caa/` contains neuron firing analysis material.
- `step_newemotions_artifacts/` stores source data and artifacts used across later phases.

### PPlex-Project

This folder contains the Step 4 notebook flow, evaluation artifacts, and report-writing helpers.

- `Step4_Codebase/` contains the Step 4 execution notebooks.
- `Report_Paper_Helpers/` contains reusable charts, logs, and supporting material for the report.
- `step*_artifacts/` folders store generated outputs for each step.

## How To Reproduce

The project is designed to be rerun in order. A practical execution sequence is:

1. Run Phase 0 to verify the environment and prepare the workspace.
2. Run the four Phase 1 scripts in order.
3. Open the Step 4 notebooks and execute them in sequence.
4. Run the Phase 2e evaluation notebook.
5. Open the neuron analysis notebook in Conv-CAA.
6. Use the detailed reports in `Results-repo/` to interpret the outputs.

For a compact command list and Windows-specific notes, use [QUICKSTART.md](QUICKSTART.md).

## Missing Packaged Setup Files

This workspace does not include a packaged dependency manifest.

- `environment.yml` is not present.
- `requirements.txt` is not present.
- `cleanup.sh` is not present.
- A Windows cleanup helper exists at [Full-Duplex-Steer-Personaplex/cleanup.ps1](Full-Duplex-Steer-Personaplex/cleanup.ps1) if you need to reset generated outputs.

## External Data And Model Notes

Several phases rely on external assets that are not bundled as a single installer in this repository. The reports and notebooks reference:

- RAVDESS audio data for emotion analysis.
- Personaplex / Moshi model checkpoints.
- SpeechBrain emotion evaluation models.
- LoRA checkpoints and generated audio outputs created during the reproduction runs.

If those assets are missing in a fresh environment, the corresponding phase cannot be fully reproduced without the original data or model files.

## Output Folders

Generated artifacts are written into phase-specific output directories.

- `Full-Duplex-Steer-Personaplex/phase0/outputs/`
- `Full-Duplex-Steer-Personaplex/phase1/outputs/`
- `Full-Duplex-Steer-Personaplex/Phase2/`
- `Full-Duplex-Steer-Personaplex/phase2e/`
- `Full-Duplex-Steer-Personaplex/phase3/`
- `PPlex-Project/step*_artifacts/`

Treat these outputs as disposable and regenerate them when needed.

## Notes For Future Agents

- Prefer relative paths and workspace discovery logic instead of hardcoded absolute paths.
- Keep `.venv`, caches, and other dependency noise out of the main reproduction notes.
- Use the phase reports as the source of truth when summarizing results.