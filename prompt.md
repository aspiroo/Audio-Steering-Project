# Prompt to give an agent like OpenCode, that can do the reproduction of your work automatically

Reproduce the Full-Duplex Steer Personaplex project from the checked-in source only.

Work from these real entry points in order:
1. [Full-Duplex-Steer-Personaplex/phase0/scripts/run_phase0.py](Full-Duplex-Steer-Personaplex/phase0/scripts/run_phase0.py)
2. [Full-Duplex-Steer-Personaplex/phase1/scripts/run_phase1_1_chunk.py](Full-Duplex-Steer-Personaplex/phase1/scripts/run_phase1_1_chunk.py)
3. [Full-Duplex-Steer-Personaplex/phase1/scripts/run_phase1_2_probe.py](Full-Duplex-Steer-Personaplex/phase1/scripts/run_phase1_2_probe.py)
4. [Full-Duplex-Steer-Personaplex/phase1/scripts/run_phase1_3_sweep_chunk.py](Full-Duplex-Steer-Personaplex/phase1/scripts/run_phase1_3_sweep_chunk.py)
5. [Full-Duplex-Steer-Personaplex/phase1/scripts/run_phase1_4_steerability_gate.py](Full-Duplex-Steer-Personaplex/phase1/scripts/run_phase1_4_steerability_gate.py)
6. [Full-Duplex-Steer-Personaplex/cleanup.ps1](Full-Duplex-Steer-Personaplex/cleanup.ps1) if a clean output tree is needed
7. [PPlex-Project/Step4_Codebase/step4_execution.ipynb](PPlex-Project/Step4_Codebase/step4_execution.ipynb)
8. [PPlex-Project/Step4_Codebase/step4_stepE_synthetic_dataset.ipynb](PPlex-Project/Step4_Codebase/step4_stepE_synthetic_dataset.ipynb)
9. [PPlex-Project/Step4_Codebase/step4_stepF_ser_scoring.ipynb](PPlex-Project/Step4_Codebase/step4_stepF_ser_scoring.ipynb)
10. [PPlex-Project/Step4_Codebase/step4_stepG_human_eval.ipynb](PPlex-Project/Step4_Codebase/step4_stepG_human_eval.ipynb)
11. [PPlex-Project/Step4_Codebase/step4_stepH_capability_and_comparison.ipynb](PPlex-Project/Step4_Codebase/step4_stepH_capability_and_comparison.ipynb)
12. [Full-Duplex-Steer-Personaplex/phase2e/phase2E_emotion_speechbrain_eval.ipynb](Full-Duplex-Steer-Personaplex/phase2e/phase2E_emotion_speechbrain_eval.ipynb)
13. [Full-Duplex-Steer-Personaplex/conv_caa/Neuron%20firing%20analysis/nf.ipynb](Full-Duplex-Steer-Personaplex/conv_caa/Neuron%20firing%20analysis/nf.ipynb)

Constraints:
- Do not download missing files unless the repo explicitly references them and they are clearly external datasets or models.
- Prefer relative paths and workspace discovery logic over hardcoded absolute paths.
- Treat generated outputs as disposable; regenerate them if needed.
- Keep `.venv`, caches, and dependency noise out of the reproduction report.

Deliverables:
- A short inventory of the actual entry points you used.
- A step-by-step execution order.
- A list of missing external dependencies or datasets, if any.
- A reproduction status report for each phase.