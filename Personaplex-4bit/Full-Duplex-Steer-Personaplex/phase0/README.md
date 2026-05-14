# Phase 0 Runbook

## One-command execution

```powershell
& "D:\conda_envs\personaplex\python.exe" "./Full-Duplex-Steer-Personaplex\phase0\scripts\run_phase0.py"
```

## Outputs

- `phase0/outputs/phase0_env_check.json`
- `phase0/outputs/phase0_dataset_audit.json`
- `phase0/outputs/phase0_checkpoint_setup.json`
- `extended_research_master_log.jsonl`

## CUDA safety flags

Before long extraction/generation runs:

```powershell
. "./Full-Duplex-Steer-Personaplex\phase0\cuda_safety_flags.ps1"
```
