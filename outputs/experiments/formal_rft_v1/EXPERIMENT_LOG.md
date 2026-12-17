# Formal RTX 4090 Experiment Launch Log (2026-12-17)

- **Slurm Job ID**: `3344004` (XJTLU HPC `gpu4090`, `--qos=1gpu`, 4h walltime, resumable every 24 trajectories)
- **Frozen Benchmark Manifests** (`data/formal_bench_v1/` on HPC, built via `scripts/build_formal_benchmark.py`):
  - `train_manifest.json`: **180 tasks** across 9 ID families (`sha256=de889b00e579...`) — split cleanly into **18 disjoint warmup tasks** (2/family) + **162 main train tasks** (18/family)
  - `frozen_id_manifest.json`: **72 tasks** across 9 ID families (`sha256=ffb3c83d17b2...`, disjoint gene/sample slices)
  - `frozen_ood_manifest.json`: **52 tasks** across **6 completely unseen OOD families** (`sha256=09e22327dd82...`):
    1. `ood_uniprot_length_filter` (8 tasks, real `human_swissprot_50.fasta`)
    2. `ood_uniprot_group_stats` (8 tasks, real UniProt JSON + median)
    3. `ood_clinical_visit_lab_window` (10 tasks, synthetic patients `P101–P199`, inclusive `[0, W]` window)
    4. `ood_clinical_unit_cohort` (10 tasks, synthetic clinical unit conversion `mmol/L → mg/dL` + cohort summary)
    5. `ood_geo_dual_diff_json` (8 tasks, real `GSE52778` unseen `Alb` vs `Alb_Dex` diff → JSON)
    6. `ood_perturbation_decoy` (8 tasks, decoy file + decoy columns + extra nulls)
- **Protocol (`scripts/run_formal_rft_4090.py`, Seed 42)**:
  - **Stage 0**: Cold-start warmup (`W0`) on 18 disjoint demos (1 epoch, `r=16`) to prevent zero-pass coverage collapse.
  - **Stage 1**: Batched GPU rollouts (`bs=12`, `K=6` on 162 main train tasks = **972 trajectories**).
  - **Stage 2**: Matched-task `dataset_builder` (`max_per_task=3`) for Arm C vs Execution-Only + verified Arm B gold demos (`180/180` 100% L3 PASS).
  - **Stage 3**: Controlled LoRA (`r=16`, matched supervised-token budget, ALL starting from identical base `Qwen3-4B-Instruct-2507`).
  - **Stage 4**: Frozen greedy evaluation on all **124 held-out tasks** (72 ID + 52 OOD) + template-clustered 95% bootstrap CIs (`10,000` resamples).
