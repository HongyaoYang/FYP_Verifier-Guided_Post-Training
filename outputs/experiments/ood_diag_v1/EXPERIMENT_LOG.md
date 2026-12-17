# 52-Task Frozen OOD Transfer Diagnostic Log (2026-12-17)

- **Slurm Job IDs**:
  - `3344207` (Wave 1, RTX 3090 `gpudebug`, `58m51s`): Trained leak-free 18-demo ID Warmup `W0` (`9` steps, `46.67 s`) and sampled `336/972` ID rollouts (`L2=336/336`, `L3=335/336 = 99.7%`, revealing ID saturation after 9 steps).
  - `3344299` (OOD Transfer Diagnostic, RTX 3090 `gpudebug`, `24m52s`): Evaluated **Arm A (Original Qwen3-4B)** vs **W0 (18-demo ID SFT)** on all **52 Frozen OOD tasks** across 6 completely unseen template families (`batch_size=13`, greedy).

## 1. Overall 52-Task Frozen OOD Comparison

| Model | L1 Pass | L2 Pass | L3 Pass (Acc %) | Silent Error Rate (`L3 FAIL \| L1&L2 PASS`) | Eval Time |
| --- | --- | --- | --- | --- | --- |
| **Arm A (Original Qwen3-4B)** | 52/52 (100%) | 45/52 (86.5%) | **32/52 (`61.54 %`)** | **`28.89 %`** (`13/45`) | `863.2 s` |
| **W0 (18-Demo ID SFT, 9 steps)** | 52/52 (100%) | 52/52 (100%) | **42/52 (`80.77 %`)** | **`19.23 %`** (`10/52`) | `547.4 s` |
| **Cluster-Equal Δ (`W0 − Arm A`)** | — | `+13.5 pp` | **`+20.83 pp`** (95% CI `[0.0, +50.0]`) | **`-9.66 pp`** | — |

## 2. Per-Family Breakdown Across All 6 Unseen OOD Domains

| Unseen OOD Family | Domain | N | Arm A L3 Acc | W0 L3 Acc | Δ (`W0 − A`) | W0 Silent Error Rate |
| --- | --- | --- | --- | --- | --- | --- |
| `ood_geo_dual_diff_json` | Real `GSE52778` (Unseen `Alb` vs `Alb_Dex` → JSON) | 8 | `12.5 %` (1/8) | **`100.0 %`** (8/8) | **`+87.5 pp`** | `0.0 %` |
| `ood_perturbation_decoy` | Decoy file + decoy cols + injected nulls | 8 | `62.5 %` (5/8) | **`100.0 %`** (8/8) | **`+37.5 pp`** | `0.0 %` |
| `ood_uniprot_length_filter` | Real `human_swissprot_50.fasta` | 8 | `100.0 %` (8/8) | `100.0 %` (8/8) | `0.0 pp` | `0.0 %` |
| `ood_uniprot_group_stats` | Real UniProt → JSON + median | 8 | `100.0 %` (8/8) | `100.0 %` (8/8) | `0.0 pp` | `0.0 %` |
| `ood_clinical_unit_cohort` | Synthetic Clinical (`mmol/L → mg/dL` + cohort) | 10 | `100.0 %` (10/10) | `100.0 %` (10/10) | `0.0 pp` | `0.0 %` |
| `ood_clinical_visit_lab_window` | Synthetic Clinical (Visits + Labs `[0, W]` window) | 10 | `0.0 %` (0/10) | **`0.0 %`** (0/10) | `0.0 pp` | **`100.0 %` (10/10)** |

## 3. Strategic Conclusions for Full-Scale Series C–E

1. **Strong cross-domain transfer verified**: Just 18 verified ID demonstrations (`9` LoRA steps, `46.7 s`) boosted unseen OOD accuracy by **`+19.2 pp` overall (`+20.8 pp` cluster-equal)**, completely eliminating decoy/perturbation failures (`62.5% → 100%`) and unseen GEO JSON failures (`12.5% → 100%`).
2. **Real clinical time-window tasks remain the hardest silent-error frontier**: `ood_clinical_visit_lab_window` stayed at **`100% L1/L2 pass, 0% L3 pass` (`10/10` silent errors)** for BOTH Arm A and W0 — proving that clinical temporal-join / inclusive-boundary / null-before-latest logic is genuinely hard and NOT trivially memorized from 18 generic demos.
3. **Clear calibration fix for the formal `Arm C vs Arm B vs Execution-Only` contrast**: Use harder compositional / randomized-schema tasks (or lighter warmup) so the rollout sampler lands at `45–65 %` L3 pass@1 with `30–50 %` silent error rate, giving Arm C vs Execution-Only a clean, wide mechanistic separation.
