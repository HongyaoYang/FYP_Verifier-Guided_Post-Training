# Verifier-Guided Post-Training for Reliable Tool-Using Large Language Models

**Author:** Hongyao Yang (Academy of Life and Natural Sciences, Xi'an Jiaotong-Liverpool University)  

[![Project: XJTLU FYP](https://img.shields.io/badge/Project-XJTLU%20FYP-254463?style=flat-square)](docs/proposal/) [![Stage: Proof of concept](https://img.shields.io/badge/Stage-Proof%20of%20concept-08776F?style=flat-square)](outputs/experiments/poc_gc_run1/poc_gc_results.jsonl) [![Verifier: 3 layers](https://img.shields.io/badge/Verifier-3%20layers-525968?style=flat-square)](scripts/poc_tool_gc_verify.py)

A tool can run without errors and still write the wrong answer. In the pilot, a workflow returned a fraction where the output required a percentage. The call and execution checks passed; the output check caught the unit error.

**Open question:** Does training on trajectories that pass all three checks improve tool use on unseen tasks? The pilot demonstrates error detection. It does not establish a benefit from fine-tuning.

[Run evidence](outputs/experiments/poc_gc_run1/poc_gc_results.jsonl) · [Verifier demo](scripts/poc_tool_gc_verify.py) · [Proposal](docs/proposal/) · [Reading list](#7-core-reading-list)

## 1. Research Problem & Core Hypothesis

**Planned research split:** 75% LLM post-training and agent engineering · 25% bioinformatics workflow validation.

**Research Question.** Can fine-tuning a compact open-weight LLM on execution-verified trajectories—filtered by a deterministic three-layer verifier—improve end-to-end tool-use reliability and generalization on unseen data-analysis and bioinformatics tasks compared with standard supervised fine-tuning (SFT)?

**研究问题。** 在隔离沙箱中实际执行工具调用，并用确定性三层验证器（调用合法性 × 执行状态 × 最终产物与单位正确性）筛选通过轨迹进行 LoRA 微调（RFT），能否在未见数据分析与生信任务上显著超越标准示范 SFT？

- **Why Execution Success $\neq$ Task Correctness:** A syntactically valid tool call that executes without crashing can still silently corrupt downstream scientific analysis (e.g., calling `compute_gc(unit="fraction")` writes `0.50` into a `gc_percent` column expecting `50.0 %`).
- **Primary Hypothesis ($H_1$):** Verifier-guided Rejection-Sampling Fine-Tuning (**Arm C**) will achieve a significantly higher end-to-end task success rate than budget-matched Standard LoRA SFT (**Arm B**) and Zero-Shot (**Arm A**) on held-out, out-of-distribution (OOD), and perturbed tasks—and this gain will persist against a **Same-Pool Random Selection Ablation**.

![FYP 6-Step Research Workflow](docs/FYP_Current_Workflow_Steps.png)

---

## 2. Key Documents & Verified Evidence

| Artifact | Path | Description |
| :--- | :--- | :--- |
| **FYP Proposal (Word)** | [SCI301_CW002_FYP_Proposal_Hongyao_Yang.docx](docs/proposal/SCI301_CW002_FYP_Proposal_Hongyao_Yang.docx) | Full formatted proposal (19 verified Tier-1/2 peer-reviewed sources, 3 technical figures, 2 synthesis tables, mathematical models) |
| **FYP Proposal (Markdown)** | [SCI301_CW002_FYP_Proposal_Hongyao_Yang.md](docs/proposal/SCI301_CW002_FYP_Proposal_Hongyao_Yang.md) | Web-readable Markdown mirror with embedded figures |
| **M1 HPC Inference Check** | [m1_hpc_qwen_hello_2026-11-29.md](outputs/experiments/m1_hpc_qwen_hello_2026-11-29.md) · [qwen_hello.py](scripts/qwen_hello.py) | `Qwen3-4B-Instruct-2507` on XJTLU HPC RTX 3090 (Slurm Job `3248483`): `7.51 / 24.0 GB` VRAM, `13.90 s` load, `3.15 s` generation |
| **M2 End-to-End Tool + Verifier PoC** | [poc_tool_gc_verify.py](scripts/poc_tool_gc_verify.py) · [poc_gc_results.jsonl](outputs/experiments/poc_gc_run1/poc_gc_results.jsonl) | 3-tool sandbox (`read_fasta`, `compute_gc`, `write_csv`) + 3-layer verifier (Slurm Job `3300039`): positive `PASS`, `unit="fraction"` negative `L1/L2 PASS → L3 FAIL`, live Qwen3-4B 4-turn `PASS` on 5 real human sequences |

---

## 3. Repository Architecture

The tree describes the intended layout. See the linked evidence above for completed runs.

```text
FYP_Verifier-Guided_Post-Training/
├── configs/                    # Model, LoRA, rollout, and evaluation YAML configs
├── data/
│   ├── raw/                    # Authoritative public datasets (kept on HPC; manifest tracked)
│   ├── tasks/                  # Template-grouped JSONL splits (train / dev / test_id / test_ood / perturb)
│   └── trajectories/           # Rollout pools, verified datasets, and curated SFT demos (JSONL)
├── docs/
│   ├── FYP_Current_Workflow_Steps.png
│   └── proposal/               # Full FYP Proposal (.docx, .md) & publication-grade figures
├── outputs/
│   └── experiments/            # Verified HPC logs, JSONL trajectories, and CSV artifacts
├── scripts/                    # Standalone HPC scripts & Slurm launchers
└── src/
    ├── tools/                  # Handle-based Python/pandas/Biopython tool registry & JSON schemas
    ├── sandbox/                # Isolated subprocess runner (timeouts, memory caps, RO inputs, no-net)
    ├── verifier/               # Deterministic 3-layer verifier (V_call, V_exec, V_out) + unit tests
    ├── rollout/                # Batched / vLLM N×K trajectory sampler + per-task balancing
    ├── train/                  # Matched-budget LoRA SFT / RFT / Iterative RFT trainer
    └── eval/                   # Frozen evaluation harness, 95% template-clustered bootstrap CI, cost logs
```

---

## 4. Planned datasets and evaluation splits

The proposed benchmark expands beyond the pilot. The following task counts, splits and calibration targets are design goals:

- **Bioinformatics Sources (25%):**
  - **NCBI RefSeq** (real gene/CDS FASTA sequences with natural lengths and gene symbols) for multi-step Biopython workflows.
  - **NCBI GEO / Bioconductor `airway`** (real RNA-seq expression matrices + sample metadata) for multi-step tabular QC, normalization, and differential filtering.
  - **UniProt / Swiss-Prot** (curated protein FASTA) for OOD biological modality testing.
- **General Tool-Use Sources (75%):**
  - Parameterized Python/pandas analytical tool tasks with implicit unit/schema traps and **BioAgent-style perturbations** (corrupted inputs, decoy directory files, prompt bloat).
  - **BFCL** public subset (`200–400` tasks) for external comparability with published literature (e.g., ToolRL).
- **Task Diversity & Anti-Leakage Partitioning:**
  - **25–30 distinct task templates** across 3 tiers (Level 1 single tool calls, Level 2 Python/expression tables, Level 3 multi-step Biopython workflows), calibrated so Arm A zero-shot lands around **35%–65% pass@1**.
  - **Template-grouped split:** `Train` (`1,200–1,500` tasks across 18–22 templates), `Dev` (`60–100` tasks), and **Frozen Test + OOD + Perturbations** (`300–400` tasks including 6–8 unseen templates, SHA-256 hashed before tuning) + `BFCL` (`200–400` tasks).

---

## 5. Deterministic 3-Layer Verifier & Controlled Experimental Matrix

Under the proposed protocol, each trajectory $\tau$ is scored by a deterministic composite verifier:

$$V(x, \tau) = V_{\text{call}}(\tau) \cdot V_{\text{exec}}(\tau) \cdot V_{\text{out}}(x, \tau) \in \{0, 1\}$$

1. **Layer 1 ($V_{\text{call}}$):** Valid JSON tool call, allowed tool name, strict argument types and enum constraints.
2. **Layer 2 ($V_{\text{exec}}$):** Crash-free execution inside a resource-limited subprocess sandbox (30 s timeout, memory cap, read-only input, no network) producing a non-empty target file.
3. **Layer 3 ($V_{\text{out}}$):** Independent recomputation of ground-truth outputs checking exact columns, sequence/gene IDs, row counts, numerical tolerances ($\le 10^{-4}$), and required units.

In the planned comparison, the training arms start from the identical checkpoint (`Qwen/Qwen3-4B-Instruct-2507`) with strictly matched LoRA rank, learning rate, token budget, loss masking (excluding system prompts and tool observations), and decoding limits on XJTLU HPC (`NVIDIA RTX 4090 / RTX 3090 24 GB`, `-A shuihuawang_fyp --qos=1gpu`):

| Arm / Condition | Training Data Source | Purpose |
| :--- | :--- | :--- |
| **Arm A (Zero-Shot)** | None | Native baseline & initial 3-layer error profile |
| **Arm B (Standard SFT)** | Curated reference demonstrations (matched tokens) | Standard supervised post-training baseline |
| **Arm C (Verifier RFT)** | $N \times K$ ($K = 8\text{–}12$) rollouts filtered by $V=1$, per-task capped (`4K–6K` balanced trajectories) | Primary method (+ optional Round-2 Iterative RFT) |
| **Ablation 1: Same-Pool Random** | Random rollouts from Arm C's pool at matched tokens | Isolates verifier filtering from on-policy data-source confounding |
| **Ablation 2: Static vs. Output Verifier** | Filtered by `V_call & V_exec` only vs. full `V_call & V_exec & V_out` | Directly quantifies the benefit of Layer 3 artifact verification |
| **Cross-Model Replication** | Repeat core arms on a 2nd open-weight model family (e.g., Llama-3.1-8B / Mistral-7B) | Tests cross-architecture transfer |

**Evaluation & Statistics:** Paired end-to-end accuracy difference $\hat{\Delta} = \hat{p}_C - \hat{p}_B$ with **95% template-clustered bootstrap confidence intervals** (10,000 resamples) and paired McNemar tests, alongside per-layer error decomposition and full GPU-hour cost accounting (`accuracy gain per GPU-hour`).

---

## 6. Progress & Milestones (Updated 7 December 2026)

| Milestone | Status | Verified Evidence / Next Action |
| :--- | :---: | :--- |
| **M0: Literature & Proposal** | Completed | Synthesized 5 core papers + 14 Tier-1/2 extensions; completed SCI301 Oral & CW002 Proposal (`docs/proposal/`). |
| **M1: HPC Deployment** | Completed | Verified `Qwen3-4B-Instruct-2507` on XJTLU HPC RTX 3090 (Slurm Job `3248483`, peak `7.51 / 24.0 GB` VRAM, `13.90 s` load). |
| **M2: End-to-End Tool + Verifier PoC** | Completed | Verified 3-tool sandbox + 3-layer verifier (Slurm Job `3300039`); positive `PASS`, `unit="fraction"` negative caught at Layer 3, live Qwen3-4B `PASS` on 5 real sequences. |
| **M3: GPU Alignment & Raw Data Ingestion** | Next | Align PyTorch/CUDA wheel on `gpu4090`/`gpu3090` (`--qos=1gpu`); ingest RefSeq, GEO/Airway, UniProt, and BFCL raw datasets. |
| **M4: 25–30 Template Benchmark & Verifier Suite** | Planned | Implement modular task generators, reference solutions, adversarial verifier unit tests, and Arm A difficulty calibration. |
| **M5: Rollout Filtering, LoRA Arms & Ablations** | Planned | Run $N \times K$ rollouts → Arms B/C/Same-Pool/Static-vs-Output ablations (+ optional Round-2 Iterative RFT) on RTX 4090. |
| **M6: Cross-Model Replication & Dissertation** | Planned | Replicate on 2nd open-weight family, compile cost-efficiency analysis, interactive demo, and FYP dissertation. |

---

## 7. Core Reading List

- [DeepSeek-R1](https://www.nature.com/articles/s41586-025-09422-z) (*Nature*, 2025) — Verifiable rewards, GRPO, and rejection sampling.
- [ToolRL](https://proceedings.neurips.cc/paper_files/paper/2025/hash/97c5b2707228e7e3fb67e4ecc2e0e607-Abstract-Conference.html) (*NeurIPS*, 2025) — Fine-grained tool-calling rewards, multi-turn bottleneck, and cross-model gap.
- [AutoTool](https://proceedings.mlr.press/v306/zou26p.html) (*ICML*, 2026) — Dynamic tool selection and unseen-tool generalization.
- [BFCL](https://proceedings.mlr.press/v267/patil25a.html) (*ICML*, 2025) — AST, execution, stateful multi-turn evaluation, and contamination testing.
- [BioAgent Bench](https://proceedings.mlr.press/v306/fa26a.html) (*ICML*, 2026) — End-to-end bioinformatics agent workflows, open-weight gaps, and perturbation robustness.
- Extended Tier-1 journal context in [Proposal References](docs/proposal/SCI301_CW002_FYP_Proposal_Hongyao_Yang.md#references): *Cell* (2024), *Nature* (2023), *Nature Methods* (2021), *Nature Machine Intelligence* (2024), *Bioinformatics* (2009, 2024), *Briefings in Bioinformatics* (2025), *Trends in Genetics* (2024), *ACM Computing Surveys* (2024), *TMLR* (2023), *ICLR* (2022, 2023), *NeurIPS* (2023, 2024).
