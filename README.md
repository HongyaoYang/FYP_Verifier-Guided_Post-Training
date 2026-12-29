# Verifier-Guided Post-Training for Tool-Using LLMs

[![Project: XJTLU FYP](https://img.shields.io/badge/Project-XJTLU%20FYP-254463?style=flat-square)](docs/proposal/) [![Stage: Pilot experiments](https://img.shields.io/badge/Stage-Pilot%20experiments-08776F?style=flat-square)](#pilot-results) [![Verifier: 3 layers](https://img.shields.io/badge/Verifier-3%20layers-525968?style=flat-square)](src/verifier_rft/verifier.py)

**Hongyao Yang** · Final Year Project · Academy of Life and Natural Sciences, Xi’an Jiaotong-Liverpool University

Can a language model learn to produce more reliable results if we train it only on tool-use traces whose **outputs** pass an independent check? This study compares that approach with training on reference demonstrations and on traces that simply ran without errors.

[Verifier design](#verifier-design) · [Pilot results](#pilot-results) · [Study protocol](#study-protocol) · [Code and evidence](#code-and-evidence) · [Proposal](docs/proposal/SCI301_CW002_FYP_Proposal_Hongyao_Yang.md)

> **Pilot finding**  
> In a 52-task transfer test, the warmup model executed every workflow successfully. Ten outputs were still wrong. All ten involved matching synthetic patient visits to lab results within a time window.

## Verifier design

Consider a CSV column named `gc_percent`. A tool writes `0.50` where the task expects `50.0`. The call is valid and the file exists. Only checking the values against the requested units reveals the error.

| Check | Question | Unit-error example |
| :--- | :--- | :--- |
| **L1 · Call** | Are the tool name and arguments valid? | Pass — the tool accepts fractions. |
| **L2 · Execution** | Did the workflow run and produce the requested file? | Pass — the CSV exists. |
| **L3 · Output** | Do the schema, identifiers and values match the reference under the task rules? | Fail — the scale is wrong. |

The [verifier](src/verifier_rft/verifier.py) records the first failed layer and rule-level errors. It skips L3 when an earlier check fails and distinguishes `UNJUDGEABLE` from an incorrect answer. The proposed training filter retains only traces that pass all three checks.

[Inspect the unit-error test](scripts/poc_tool_gc_verify.py) · [View recorded verdicts](outputs/experiments/poc_gc_run1/poc_gc_results.jsonl) · [Open the study workflow](docs/FYP_Current_Workflow_Steps.png)

## Pilot results

### Transfer to unseen task families

The base model and a model trained on 18 in-distribution demonstrations (W0) each attempted the same 52 tasks from six unseen families. Both used greedy decoding.

| Qwen3-4B-Instruct-2507 | Executed | Correct output | Wrong output after successful execution |
| :--- | ---: | ---: | ---: |
| Base model | 45/52 | 32/52 (61.5%) | 13/45 (28.9%) |
| Supervised warmup (W0) | 52/52 | 42/52 (80.8%) | 10/52 (19.2%) |

The ten additional correct answers came from two families: seven gene-expression comparisons and three tasks with distracting files or columns. Neither model solved any of the ten synthetic visit-window tasks. **This comparison measures supervised warmup, not the effect of verifier filtering.**

[Transfer log](outputs/experiments/ood_diag_v1/EXPERIMENT_LOG.md) · [Results by family](outputs/experiments/ood_diag_v1/ood_a_vs_w0_summary.json)

### Four-way training pilot

A separate test used 27 training tasks and nine held-out tasks from the same nine template families. It checked whether sampling, filtering, LoRA training and evaluation worked together.

| Training condition | Training examples | Correct outputs |
| :--- | :--- | ---: |
| Base model | None | 3/9 |
| Supervised fine-tuning (SFT) | 27 reference demonstrations | 9/9 |
| Execution-only filtering | 17 traces passing L1 and L2 | 4/9 |
| Verifier-guided fine-tuning | 17 traces passing all three layers | 4/9 |

**Coverage limited the comparison.** Only 9 of 27 training tasks yielded a passing trace. Reference demonstrations covered all nine families, while five families contributed no verified traces. The two filtering conditions tied on this small test. These results do not establish an advantage for output verification.

[Four-way experiment log](outputs/experiments/mini_4arm_e2e/EXPERIMENT_LOG.md) · [Machine-readable summary](outputs/experiments/mini_4arm_e2e/mini_4arm_e2e_summary.json)

## Study protocol

The main comparison asks whether checking outputs adds value beyond successful execution. The [formal run log](outputs/experiments/formal_rft_v1/EXPERIMENT_LOG.md) documents the launch and intended design. This repository does not report a completed full-scale comparison.

| Stage | Recorded design |
| :--- | :--- |
| Split | 18 warmup tasks and 162 main training tasks; 72 held-out in-distribution tasks and 52 transfer tasks |
| Sampling | Six attempts per main training task, with at most three retained traces per task |
| Training | Compare verified and execution-only traces on matched tasks; include reference SFT and a zero-shot baseline. Match supervised-token budgets across trained conditions. |
| Evaluation | Compare output correctness on the same tasks. Report errors by layer and 95% bootstrap intervals clustered by template. |

<details>
<summary>Original proposal and planned extensions</summary>

The proposal targets 25–30 templates across general data analysis and bioinformatics. It also describes random selection from the same rollout pool, replication with a second model family and GPU-hour accounting. These are proposed extensions, not results from the pilots above.

[Read the proposal](docs/proposal/SCI301_CW002_FYP_Proposal_Hongyao_Yang.md) · [Download the Word version](docs/proposal/SCI301_CW002_FYP_Proposal_Hongyao_Yang.docx)

</details>

## Code and evidence

| Start here | Repository files |
| :--- | :--- |
| Tool calls and sampling | [Tool definitions](src/verifier_rft/tools.py) · [Rollout generation](src/verifier_rft/rollout.py) |
| Selection and training | [Output checks](src/verifier_rft/verifier.py) · [Dataset builder](src/verifier_rft/dataset_builder.py) · [Trainer](src/verifier_rft/trainer.py) |
| Early checks | [HPC inference](outputs/experiments/m1_hpc_qwen_hello_2026-11-29.md) · [First end-to-end run](outputs/experiments/vertical_slice_week1/EXPERIMENT_LOG.md) |
| Development runs | [Calibration 1](outputs/experiments/dev_calibration_v1/EXPERIMENT_LOG.md) · [Calibration 2](outputs/experiments/dev_calibration_v2/EXPERIMENT_LOG.md) · [All experiment records](outputs/experiments/) |

The public snapshot includes core modules and recorded outputs. Some launch scripts, data manifests and checkpoints referenced by the HPC logs are not included, so the full experiments cannot be rerun from this repository alone.

## Selected reading

- [DeepSeek-R1](https://www.nature.com/articles/s41586-025-09422-z) (*Nature*, 2025) — Verifiable rewards, GRPO, and rejection sampling.
- [ToolRL](https://proceedings.neurips.cc/paper_files/paper/2025/hash/97c5b2707228e7e3fb67e4ecc2e0e607-Abstract-Conference.html) (*NeurIPS*, 2025) — Fine-grained tool-calling rewards, multi-turn bottleneck, and cross-model gap.
- [AutoTool](https://proceedings.mlr.press/v306/zou26p.html) (*ICML*, 2026) — Dynamic tool selection and unseen-tool generalization.
- [BFCL](https://proceedings.mlr.press/v267/patil25a.html) (*ICML*, 2025) — AST, execution, stateful multi-turn evaluation, and contamination testing.
- [BioAgent Bench](https://proceedings.mlr.press/v306/fa26a.html) (*ICML*, 2026) — End-to-end bioinformatics agent workflows, open-weight gaps, and perturbation robustness.
