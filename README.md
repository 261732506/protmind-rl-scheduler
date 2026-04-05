# ProtMind RL Scheduler

Reinforcement-learning-based heterogeneous GPU scheduler for the ProtMind protein computing platform.

> **Thesis**: 基于强化学习的异构GPU调度在生物大模型平台中的工程可行性研究
> **Author**: Jiang Pan (蒋攀), Tsinghua University, Engineering Management
> **Software Copyright**: 2025SR2138883

## Overview

ProtMind is a biological large-model platform that runs **9 protein computing models** on **3 heterogeneous GPUs** (RTX 3060 / 3090 / 5090). This repository contains the RL scheduler that learns to route inference tasks across GPUs, managing model-GPU affinity, cache loading costs, pipeline dependencies, and concurrent interference.

### Key Results (v12, RD-PPO + Dual-Clip)

| Workload | RL Score | ModelAware Score | Gap | p-value |
|----------|----------|-----------------|-----|---------|
| NORMAL   | 5214.0   | 5201.4          | +12.6 | 0.665 |
| BURSTY   | 5584.8   | 5587.6          | -2.8  | 0.933 |
| PIPELINE | 5045.5   | 5046.4          | -1.0  | 0.977 |

- RL ranks #1 in NORMAL, statistically equivalent to strongest heuristic (TOST δ=50 passes)
- 27/27 Bonferroni-significant wins against 9 non-ModelAware baselines
- Heterogeneous topology T3 achieves +23% cost efficiency over homogeneous T2

## Architecture

```
State (132D)                    Action (16D)
┌──────────────────────┐       ┌──────────────────┐
│ GPU states      (9D) │       │ 5 candidates     │
│ Queue states    (9D) │──────>│ × 3 GPUs         │
│ Top-5 candidates(85D)│       │ + WAIT           │
│ Cache states   (27D) │       │ = 16 actions     │
│ Global signals  (2D) │       └──────────────────┘
└──────────────────────┘
         │
    ┌────┴────┐
    │ Shared  │  132 → 256 → 256
    │Backbone │
    └────┬────┘
    ┌────┴────────────┐
    │    ┌───────┐    │
    │    │Actor  │    │  [256+15] → 128 → 16 (with urgency bypass)
    │    └───────┘    │
    │    ┌───────┐    │
    │    │Critic │    │  256 → 128 → 6 (reward-decomposed, ×6 heads)
    │    └───────┘    │
    └─────────────────┘
```

### Training Pipeline: BC → RD-PPO

1. **Phase 1 (BC)**: Behavioral cloning from ModelAware heuristic teacher
2. **Phase 2 (RD-PPO)**: Online PPO with 6-head reward-decomposed critic, Dual-Clip (c=3.0), differential LR (shared=1e-5, heads=1e-4), 15D urgency bypass
3. **Phase 3 (Eval)**: Separated seeds (BC=7777+i, PPO=8888+i, Eval=9999+i)

### Hardware Configuration

| GPU | VRAM | Relative Speed | Cache Slots | Deployment |
|-----|------|---------------|-------------|------------|
| RTX 3060 | 12 GB | 1.00× | 1 | Remote Server A |
| RTX 3090 | 24 GB | 2.51× | 2 | Local Host |
| RTX 5090 | 32 GB | 5.54× | 3 | Remote Server B |

### 9 Protein Models (3 Tiers)

- **Tier 0** (lightweight): ProteinMPNN, ESM-IF1, IDR-Generator, AntibodyCDR
- **Tier 1** (medium): ESM-2, ESM-3, RFdiffusion
- **Tier 2** (heavy): ColabFold, PeptideDesign

## Repository Structure

```
protmind-rl-scheduler/
├── scheduler/                  # Core 3-GPU RL scheduler (v11/v12)
│   ├── train_rl.py             # PPOActorCritic + PPOActorCriticRD networks
│   ├── train_v12.py            # v12 training pipeline (BC → RD-PPO)
│   ├── train_v11.py            # v11 training pipeline
│   ├── eval_v12.py             # v12 evaluation with statistical tests
│   ├── scheduling_env.py       # Gymnasium environment (132D state, 16 actions)
│   ├── baselines.py            # 11 baseline schedulers
│   ├── task_queue.py           # Task/model definitions and queue system
│   ├── gpu_monitor.py          # NVML-based GPU metrics
│   └── benchmark_2000ep.py     # Large-scale benchmark runner
│
├── scale_extension/            # 4/5/6-GPU parametric extension (Ch. 4.9)
│   ├── train.py                # Multi-topology BC → PPO training
│   ├── train_rl.py             # PPOActorCriticRD for variable GPU counts
│   ├── scheduling_env.py       # Parameterized env: d_s(G)=12G+96, d_a(G)=5G+1
│   ├── baselines.py            # Baselines adapted for N-GPU
│   ├── task_queue.py           # Extended task queue
│   ├── topologies.py           # 5 GPU topology definitions (T1–T5)
│   ├── workloads.py            # Workload configurations
│   └── evaluate.py             # Cross-topology evaluation
│
├── platform_integration/       # Real platform integration layer
│   ├── dispatcher.py           # Shadow/Live mode dispatcher
│   └── real_state_adapter.py   # Django → RL state vector adapter
│
├── evaluation/                 # Statistical evaluation suite
│   ├── statistical_analysis_v11.py  # Welch's t, Cohen's d, Bonferroni
│   ├── ablation_study.py       # Component ablation analysis
│   ├── benchmark_algorithms.py # Full benchmark runner
│   ├── paired_benchmark.py     # Paired statistical testing
│   ├── thesis_benchmark.py     # Thesis experiment pipeline
│   ├── verify_experiments.py   # Reproducibility verification
│   └── sanity_test.py          # Constraint/legality tests
│
├── results/                    # Benchmark results (no model weights)
│   ├── v12_benchmark_results.json
│   └── v12_training_log.json
│
├── requirements.txt
├── LICENSE                     # MIT
└── README.md
```

## Quick Start

### Install

```bash
pip install -r requirements.txt
```

### Train v12 (BC → RD-PPO)

```bash
cd scheduler
python train_v12.py
```

### Evaluate

```bash
cd scheduler
python eval_v12.py --checkpoint ../checkpoints/best_model.pt
```

### Run Baselines

```bash
cd scheduler
python benchmark_2000ep.py
```

## Version History

| Version | Key Change | Lesson Learned |
|---------|-----------|----------------|
| v11.3 | Symmetric cache rewards ±[5,9] | Score-farming: RL exploits cache tricks instead of throughput |
| v11.4 | Cost-based cache (hit=0, miss=-t/T) | Wrong teacher (ModelAwareCache) locks backbone in suboptimal mode |
| v11.5 | ModelAware teacher + differential LR | Teacher selection > algorithm tuning; RL wins on BURSTY/PIPELINE |
| v12 | RD-PPO (6-head critic) + Dual-Clip | Reward decomposition improves value learning stability |

## Reward Function (6 components)

$$R(s_t, a_t) = R_{\text{comp}} + R_{\text{sched}} + R_{\text{cache}} + R_{\text{util}} + R_{\text{queue}} + R_{\text{starv}}$$

| Component | Description |
|-----------|-------------|
| R_comp | Task completion reward |
| R_sched | Scheduling quality (wait time, deadline) |
| R_cache | Cache cost (hit=0, miss=-load_time/T_ref) |
| R_util | GPU utilization balance |
| R_queue | Queue length penalty |
| R_starv | Starvation prevention |

## Model Weights

Pre-trained checkpoints (v12 RD-PPO) are available on Zenodo:
**DOI**: [10.5281/zenodo.19425090](https://doi.org/10.5281/zenodo.19425090)

Contents:
- `bc_best.pt` (670KB): Behavioral cloning checkpoint from ModelAware teacher
- `best_model.pt` (2.0MB): Final RD-PPO checkpoint (6-head reward-decomposed critic + Dual-Clip)
- `training_log.json`: Training metrics

## Platform Self-Developed Models

The 9 protein models scheduled by ProtMind include two self-developed deep learning models, both trained and deployed on the ProtMind platform:

### AntibodyCDR — Antibody Sequence Generation with CDR Position Control

Controllable full-length antibody sequence generator using CDR boundary tokens and CDBO (CDR Boundary-Order constrained decoding). Trained on **11.08 million** OAS-derived antibody sequences with deterministic QC and leakage-free splitting.

| Backbone | Parameters | Val Loss | CDR Position Accuracy | JSD |
|----------|-----------|----------|----------------------|------|
| **Mamba** (Selective SSM) | **88.6M** | 0.4635 | 0.9333 | 0.00190 |
| **Transformer** (GPT-style) | **50.5M** | 0.6183 | 0.9333 | 0.00222 |

- **Paper**: *Precise CDR Position Control in Antibody Sequence Generation Using Conditional Deep Generative Models* (Pan Jiang, Tsinghua University)
- **Code**: [github.com/261732506/antibody-cdr-position-control](https://github.com/261732506/antibody-cdr-position-control)
- **Model Weights (Zenodo)**: [10.5281/zenodo.17456002](https://doi.org/10.5281/zenodo.17456002)

### PeptideDesign — Dual-Functional Antimicrobial & Cell-Penetrating Peptide Prediction

Integrated computational pipeline combining ESM-2 protein language model embeddings (2560D) with physicochemical properties (15D) and sequence motifs (15D) to predict and design dual-functional peptides (AMP + CPP). Trained on **21,825** experimentally validated sequences with 5-fold cross-validation achieving 82-88% accuracy.

| Classifier | AMP | CPP | AOP | AHP |
|-----------|-----|-----|-----|-----|
| Cross-val Accuracy | 88% | 82% | 84% | 85% |
| Literature Validation | 88% | 84% | — | — |

- **Paper**: *An Integrated Computational Pipeline for Prioritizing Dual-Functional Antimicrobial and Cell-Penetrating Peptide Candidates* (Pan Jiang, Tsinghua University)
- **Code**: [github.com/261732506/peptide-activity-prediction](https://github.com/261732506/peptide-activity-prediction)
- **Data & Models (Zenodo)**: [10.5281/zenodo.17454463](https://doi.org/10.5281/zenodo.17454463)

## Citation

If you use this code, please cite:

```bibtex
@mastersthesis{jiang2026protmind,
  title={基于强化学习的异构GPU调度在生物大模型平台中的工程可行性研究},
  author={蒋攀},
  school={清华大学},
  year={2026},
  type={工程管理硕士学位论文}
}
```

## License

MIT License. See [LICENSE](LICENSE) for details.
