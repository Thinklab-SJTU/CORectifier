# ✨ CORectifier

This is the official implementation of our NeurIPS 2026 paper "[**CORectifier: Hierarchically Rectifying Policy Rollouts for Reinforcement Learning in Combinatorial Solvers**](https://openreview.net/forum?id=bpt10w03zk)".

**Authors**: [**Wenzheng Pan**](https://wzever.github.io/) · [**Nuoyan Chen**](https://cny123222.github.io/about/) · [**Jiaxi Liu**](https://ecthelionliu.github.io) · [**Jiale Ma**](https://heatingma.github.io/) · [**Junchi Yan**](https://thinklab.sjtu.edu.cn) | [![NeurIPS 2026](https://img.shields.io/badge/NeurIPS-2026-b31b1b.svg)](https://openreview.net/pdf?id=bpt10w03zk) [[PDF](https://openreview.net/pdf?id=bpt10w03zk)]

---
> 🎉 **Note:** We are building a suite of standardized benchmarks, toolkits, and shared resources for neural combinatorial optimization (NCO) and AI for optimization (AI4Opt). Explore [**Our Systematic Benchmark Works**](#nco-benchmarks).

> 🎉 **News: CORectifier joins our recent NCO series!** CORectifier is the newest member of our growing series of NCO methods, each exploring a distinct role in combinatorial solvers. Also check out **[COExpander](https://github.com/Thinklab-SJTU/COExpander)** (ICML 2025), which introduces adaptive solution expansion on top of generative heatmap predictors. We'll keep building this series, sharing strong methods with clear, distinctive roles and a common goal: better neural combinatorial solvers. Stay tuned!

---
CORectifier gives RL-based local constructive (LC) solvers useful action-level supervision without breaking feasibility. During training, a hierarchical **batch → trajectory → segment** gate selectively replaces a policy action with the feasible successor from an expert tour, then continues the rollout from the executed state. The policy is optimized with the resulting rollout reward and likelihoods; at inference time, the model is used normally with no expert data or rectifier.

![CORectifier overview](assets/fig1.png)

## 🌟 What the paper adds

- **State-consistent guidance:** every replacement is checked against the current feasible state, so sequential constraints remain intact.
- **Three levels of control:** batch, trajectory and contiguous segment gates regulate when and how much expert information enters training.
- **Routing tasks:** this release covers the Traveling Salesman Problem (TSP), Asymmetric TSP (ATSP) and Capacitated Vehicle Routing Problem (CVRP).
- **Better scaling for RL4CO:** the paper reports gains through 500-node routing instances while keeping greedy inference lightweight.

## 🧰 Install

Linux, Python 3.8+, PyTorch with CUDA and a C/C++ compiler are the tested setup.

```bash
conda create -n corectifier python=3.8
conda activate corectifier
pip install -r requirements.txt
make -C ATSP/utils
make -C CVRP/utils/c_local_search
```

Entries default to `cuda:0`. Set `USE_CUDA=False` in the corresponding task entry for CPU evaluation.

## 📦 Data and pretrained weights

| Resource | Source | Local directory |
| --- | --- | --- |
| Test data | [ML4CO-Bench-101-SL · test_dataset](https://huggingface.co/datasets/ML4CO/ML4CO-Bench-101-SL/tree/main/test_dataset) | `data/test/{tsp,atsp,cvrp}/` |
| Training data | [ML4CO-Bench-101-SL · train_dataset](https://huggingface.co/datasets/ML4CO/ML4CO-Bench-101-SL/tree/main/train_dataset) | See each `TRAIN_FOLDER_DICT` |
| Pretrained weights | [ML4CO/CORectifier](https://huggingface.co/ML4CO/CORectifier/tree/main) | `weights/{tsp,atsp,cvrp}/` |

From the repository root, download the 12 checkpoints and the test files used. Training data is optional for evaluation. Each released `.pt` file is a PyTorch state dictionary.

## 🚀 Evaluate

### Supported settings
| Task | Size | Instances per size | Augmentation factors | Post-processing |
| --- | --- | --- | --- | --- |
| TSP | 50, 100, 500 | 1,280 / 1,280 / 128 | 1, 16, 128 | 2-opt |
| CVRP | 50, 100 | 10,000 | 1, 16 | Classic local search |
| CVRP | 200, 500 | 100 | 1, 16, 128 | Classic local search |
| ATSP | 50, 100 | 2,500 | 1, 16, 128 | 2-opt |
| ATSP | 200 | 100 | 1, 128 | 2-opt |
| ATSP | 500 | 100 | 1, 64 | 2-opt |

### Commands
```bash
python TSP/test_tsp.py
python ATSP/test_atsp.py
python CVRP/test_cvrp.py
```

These scripts default to size 50 with 16 augmentations and post-processing. Change `TEST_DATA` and `NUM_AUG` in the corresponding entry to select another configuration.

### Real-world instances

```bash
python TSP/test_tsplib.py
python CVRP/test_cvrplib.py
```

These scripts enumerate `data/test/tsp/tsplib/` and `data/test/cvrp/cvrplib/`. The unified benchmark and the original paper use different library subsets. Check the instance list before comparing averages. TSPLIB defaults to the TSP-50 model. CVRPLIB uses the dedicated `weights/cvrp/cvrp100_cvrplib.pt` checkpoint.

## 🏋️ Train

Before training, prepare an independent validation set for the selected task and size. You can use [ML4CO-Kit](https://github.com/Thinklab-SJTU/ML4CO-Kit) to generate fresh instances from the same distribution as the training data. Include reference solutions in the ML4CO-Kit text format and keep the validation instances separate from both training and test data.

The paths in `VAL_PATH_DICT` are placeholders. Save your file at the corresponding path below or update the entry to point to your own file. The paths shown here are relative to the repository root.

| Task | Example validation file |
| --- | --- |
| TSP | `data/val/tsp/tsp50_val.txt` |
| ATSP | `data/val/atsp/atsp50_val.txt` |
| CVRP | `data/val/cvrp/cvrp50_val.txt` |

Replace `50` with the selected `NODES_NUM`. Each script validates on one instance by default. Set `trainer_params['val_num']` to evaluate more instances.

```bash
python TSP/train_tsp.py
python ATSP/train_atsp.py
python CVRP/train_cvrp.py
```

**For best training results, train progressively from smaller to larger instances. Each larger scale should continue from the final checkpoint of the previous scale.** Use `50 → 100 → 500` for TSP and `50 → 100 → 200 → 500` for ATSP/CVRP. The smallest scale starts without a predecessor checkpoint. At each scale, we recommend a short labeled IL warm-up before continuing with Rectified RL (RRL).

Set `NODES_NUM` in the entry script to select a scale. RRL epochs, batch size, samples per epoch and initial learning rate are selected automatically from **Appendix E, Tables 14–15**. The separate pre-training column gives the warm-up budget to set manually when running that stage:

| Task | Size | Pre-training epochs | RRL epochs | RRL batch size | Samples / epoch | Initial LR |
| --- | --- | --- | --- | --- | --- | --- |
| TSP | 50 | 200 | 2,000 | 200 | 10,000 | 2e-4 |
| TSP | 100 | 100 | 10,000 | 64 | 10,000 | 1e-4 |
| TSP | 500 | 100 | 1,000 | 2 | 10,000 | 1e-4 |
| ATSP | 50 | 200 | 8,000 | 200 | 10,000 | 4e-4 |
| ATSP | 100 | 100 | 3,000 | 64 | 10,000 | 2e-4 |
| ATSP | 200 | 100 | 3,000 | 8 | 10,000 | 2e-4 |
| ATSP | 500 | 100 | 2,000 | 2 | 10,000 | 5e-5 |
| CVRP | 50 | 1,000 | 12,000 | 200 | 10,000 | 2e-4 |
| CVRP | 100 | 1,000 | 12,000 | 128 | 10,000 | 2e-4 |
| CVRP | 200 | 500 | 8,000 | 16 | 10,000 | 1e-4 |
| CVRP | 500 | 100 | 2,000 | 8 | 10,000 | 1e-4 |

Download the labeled shards for the selected scale from the training split. Place the `.txt` files inside the directory named by `TRAIN_FOLDER_DICT`. For example, copy `train_dataset/tsp/tsp_50/*.txt` into `data/train/TSP/TSP50_Uniform_Concorde/`.

1. **Load the previous scale's final checkpoint.** Set `trainer_params['model_load']['enable']=True` and point `path` to the preceding run's final `checkpoint-<epoch>.pt`. Set `epoch=0` for the new stage.
2. **Warm up with labeled IL.** Keep `USE_LABEL=True`. Enable `trainer_params['IL_loss']=True` for TSP/ATSP or `USE_IL=True` for CVRP. Set `MAX_EPOCHS` to the pre-training budget above and adjust batch size to available memory.
3. **Continue with RRL.** Load the warm-up's final checkpoint, disable the IL flag and restore the selected scale's RRL budget. After RRL finishes, use its final checkpoint to initialize the next scale.

Public weights initialize the model with a fresh optimizer. When loading a full local training checkpoint, ATSP defaults to `only_weight=True` and TSP/CVRP also restore optimizer state. Check the learning rate at the start of each stage. All three tasks use Adam with `weight_decay=1e-6`. Training POMO size is `min(size, 200)`.

## 🎛️ Rectifier knobs

| Setting | Meaning |
| --- | --- |
| `use_label` / `USE_LABEL` | Enable expert-labeled batches during training. |
| `label_prob` | Batch-level probability of choosing labeled data. |
| `instance_prob` | Fraction gate for trajectories/instances selected for rectification. |
| `rect_range=[α, β]` | TSP/ATSP segment fraction sampled for replacement. |
| `act_prob` | CVRP route gate; TSP/ATSP keep it at `1.0` and use their segment masks. |
| `IL_loss` / `USE_IL` | Optional imitation objective; disabled by default. |

Appendix defaults are `label_prob=instance_prob=0.1` for TSP/CVRP and `0.5` for ATSP; `rect_range=[0.1, 0.2]` for TSP and `[0.8, 1.0]` for ATSP; CVRP uses `act_prob=0.1`. Independent cosine schedules use `T_max=10/20/40/40/40` for batch probability, instance probability, segment lower/upper bounds and CVRP route probability, where applicable.

The reference tour is used only while training. The executed action is rescored by the policy, preserving the original RL objective and feasibility checks.

<a name="nco-benchmarks"></a>

## 📈 Our Systematic Benchmark Works

We are systematically building a foundational framework for ML4CO/AI4Opt with a collection of resources that complement each other in a cohesive manner.

⭐ [ML4MILP-Bench (ICLR 2027)](https://github.com/Thinklab-SJTU/ML4MILP-Bench) benchmarks neural primal heuristics for mixed-integer linear programming (MILP). It separates variable scoring, assignment construction, and solution refinement so researchers can measure how much neural predictions and solver-backed search each contribute to performance.

⭐ [M²GenCO (ICML 2026)](https://github.com/Thinklab-SJTU/M2GenCO) studies problem distributions themselves as reusable meta-learning tasks. It extends the ML4CO-Bench-101 setting with meta-pretraining, standardized support-query adaptation splits, and released checkpoints for evaluating how generative CO solvers transfer across distributions and problem families.

⭐ [ML4CO-Bench-101 (NeurIPS 2025)](https://github.com/Thinklab-SJTU/ML4CO-Bench-101): a benchmark that categorizes neural combinatorial optimization (NCO) solvers by solving paradigms, model designs, and learning strategies. It evaluates applicability and generalization of different NCO approaches across a broad range of combinatorial optimization problems to uncover universal insights that can be transferred across various domains of ML4CO.

⭐ [ML4TSPBench (ICLR 2025)](https://github.com/Thinklab-SJTU/ML4TSPBench): a benchmark focusing on exploring the TSP for representativeness. It offers a deep dive into various methodology designs, enabling comparisons and the development of specialized algorithms.

⭐ [PredictiveCO-Benchmark (NeurIPS 2024)](https://github.com/Thinklab-SJTU/PredictiveCO-Benchmark): a benchmark for decision-focused learning (DFL) approaches on predictive combinatorial optimization problems.

⭐ [ML4CO-Kit (Since 2023)](https://github.com/Thinklab-SJTU/ML4CO-Kit), a general-purpose toolkit that provides implementations of common algorithms used in ML4CO, along with basic training frameworks, traditional solvers and data generation tools. It aims to simplify the implementation of key techniques and offer a solid base for developing machine learning models for COPs.

⭐ [Awesome-ML4CO (Since 2021)](https://github.com/Thinklab-SJTU/awesome-ml4co), a curated collection of literature in the ML4CO field, organized to support researchers in accessing both foundational and recent developments.

## 📚 Acknowledgements & Citation

The implementations partly build on [POMO](https://github.com/yd-kwon/POMO), [MatNet](https://github.com/yd-kwon/MatNet), [AM](https://github.com/wouterkool/attention-learn-to-route), [UniCO](https://github.com/Thinklab-SJTU/UniCO), [ML4CO-Bench-101](https://github.com/Thinklab-SJTU/ML4CO-Bench-101), and [ML4CO-Kit](https://github.com/Thinklab-SJTU/ML4CO-Kit).

If you find CORectifier valuable for your research or applied projects:

```
@inproceedings{
CORectifier,
title={{COR}ectifier: Hierarchically Rectifying Policy Rollouts for Reinforcement Learning in Combinatorial Solvers},
author={Wenzheng Pan and Nuoyan Chen and Jiaxi Liu and Jiale Ma and Junchi Yan},
booktitle={The Fortieth Annual Conference on Neural Information Processing Systems},
year={2026}
}
```

Note: Please use the BibTeX entry exported from [OpenReview](https://openreview.net/forum?id=bpt10w03zk) after the camera-ready version is publicly available as the authoritative citation.
