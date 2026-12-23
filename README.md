# ✨ CORectifier

This is the official implementation of our NeurIPS 2026 paper "[**CORectifier: Hierarchically Rectifying Policy Rollouts for Reinforcement Learning in Combinatorial Solvers**](https://openreview.net/forum?id=bpt10w03zk)".

**Authors**: [**Wenzheng Pan**](https://wzever.github.io/) · [**Nuoyan Chen**](https://cny123222.github.io/about/) · [**Jiaxi Liu**](https://ecthelionliu.github.io) · [**Jiale Ma**](https://heatingma.github.io/) · [**Junchi Yan**](https://thinklab.sjtu.edu.cn) | [![NeurIPS 2026](https://img.shields.io/badge/NeurIPS-2026-b31b1b.svg)](paper_preview.pdf) [[PDF](https://openreview.net/pdf?id=bpt10w03zk)]

---
> 🎉 **News!** We are building a suite of standardized benchmarks, toolkits, and shared resources for neural combinatorial optimization (NCO) and AI for optimization (AI4Opt). Explore [**Our Systematic Benchmark Works**](#nco-benchmarks).

> 🎉 **News: CORectifier joins our recent NCO series!** CORectifier is the newest member of our growing series of NCO methods, each exploring a distinct role in combinatorial solvers. Also check out **[COExpander](https://github.com/Thinklab-SJTU/COExpander)** (ICML 2025), which introduces adaptive solution expansion on top of generative heatmap predictors. We'll keep building this series, sharing strong methods with clear, distinctive roles and a common goal: better neural combinatorial solvers. Stay tuned!

---
CORectifier gives policy-gradient solvers useful action-level supervision without breaking feasibility. During training, a hierarchical **batch → trajectory → segment** gate selectively replaces a policy action with the feasible successor from an expert tour, then continues the rollout from the executed state. The policy is optimized with the resulting rollout reward and likelihoods; at inference time, the model is used normally with no expert data or rectifier.

![CORectifier overview](assets/fig1.png)

## 🌟 What the paper adds

- **State-consistent guidance:** every replacement is checked against the current feasible state, so sequential constraints remain intact.
- **Three levels of control:** batch, trajectory and contiguous segment gates regulate when and how much expert information enters training.
- **One training recipe across CO:** the release covers Traveling Salesman Problem (TSP), Asymmetric TSP (ATSP), Prize-Collecting TSP (PCTSP), Capacitated Vehicle Routing Problem (CVRP), Knapsack Problem (KP), with TSPLIB and CVRPLIB evaluation entries. More applicable tasks: Job-Shop Scheduling Problem (JSSP), Single Machine Total Weighted Tardiness Problem (SMTWTP), etc. 
- **Better scaling for RL:** the paper reports strong gains through 500-node routing instances while keeping greedy inference lightweight.

## 🧰 Install

Linux, Python 3.8, PyTorch with CUDA and a C/C++ compiler are the tested setup.

```bash
conda create -n corectifier python=3.8
conda activate corectifier
pip install -r requirements.txt
make -C ATSP/utils
make -C CVRP/utils/c_local_search
```

Entries default to `cuda:0`. Set `USE_CUDA=False` in a POMO/MatNet script or `opts.no_cuda=True` for PCTSP to run on CPU.

## 🗂️ Repository map

```text
TSP/ ATSP/ CVRP/ KP/       POMO/MatNet tasks and train/test entry points
PCTSP/                       Attention Model task
weights/                     19 released checkpoints (main rows + CVRPLIB-100)
data/{train,test}/          ignored datasets; keep the .gitkeep files
assets/fig1.png              paper overview figure
```

The task layout follows the original research code. Every resource path in an entry is relative to the repository and is declared in explicit dictionaries such as `TEST_PATH_DICT`, `TRAIN_FOLDER_DICT`, `VAL_PATH_DICT` and `WEIGHT_DICT`.

## 📦 Data

| Dataset | Download |
| --- | --- |
| TSP / ATSP / CVRP training data | [Hugging Face · ML4CO-Bench-101-SL](https://huggingface.co/datasets/ML4CO/ML4CO-Bench-101-SL/tree/main/train_dataset) |
| KP / PCTSP training data | [Google Drive](https://drive.google.com/file/d/1KTGGG4nyqZ4zzHm1sAe10zyDrnPgtADz/view?usp=sharing) (`corectifier_train_data_pctsp_kp.tar.gz`) |
| All test data, including TSPLIB / CVRPLIB | [Google Drive](https://drive.google.com/file/d/1PhGWH1VN5qDzxQt8_YG4hQhFDJZuokOd/view?usp=sharing) (`corectifier_test_data.tar.gz`) |

Place training shards under `data/train/<TASK>/<scale_folder>/` and test files under `data/test/<TASK>/`. Task names are uppercase; keep the exact scale-folder and file names declared in `TRAIN_FOLDER_DICT`, `TEST_PATH_DICT` and `VAL_PATH_DICT`. For example:

```text
data/
├── train/
│   ├── TSP/TSP50_Uniform_Concorde/<shard>.txt
│   ├── ATSP/ATSP50_Uniform_LKH-500/<shard>.txt
│   ├── CVRP/CVRP50_Uniform_C40_HGS-1s/<shard>.txt
│   ├── KP/KP50_Uniform_1.28m/kp50_uniform_c12.5_train_1.28m_1.txt
│   └── PCTSP/pctsp20/pctsp20_train.txt
└── test/
    ├── TSP/  ATSP/  CVRP/  KP/     matching test .txt files
    ├── PCTSP/                       matching *_val.txt and *_cost.txt pairs
    ├── TSPLIB/                      library instance files
    └── CVRPLIB/                     library instance files
```

The KP/PCTSP archive contains the complete training data used by the original code, with paths beginning at `data/train/`; the test archive begins at `data/test/`. Save the downloaded data archives under `data/`, then extract them from the repository root:

```bash
tar -xzf data/corectifier_train_data_pctsp_kp.tar.gz
tar -xzf data/corectifier_test_data.tar.gz
```

Datasets and archives are excluded from Git; keep `data/train/.gitkeep` and `data/test/.gitkeep`. The local toy shards contain only one labeled example per scale for smoke tests. Replace them with the full downloaded shards before training, removing the toy files from those scale folders. PCTSP evaluation requires both the matching `*_val.txt` and `*_cost.txt` files.

Synthetic main-task scales match the released checkpoints: TSP **50/100/500**, ATSP **50/100/200/500**, CVRP **50/100/200/500**, KP **50/100/200/500**, and PCTSP **20/50/100**. Larger instances are available only through the TSPLIB/CVRPLIB extension files.

## 🧠 Pretrained weights

Download `corectifier_weights.tar.gz` from [Google Drive](https://drive.google.com/file/d/1-EMTUzucT1Ii-Yms002-TQWivNwsfD0P/view?usp=sharing) and save it at the repository root. The archive already contains the `weights/` directory:

```bash
tar -xzf corectifier_weights.tar.gz
```

Keep the checkpoint filenames declared in each task's `WEIGHT_DICT` (`LOAD_PATH_DICT` for PCTSP). Checkpoints and the archive are excluded from Git; keep `weights/.gitkeep`.

## 🚀 Evaluate

```bash
python TSP/test_tsp.py
python ATSP/test_atsp.py
python CVRP/test_cvrp.py
python KP/test_kp.py
python PCTSP/test/test_pctsp.py
```

Defaults use the smallest supported checkpoint and its **full test dataset**, augmentation **16**, CUDA device **0**, TSP/ATSP **2-opt**, and CVRP **classic local search**. `NUM_INSTANCES_DICT` selects `num_instances` (PCTSP `opts.val_size`) for the chosen scale: TSP-50/100 **1,280**, TSP-500 **128**; ATSP-50/100 **2,500**, ATSP-200/500 **100**; CVRP-50/100 **10,000**, CVRP-200/500 **100**; KP **1,280** per scale; PCTSP **10,000** per scale. Change `TEST_DATA` (PCTSP `NODES_NUM`) to select a scale and set `NUM_AUG`/`aug_factor` to the paper row (e.g., `1`, `16` or `128`) as needed.

For real-world generalization:

```bash
python TSP/test_tsplib.py
python CVRP/test_cvrplib.py
```

The TSPLIB/CVRPLIB scripts enumerate the copied library files and select a compatible released model through their explicit `WEIGHT_DICT`.

The CVRPLIB entry maps the 100-customer model to `cvrp100_cvrplib.pt` (epoch 7192), matching the original evaluation script. It comes from the same synthetic CVRP100 training run as `cvrp100.pt` (epoch 10619), with Rectifier enabled and imitation loss disabled. The separate file preserves the original checkpoint choice for CVRPLIB evaluation; it is not a model trained on CVRPLIB.

## 🏋️ Train

```bash
python TSP/train_tsp.py
python ATSP/train_atsp.py
python CVRP/train_cvrp.py
python KP/train_kp.py
python PCTSP/train_pctsp.py
```

**For best training results, train progressively from smaller to larger instances. Each larger scale should continue from the final checkpoint of the previous scale.** Use `50 → 100 → 500` for TSP, `20 → 50 → 100` for PCTSP, and `50 → 100 → 200 → 500` for ATSP/CVRP/KP. The smallest scale starts without a predecessor checkpoint. At each scale, we recommend a short labeled IL warm-up before continuing with Rectified RL (RRL).

Set `NODES_NUM` in the entry script (`ITEMS_NUM` for KP) to select a scale. RRL epochs, batch size, samples per epoch and initial learning rate are selected automatically from **Appendix E, Tables 14–15**. The separate pre-training column gives the warm-up budget to set manually when running that stage:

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
| KP | 50 / 100 | 1,000 | 5,000 | 200 | 10,000 | 1e-4 |
| KP | 200 | 500 | 1,000 | 64 | 10,000 | 5e-5 |
| KP | 500 | 100 | 1,000 | 16 | 10,000 | 5e-5 |
| PCTSP | 20 / 50 / 100 | 200 | 10,000 | 64 | 6,400 | 1e-4 |

Table 14 calls the TSP/ATSP/PCTSP warm-up stage **IL**; Table 15 lists CVRP/KP budgets as **pretrain**. To follow the recommended recipe:

1. **Load the previous scale's final checkpoint.** For TSP/ATSP/CVRP/KP, set `trainer_params['model_load']['enable']=True` and point `path` to the preceding run's final `checkpoint-<epoch>.pt`; set `epoch=0` to run the new scale's full epoch budget. For PCTSP, set `opts.load_path` to the preceding run's final `epoch-<epoch>.pt`, with `opts.resume=None` and `opts.epoch_start=0`.
2. **Warm up with labeled IL.** Keep `USE_LABEL=True` / `opts.use_label=True`. Enable `trainer_params['IL_loss']=True` for TSP/ATSP, `USE_IL=True` for CVRP/KP, or `opts.il_loss=True` for PCTSP. Set `MAX_EPOCHS` / `opts.n_epochs` to the pre-training budget above; adjust the IL batch size to available memory.
3. **Continue with RRL.** Load the warm-up's final checkpoint, disable the IL flag, and restore the selected scale's RRL budget and Rectifier settings. After RRL finishes, use its final checkpoint to initialize the next scale.

ATSP's `only_weight=True` and PCTSP's `load_path` initialize model weights for a new stage. TSP/CVRP/KP also restore optimizer state, so check the loaded learning rate and reset it to the selected scale's initial LR when starting a new stage.

All tasks use Adam with `weight_decay=1e-6`. Defaults use CUDA device 0 and validation augmentation 16. **Rectifier is enabled** (`USE_LABEL=True` or `opts.use_label=True`); IL and checkpoint loading are opt-in through the settings above. TSP/ATSP use 2-opt during validation; CVRP uses local search. Training POMO size is `min(size, 200)`.

Download the full labeled training shards before running these budgets. For a toy smoke test, manually set `MAX_EPOCHS`, `BATCH_SIZE` and `SAMPLES_PER_EPOCH` to 1 (PCTSP: `opts.n_epochs`, `opts.batch_size` and `opts.epoch_size`). PCTSP's `options.py` also selects the same settings and matching data paths from `--graph_size`, while preserving explicit CLI overrides.

## 🎛️ Rectifier knobs

| Setting | Meaning |
| --- | --- |
| `use_label` / `USE_LABEL` | Enable expert-labeled batches during training. |
| `label_prob` | Batch-level probability of choosing labeled data. |
| `instance_prob` | Fraction gate for trajectories/instances selected for rectification. |
| `rect_range=[α, β]` | TSP/ATSP/PCTSP segment fraction sampled for replacement. |
| `act_prob` | CVRP route gate; TSP/ATSP/PCTSP keep it at `1.0` and use their segment masks. |
| `IL_loss` / `opts.il_loss` | Optional imitation objective; disabled by default. |

Appendix defaults are `label_prob=instance_prob=0.1` for TSP/PCTSP/CVRP/KP and `0.5` for ATSP; `rect_range=[0.1, 0.2]` for TSP/PCTSP and `[0.8, 1.0]` for ATSP; CVRP uses `act_prob=0.1`. Independent cosine schedules use `T_max=10/20/40/40/40` for batch probability, instance probability, segment lower/upper bounds and CVRP route probability, where applicable.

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
