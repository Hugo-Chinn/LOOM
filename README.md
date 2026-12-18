# LOOM: Behavior-Conditioned Recurrent Multi-Task Modeling

LOOM refines shared token states along a behavior graph using a shared Mixer,
behavior-conditioned updates, progressive task readouts and optional auxiliary
supervision. The portable PyTorch core accepts tokens from your own backbone.
The historical UniRank research implementation is retained separately.

## 研究主线

LOOM 研究如何通过共享更新模块，在多个用户行为任务之间反复更新表征。项目目前的判断是：**Loop 多任务建模具有进一步探索的前景，但沿什么结构循环，以及线上是否需要保留全部循环，仍是两个核心问题。**

下面的实验现象来自项目负责人对既有实验的总结（2026-12-09）；具体数据集、逐任务/逐 seed 指标和原始结果链接待补。它们是研究动机，不是本仓库 smoke test 得出的效果结论。

```mermaid
flowchart LR
    A[Loop 多任务建模] --> B[沿什么行为结构循环？]
    A --> C[线上需要保留多轮循环吗？]
    B --> D[固定结构各有优劣<br/>多结构集成出现收益]
    D --> E[方向一：动态结构下训练单个模型]
    C --> F[多轮更新表征<br/>增加推理步骤]
    F --> G[方向二：多轮知识蒸馏到单次模型]
```

### 方向一 · 从固定行为结构到动态 Loop

此前根据行为数据分析来指定 Loop 的结构，但实验中观察到：**分析得到的结构不一定在所有指标上最好；不同结构各有优势和回退，将多个结构下训练的模型集成后，效果还可能进一步改善。** 在已比较的结构与指标范围内，没有观察到一个全面占优的固定结构。

> **负责人判断（根据讨论整理）：** 与其继续只寻找一条预先指定的行为链，不如探索训练时不固定行为结构，让单个模型学习不同结构中的互补信息。

接下来要回答：训练过程中改变结构，或根据输入/状态选择结构，能否在合理的计算预算内得到更好的单模型？动态结构有多种可能实现，当前尚未确定采用结构采样、可学习路由还是其他方式。多模型集成的收益也不能直接证明动态单模型有效，需要排除容量与计算预算带来的影响。

[Idea 与讨论](ideas/I001-dynamic-behavior-structure/idea.md) · [研究任务与建议验收项](tasks/T001-dynamic-behavior-structure/brief.md)

### 方向二 · 多轮训练，单次推理

某个目标行为的预测可能需要经过多轮更新。这里以“三轮到一轮”为研究示例，而不是所有任务统一需要三轮：**能否把多轮 Loop 的表征或预测知识蒸馏到一个单次推理模型中，使它接近多轮模型，并优于直接训练的同容量单次模型？**

> **负责人判断（根据讨论整理）：** 可以在训练时利用多轮推理能力，再通过自蒸馏把能力保留在线上的单次模型中；不必要求部署模型始终承担多轮循环成本。

需要同时验证效果与实际推理成本。自蒸馏如何组织、教师如何产生、蒸馏预测还是中间表征，均属于待研究设计；“一轮更新”也不自动等于端到端延迟缩短三倍。

[Idea 与讨论](ideas/I002-one-step-distillation/idea.md) · [研究任务与建议验收项](tasks/T002-one-step-distillation/brief.md)

### 当前任务与结果应如何判断

| 方向 | 首先做什么 | 核心对照 | 需要交付的证据 | 状态 |
|---|---|---|---|---|
| 动态行为结构 | 整理固定结构差异与集成收益，再做动态单模型验证 | 各固定结构、固定结构集成、动态单模型 | 逐任务 AUC/logloss、共同 seeds、参数量与计算预算；收益及回退均保留 | 研究草案，未分配 |
| 单次推理蒸馏 | 明确多轮教师与单次学生，再验证蒸馏收益 | 多轮模型、同容量直接训练的单次模型、蒸馏单次模型 | 逐任务质量差距、推理调用路径、实测延迟与资源开销 | 研究草案，未分配 |

验收先看问题是否被公平地检验，而不是要求每次尝试都提升。具体数据、seeds、效果容差和资源预算由任务进一步确认；目前没有预设或已达成的数值门槛。负责人意见、实验结果与后续 review 分别记录，负结果也纳入判断。

[全部研究记录](ideas/README.md) · [任务列表](tasks/README.md) · [参与与提交说明](CONTRIBUTING.md)

## Validation Status

The supported CPU training/inference workflow and same-seed repeatability have
been tested. Historical industrial four-seed AUC reproduction and clean
dependency installation are **not yet verified**; remote CI status must be
checked separately. See [validation evidence and limits](docs/VALIDATION.md).

## From Zero To Training And Inference

Python 3.10+ is required. This quick start works on CPU:

```bash
git clone https://github.com/Hugo-Chinn/LOOM.git
cd LOOM
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[dev]"

loom demo-data --output runs_local/demo-data
loom train --config configs/portable/default.yaml --data runs_local/demo-data \
  --output runs_local/demo/S20262027 --seed 20262027
loom predict --checkpoint runs_local/demo/S20262027/best.pt \
  --input runs_local/demo-data/test.npz --output runs_local/demo/predictions.npz
python -m pytest tests -q
```

For GPU training, install an appropriate PyTorch CUDA build and pass
`--device cuda:0`. Synthetic demo results check the pipeline only, not superiority.
Each run saves `best.pt`, `resolved_config.json`, and `metrics.json` containing
**AUC/logloss per task**, observed label counts, seed and selected epoch.

## New Dataset And Backbone

Use NPZ arrays `x [N,F]`, `y [N,K]`, `tasks [K]` for the numeric reference runner,
or attach `loom.LOOM` to an encoder returning `[B,T,D]` tokens. Dataset-specific
encoding and label semantics remain your responsibility. The numeric encoder is
not the historical RankMixer feature/sequence tokenizer.

- [New dataset, custom backbone and inference](docs/NEW_DATASET.md)
- [Core equations and compatibility boundary](docs/METHOD.md)
- [Configuration schema and bounded search space](docs/CONFIGURATION.md)
- [Pluggable updates and architecture exploration](docs/ARCHITECTURE_EXPLORATION.md)
- [Repository architecture and migration map](docs/REPOSITORY.md)
- [Historical Native Full presets and Taobao reproduction](docs/HISTORICAL_REPRODUCTION.md)

## Four-Seed Component Exploration

```bash
python -m loom.sweep --config configs/portable/default.yaml --data runs_local/demo-data \
  --output runs_local/demo-ablation \
  --variants full no_bcu no_mas no_cbm untied \
  --seeds 20262027 20262028 20262029 20262030 --max-runs 20
```

Selection uses validation only; each seed's per-task test metrics are retained.
The sweep also exports `per_seed_task.csv` and `per_task_summary.csv`, with
sample standard deviations and paired deltas against Full over shared seeds.
Keep backbone, data and training fixed. No-CBM routes the first parent at merge
nodes; it is N/A without merges. Untied updates increase parameter capacity.

GitHub Actions tests the API and end-to-end CPU workflow. Manual `Portable LOOM`
dispatch with `explore=true` runs a bounded synthetic ablation study and uploads
artifacts. This is not a research benchmark or autonomous AGI service.

## Repository Layout

| Path | Purpose |
|---|---|
| `loom/` | Installable backbone-independent core and CLI |
| `configs/portable/default.yaml` | Complete small reference configuration |
| `configs/research/` | All historical experiment configurations |
| `tasks/` | Student assignments, submissions and mentor reviews |
| `ideas/` | Research directions, hypotheses and attempt records |
| `tools/` | Local research-progress checks |
| `tests/` | Core, ablation and end-to-end tests |
| `docs/` | Method, configuration and dataset integration |
| `research/` | Isolated historical models, framework and exploratory tools |

New recurrent architectures can register an update factory without changing
graph execution or losses. The default remains `mixer`; an exploratory
`attention` example is in `configs/portable/attention.yaml`. Registry candidates
share shape/gradient/checkpoint tests. No superiority is claimed for the example.

Original benchmark reproduction uses the [historical research entry](research/README.md),
original preprocessing and dataset-specific YAML. See [UniRank documentation](research/README_UNIRANK.md).
Some historical configs contain local paths; analysis scripts may need excluded
artifacts. Portable checkpoints are not compatible with every historical extension.
Datasets, weights, logs and reports are excluded. A historical heatmap pilot
script in `research/scripts/` contains explicitly labeled synthetic placeholders,
not measured results. The portable package never imports the research archive.

## Attribution And License

Built on [UniRank](https://github.com/salmon1802/UniRank). Mixer operators follow
its implementations. Original copyright notices, upstream documentation and
the Apache-2.0 [LICENSE](LICENSE) are retained.
