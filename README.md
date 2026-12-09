# LOOM: Behavior-Conditioned Recurrent Multi-Task Modeling

LOOM refines shared token states along a behavior graph using a shared Mixer,
behavior-conditioned updates, progressive task readouts and optional auxiliary
supervision. The portable PyTorch core accepts tokens from your own backbone.
The historical UniRank research implementation is retained separately.

## 学生从这里开始

- [Coding agent 参与协议](docs/STUDENT_AGENT_GUIDE.md)：主动引导选题、review、实验与结果提交。
- [加入后的操作指南](CONTRIBUTING.md)：创建个人分支、记录结果、提交 PR。
- [任务与验收说明](tasks/README.md)：定量任务、开放探索和复现任务。
- [入门任务示例](tasks/T000-onboarding/brief.md)：先确认分配与预算，再运行小数据流程。
- [研究方向与尝试](ideas/README.md)：导师提示、假设及正负结果。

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
- [Coding-agent instructions](AGENTS.md)
- [Pluggable updates and architecture exploration](docs/ARCHITECTURE_EXPLORATION.md)
- [Agent experiment/PR template](docs/AGENT_TASK_TEMPLATE.md)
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

## Student Research Workflow

Start with [tasks/](tasks/README.md): mentor-defined questions, quantitative or
open-ended acceptance criteria, student submissions, and progress checks.
Each task owns its experiment records; mentors review evidence before acceptance.

## Research Ideas And Attempts

Use [ideas/](ideas/README.md) to record hypotheses, bounded experiment plans,
positive and negative results, and evidence links. Templates keep proposed
ideas separate from measured conclusions.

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
