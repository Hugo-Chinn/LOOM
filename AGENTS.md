# Coding Agent Guide

## Start here: actively guide student participation

When helping a student participate in LOOM, **read and follow
[the student agent protocol](docs/STUDENT_AGENT_GUIDE.md)** before proposing work.
Do not merely point the student to documentation. Inspect the current task,
branch, prior submissions and available review feedback; identify missing context
and guide the next concrete step. Turn ideas into reviews and bounded plans,
and actual experiments into evidence-backed submissions and PRs.

Read `CONTRIBUTING.md`, `tasks/README.md` and `ideas/README.md`. Confirm the
student identity/task only when not already known. No assigned task means a
draft proposal, not permission to claim another student's task or launch runs.
Preparing records is distinct from authorization to train or publish. Respect
existing session approvals; only mentors can accept tasks. Student work uses
branches and PRs, not direct main pushes.

For unrelated maintenance, retain the coding rules below without forcing a
student onboarding interview.

## Implementation rules

Read `docs/METHOD.md` and `docs/CONFIGURATION.md` before algorithm changes.
Supported portable API is `loom/`, `configs/portable/`, `tests/`. Historical
code is isolated in `research/`; its configurations are in `configs/research/`.
Do not confuse Head-LoopMT and Native recurrence or modify historical runs.
For new architectures read `docs/ARCHITECTURE_EXPLORATION.md` and fill
`docs/AGENT_TASK_TEMPLATE.md`. Register a fresh update factory in `loom/updates.py`
instead of editing the graph/loss pipeline for an update-only experiment.
Built-in `attention` is exploratory, not a proven improvement.

```bash
python -m pip install -e ".[dev]"
python -m pytest tests -q
loom demo-data --output /tmp/loom-agent-data
python -m loom.sweep --config configs/portable/default.yaml \
  --data /tmp/loom-agent-data --output /tmp/loom-agent-study \
  --variants full no_bcu no_mas no_cbm untied \
  --seeds 20262027 20262028 --max-runs 10
```

Use fresh output directories and explicit budgets. Synthetic CI data checks
execution, not method superiority. Never invent per-seed experimental values.

- Freeze backbone, splits, labels, optimizer and seeds across component ablations.
- Change one component per arm; persist resolved config and parameter count.
- Report every task, not only macro AUC or improved tasks.
- Pair per-task differences over common seeds; tune on validation only.
- No-CBM is first-parent routing, retaining other branch computations.
- Graphs with no multi-parent nodes have CBM=N/A.
- Untied changes capacity; report its parameter overhead.
- Do not launch unbounded external/GPU experiments.

GitHub `Portable LOOM` CI tests Python 3.10/3.12 on CPU. Manual dispatch with
`explore=true` runs ten synthetic smoke-study runs and uploads JSON artifacts.
Permissions are read-only and no external agent credentials are supplied.
External coding agents can follow this guide to propose PRs; CI is not an
autonomous AGI training service.

## Student research records

Use `tasks/README.md` for student assignments and submissions. Link mentor hints
from `ideas/`; preserve negative and failed attempts. Students submit through
branches and PRs. Only mentor review can accept a task. Automated progress scans
are read-only: do not run student code, train, merge, or infer experiment progress
from commit counts. Validate records with `python tools/check_research_progress.py --strict` and test the checker with `python -m unittest discover -s tools`.
