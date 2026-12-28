#!/usr/bin/env python
"""Parse T004 run outputs into a raw per-run x task table.
Usage: collect_results.py RUNS_DIR PREFIX OUT_JSON OUT_CSV
Reads out/stdout.log and out/run_meta.txt of every RUNS_DIR/<PREFIX>* directory (no .failed_*)."""
import sys, re, json, csv, hashlib
from pathlib import Path
runs, prefix, oj, oc = Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4]
TASKS = ["is_click", "cart", "fav", "buy"]
TASKRE = re.compile(r"\[Task: (\w+)\]\[Metrics\] (.*?)$", re.M)
def metrics(s):
    return {k: float(v) for k, v in re.findall(r"(\w+): ([-\d.eE+]+)", s)}
rows, status = [], []
for d in sorted(runs.glob(prefix + "*")):
    if ".failed_" in d.name or not d.is_dir(): continue
    meta = (d / "out/run_meta.txt").read_text() if (d / "out/run_meta.txt").exists() else ""
    m = re.search(r"struct=(\S+) seed=(\d+)", meta); rc = re.search(r"exit=(\S+)", meta)
    st = {"run": d.name, "struct": m and m.group(1), "seed": m and int(m.group(2)), "exit": rc and rc.group(1),
          "start": (re.search(r"start=(\S+)", meta) or [None, None])[1], "end": (re.search(r"end=(\S+)", meta) or [None, None])[1]}
    log = (d / "out/stdout.log").read_text(errors="replace").replace("\r", "\n") if (d / "out/stdout.log").exists() else ""
    p = re.search(r"Total number of parameters: (\d+)", log); st["params"] = p and int(p.group(1))
    b = re.search(r"Start training: (\d+) local batches/epoch", log); st["batches_per_epoch"] = b and int(b.group(1))
    evals = [(int(e.group(1)), int(e.group(2)), e.end()) for e in re.finditer(r"Evaluation @epoch (\d+) - batch (\d+)", log)]
    saves = [(s.start(), float(s.group(1))) for s in re.finditer(r"Save best model: monitor\(max\)=([\d.]+)", log)]
    sel = None
    if saves:
        pos = saves[-1][0]; prior = [e for e in evals if e[2] < pos]
        sel = prior[-1][:2] if prior else None
    st["selected_epoch_batch"] = sel; st["best_valid_monitor"] = saves[-1][1] if saves else None
    st["train_steps"] = sum(1 for _ in evals) and (max(e[0] for e in evals) - 1) * (st["batches_per_epoch"] or 0) + evals[-1][1]
    st["early_stop"] = "Early stopping" in log or "early stop" in log.lower().split("early_stop_patience")[-1]
    ti = log.find("Test evaluation")
    test = {}
    if ti >= 0:
        for t, s in TASKRE.findall(log[ti:]): test.setdefault(t, metrics(s))
    val = {}
    if evals and saves:
        seg = log[evals[-1][2] if sel is None else [e for e in evals if e[:2] == tuple(sel)][0][2]:saves[-1][0]]
        for t, s in TASKRE.findall(seg): val.setdefault(t, metrics(s))
    st["test_complete"] = all(t in test and "AUC" in test[t] and "logloss" in test[t] for t in TASKS)
    mp = d / "out/Taobao_Action"
    mods = list(mp.glob("*.model")) if mp.exists() else []
    st["checkpoint"] = mods[0].name if mods else None
    st["checkpoint_sha256"] = hashlib.sha256(mods[0].read_bytes()).hexdigest() if mods else None
    status.append(st)
    for t in TASKS:
        for mn in ("AUC", "logloss"):
            rows.append({"run": d.name, "struct": st["struct"], "seed": st["seed"], "split": "test", "task": t, "metric": mn,
                         "value": test.get(t, {}).get(mn), "valid_value_selected": val.get(t, {}).get(mn),
                         "selected_epoch_batch": sel and f"{sel[0]}/{sel[1]}", "exit": st["exit"],
                         "evidence": f"remote_results/T004/runs/{d.name}/out/stdout.log"})
json.dump({"status": status, "rows": rows}, open(oj, "w"), indent=1)
with open(oc, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
for s in status: print(s["run"], s["exit"], s["params"], s["train_steps"], s["selected_epoch_batch"], s["test_complete"])
