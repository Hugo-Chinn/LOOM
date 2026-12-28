#!/usr/bin/env python
"""Build one T004 run config: deep-copy DAGTrue_S{seed} from the historical YAML, swap only
behavior_graph from the chosen preset, set causal history visibility and run-local paths.
Usage: build_run_config.py REPO HIST_YAML DATASET_YAML STRUCT SEED DATA_ROOT MODEL_ROOT CFG_DIR
"""
import copy, json, sys, hashlib
from pathlib import Path
import yaml

repo, hist, dsy, struct, seed, data_root, model_root, cfg = sys.argv[1:9]
seed = int(seed); cfg = Path(cfg)
if cfg.exists():
    raise SystemExit(f"CFG must not exist: {cfg}")
H = yaml.safe_load(open(hist))  # yaml anchors are expanded by safe_load
base_key = f"DAGTrue_S{seed}"; src_key = f"{struct}_S{seed}"
if src_key not in H:
    raise SystemExit(f"{src_key} not in historical YAML")
TASKS = ["is_click", "cart", "fav", "buy"]
graph = copy.deepcopy(H[src_key]["behavior_graph"])
# graph validation: exactly the four labels, legal parents, no self loop, acyclic
assert sorted(graph) == sorted(TASKS), graph
for n, ps in graph.items():
    assert n not in ps and all(p in TASKS for p in ps), (n, ps)
seen, stack = set(), set()
def dfs(n):
    if n in stack: raise SystemExit(f"cycle at {n}")
    if n in seen: return
    stack.add(n); [dfs(p) for p in graph[n]]; stack.discard(n); seen.add(n)
[dfs(n) for n in TASKS]
entry = copy.deepcopy(H[base_key])
# check the preset differs from DAGTrue only in behavior_graph/seed (otherwise record)
other_diff = sorted(k for k in set(entry) | set(H[src_key])
                    if k not in ("behavior_graph",) and entry.get(k) != H[src_key].get(k))
entry["behavior_graph"] = graph
entry["history_feedback_visibility"] = "causal"
expid = f"{struct}_S{seed}_causal"
base = copy.deepcopy(H["Base"]); base["model_root"] = model_root; base["keep_checkpoint"] = True
cfg.mkdir(parents=True)
yaml.safe_dump({"Base": base, expid: entry}, open(cfg / "model_config.yaml", "w"), sort_keys=True)
D = yaml.safe_load(open(dsy)); d = D["Taobao_Action"]
d["data_root"] = data_root
for split in ("train", "valid", "test"):
    for kind, key in (("data", f"{split}_data"), ("user_info", f"{split}_user_info"), ("item_info", f"{split}_item_info")):
        d[key] = f"{data_root}/Taobao_Action/{split}/{kind}"
d["rebuild_dataset"] = False
yaml.safe_dump(D, open(cfg / "dataset_config.yaml", "w"), sort_keys=True)
prov = {"expid": expid, "structure": struct, "seed": seed, "base_entry": base_key, "graph_source": src_key,
        "behavior_graph": graph, "preset_non_graph_differences_vs_DAGTrue": other_diff,
        "changes": ["behavior_graph from preset", "history_feedback_visibility=causal",
                    "run-local data/checkpoint paths", "Base.keep_checkpoint=true"],
        "hist_yaml_sha256": hashlib.sha256(open(hist, "rb").read()).hexdigest()}
json.dump(prov, open(cfg / "provenance.json", "w"), indent=2)
print(expid)
