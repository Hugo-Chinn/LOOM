#!/usr/bin/env python
"""Per-graph structure facts mirroring RankMixer._initialize_behavior_graph (topological order,
depths, descendants = deep_progressive auxiliary stages, parent fusion nodes).
Usage: graph_coverage.py RUNS_DIR PREFIX OUT_JSON"""
import sys, json
from pathlib import Path
L = ["is_click", "cart", "fav", "buy"]
res = {}
for d in sorted(Path(sys.argv[1]).glob(sys.argv[2] + "*")):
    if ".failed_" in d.name: continue
    p = json.load(open(d / "config/provenance.json")); s = p["struct"] if "struct" in p else d.name.split("_")[1]
    if s in res: continue
    g = p["behavior_graph"]; par = [[L.index(x) for x in g[l]] for l in L]
    ch = [[c for c in range(4) if i in par[c]] for i in range(4)]
    indeg = [len(x) for x in par]; q = [i for i in range(4) if indeg[i] == 0]; order = []
    while q:
        n = q.pop(0); order.append(n)
        for c in ch[n]:
            indeg[c] -= 1
            if indeg[c] == 0: q.append(c)
    dep = [0] * 4
    for n in order:
        if par[n]: dep[n] = max(dep[x] for x in par[n]) + 1
    desc = []
    for n in range(4):
        seen, stack = set(), list(ch[n])
        while stack:
            c = stack.pop()
            if c not in seen: seen.add(c); stack += ch[c]
        desc.append(sorted(seen, key=order.index))
    res[s] = {"graph": g, "topological_order": [L[i] for i in order], "depth": dict(zip(L, dep)),
              "aux_supervision_stages": {L[i]: [L[j] for j in desc[i]] for i in range(4)},
              "n_aux_heads": sum(len(x) for x in desc), "fusion_nodes(>=2 parents)": [L[i] for i in range(4) if len(par[i]) >= 2],
              "roots": [L[i] for i in range(4) if not par[i]], "edges": sum(len(x) for x in par)}
json.dump(res, open(sys.argv[3], "w"), indent=1)
for s, r in res.items():
    print(s, "| order", "→".join(r["topological_order"]), "| depth", r["depth"], "| aux", r["aux_supervision_stages"], "| n_aux", r["n_aux_heads"], "| fusion", r["fusion_nodes(>=2 parents)"])
