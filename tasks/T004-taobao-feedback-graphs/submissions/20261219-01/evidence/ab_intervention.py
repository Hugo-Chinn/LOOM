#!/usr/bin/env python
"""T004 A/B future-event intervention check (brief: 'make the pairwise check').

Two synthetic datasets differ only by a buy at T0+150 matching exposure A (T0+100) and not B (T0+120).
For each visibility mode, build batches for user 0's test-split samples through the real
BlockedBatchCollator and a fixed-weight RankMixer (eval mode), then compare for sample B:
history action ids, loader mask, multi_masks, model-side sequence embedding, attention pooling
and final predictions. Also confirms the intervention flips A's buy label.
Usage: ab_intervention.py REPO_ROOT SYNTH_ROOT SMOKE_CFG OUT_JSON
"""
import json, sys, os
from pathlib import Path
repo, synth, cfg, out = map(Path, sys.argv[1:5])
sys.path.insert(0, str(repo / "research"))
os.chdir(repo / "research")
import numpy as np, pandas as pd, torch, yaml
from unirank.features import FeatureMap
from unirank.pytorch.dataloaders.unirank_dataloader import BlockedBatchCollator
from unirank.pytorch.torch_utils import build_batch_dict_from_tensor  # noqa: F401
import model_zoo

torch.manual_seed(0)
mc = yaml.safe_load(open(cfg / "model_config.yaml"))
key = [k for k in mc if k != "Base"][0]
params = {**mc["Base"], **mc[key]}
params.update(gpu=-1, model_id="ab", enable_torch_compile=False)
results = {}

def load(variant):
    root = synth / f"pre_{variant}" / "Taobao_Action"
    fm = FeatureMap("Taobao_Action", str(root))
    fm.load(str(root / "feature_map.json"), params)
    data = pd.read_parquet(root / "test/data/part-00000.parquet")
    return root, fm, data

def batch(root, fm, data, mode):
    cols = list(data.columns)
    col_index = {c: i for i, c in enumerate(cols)}
    coll = BlockedBatchCollator(fm, params["max_len"], col_index,
                                str(root / "test/user_info"), str(root / "test/item_info"),
                                history_feedback_visibility=mode)
    rows = data[data.user_index == 0].sort_values("seq_len").to_numpy(dtype=np.float64)
    return coll({"rows": rows, "user_info_file": root / "test/user_info/part-00000.parquet",
                 "item_info_file": root / "test/item_info/part-00000.parquet"}), data[data.user_index == 0].sort_values("seq_len")

for mode in ("full", "causal"):
    per = {}
    model = None
    for variant in ("with_buy", "without_buy"):
        root, fm, data = load(variant)
        if model is None:
            model = getattr(model_zoo, params["model"])(fm, **params)
            model.eval()
            state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            model.load_state_dict(state)
        (bd, item, mask, mm), rows = batch(root, fm, data, mode)
        cap = {}
        h = model.attention_layers.register_forward_hook(lambda m, i, o: cap.update(seq_in=i[1].detach().clone(), att_mask=i[2].detach().clone(), pooled=o.detach().clone()))
        with torch.no_grad():
            pred = model((bd, item, mask, mm))
        h.remove()
        per[variant] = dict(rows=rows, action=item["action"].clone(), mask=mask.clone(),
                            mm=torch.stack(mm, -1).clone(), pred={k: v.detach().clone() for k, v in pred.items() if k.endswith("_pred")}, **cap)
    w, wo = per["with_buy"], per["without_buy"]
    # rows sorted by seq_len: index 0 = A (T0+100), 1 = B (T0+120), 2 = C (T0+300)
    a_buy = (float(w["rows"].iloc[0]["buy"]), float(wo["rows"].iloc[0]["buy"]))
    rep = {"A_buy_label_with_vs_without": a_buy, "intervention_effective": a_buy[0] != a_buy[1]}
    for name, idx in (("B", 1), ("C_after_buy", 2)):
        d = {}
        for f in ("action", "mask", "mm", "seq_in", "att_mask", "pooled"):
            d[f + "_identical"] = bool(torch.equal(w[f][idx], wo[f][idx]))
        d["pred_max_abs_diff"] = max(float((w["pred"][k][idx] - wo["pred"][k][idx]).abs().max()) for k in w["pred"])
        d["history_action_ids_with"] = w["action"][idx].tolist()
        d["history_action_ids_without"] = wo["action"][idx].tolist()
        rep[name] = d
    results[mode] = rep
out.parent.mkdir(parents=True, exist_ok=True)
json.dump(results, open(out, "w"), indent=2)
print(json.dumps({m: {k: (v if not isinstance(v, dict) else {kk: vv for kk, vv in v.items() if not kk.startswith("history")}) for k, v in r.items()} for m, r in results.items()}, indent=1))
