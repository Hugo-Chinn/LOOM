#!/usr/bin/env python
"""Real-data leakage audit: for sampled target rows, does history contain a cate/brand-matched
exposure whose cart/fav/buy feedback is visible to the loader although its window is still open
(or, with event-time columns, whose first event happens at/after the target time)?
Usage: audit_open_window.py TAOBAO_ACTION_DIR SPLIT BLOCK N_SAMPLES MODE(full|causal) OUT_JSON"""
import sys, json, numpy as np, pandas as pd, pyarrow.parquet as pq
root, split, blk, n, mode, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5], sys.argv[6]
part = f"part-{blk:05d}.parquet"
d = pq.read_table(f"{root}/{split}/data/{part}").to_pandas()
u = pq.read_table(f"{root}/{split}/user_info/{part}").to_pandas().set_index("user_index")
it = pq.read_table(f"{root}/{split}/item_info/{part}").to_pandas().set_index("item_index")
cb = dict(zip(it.index, zip(it["cate_id"], it["brand"])))
av = json.load(open(f"{root}/meta_data.json"))["action_vocab"]
names = {v: k for k, v in av.items()}
has_ev = "full_first_buy_time_seq" in u.columns
rng = np.random.default_rng(2); idx = rng.choice(len(d), min(n, len(d)), replace=False)
W, L = 86400, 100
res = {lab: {"flag": [], "y": []} for lab in ("cart", "fav", "buy")}
viol = {lab: 0 for lab in res}; unknown = 0
for i in idx:
    r = d.iloc[i]; s = int(r.seq_len); row = u.loc[r.user_index]
    ts = np.asarray(row.full_timestamp_seq); ac = np.asarray(row.full_action_seq); items = np.asarray(row.full_item_seq)
    t = ts[s]; lo = max(0, s - L); key = cb.get(items[s])
    same = np.array([cb.get(x) == key for x in items[lo:s]], dtype=bool)
    for lab in res:
        vis = np.array([lab in names[a].split("|") for a in ac[lo:s]], dtype=bool)
        if mode == "causal":
            ev = np.asarray(row[f"full_first_{lab}_time_seq"])[lo:s]
            vis = vis & (ts[lo:s] < t) & (ev >= 0) & (ev < t)
            viol[lab] += int((vis & (ev >= t)).sum())
        elif has_ev:
            ev = np.asarray(row[f"full_first_{lab}_time_seq"])[lo:s]
            viol[lab] += int((vis & ((ev >= t) | (ts[lo:s] >= t))).sum())
        else:
            unknown += int((vis & (ts[lo:s] + W > t)).sum())
        openw = ts[lo:s] + W > t
        res[lab]["flag"].append(bool((same & openw & vis).any())); res[lab]["y"].append(float(r[lab]))
summary = {"root": "<masked>", "split": split, "block": blk, "samples": int(len(idx)), "mode": mode,
           "has_event_time_columns": bool(has_ev), "visible_future_feedback_positions": viol,
           "undeterminable_open_window_positions": unknown if not has_ev else 0, "per_task": {}}
for lab, v in res.items():
    f, y = np.array(v["flag"]), np.array(v["y"])
    summary["per_task"][lab] = {"base_rate": float(y.mean()), "flag_share": float(f.mean()),
        "p_y1_given_flag": float(y[f].mean()) if f.any() else None, "positives_flagged": float(f[y == 1].mean()) if (y == 1).any() else None}
json.dump(summary, open(out, "w"), indent=2); print(json.dumps(summary, indent=1))
