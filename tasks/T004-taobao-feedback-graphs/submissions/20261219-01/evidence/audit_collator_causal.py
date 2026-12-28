#!/usr/bin/env python
"""End-to-end real-data causal audit through the real BlockedBatchCollator (max_len from config).
For every split/block, sample K target rows, build batches in 'full' and 'causal' modes and check,
against an independent per-row reimplementation from raw user_info columns, that in causal mode:
  * every visible is_click bit has history exposure time < t;
  * every visible cart/fav/buy bit has a recorded first event time in [0, t);
  * the output equals the expected rewrite exactly; mask / item ids / labels equal full mode.
Also counts how many feedback bits full mode exposes that are not observable at t (the old leak).
Usage: audit_collator_causal.py REPO DATA_ROOT FEATURE_MAP_JSON MAX_LEN K OUT_JSON"""
import sys, os, json
from pathlib import Path
repo, root, fmj, max_len, K, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), Path(sys.argv[6])
sys.path.insert(0, str(repo / "research"))
import numpy as np, pandas as pd, torch
from unirank.features import FeatureMap
from unirank.pytorch.dataloaders.unirank_dataloader import BlockedBatchCollator

fm = FeatureMap("Taobao_Action", str(root)); fm.load(str(fmj), {})
av = json.load(open(root / "meta_data.json"))["action_vocab"]
names = {int(v): k for k, v in av.items()}
LABS = ["is_click", "cart", "fav", "buy"]
def bits(code):
    p = set() if names[code] == "exposure" else set(names[code].split("|"))
    return [l in p for l in LABS]
code2bits = {c: bits(c) for c in names}
bits2code = {tuple(b): c for c, b in code2bits.items()}
rng = np.random.default_rng(20261219)
tot = {"rows": 0, "hist_positions": 0, "same_ts_positions": 0, "after_t_positions": 0,
       "causal_violations": {l: 0 for l in LABS}, "causal_mismatch_vs_reference": 0,
       "non_action_tensor_mismatch": 0,
       "full_mode_unobservable_visible": {l: 0 for l in LABS}, "full_visible": {l: 0 for l in LABS},
       "causal_visible": {l: 0 for l in LABS}, "blocks": []}
for split in ("train", "valid", "test"):
    for f in sorted((root / split / "data").glob("part-*.parquet")):
        d = pd.read_parquet(f)
        idx = rng.choice(len(d), min(K, len(d)), replace=False)
        sub = d.iloc[np.sort(idx)]
        ci = {c: i for i, c in enumerate(d.columns)}
        uf, itf = root / split / "user_info" / f.name, root / split / "item_info" / f.name
        u = pd.read_parquet(uf).set_index("user_index")
        res = {}
        for mode in ("full", "causal"):
            coll = BlockedBatchCollator(fm, max_len, ci, str(root / split / "user_info"), str(root / split / "item_info"),
                                        history_feedback_visibility=mode)
            res[mode] = coll({"rows": sub.to_numpy(dtype=np.float64), "user_info_file": uf, "item_info_file": itf})
        bf, itf_, mf, mmf = res["full"]; bc, itc, mc, mmc = res["causal"]
        same = torch.equal(mf, mc) and all(torch.equal(itf_[k], itc[k]) for k in itf_ if k != "action") \
            and all(torch.equal(bf[k], bc[k]) for k in bf)
        tot["non_action_tensor_mismatch"] += int(not same)
        A_f = itf_["action"][:, :-1].numpy(); A_c = itc["action"][:, :-1].numpy()
        bstat = {"split": split, "block": f.name, "rows": len(sub), "violations": 0, "mismatch": 0}
        for r in range(len(sub)):
            row = sub.iloc[r]; s = int(row.seq_len); ur = u.loc[int(row.user_index)]
            ts = np.asarray(ur.full_timestamp_seq); t = ts[s]
            lo = max(0, s - max_len); n = s - lo
            hts = ts[lo:s]
            ev = {l: np.asarray(ur[f"full_first_{l}_time_seq"])[lo:s] for l in LABS[1:]}
            off = max_len - n  # pre padding
            tot["hist_positions"] += n; tot["same_ts_positions"] += int((hts == t).sum()); tot["after_t_positions"] += int((hts > t).sum())
            for p in range(n):
                cf, cc = int(A_f[r, off + p]), int(A_c[r, off + p])
                bfull, bcaus = code2bits[cf], code2bits[cc]
                obs = [hts[p] < t] + [hts[p] < t and 0 <= ev[l][p] < t for l in LABS[1:]]
                exp = tuple(bool(b and o) for b, o in zip(bfull, obs))
                if bits2code[exp] != cc: tot["causal_mismatch_vs_reference"] += 1; bstat["mismatch"] += 1
                for j, l in enumerate(LABS):
                    tot["full_visible"][l] += int(bfull[j]); tot["causal_visible"][l] += int(bcaus[j])
                    if bfull[j] and not obs[j]: tot["full_mode_unobservable_visible"][l] += 1
                    if bcaus[j] and not obs[j]: tot["causal_violations"][l] += 1; bstat["violations"] += 1
            if A_c[r, :off].any() or A_f[r, :off].any(): tot["causal_mismatch_vs_reference"] += 1
        tot["rows"] += len(sub); tot["blocks"].append(bstat)
        print(split, f.name, bstat, flush=True)
tot["passed"] = sum(tot["causal_violations"].values()) == 0 and tot["causal_mismatch_vs_reference"] == 0 and tot["non_action_tensor_mismatch"] == 0
tot["config"] = {"max_len": max_len, "rows_per_block": K, "seed": 20261219, "data_root": "<T004 causal preprocessed>"}
json.dump(tot, open(out, "w"), indent=1)
print(json.dumps({k: v for k, v in tot.items() if k != "blocks"}, indent=1))
