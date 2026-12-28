#!/usr/bin/env python
"""full-mode patched collator vs original collator, tensor-by-tensor.
Usage: check_full_equiv.py REPO ORIG_LOADER_PY DATA_ROOT FEATURE_MAP SPLIT BLOCK N OUT_JSON"""
import sys, json, importlib.util
from pathlib import Path
repo, orig, root, fmj, split, blk, n, out = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]), sys.argv[4], sys.argv[5], int(sys.argv[6]), int(sys.argv[7]), sys.argv[8]
sys.path.insert(0, str(repo / "research"))
import numpy as np, pandas as pd, torch
from unirank.features import FeatureMap
from unirank.pytorch.dataloaders.unirank_dataloader import BlockedBatchCollator as New
spec = importlib.util.spec_from_file_location("unirank.pytorch.dataloaders._orig", orig); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
fm = FeatureMap("Taobao_Action", str(root)); fm.load(fmj, {})
part = f"part-{blk:05d}.parquet"; d = pd.read_parquet(root / split / "data" / part).iloc[:n]
ci = {c: i for i, c in enumerate(d.columns)}
pl = {"rows": d.to_numpy(dtype=np.float64), "user_info_file": root / split / "user_info" / part, "item_info_file": root / split / "item_info" / part}
a = New(fm, 100, ci, str(root / split / "user_info"), str(root / split / "item_info"))(pl)
b = m.BlockedBatchCollator(fm, 100, ci, str(root / split / "user_info"), str(root / split / "item_info"))(pl)
eq = {"batch_dict": all(torch.equal(a[0][k], b[0][k]) for k in b[0]) and a[0].keys() == b[0].keys(),
      "item_dict": all(torch.equal(a[1][k], b[1][k]) for k in b[1]) and a[1].keys() == b[1].keys(),
      "mask": torch.equal(a[2], b[2]), "multi_masks": all(torch.equal(x, y) for x, y in zip(a[3], b[3]))}
res = {"split": split, "block": blk, "rows": len(d), "equal": eq, "all_equal": all(eq.values())}
json.dump(res, open(out, "w"), indent=1); print(res)
