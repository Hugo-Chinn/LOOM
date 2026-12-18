#!/usr/bin/env python
"""T003 real-data knowability audit (read-only, no training).

For every split and block of a preprocessed Taobao_Action directory, and for
each sample's history positions actually fed to the model (last max_len
exposures before seq_len), classify the history action feedback:

  - history exposure h at time t_h, sample prediction time t_s = exposure time.
  - click feedback is available at an unknown point after t_h (raw_sample
    has no click time). Same-timestamp history (t_h == t_s) is counted apart.
  - cart/fav/buy bits are defined as "any matching behavior in (t_h, t_h+86400]"
    (actually [t_h, t_h+W] by searchsorted side=left). The bit's earliest
    possible availability is the first matching behavior time, which is not
    stored; we bound it: if t_s - t_h >= W the full window had closed before
    t_s (knowable at window close); if t_s - t_h < W the window was still open
    at t_s, so the bit may encode an event after t_s (potential violation).
    Positive bits with open windows are "potential violations" ("无法判定"
    without first-event times). Zero bits with open windows also leak
    ("not yet happened" vs "will not happen"), counted separately.

Usage: python -I real_data_knowability.py DATA_DIR OUT_JSON [MAX_LEN]
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(sys.argv[1]).resolve()
OUT = Path(sys.argv[2]).resolve()
MAX_LEN = int(sys.argv[3]) if len(sys.argv) > 3 else 100
W = 86400

meta = json.loads((DATA / "meta_data.json").read_text())
vocab = meta["action_vocab"]
code_bits = {}
for name, code in vocab.items():
    parts = set(name.split("|")) if name != "exposure" else set()
    code_bits[int(code)] = tuple(int(x in parts) for x in ("is_click", "cart", "fav", "buy"))
lut = np.zeros((max(code_bits) + 1, 4), dtype=np.int8)
for c, b in code_bits.items():
    lut[c] = b

def split_start(split):
    if split == "train":
        return None
    rng = meta["split_by_date"][f"{split}_range"].split("~")[0].strip()
    return int(pd.Timestamp(rng + " 00:00:00", tz=meta["split_by_date"]["timezone"]).timestamp())


report = {"data_dir": "$DATA_ROOT/Taobao_Action", "max_len": MAX_LEN, "window_seconds": W,
          "action_vocab": vocab, "splits": {}}

for split in ("train", "valid", "test"):
    d = DATA / split
    agg = {"samples": 0, "history_positions": 0, "same_timestamp_positions": 0,
           "open_window_positions": 0, "open_window_samples": 0,
           "open_window_positive_cfb_bits": [0, 0, 0], "open_window_any_positive_cfb": 0,
           "closed_window_positions": 0, "click_positive_history": 0,
           "click_positive_same_timestamp": 0, "cross_split_open_window_positions": 0, "cross_split_open_window_positive_cfb": 0,
           "blocks": 0}
    for fp in sorted((d / "data").glob("part-*.parquet")):
        ui = pd.read_parquet(d / "user_info" / fp.name, columns=["user_index", "full_action_seq", "full_timestamp_seq"])
        ui = ui.set_index("user_index")
        df = pd.read_parquet(fp, columns=["user_index", "seq_len"])
        agg["blocks"] += 1
        acts = ui["full_action_seq"].to_dict()
        tss = ui["full_timestamp_seq"].to_dict()
        boundary = split_start(split)
        for u, g in df.groupby("user_index", sort=False):
            a = np.asarray(acts[u], dtype=np.int64)
            t = np.asarray(tss[u], dtype=np.int64)
            for s in g["seq_len"].to_numpy():
                s = int(s)
                agg["samples"] += 1
                lo = max(0, s - MAX_LEN)
                if s == 0:
                    continue
                th = t[lo:s]
                ts = t[s]
                bits = lut[a[lo:s]]
                gap = ts - th
                same = gap == 0
                open_w = gap < W
                agg["history_positions"] += int(s - lo)
                agg["same_timestamp_positions"] += int(same.sum())
                agg["open_window_positions"] += int(open_w.sum())
                agg["closed_window_positions"] += int((~open_w).sum())
                agg["click_positive_history"] += int(bits[:, 0].sum())
                agg["click_positive_same_timestamp"] += int((bits[:, 0] * same).sum())
                if open_w.any():
                    agg["open_window_samples"] += 1
                pos = bits[:, 1:] * open_w[:, None]
                for k in range(3):
                    agg["open_window_positive_cfb_bits"][k] += int(pos[:, k].sum())
                agg["open_window_any_positive_cfb"] += int((pos.sum(1) > 0).sum())
                if boundary is not None:
                    cross = open_w & (th < boundary)
                    agg["cross_split_open_window_positions"] += int(cross.sum())
                    agg["cross_split_open_window_positive_cfb"] += int(((pos.sum(1) > 0) & cross).sum())
    report["splits"][split] = agg
    print(split, json.dumps(agg))

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2))
