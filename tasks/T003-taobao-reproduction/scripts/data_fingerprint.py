"""Data fingerprint for preprocessed Taobao_Action (run with python -I).

Usage: python -I data_fingerprint.py DATA_DIR OUT_JSON

Per split: rows, positive counts per label, sample dates (from
full_timestamp_seq[seq_len] in the paired user_info block, in meta timezone),
block counts, and a SHA-256 manifest of every parquet/json file. Paths in the
output are relative to DATA_DIR.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

data_dir = Path(sys.argv[1])
out = Path(sys.argv[2])
meta = json.loads((data_dir / "meta_data.json").read_text())
tz = meta["split_by_date"]["timezone"]
labels = meta["label"]


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


res = {"data_dir": "<DATA_ROOT>/Taobao_Action", "timezone": tz, "label_order": labels,
       "vocab_size": meta["vocab_size"], "splits": {}}
for split in ["train", "valid", "test"]:
    s = {"rows": 0, "positives": {l: 0 for l in labels}, "dates": {},
         "blocks": {k: len(list((data_dir / split / k).glob("*.parquet")))
                    for k in ["data", "user_info", "item_info"]},
         "unpaired_blocks": []}
    for fp in sorted((data_dir / split / "data").glob("*.parquet")):
        for k in ["user_info", "item_info"]:
            if not (data_dir / split / k / fp.name).exists():
                s["unpaired_blocks"].append(f"{k}/{fp.name}")
        d = pq.read_table(fp, columns=["user_index", "seq_len"] + labels).to_pandas()
        s["rows"] += len(d)
        for l in labels:
            s["positives"][l] += int((d[l] > 0.5).sum())
        ui = pd.read_parquet(data_dir / split / "user_info" / fp.name,
                             columns=["user_index", "full_timestamp_seq"]).set_index("user_index")
        tss = ui["full_timestamp_seq"]
        t = np.fromiter((tss.at[u][k] for u, k in zip(d["user_index"].to_numpy(), d["seq_len"].to_numpy())),
                        dtype=np.int64, count=len(d))
        days = pd.to_datetime(t, unit="s", utc=True).tz_convert(tz).strftime("%Y-%m-%d")
        for day, c in pd.Series(days).value_counts().items():
            s["dates"][day] = s["dates"].get(day, 0) + int(c)
    s["dates"] = dict(sorted(s["dates"].items()))
    s["positive_rate"] = {l: s["positives"][l] / s["rows"] for l in labels}
    res["splits"][split] = s

files = sorted(p for p in data_dir.rglob("*") if p.is_file() and p.suffix in (".parquet", ".json"))
manifest = [{"path": str(p.relative_to(data_dir)), "bytes": p.stat().st_size, "sha256": sha256(p)} for p in files]
res["file_count"] = len(manifest)
res["manifest"] = manifest
res["manifest_digest_sha256"] = hashlib.sha256(
    "\n".join(f"{m['path']}\t{m['bytes']}\t{m['sha256']}" for m in manifest).encode()).hexdigest()

expected = {"rows": {"train": 17822296, "valid": 2871767, "test": 2907238},
            "user_id": 470571, "item_id": 846812, "blocks": {"train": 32, "valid": 8, "test": 8},
            "label_order": ["is_click", "cart", "fav", "buy"],
            "dates": {"train": ("2017-05-06", "2017-05-11"), "valid": ("2017-05-12", "2017-05-12"),
                      "test": ("2017-05-13", "2017-05-13")}}
chk = {
    "rows": all(res["splits"][k]["rows"] == v for k, v in expected["rows"].items()),
    "user_id_vocab": meta["vocab_size"]["user_id"] == expected["user_id"],
    "item_id_vocab": meta["vocab_size"]["item_id"] == expected["item_id"],
    "blocks": all(all(n == expected["blocks"][k] for n in res["splits"][k]["blocks"].values())
                  for k in expected["blocks"]) and not any(res["splits"][k]["unpaired_blocks"] for k in expected["blocks"]),
    "label_order": labels == expected["label_order"],
    "timezone": tz == "Asia/Shanghai",
    "dates": all(min(res["splits"][k]["dates"]) == a and max(res["splits"][k]["dates"]) == b
                 for k, (a, b) in expected["dates"].items()),
}
res["checks_vs_HISTORICAL_REPRODUCTION"] = chk
res["all_pass"] = all(chk.values())
out.write_text(json.dumps(res, indent=1))
print(json.dumps({k: v for k, v in res.items() if k not in ("manifest", "vocab_size")}, indent=1))
