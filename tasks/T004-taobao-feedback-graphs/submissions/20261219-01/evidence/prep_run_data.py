#!/usr/bin/env python
"""Per-run data view: copy metadata (writable), hard-link read-only parquet parts.
Usage: prep_run_data.py SRC_TAOBAO_ACTION DST_TAOBAO_ACTION BLOCKS_LIMIT(0=all)"""
import json, os, shutil, sys
from pathlib import Path
src, dst, lim = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
if dst.exists(): raise SystemExit(f"exists: {dst}")
dst.mkdir(parents=True)
for f in ("meta_data.json", "block_manifest.json"):
    shutil.copy2(src / f, dst / f)
kept = {}
for split in ("train", "valid", "test"):
    parts = sorted(p.name for p in (src / split / "data").glob("part-*.parquet"))
    if lim: parts = parts[:lim]
    kept[split] = parts
    for kind in ("data", "user_info", "item_info"):
        (dst / split / kind).mkdir(parents=True)
        for p in parts:
            s = src / split / kind / p
            os.chmod(s, 0o444)
            os.link(s, dst / split / kind / p)
json.dump({"source": "$T004_PREPROCESSED/Taobao_Action", "blocks_limit": lim or None, "kept": kept,
           "method": "metadata copied; parquet hard-linked read-only"}, open(dst / "run_copy_provenance.json", "w"), indent=2)
