#!/usr/bin/env python
"""Create an independent writable Taobao_Action copy for one run.

The historical entry may write feature_map.json / feature_processor.pkl /
feature_vocab.json into the dataset directory, so each run gets its own copy.
Parquet files are hard-linked when possible (read-only use), otherwise copied;
meta_data.json and block_manifest.json are copied as files.

--blocks N keeps only part-00000..N-1 of every split (small-sample trial).
Vocabularies and meta_data.json are unchanged, so historical vocab checks still
apply; row counts then differ from the full fingerprint by design.

Usage: python -I make_run_copy.py SRC_TAOBAO_ACTION DST_DATA_ROOT [--blocks N]
"""
import argparse
import json
import os
import shutil
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("src", type=Path)
p.add_argument("dst_root", type=Path)
p.add_argument("--blocks", type=int, default=0)
a = p.parse_args()
src = a.src.resolve()
dst = a.dst_root.resolve() / "Taobao_Action"
if dst.exists():
    raise SystemExit(f"refusing to overwrite {dst}")
dst.mkdir(parents=True)
for name in ("meta_data.json", "block_manifest.json"):
    shutil.copy2(src / name, dst / name)
kept = {}
for split in ("train", "valid", "test"):
    parts = sorted((src / split / "data").glob("part-*.parquet"))
    if a.blocks:
        parts = parts[: a.blocks]
    kept[split] = [x.name for x in parts]
    for sub in ("data", "user_info", "item_info"):
        (dst / split / sub).mkdir(parents=True)
        for x in parts:
            s, d = src / split / sub / x.name, dst / split / sub / x.name
            try:
                os.link(s, d)
            except OSError:
                shutil.copy2(s, d)
(dst / "run_copy_provenance.json").write_text(json.dumps(
    {"source": "$PREPROCESSED/Taobao_Action", "blocks_limit": a.blocks or None, "kept": kept}, indent=2))
print(json.dumps(kept))
