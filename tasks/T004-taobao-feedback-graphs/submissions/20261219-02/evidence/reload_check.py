#!/usr/bin/env python
"""Checkpoint reload check: rebuild model from a run's config, load saved weights, re-evaluate test.
Usage: reload_check.py REPO RUN_DIR OUT_JSON   (run with CUDA_VISIBLE_DEVICES set)"""
import sys, os, json, re, logging
from pathlib import Path
repo, rd, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
sys.path.insert(0, str(repo / "research")); os.chdir(repo / "research")
import torch
from unirank.utils import load_config
from unirank.features import FeatureMap
from unirank.pytorch.dataloaders import RankDataLoader
import model_zoo
logging.basicConfig(level=logging.INFO, stream=sys.stdout)
expid = json.load(open(rd / "config/provenance.json"))["expid"]
params = load_config(str(rd / "config"), expid)
params.update(gpu=0 if torch.cuda.is_available() else -1, num_workers=4, distributed=False, rank=0, local_rank=0, world_size=1, verbose=0)
data_dir = os.path.join(params["data_root"], params["dataset_id"])
fm = FeatureMap(params["dataset_id"], data_dir); fm.load(os.path.join(data_dir, "feature_map.json"), params)
model = getattr(model_zoo, params["model"])(fm, **params); model.model_to_device()
ck = next((rd / "out/Taobao_Action").glob("*.model"))
model.load_weights(str(ck))
gen = RankDataLoader(fm, stage="test", **params).make_iterator()
res = model.evaluate(gen)
log = (rd / "out/stdout.log").read_text(errors="replace").replace("\r", "\n")
seg = log[log.find("Test evaluation"):]
logged = {t: {k: float(v) for k, v in re.findall(r"(\w+): ([-\d.]+)", s)} for t, s in re.findall(r"\[Task: (\w+)\]\[Metrics\] (.*?)$", seg, re.M)}
print("RESULT", res)
json.dump({"run": rd.name, "checkpoint": ck.name, "reloaded": {k: float(v) for k, v in dict(res).items()} if res else None,
           "logged_test": logged}, open(out, "w"), indent=1)
