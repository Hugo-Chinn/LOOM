#!/usr/bin/env python
"""T003 synthetic paired knowability check (diagnostic only, no training).

Builds two tiny Ali_Display_Ad_Click-format raw datasets that differ ONLY in one
behavior_log event: a `buy` at t0+150 s that matches exposure A (t0+100 s,
cate/brand A) and does not match exposure B (t0+120 s, cate/brand B). Both
datasets pass through the real historical preprocessing, the real blocked
dataloader collator, and the real RankMixer DAGTrue model (fixed weights, eval
mode). For the sample of exposure B it compares, layer by layer:

  1. A's buy label (intervention validity)
  2. B's history action ids (preprocessed full_action_seq[:seq_len])
  3. loader mask (history validity) and loader task masks (multi_masks)
  4. model input item_dict['action'] / item ids
  5. sequence embeddings and target-attention pooled output
  6. final per-task predictions

B's prediction input must be identical between the two variants.

Usage: python -I synthetic_pair_check.py REPO_ROOT OUT_DIR
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(sys.argv[1]).resolve()
OUT = Path(sys.argv[2]).resolve()
sys.path.insert(0, str(REPO / "research"))
sys.path.insert(0, str(REPO / "research" / "data" / "Taobao"))

import torch  # noqa: E402
import yaml  # noqa: E402

import preprocess_Taobao_seq_action as prep  # noqa: E402

T0 = int(pd.Timestamp("2017-05-11 12:00:00", tz="Asia/Shanghai").timestamp())
USER = "1001"
A_AD, B_AD = "11", "22"
CATE_A, BRAND_A = "501", "601"
CATE_B, BRAND_B = "502", "602"


def write_tar_csv(df, directory, stem):
    import tarfile
    import io
    data = df.to_csv(index=False).encode()
    path = directory / f"{stem}.csv.tar.gz"
    with tarfile.open(path, "w:gz") as tf:
        info = tarfile.TarInfo(f"{stem}.csv")
        info.size = len(data)
        tf.addfile(info, io.BytesIO(data))


def build_raw(directory, with_future_buy):
    directory.mkdir(parents=True, exist_ok=True)
    # Exposures: filler history for the user on 3 dates so the date split has
    # train/valid/test days; A and B are the probed pair on the train day.
    rows = []
    filler_ads = ["33", "44"]
    day = 86400
    # 12 filler exposures before A (also ensures min_user_interactions)
    for k in range(12):
        rows.append((USER, T0 - 3600 * (12 - k), filler_ads[k % 2], "430548_1007", 1, 0))
    rows.append((USER, T0 + 100, A_AD, "430548_1007", 0, 1))   # exposure A, clicked
    rows.append((USER, T0 + 120, B_AD, "430548_1007", 1, 0))   # exposure B (probe)
    rows.append((USER, T0 + 3000, filler_ads[0], "430548_1007", 1, 0))  # after B
    # valid/test days (one exposure each) so date split yields 3 non-empty splits
    for d in range(1, 9):
        rows.append((USER, T0 + d * day, filler_ads[d % 2], "430548_1007", 1, 0))
    # A second user to make vocab/statistics non-degenerate
    for k in range(14):
        rows.append(("2002", T0 - 7200 + k * day // 2, filler_ads[k % 2], "430548_1007", 1, k % 3 == 0))
    raw = pd.DataFrame(rows, columns=["user", "time_stamp", "adgroup_id", "pid", "nonclk", "clk"])
    raw["clk"] = raw["clk"].astype(int)
    write_tar_csv(raw, directory, "raw_sample")

    ads = pd.DataFrame([
        (A_AD, CATE_A, "7001", "8001", BRAND_A, 10.0),
        (B_AD, CATE_B, "7002", "8002", BRAND_B, 20.0),
        ("33", "503", "7003", "8003", "603", 30.0),
        ("44", "504", "7004", "8004", "604", 40.0),
    ], columns=["adgroup_id", "cate_id", "campaign_id", "customer", "brand", "price"])
    write_tar_csv(ads, directory, "ad_feature")

    users = pd.DataFrame([
        (USER, 1, 2, 1, 3, 1, 2, 0, 2),
        ("2002", 2, 3, 2, 4, 2, 3, 1, 3),
    ], columns=["userid", "cms_segid", "cms_group_id", "final_gender_code", "age_level",
                "pvalue_level", "shopping_level", "occupation", "new_user_class_level"])
    write_tar_csv(users, directory, "user_profile")

    beh = [(USER, T0 - 50000, "pv", "503", "603")]  # irrelevant, earlier
    if with_future_buy:
        beh.append((USER, T0 + 150, "buy", CATE_A, BRAND_A))  # matches A, not B; after B
    behavior = pd.DataFrame(beh, columns=["user", "time_stamp", "btag", "cate", "brand"])
    write_tar_csv(behavior, directory, "behavior_log")


def preprocess(raw_dir, out_dir):
    prep.preprocess_and_split(
        data_dir=str(raw_dir), output_dir=str(out_dir),
        min_user_interactions=10, min_feat_count=1,
        train_ratio=0.8, valid_ratio=0.1, test_ratio=0.1,
        n_user_parts=1, train_blocks=1, valid_blocks=1, test_blocks=1,
        behavior_label_window_seconds=86400, overwrite=True,
    )


def dataset_config(data_root):
    src = REPO / "configs/research/config_rankmixer_structure_ablation_dag/dataset_config.yaml"
    cfg = yaml.safe_load(src.read_text())["Taobao_Action"]
    meta = json.loads((data_root / "Taobao_Action" / "meta_data.json").read_text())
    for col in cfg["feature_cols"]:
        if "vocab_size" in col:
            col["vocab_size"] = int(meta["vocab_size"][col["name"]])
    cfg["data_root"] = str(data_root)
    d = data_root / "Taobao_Action"
    for split in ("train", "valid", "test"):
        cfg[f"{split}_data"] = str(d / split / "data")
        cfg[f"{split}_user_info"] = str(d / split / "user_info")
        cfg[f"{split}_item_info"] = str(d / split / "item_info")
    return cfg


def build_model_and_batch(data_root, model_root):
    from unirank.preprocess import FeatureProcessor, build_dataset
    from unirank.features import FeatureMap
    from unirank.pytorch.dataloaders.unirank_dataloader import UniRankDataloader
    import model_zoo

    mcfg = yaml.safe_load((REPO / "configs/research/config_rankmixer_structure_ablation_dag/model_config.yaml").read_text())
    params = dict(mcfg["Base"])
    params.update(mcfg["DAGTrue_S20262027"])
    params.update(dataset_config(data_root))
    params.update(model_id="DAGTrue_synthetic_pair", gpu=-1, model_root=str(model_root),
                  enable_torch_compile=False, enable_bf16=False, num_workers=0,
                  distributed=False, rank=0, local_rank=0, world_size=1)
    fe = FeatureProcessor(**params)
    build_dataset(fe, **params)
    data_dir = data_root / "Taobao_Action"
    fmap = FeatureMap("Taobao_Action", str(data_dir))
    fmap.load(str(data_dir / "feature_map.json"), params)

    loader = UniRankDataloader(
        fmap, params["train_data"], user_info=params["train_user_info"],
        item_info=params["train_item_info"], batch_size=4096, shuffle=False,
        num_workers=0, max_len=params["max_len"], drop_last=False, split="train",
        block_cache_size=1)
    batches = list(loader)
    assert len(batches) == 1, len(batches)
    torch.manual_seed(20262027)
    model = getattr(model_zoo, params["model"])(fmap, **params)
    return model, batches[0], fmap, params


def capture(model, batch, row):
    """Run the model in eval mode; capture sequence embeddings, attention output, preds."""
    store = {}
    h1 = model.attention_layers.register_forward_hook(
        lambda m, i, o: store.update(target=i[0].detach().clone(), seq_emb=i[1].detach().clone(),
                                     att_mask=i[2].detach().clone(), pooled=o.detach().clone()))
    model.eval()
    with torch.no_grad():
        out = model(batch)
    h1.remove()
    labels = ["is_click", "cart", "fav", "buy"]
    preds = torch.cat([out[f"{lab}_pred"].reshape(-1, 1) for lab in labels], dim=1)
    return {k: v[row] for k, v in store.items()}, preds[row].detach()


def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    results = {}
    for variant, flag in (("without_buy", False), ("with_buy", True)):
        vdir = OUT / variant
        build_raw(vdir / "raw", flag)
        preprocess(vdir / "raw", vdir / "data" / "Taobao_Action")
        results[variant] = vdir
    report = {"t0": T0, "A_time": T0 + 100, "B_time": T0 + 120, "buy_time": T0 + 150,
              "A": {"cate": CATE_A, "brand": BRAND_A}, "B": {"cate": CATE_B, "brand": BRAND_B}}

    layers = {}
    weights = None
    for variant, vdir in results.items():
        d = vdir / "data" / "Taobao_Action"
        data = pd.read_parquet(d / "train" / "data")
        ui = pd.read_parquet(d / "train" / "user_info")
        meta = json.loads((d / "meta_data.json").read_text())
        code2name = {v: k for k, v in meta["action_vocab"].items()}
        model, batch, fmap, params = build_model_and_batch(vdir / "data", vdir / "models")
        if weights is None:
            weights = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            model.load_state_dict(weights)  # identical weights across variants
        batch_dict, item_dict, mask, multi_masks = batch
        rows_info = []
        full_ts = {int(r.user_index): list(r.full_timestamp_seq) for r in ui.itertuples()}
        full_act = {int(r.user_index): list(r.full_action_seq) for r in ui.itertuples()}
        for i, r in enumerate(data.itertuples()):
            ts = full_ts[int(r.user_index)][int(r.seq_len)]
            rows_info.append((i, int(r.user_index), int(r.seq_len), ts))
        a_row = next(i for i, u, s, ts in rows_info if ts == T0 + 100)
        b_row = next(i for i, u, s, ts in rows_info if ts == T0 + 120)
        b_user, b_len = rows_info[b_row][1], rows_info[b_row][2]
        cap, pred = capture(model, batch, b_row)
        layers[variant] = {
            "A_labels": data.iloc[a_row][["is_click", "cart", "fav", "buy"]].astype(float).tolist(),
            "B_labels": data.iloc[b_row][["is_click", "cart", "fav", "buy"]].astype(float).tolist(),
            "B_history_action_ids_preprocessed": full_act[b_user][:b_len],
            "B_history_action_names": [code2name[c] for c in full_act[b_user][:b_len]],
            "B_history_timestamps": full_ts[b_user][:b_len],
            "loader_mask": mask[b_row].tolist(),
            "loader_task_masks": [m[b_row].tolist() for m in multi_masks],
            "model_input_action": item_dict["action"][b_row].tolist(),
            "model_input_item_id": item_dict["item_id"][b_row].tolist(),
            "attention_mask": cap["att_mask"].tolist(),
            "seq_emb": cap["seq_emb"],
            "pooled": cap["pooled"],
            "pred": pred,
        }

    w, wo = layers["with_buy"], layers["without_buy"]
    def same(key):
        a, b = w[key], wo[key]
        if torch.is_tensor(a):
            return bool(torch.equal(a, b)), float((a - b).abs().max())
        return a == b, None
    rows = []
    for key, desc in [
        ("A_labels", "A 标签 is_click/cart/fav/buy（干预有效性：buy 应改变）"),
        ("B_labels", "B 自身标签"),
        ("B_history_action_ids_preprocessed", "B 历史 action（预处理 full_action_seq[:seq_len]）"),
        ("loader_mask", "加载器历史有效性掩码 mask"),
        ("loader_task_masks", "加载器任务掩码 multi_masks（is_click/cart/fav/buy）"),
        ("model_input_action", "模型实际输入 item_dict['action']"),
        ("model_input_item_id", "模型实际输入 item_id（历史+目标）"),
        ("attention_mask", "注意力实际使用的掩码"),
        ("seq_emb", "历史序列嵌入（target attention 输入）"),
        ("pooled", "target attention 池化输出"),
        ("pred", "B 的各任务预测"),
    ]:
        eq, diff = same(key)
        rows.append({"layer": key, "desc": desc, "identical": eq, "max_abs_diff": diff})
    report["comparison"] = rows
    report["details"] = {v: {k: (val.tolist() if torch.is_tensor(val) and k == "pred" else val)
                             for k, val in d.items() if k not in ("seq_emb", "pooled")}
                         for v, d in layers.items()}
    leak = not all(r["identical"] for r in rows if r["layer"] not in ("A_labels",))
    report["intervention_effective"] = not rows[0]["identical"]
    report["B_input_changed"] = leak
    (OUT / "synthetic_pair_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str))
    print(json.dumps({k: report[k] for k in ("intervention_effective", "B_input_changed")}, indent=2))
    for r in rows:
        print(f"{'SAME' if r['identical'] else 'DIFF'}  {r['layer']:<36} max|Δ|={r['max_abs_diff']}  {r['desc']}")


if __name__ == "__main__":
    main()
