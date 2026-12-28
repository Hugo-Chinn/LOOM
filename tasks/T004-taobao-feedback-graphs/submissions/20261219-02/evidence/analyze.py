#!/usr/bin/env python
"""Paired candidate - reference analysis per task/metric (pre-registered rule).
Usage: analyze.py RESULTS_JSON OUT_JSON OUT_MD
Rule: gain/regression only if all paired diffs share the sign (AUC: + gain; logloss: - gain) and
|mean diff| > reference cross-seed sample std; else 'no distinguishable difference'.
<2 pairs: std unknown, rule not applicable."""
import sys, json, statistics as st
d = json.load(open(sys.argv[1]))
REF = "DAGTrue"; TASKS = ["is_click", "cart", "fav", "buy"]; METRICS = ["AUC", "logloss"]
CANDS = ["DAGCartRoot", "DAGFavRoot", "DAGSinkSwap", "DAGChainTrue", "DAGChainReverse", "DAGChainShuffle"]
valid = {(s["struct"], s["seed"]) for s in d["status"] if s["exit"] == "0" and s["test_complete"]}
val = {(r["struct"], r["seed"], r["task"], r["metric"]): r["value"] for r in d["rows"] if (r["struct"], r["seed"]) in valid}
out, md = [], []
md.append("| 候选 | 任务 | 指标 | 配对 seeds | 参考均值±std | 候选均值±std | 逐 seed 差值 (候选−参考) | 差值均值 | 差值 std | 差值范围 | 判读 |")
md.append("|---|---|---|---|---|---|---|---|---|---|---|")
def ms(x): return f"{st.mean(x):.6f}±{st.stdev(x):.6f}" if len(x) > 1 else (f"{x[0]:.6f}±NA" if x else "NA")
for c in CANDS:
    for t in TASKS:
        for m in METRICS:
            seeds = sorted(s for (st_, s) in valid if st_ == c and (REF, s) in valid)
            ref_all = [val[(REF, s, t, m)] for (st_, s) in sorted(valid) if st_ == REF]
            refp = [val[(REF, s, t, m)] for s in seeds]; cp = [val[(c, s, t, m)] for s in seeds]
            diffs = [a - b for a, b in zip(cp, refp)]
            rec = {"candidate": c, "task": t, "metric": m, "seeds": seeds, "ref": refp, "cand": cp, "diffs": diffs}
            if len(diffs) < 2:
                rec["verdict"] = "未测" if not diffs else "仅一对，波动未知"
            else:
                mean = st.mean(diffs); sd = st.stdev(diffs); thr = st.stdev(refp)
                good = (lambda x: x > 0) if m == "AUC" else (lambda x: x < 0)
                same = all(x > 0 for x in diffs) or all(x < 0 for x in diffs)
                rec.update(mean=mean, std=sd, min=min(diffs), max=max(diffs), ref_std=thr)
                if same and abs(mean) > thr:
                    rec["verdict"] = "收益" if good(mean) else "回退"
                else:
                    rec["verdict"] = "无可区分差异"
            out.append(rec)
            if diffs:
                md.append(f"| {c} | {t} | {m} | {len(seeds)} | {ms(refp)} | {ms(cp)} | " + ", ".join(f"{x:+.6f}" for x in diffs) +
                          f" | {rec.get('mean', diffs[0]):+.6f} | " + (f"{rec['std']:.6f}" if 'std' in rec else "NA") +
                          f" | " + (f"[{rec['min']:+.6f}, {rec['max']:+.6f}]" if 'min' in rec else "NA") + f" | {rec['verdict']} |")
            else:
                md.append(f"| {c} | {t} | {m} | 0 | NA | NA | NA | NA | NA | NA | 未测 |")
json.dump(out, open(sys.argv[2], "w"), indent=1)
open(sys.argv[3], "w").write("\n".join(md) + "\n")
print("\n".join(md))
