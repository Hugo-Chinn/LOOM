"""Compare T004 causal preprocessing output with T003 preprocessing: shared columns must be identical."""
import sys, json, hashlib
from pathlib import Path
import pyarrow.parquet as pq
old, new, out = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
res = {"blocks": [], "all_equal": True}
for split in ("train", "valid", "test"):
    for sub in ("data", "item_info", "user_info"):
        for f in sorted((old / split / sub).glob("*.parquet")):
            g = new / split / sub / f.name
            to = pq.read_table(f); tn = pq.read_table(g)
            cols = to.column_names
            eq = tn.num_rows == to.num_rows and all(tn.column(c).equals(to.column(c)) for c in cols)
            extra = [c for c in tn.column_names if c not in cols]
            r = {"split": split, "sub": sub, "file": f.name, "rows": to.num_rows, "shared_equal": bool(eq), "extra_cols": extra}
            if sub == "user_info" and extra:
                # check alignment: event-time lists same length as timestamp lists, ev>=ts or -1
                ts = tn.column("full_timestamp_seq").to_pylist()
                bad = 0
                for c in extra:
                    ev = tn.column(c).to_pylist()
                    for a, b in zip(ts, ev):
                        if len(a) != len(b): bad += 1; continue
                        bad += sum(1 for x, y in zip(a, b) if y != -1 and y < x)
                r["event_time_misaligned"] = bad
                if bad: res["all_equal"] = False
            if not eq: res["all_equal"] = False
            res["blocks"].append(r)
    nf = len(list((new / split / "data").glob("*.parquet")))
    res[f"{split}_blocks_new"] = nf
json.dump(res, open(out, "w"), indent=1)
print("all_equal", res["all_equal"], "files", len(res["blocks"]), {k: v for k, v in res.items() if k.endswith("_new")})
print("rows by split", {s: sum(b["rows"] for b in res["blocks"] if b["split"] == s and b["sub"] == "data") for s in ("train","valid","test")})
