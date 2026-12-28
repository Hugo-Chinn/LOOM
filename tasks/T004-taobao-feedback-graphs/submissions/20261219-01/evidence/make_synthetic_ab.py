#!/usr/bin/env python
"""Tiny synthetic Ali_Display_Ad_Click CSVs for the T004 A/B future-event intervention test.

User 1 has exposures on 8 days. On the last day (test split): exposure A at T0+100 (cate 1/brand 1),
exposure B at T0+120 (cate 2/brand 2). Variant "with_buy" adds a buy at T0+150 matching A only.
Filler users make the vocabularies non-trivial. Usage: make_synthetic_ab.py OUT_DIR {with_buy,without_buy}
"""
import sys
from pathlib import Path
import pandas as pd

out = Path(sys.argv[1]); variant = sys.argv[2]
assert variant in ("with_buy", "without_buy")
out.mkdir(parents=True, exist_ok=True)
DAY0 = 1494000000 - (1494000000 % 86400) - 8 * 3600 + 86400  # Asia/Shanghai midnight
T0 = DAY0 + 7 * 86400 + 3600  # last (8th) day, 01:00 local
rows, beh = [], []
for u in range(1, 7):
    for d in range(8):
        for k in range(3):
            ts = DAY0 + d * 86400 + 7200 + 600 * k + u
            ad = 3 + (u + d + k) % 6
            rows.append((u, ts, ad, "p1", 0 if k else 1, 1 if k == 0 else 0))
            if u > 1 and k == 0:
                beh.append((u, ts + 30, "cart", 10 + ad % 3, 10 + ad % 3))
rows.append((1, T0 + 100, 1, "p1", 0, 1))  # exposure A, clicked
rows.append((1, T0 + 120, 2, "p1", 1, 0))  # exposure B
rows.append((1, T0 + 300, 3, "p1", 1, 0))  # later exposure C (sees both)
if variant == "with_buy":
    beh.append((1, T0 + 150, "buy", 1, 1))  # buy matching A (cate 1, brand 1), not B
beh.append((1, T0 + 10, "pv", 1, 1))
pd.DataFrame(rows, columns=["user", "time_stamp", "adgroup_id", "pid", "nonclk", "clk"]).to_csv(out / "raw_sample.csv", index=False)
ads = [(1, 1, 1, 1, 1, 10.0), (2, 2, 2, 2, 2, 20.0)] + [(a, 10 + a % 3, a, a, 10 + a % 3, 5.0 * a) for a in range(3, 9)]
pd.DataFrame(ads, columns=["adgroup_id", "cate_id", "campaign_id", "customer", "brand", "price"]).to_csv(out / "ad_feature.csv", index=False)
pd.DataFrame([(u, 1, 1, 1, 1, 1, 1, 0, 1) for u in range(1, 7)],
             columns=["userid", "cms_segid", "cms_group_id", "final_gender_code", "age_level",
                      "pvalue_level", "shopping_level", "occupation", "new_user_class_level"]).to_csv(out / "user_profile.csv", index=False)
pd.DataFrame(beh, columns=["user", "time_stamp", "btag", "cate", "brand"]).to_csv(out / "behavior_log.csv", index=False)
print(out, "T0=", T0)
