"""オリ展の外れ値（場ごと・項目ごとに |x−中央値| > 8×1.4826×MAD）を行で書き出す。速すぎる側（順位で有利になる側）を区別。
出力: db_oriten_outliers.csv"""
import sqlite3, pandas as pd
from pathlib import Path
OUT = Path(__file__).resolve().parent
con = sqlite3.connect("file:/home/user/verbose-engine/data/boatrace.db?mode=ro", uri=True)
o = pd.read_sql_query("select * from oriten where hd between '20240301' and '20261130'", con)
rows = []
for j, g in o.groupby("jcd"):
    for c in ["lap", "mawari", "chokusen"]:
        s = g[c].dropna()
        if s.empty: continue
        med = s.median(); sd = 1.4826 * ((s - med).abs().median() or 0.01)
        x = g[(g[c] - med).abs() > 8 * sd].copy()
        x["col"] = c; x["value"] = x[c]; x["venue_median"] = med; x["z"] = (x[c] - med) / sd; x["side"] = x.z.map(lambda z: "fast" if z < 0 else "slow")
        rows.append(x)
r = pd.concat(rows)
# 同レース内の中央値との差も付ける
rm = o.groupby(["hd", "jcd", "rno"])[["lap", "mawari", "chokusen"]].median().reset_index().melt(["hd", "jcd", "rno"], var_name="col", value_name="race_median")
r = r.merge(rm, on=["hd", "jcd", "rno", "col"], how="left")
r = r[["hd", "jcd", "rno", "lane", "col", "value", "race_median", "venue_median", "z", "side", "lap", "mawari", "chokusen"]].sort_values(["side", "hd"])
r.to_csv(OUT / "db_oriten_outliers.csv", index=False)
print(r.side.value_counts()); print(r[r.side == "fast"].to_string())
