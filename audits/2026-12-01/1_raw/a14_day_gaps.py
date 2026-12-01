"""日×場ごとに、results にあるレース数と entries / beforeinfo / oriten / odds(3連単) のレース数を比べ、まとまった欠け（その日・場の半分以上）を書き出す。
beforeinfo は 2025-04-21 以降、odds は 2025-03-01 以降、oriten は 江戸川(03)以外・津(09)は 2025-10 以降 だけを対象。
出力: db_day_gaps.csv"""
import sqlite3, pandas as pd
from pathlib import Path
OUT = Path(__file__).resolve().parent
con = sqlite3.connect("file:/home/user/verbose-engine/data/boatrace.db?mode=ro", uri=True)
W = "hd between '20240301' and '20261130'"
base = pd.read_sql_query(f"select hd,jcd,count(distinct rno) n from results where {W} group by 1,2", con)
for t, sql in [("entries", f"select hd,jcd,count(distinct rno) n from entries where {W} group by 1,2"),
               ("beforeinfo", f"select hd,jcd,count(distinct rno) n from beforeinfo where {W} group by 1,2"),
               ("oriten", f"select hd,jcd,count(distinct rno) n from oriten where {W} group by 1,2"),
               ("odds3t", f"select hd,jcd,count(distinct rno) n from odds where ticket_type='sanrensho' and {W} group by 1,2")]:
    base = base.merge(pd.read_sql_query(sql, con).rename(columns={"n": t}), how="left")
base = base.fillna(0)
rows = []
for t, cond in [("entries", base.hd >= "0"), ("beforeinfo", base.hd >= "20250421"), ("odds3t", base.hd >= "20250301"),
                ("oriten", (base.jcd != "03") & ~((base.jcd == "09") & (base.hd < "20251001")) & (base.hd >= "20240311"))]:
    x = base[cond & (base[t] < base.n * 0.5)]
    for _, r in x.iterrows(): rows.append({"table": t, "hd": r.hd, "jcd": r.jcd, "races_results": int(r.n), "races_table": int(r[t])})
d = pd.DataFrame(rows); d.to_csv(OUT / "db_day_gaps.csv", index=False)
print(d.groupby("table").size()); print(d.groupby(["table", "hd"]).size().reset_index(name="venues").to_string())
