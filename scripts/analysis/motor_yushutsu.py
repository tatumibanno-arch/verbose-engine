"""好モーターを引いた選手の優出率（notes/search/2026-12-07-motor-yushutsu-plan.md）"""
import duckdb, numpy as np, pandas as pd
P = "data/parquet"
e = duckdb.connect().sql(f"""select hd, lpad(cast(jcd as varchar),2,'0') jcd, cast(rno as int) rno, racer_no, grade, cast(motor_no as int) motor,
  try_cast(json_extract(data,'$.motor_2ren_rate') as double) m2, try_cast(json_extract(data,'$.national_win_rate') as double) nw,
  json_extract_string(data,'$.race_name') rn from '{P}/entries_*.parquet' where hd between '20231201' and '20261130'""").df()
days = e[["jcd", "hd"]].drop_duplicates().assign(dt=lambda x: pd.to_datetime(x.hd)).sort_values(["jcd", "dt"])
days["meet"] = days.groupby("jcd").dt.diff().dt.days.ne(1).cumsum()
e = e.merge(days[["jcd", "hd", "meet", "dt"]], on=["jcd", "hd"])
e["final"] = e.rn.fillna("").str.contains("優勝") & ~e.rn.fillna("").str.contains("準優")
has = e.groupby("meet").final.any(); e = e[e.meet.map(has)]
e = e.sort_values(["meet", "dt", "rno"])
g = e.groupby(["meet", "racer_no"]).agg(grade=("grade", "first"), m2=("m2", "first"), nw=("nw", "first"), yu=("final", "any"),
                                         n=("rno", "size")).reset_index()
g = g[g.m2 > 0]
g["mq"] = g.groupby("meet").m2.rank(pct=True)
g["モーター"] = pd.cut(g.mq, [0, .2, .4, .6, .8, 1], labels=["下位20%", "〜40%", "中", "〜80%", "上位20%"])
g["勝率"] = pd.qcut(g.nw, 5, labels=["勝率 最下位", "低", "中", "高", "勝率 最上位"])
print("節", g.meet.nunique(), "選手×節", len(g), "優出率 全体 %.3f" % g.yu.mean())
pd.set_option("display.width", 200)
for col in ["grade", "勝率"]:
    t = g.pivot_table(index=col, columns="モーター", values="yu", aggfunc="mean", observed=True)
    n = g.pivot_table(index=col, columns="モーター", values="yu", aggfunc="size", observed=True)
    print("\n優出率", col); print((100 * t).round(1).to_string()); print("件数"); print(n.to_string())
print("\n全体", (100 * g.groupby("モーター", observed=True).yu.mean()).round(1).to_dict())
# 腕をそろえた差: 勝率区分ごとの差を平均
t = g.pivot_table(index="勝率", columns="モーター", values="yu", aggfunc="mean", observed=True)
print("上位20%−下位20%（勝率区分ごと）", (100 * (t["上位20%"] - t["下位20%"])).round(1).to_dict())
