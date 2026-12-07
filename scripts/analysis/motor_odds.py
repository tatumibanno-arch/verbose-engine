"""好モーターはオッズに入っているか（notes/search/2026-12-07-motor-odds-plan.md）"""
import duckdb, numpy as np, pandas as pd
P = "data/parquet"; c = duckdb.connect(); K = ["hd", "jcd", "rno"]
q = lambda s: c.sql(s).df()
W = "hd between '20251101' and '20261130'"
e = q(f"""select hd, lpad(cast(jcd as varchar),2,'0') jcd, cast(rno as int) rno, cast(lane as int) lane,
  try_cast(json_extract(data,'$.motor_2ren_rate') as double) m2 from '{P}/entries_*.parquet' where hd between '20251001' and '20261130'""")
r = q(f"select hd, lpad(cast(jcd as varchar),2,'0') jcd, cast(rno as int) rno, cast(lane as int) lane, try_cast(position as int) pos from '{P}/results_*.parquet' where {W}")
o = q(f"select hd, lpad(cast(jcd as varchar),2,'0') jcd, cast(rno as int) rno, cast(combination as int) lane, odds from '{P}/odds_*.parquet' where ticket_type='tansho' and {W}")
pt = q(f"select hd, lpad(cast(jcd as varchar),2,'0') jcd, cast(rno as int) rno, try_cast(combination as int) lane, max(payout) payout from '{P}/payouts_*.parquet' where ticket_type='tansho' and {W} group by all")
days = e[["jcd", "hd"]].drop_duplicates().assign(dt=lambda x: pd.to_datetime(x.hd)).sort_values(["jcd", "dt"])
days["meet"] = days.groupby("jcd").dt.diff().dt.days.ne(1).cumsum(); days["day"] = days.groupby("meet").cumcount() + 1
e = e.merge(days[["jcd", "hd", "meet", "day"]], on=["jcd", "hd"])
e = e[e.m2 > 0]
# 節の中の順位は、その節で使われたモーターの2連率（節の初出の値）で
mm = e.sort_values(["meet", "hd"]).groupby(["meet", "jcd"]).apply(lambda g: g.drop_duplicates("m2")).reset_index(drop=True) if False else None
e["mq"] = e.groupby("meet").m2.rank(pct=True)
e["節内"] = pd.cut(e.mq, [0, .2, .4, .6, .8, 1], labels=["下位20%", "〜40%", "中", "〜80%", "上位20%"])
e["レース内"] = e.groupby(K).m2.rank(ascending=False, method="min").astype(int)
o = o[o.odds > 0]; o["q"] = 1 / o.odds; o["mk"] = o.q / o.groupby(K).q.transform("sum")
d = e.merge(r, on=K + ["lane"]).merge(o[K + ["lane", "mk"]], on=K + ["lane"]).merge(pt, on=K + ["lane"], how="left")
d = d[d.pos.notna()]
d["win"] = (d.pos == 1).astype(float); d["pay"] = np.where(d.win == 1, d.payout.fillna(0), 0)
d["half"] = np.where(d.hd < "20260501", "前半", "後半"); d["日"] = np.where(d.day <= 2, "1〜2日目", "3日目以降")
d["枠"] = np.where(d.lane == 1, "①", "②〜⑥")
print("走", len(d), "レース", d[K].drop_duplicates().shape[0])
def tab(by):
    t = d.groupby(by, observed=True).agg(n=("win", "size"), 実際=("win", "mean"), 市場=("mk", "mean"), pay=("pay", "sum"))
    t["差pt"] = 100 * (t.実際 - t.市場); t["単勝回収"] = t.pay / (100 * t.n); t["実際"] *= 100; t["市場"] *= 100
    return t.drop(columns="pay").round(2)
pd.set_option("display.width", 200); pd.set_option("display.max_rows", 200)
for by in [["節内", "half"], ["レース内", "half"], ["枠", "節内"], ["日", "節内"]]:
    print("\n==", " × ".join(by)); print(tab(by).to_string())
x = d[(d.lane == 1)]
print("\n== ① × 節内 × half"); print(x.groupby(["節内", "half"], observed=True).apply(lambda y: pd.Series({"n": len(y), "単勝回収": y.pay.sum() / (100 * len(y))})).round(3).to_string())
y = x[x.節内 == "上位20%"]; m = y.groupby(y.hd.str[:6]).apply(lambda z: z.pay.sum() / (100 * len(z)))
print("① 上位20% 月別", m.round(2).to_dict(), "勝ち月", int((m > 1).sum()), "/", len(m))
