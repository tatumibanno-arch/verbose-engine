"""note 用の蒲郡トリビア（2023-12〜2026-11 の蒲郡の成績から）。python scripts/analysis/gamagori_trivia.py"""
import duckdb, pandas as pd
c = duckdb.connect(); P = "data/parquet"; F, T = "20231201", "20261130"
r = c.sql(f"""select hd, jcd, cast(rno as int) rno, cast(json_extract(data,'$.racer_number') as int) rn,
  cast(json_extract(data,'$.entrance_position') as int) cs, cast(json_extract(data,'$.result_position') as int) pos,
  cast(lane as int) lane from '{P}/results_*.parquet' where hd between '{F}' and '{T}'""").df()
import sqlite3
e = pd.read_sql("select distinct cast(racer_no as int) rn, racer_name nm from entries where hd='20261206' and jcd='07'", sqlite3.connect("data/boatrace.db"))
r = r[r.pos.between(1, 6)]
def agg(x): return pd.Series(dict(n=len(x), w=(x.pos == 1).mean() * 100, t2=(x.pos <= 2).mean() * 100))
g = r[r.jcd == "07"].groupby("rn").apply(agg).join(r[r.jcd != "07"].groupby("rn").apply(agg), rsuffix="_他")
g = e.set_index("rn").join(g).dropna()
g["差"] = g.w - g.w_他
pd.set_option("display.width", 200)
print("今節の選手の蒲郡1着率 − ほかの場（蒲郡20走以上）"); x = g[g.n >= 20].sort_values("差", ascending=False).round(1)
print(x.head(8).to_string()); print(x.tail(5).to_string()); print(g.loc[g.nm.str.contains("西山")].round(1).to_string())
p = c.sql(f"select hd, cast(rno as int) rno, combination cb, payout from '{P}/payouts_*.parquet' where jcd='07' and ticket_type='sanrensho' and hd between '{F}' and '{T}'").df()
print("最高配当", p.sort_values("payout").tail(3).to_string())
print("多い出目", (p.cb.value_counts(normalize=True).head(5) * 100).round(1).to_string())
w = r[(r.jcd == "07") & (r.pos == 1)].copy(); w["m"] = w.hd.str[4:6].astype(int)
w["季節"] = w.m.map(lambda m: "冬12-2" if m in (12, 1, 2) else "夏6-8" if m in (6, 7, 8) else "他")
print("季節別 1コース1着率", w.groupby("季節").cs.apply(lambda s: round((s == 1).mean() * 100, 1)).to_string())
print("R別 1コース1着率", w.groupby("rno").cs.apply(lambda s: round((s == 1).mean() * 100, 1)).to_string())
print("6コース1着 本数", int((w.cs == 6).sum()), "/", len(w))
