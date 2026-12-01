"""場×月の オリ展レース取得率（oriten に行があるレース ÷ results にあるレース）と、mawari/chokusen/lap が1艇でもあるレース率。
出力: regime_oriten_race_coverage.csv（場×月）"""
import sqlite3, pandas as pd
from pathlib import Path
OUT = Path(__file__).resolve().parent
con = sqlite3.connect("file:/home/user/verbose-engine/data/boatrace.db?mode=ro", uri=True)
r = pd.read_sql_query("select distinct hd,jcd,rno from results where hd between '20240301' and '20261130'", con)
o = pd.read_sql_query("select hd,jcd,rno, count(lap) nl, count(mawari) nm, count(chokusen) nc from oriten where hd between '20240301' and '20261130' group by 1,2,3", con)
m = r.merge(o, how="left").fillna(0); m["ym"] = m.hd.str[:6]
g = m.groupby(["jcd", "ym"]).agg(races=("rno", "size"), ori=("nl", lambda s: 0), lap5=("nl", lambda s: (s >= 5).mean()), maw1=("nm", lambda s: (s >= 1).mean()), cho1=("nc", lambda s: (s >= 1).mean()))
g["ori"] = m.assign(h=(m.nl + m.nm + m.nc) > 0).groupby(["jcd", "ym"]).h.mean()
g = g.round(3); g.to_csv(OUT / "regime_oriten_race_coverage.csv")
p = g.ori.unstack(); print("race-level oriten coverage"); print((p * 100).round(0).to_string())
p = g.lap5.unstack(); print("lap>=5 boats"); print((p * 100).round(0).to_string())
