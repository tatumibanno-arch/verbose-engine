"""2025-05 前後で取り方・欠損率・分布が変わっていないか（読み取りだけ）。
分母は「results に行がある艇」（実際に走った/出走表に載った艇）。江戸川(03)はオリ展なし。
出力: regime_missing_by_month.csv（月×項目の欠損率）, regime_missing_by_venue_period.csv（場×前後）,
      regime_median_by_venue_month.csv（場×月の中央値）, regime_summary.csv"""
import sqlite3, pandas as pd, numpy as np
from pathlib import Path
OUT = Path(__file__).resolve().parent
con = sqlite3.connect("file:/home/user/verbose-engine/data/boatrace.db?mode=ro", uri=True)
W = "hd between '20240301' and '20261130'"
res = pd.read_sql_query(f"select hd,jcd,rno,lane,position, json_extract(data,'$.exhibition_time') et_r from results where {W}", con)
ent = pd.read_sql_query(f"select hd,jcd,rno,lane, json_extract(data,'$.national_win_rate') nwr, json_extract(data,'$.motor_2ren_rate') m2r from entries where {W}", con)
bi = pd.read_sql_query(f"select hd,jcd,rno,lane, exhibition_time et_b, start_st from beforeinfo where {W}", con)
ori = pd.read_sql_query(f"select hd,jcd,rno,lane,lap,mawari,chokusen from oriten where {W}", con)
d = res.merge(ent, how="left", on=["hd", "jcd", "rno", "lane"]).merge(bi, how="left", on=["hd", "jcd", "rno", "lane"]).merge(ori, how="left", on=["hd", "jcd", "rno", "lane"])
d["ym"] = d.hd.str[:6]; d["period"] = np.where(d.hd < "20250501", "A:2024-03..2025-04", "B:2025-05..2026-11")
d["m2r_zero"] = d.m2r == 0
cols = ["lap", "mawari", "chokusen", "et_r", "et_b", "start_st", "nwr", "m2r", "position"]
miss = d[cols].isna().groupby(d.ym).mean().round(4); miss["m2r_zero"] = d.groupby("ym").m2r_zero.mean().round(4); miss["n"] = d.groupby("ym").size()
miss.to_csv(OUT / "regime_missing_by_month.csv"); print(miss.to_string())
nv = d[d.jcd != "03"]
mv = nv[["lap", "mawari", "chokusen"]].isna().groupby([nv.jcd, nv.period]).mean().round(4).unstack()
mv.to_csv(OUT / "regime_missing_by_venue_period.csv"); print(mv.to_string())
med = d.groupby(["jcd", "ym"])[["lap", "mawari", "chokusen", "et_r"]].median().round(3)
med.to_csv(OUT / "regime_median_by_venue_month.csv")
# 場ごとに 月中央値の最大−最小（取り方の切り替えが分かる）
sp = med.groupby("jcd").agg(lambda s: s.max() - s.min()).round(3)
sp.to_csv(OUT / "regime_median_range_by_venue.csv"); print(sp.to_string())
s = d.groupby("period")[cols].apply(lambda g: g.isna().mean()).round(4); s["n"] = d.groupby("period").size()
s.to_csv(OUT / "regime_summary.csv"); print(s.to_string())
