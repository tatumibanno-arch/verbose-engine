"""DB 全体（2024-03-01〜2026-11-30）の紐付け・重複・欠損・異常値を数える（読み取りだけ）。
出力: db_checks_summary.csv（項目, 件数, 分母, 備考）と、例の CSV（db_*.csv）。
"""
import sqlite3, json
import pandas as pd, numpy as np
from pathlib import Path
OUT = Path(__file__).resolve().parent
con = sqlite3.connect("file:/home/user/verbose-engine/data/boatrace.db?mode=ro", uri=True)
A, B = "20240301", "20261130"
W = f"hd between '{A}' and '{B}'"
S = []
def add(item, n, denom=None, note=""):
    S.append({"item": item, "count": int(n), "denom": (int(denom) if denom is not None else ""), "note": note}); print(item, n, denom, note, flush=True)
q = lambda s: pd.read_sql_query(s, con)

ent = q(f"""select hd,jcd,rno,lane,racer_no,motor_no,close_time,
  json_extract(data,'$.national_win_rate') nwr, json_extract(data,'$.motor_2ren_rate') m2r,
  json_extract(data,'$.jcd') d_jcd, json_extract(data,'$.rno') d_rno, json_extract(data,'$.lane') d_lane, json_extract(data,'$.racer_no') d_racer
  from entries where {W}""")
res = q(f"""select hd,jcd,rno,lane,position,
  json_extract(data,'$.venue_code') d_jcd, json_extract(data,'$.race_number') d_rno, json_extract(data,'$.boat_number') d_lane,
  json_extract(data,'$.racer_number') racer_no, json_extract(data,'$.motor_number') motor_no,
  json_extract(data,'$.exhibition_time') et, json_extract(data,'$.result_position') rpos, json_extract(data,'$.race_date') rdate,
  json_extract(data,'$.st_timing') st, json_extract(data,'$.entrance_position') course
  from results where {W}""")
bi = q(f"""select hd,jcd,rno,lane,exhibition_time et,start_st,start_course, json_extract(data,'$.racer_no') racer_no,
  json_extract(data,'$.start_st_raw') st_raw from beforeinfo where {W}""")
ori = q(f"select hd,jcd,rno,lane,lap,mawari,chokusen,lap_kind,status from oriten where {W}")
pay = q(f"select hd,jcd,rno,ticket_type,combination,payout from payouts where {W}")
print("loaded", len(ent), len(res), len(bi), len(ori), len(pay), flush=True)

# ---- 1. キーの形式
for name, df in [("entries", ent), ("results", res), ("beforeinfo", bi), ("oriten", ori), ("payouts", pay)]:
    bad = ~df.jcd.isin([f"{i:02d}" for i in range(1, 25)]) | ~df.rno.between(1, 12) | ~pd.to_datetime(df.hd, format="%Y%m%d", errors="coerce").notna()
    if "lane" in df: bad |= ~df.lane.between(1, 6)
    add(f"key_format_bad:{name}", bad.sum(), len(df), "jcd 01-24, rno 1-12, lane 1-6, hd 日付")
# data JSON 内のキーと列のキーの一致
add("entries_json_key_mismatch", ((ent.d_jcd != ent.jcd) | (ent.d_rno != ent.rno) | (ent.d_lane != ent.lane) | (ent.d_racer.astype(str) != ent.racer_no.astype(str))).sum(), len(ent))
rk = (res.d_jcd != res.jcd) | (res.d_rno != res.rno) | (res.d_lane != res.lane) | (res.rdate.str.replace("-", "") != res.hd)
add("results_json_key_mismatch", rk.sum(), len(res), "venue_code/race_number/boat_number/race_date と列")
add("results_position_vs_json_mismatch", (res.position.fillna(-1) != res.rpos.fillna(-1)).sum(), len(res))

# ---- 2. 1レースの艇数・同じ選手の重複
for name, df in [("entries", ent), ("results", res), ("beforeinfo", bi), ("oriten", ori)]:
    g = df.groupby(["hd", "jcd", "rno"]).lane.agg(["count", "nunique"])
    add(f"races_lanecount_not6:{name}", (g["count"] != 6).sum(), len(g), "1レースの行数が6でない")
    if name == "results":
        g[g["count"] != 6].reset_index().to_csv(OUT / "db_results_not6.csv", index=False)
for name, df in [("entries", ent), ("results", res), ("beforeinfo", bi)]:
    d = df.dropna(subset=["racer_no"]).assign(r=lambda x: x.racer_no.astype(str))
    dup = d.duplicated(["hd", "jcd", "rno", "r"], keep=False)
    add(f"same_racer_twice_in_race:{name}", dup.sum(), len(d))
    # 同じ日に同じ選手が別の場に出ている（場コードの取り違え）
    v = d.groupby(["hd", "r"]).jcd.nunique()
    add(f"racer_in_2venues_same_day:{name}", (v > 1).sum(), len(v))
    if (v > 1).sum(): v[v > 1].reset_index().head(200).to_csv(OUT / f"db_racer_2venues_{name}.csv", index=False)

# ---- 3. テーブル間の紐付け（同じ hd,jcd,rno,lane で選手番号・モーター番号が一致するか）
m = ent.merge(res, on=["hd", "jcd", "rno", "lane"], how="outer", suffixes=("_e", "_r"), indicator=True)
add("entries_only(no results row)", (m._merge == "left_only").sum(), len(m), "中止・欠場・未取り込み")
add("results_only(no entries row)", (m._merge == "right_only").sum(), len(m), "番組表が無いのに成績がある")
ro = m[m._merge == "right_only"]
ro.groupby(["hd", "jcd"]).size().reset_index(name="rows").to_csv(OUT / "db_results_without_entries.csv", index=False)
b = m[m._merge == "both"]
mm = b.racer_no_e.astype(str) != b.racer_no_r.astype("Int64").astype(str)
add("racer_no_mismatch entries vs results", mm.sum(), len(b))
b[mm][["hd", "jcd", "rno", "lane", "racer_no_e", "racer_no_r"]].to_csv(OUT / "db_racer_mismatch_entries_results.csv", index=False)
mm2 = b.motor_no_e.astype("Int64") != b.motor_no_r.astype("Int64")
add("motor_no_mismatch entries vs results", mm2.fillna(False).sum(), len(b))
b[mm2.fillna(False)][["hd", "jcd", "rno", "lane", "motor_no_e", "motor_no_r"]].to_csv(OUT / "db_motor_mismatch_entries_results.csv", index=False)
mb = bi.merge(ent[["hd", "jcd", "rno", "lane", "racer_no"]], on=["hd", "jcd", "rno", "lane"], how="left", suffixes=("_b", "_e"))
x = mb.dropna(subset=["racer_no_b", "racer_no_e"])
add("racer_no_mismatch beforeinfo vs entries", (x.racer_no_b.astype(str) != x.racer_no_e.astype(str)).sum(), len(x))
add("beforeinfo rows without entries", mb.racer_no_e.isna().sum(), len(mb))
oe = ori.merge(ent[["hd", "jcd", "rno", "lane"]].assign(e=1), on=["hd", "jcd", "rno", "lane"], how="left")
add("oriten rows without entries", oe.e.isna().sum(), len(oe))

# ---- 4. 展示タイム: beforeinfo と results.data.exhibition_time
x = bi.merge(res[["hd", "jcd", "rno", "lane", "et"]], on=["hd", "jcd", "rno", "lane"], how="inner", suffixes=("_b", "_r"))
both = x.dropna(subset=["et_b", "et_r"])
dif = (both.et_b - both.et_r).abs() > 0.001
add("exhibition_time beforeinfo!=results", dif.sum(), len(both))
both[dif].to_csv(OUT / "db_et_mismatch.csv", index=False)
add("exhibition_time only beforeinfo has", (x.et_b.notna() & x.et_r.isna()).sum(), len(x))
add("exhibition_time only results has", (x.et_b.isna() & x.et_r.notna()).sum(), len(x))
for name, s in [("results.et", res.et), ("beforeinfo.et", bi.et)]:
    s = s.dropna(); add(f"range_out:{name} not in [6.0,7.6]", (~s.between(6.0, 7.6)).sum(), len(s), f"min={s.min()} max={s.max()}")
    add(f"zero_or_negative:{name}", (s <= 0).sum(), len(s))
s = bi.start_st.dropna(); add("range_out:beforeinfo.start_st not in [-0.5,1.0]", (~s.between(-0.5, 1.0)).sum(), len(s), f"min={s.min()} max={s.max()}")
# スタ展ST の生値と数値の整合
def st_ok(raw, v):
    if raw is None or raw == "": return pd.isna(v)
    try:
        f = float(raw.lstrip("FL")); f = -f if raw.startswith("F") else f
        return abs(f - v) < 1e-9
    except Exception: return pd.isna(v)
bad = [not st_ok(r, v) for r, v in zip(bi.st_raw, bi.start_st)]
add("beforeinfo start_st raw!=value", sum(bad), len(bi), "例: L（出遅れ）表記など")
print(bi.st_raw[[bool(z) for z in bad]].value_counts().head(10))
bi[[bool(z) for z in bad]].to_csv(OUT / "db_bi_st_raw_mismatch.csv", index=False)

# ---- 5. 結果と払戻（3連単）
res_ok = res.dropna(subset=["position"])
top = res_ok[res_ok.position <= 3].sort_values(["hd", "jcd", "rno", "position", "lane"])
races_res = res.groupby(["hd", "jcd", "rno"]).size().reset_index()[["hd", "jcd", "rno"]]
t3 = pay[pay.ticket_type == "sanrensho"]
cnt = t3.groupby(["hd", "jcd", "rno"]).size()
add("sanrensho rows per race >1 (同着など)", (cnt > 1).sum(), len(cnt))
add("races in results without sanrensho payout", len(races_res) - races_res.merge(cnt.reset_index(), on=["hd", "jcd", "rno"]).shape[0], len(races_res))
add("sanrensho payout <100 or null", ((t3.payout.isna()) | (t3.payout < 100)).sum(), len(t3), f"min={t3.payout.min()} max={t3.payout.max()}")
# 着順 1-2-3 と3連単の組番の一致（同着が無いレース）
p = top.groupby(["hd", "jcd", "rno"]).agg(n=("lane", "size"), npos=("position", "nunique"), comb=("lane", lambda s: "-".join(map(str, s))))
p = p[(p.n == 3) & (p.npos == 3)].reset_index()
z = p.merge(t3, on=["hd", "jcd", "rno"], how="inner")
zz = z.groupby(["hd", "jcd", "rno"]).apply(lambda g: (g.comb == g.combination).any()).reset_index(name="ok")
add("sanrensho combination != results 1-2-3", (~zz.ok).sum(), len(zz))
zz[~zz.ok].merge(z, on=["hd", "jcd", "rno"]).to_csv(OUT / "db_sanrensho_vs_results_mismatch.csv", index=False)
# 3連単 combination の形式
add("sanrensho combination format bad", (~t3.combination.str.match(r"^[1-6]-[1-6]-[1-6]$")).sum(), len(t3))
# position の値
add("results.position out of 1..6", (~res.position.dropna().between(1, 6)).sum(), res.position.notna().sum())
add("results.position null", res.position.isna().sum(), len(res))
# 同じ着順が複数（同着以外は異常）
dp = res_ok.groupby(["hd", "jcd", "rno"]).position.apply(lambda s: s.duplicated().sum())
add("races with duplicated position (同着か異常)", (dp > 0).sum(), len(dp))

# ---- 6. 番組表の値
for c, lo, hi in [("nwr", 0, 10), ("m2r", 0, 100)]:
    s = ent[c]; add(f"entries.{c} null", s.isna().sum(), len(s)); s = s.dropna()
    add(f"entries.{c} out of [{lo},{hi}]", (~s.between(lo, hi)).sum(), len(s), f"min={s.min()} max={s.max()}")
    add(f"entries.{c} ==0", (s == 0).sum(), len(s))
z0 = ent[ent.m2r == 0].groupby(["hd", "jcd"]).size().reset_index(name="n")
z0.to_csv(OUT / "db_motor2ren_zero_by_day.csv", index=False)

# ---- 7. オリ展
add("oriten status != '1'", (ori.status != "1").sum(), len(ori))
for c in ["lap", "mawari", "chokusen"]:
    add(f"oriten.{c} null(行あり)", ori[c].isna().sum(), len(ori))
# 場ごとの中央値・MAD で外れ値
rows = []
for (j, kind), g in ori.groupby(["jcd", "lap_kind"]):
    for c in ["lap", "mawari", "chokusen"]:
        s = g[c].dropna()
        if s.empty: continue
        med = s.median(); mad = (s - med).abs().median() or 0.01
        out = ((s - med).abs() > 8 * 1.4826 * mad)
        rows.append({"jcd": j, "lap_kind": kind, "col": c, "n": len(s), "median": med, "p01": s.quantile(.01), "p99": s.quantile(.99), "min": s.min(), "max": s.max(), "outliers_8sd": int(out.sum())})
vr = pd.DataFrame(rows); vr.to_csv(OUT / "db_oriten_venue_ranges.csv", index=False)
add("oriten robust outliers (|x-med|>8*1.4826*MAD, 場ごと)", vr.outliers_8sd.sum(), vr.n.sum())
# 単位違い: 桐生の半周 / 一周 混在、住之江・尼崎・徳山のまわり足 11 秒台、芦屋 8 秒台
kk = ori.groupby(["jcd", "lap_kind"]).size().unstack(fill_value=0); kk.to_csv(OUT / "db_oriten_lapkind_by_venue.csv")
mix = ori.groupby("jcd").lap_kind.nunique(); add("venues with mixed lap_kind", (mix > 1).sum(), len(mix))
# 1レース内の lap_kind の混在
add("races with mixed lap_kind", (ori.groupby(["hd", "jcd", "rno"]).lap_kind.nunique() > 1).sum(), ori.groupby(["hd", "jcd", "rno"]).ngroups)
# 同じ日・同じ場の別レースと 6艇分の値がまったく同じ（取り違え・使い回し）
def sig(g, c): return tuple(g.sort_values("lane")[c].round(2).tolist())
dd = []
for c in ["lap"]:
    o = ori.dropna(subset=[c]).sort_values(["hd", "jcd", "rno", "lane"])
    o = o.groupby(["hd", "jcd", "rno"]).filter(lambda g: len(g) >= 5)
    sg = o.groupby(["hd", "jcd", "rno"])[c].apply(lambda s: tuple(s.round(2))).reset_index(name="sig")
    d = sg[sg.duplicated(["hd", "jcd", "sig"], keep=False)]
    add(f"oriten identical {c} vector in 2+ races same day/venue", len(d), len(sg))
    d.to_csv(OUT / f"db_oriten_dup_{c}.csv", index=False)
sg = bi.dropna(subset=["et"]).groupby(["hd", "jcd", "rno"]).et.apply(lambda s: tuple(s.round(2))).reset_index(name="sig")
sg = sg[sg.sig.apply(len) >= 5]
d = sg[sg.duplicated(["hd", "jcd", "sig"], keep=False)]
add("beforeinfo identical et vector in 2+ races same day/venue", len(d), len(sg)); d.to_csv(OUT / "db_bi_dup_et.csv", index=False)
# 1レース内で lap が全艇同じ（0差）
g = ori.dropna(subset=["lap"]).groupby(["hd", "jcd", "rno"]).lap.agg(["nunique", "count"])
add("oriten races where all lap identical (count>=5)", ((g["nunique"] == 1) & (g["count"] >= 5)).sum(), len(g))
# lap 欠けの艇がいるレース（部分欠け）
add("oriten races with 1-5 lap values (部分欠け)", g["count"].between(1, 5).sum(), len(g))

pd.DataFrame(S).to_csv(OUT / "db_checks_summary.csv", index=False)
