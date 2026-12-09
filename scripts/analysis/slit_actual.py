"""隣同士の「のぞき」を実際の回数で数える（notes/search/2026-12-09-slit-plan.md の追加）。
外の艇Bがコースcで内隣より0.05秒以上前に出た回数（Bの攻め側）と、内の艇Aがコースc-1で外隣に0.05秒以上前に出られた回数（Aの受け側）。
直近1年・全場。全国の同じコースの基準値も出す。どちらも同じレースの中の差。
"""
import sqlite3, json, numpy as np, pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; db = sqlite3.connect(ROOT / "data/boatrace.db")
r = pd.read_sql("select hd,jcd,rno,data from results where hd between '20251210' and '20261209'", db)
d = r.data.map(json.loads)
r["racer"] = pd.to_numeric(d.map(lambda x: x.get("racer_number")), errors="coerce")
r["course"] = pd.to_numeric(d.map(lambda x: x.get("entrance_position")), errors="coerce")
r["st"] = pd.to_numeric(d.map(lambda x: x.get("st_timing")), errors="coerce")
r.loc[(r.st < -0.1) | (r.st > 1), "st"] = np.nan
r = r.drop(columns="data").dropna(subset=["course", "st"])
k = ["hd", "jcd", "rno"]
inner = r.assign(course=r.course + 1).rename(columns={"st": "st_in", "racer": "r_in"})
p = r.merge(inner[k + ["course", "st_in", "r_in"]], on=k + ["course"])  # 自分(外)と内隣のペア
p["diff"] = p.st - p.st_in
p["nozoki"] = p["diff"] <= -0.05; p["okure"] = p["diff"] >= 0.05
base = p.groupby("course").agg(n=("diff", "size"), のぞき=("nozoki", "mean"), 遅れ=("okure", "mean"))
print("== 全国の基準（直近1年、外の艇が内隣より0.05秒以上前／後ろ）"); print(base.round(3).to_string()); print()
ent = pd.read_sql("select rno,lane,racer_name,racer_no from entries where hd='20261210' and cast(jcd as int)=7 and rno between 9 and 11 order by rno,lane", db)
ent["racer_no"] = ent.racer_no.astype(int)
def logit(x): x = min(max(x, 1e-3), 1 - 1e-3); return np.log(x / (1 - x))
def inv(z): return 1 / (1 + np.exp(-z))
print("== 隣同士（実際の回数）: 攻め側=外の艇がそのコースで内隣をのぞいた回数、受け側=内の艇がそのコースで外隣にのぞかれた回数")
for R, g in ent.groupby("rno"):
    g = g.sort_values("lane").reset_index(drop=True)
    for i in range(1, 6):
        A, B = g.iloc[i - 1], g.iloc[i]; c = B.lane
        b = p[(p.racer == B.racer_no) & (p.course == c)]
        a = p[(p.r_in == A.racer_no) & (p.course == c)]
        h = p[(p.racer == B.racer_no) & (p.r_in == A.racer_no)]
        bb, aa = base.loc[c, "のぞき"], base.loc[c, "のぞき"]
        rb = (b.nozoki.sum() + 5 * bb) / (len(b) + 5); ra = (a.nozoki.sum() + 5 * bb) / (len(a) + 5)  # 5走分だけ基準に寄せる
        comb = inv(logit(rb) + logit(ra) - logit(bb))
        rb2 = (b.okure.sum() + 5 * base.loc[c, "遅れ"]) / (len(b) + 5); ra2 = (a.okure.sum() + 5 * base.loc[c, "遅れ"]) / (len(a) + 5)
        comb2 = inv(logit(rb2) + logit(ra2) - logit(base.loc[c, "遅れ"]))
        print(f"{R}R {c}{B.racer_name}→内{c-1}{A.racer_name}: 攻め側 {int(b.nozoki.sum())}/{len(b)}（{b.nozoki.mean():.0%}） 受け側 {int(a.nozoki.sum())}/{len(a)}（{a.nozoki.mean():.0%}） 全国{c}C {bb:.0%} → 合わせた見込み {comb:.0%}"
              f" ｜ 逆に遅れ 攻め側{b.okure.mean():.0%} 受け側{a.okure.mean():.0%} → {comb2:.0%}" + (f" ｜ 直接 {int(h.nozoki.sum())}/{len(h)}" if len(h) else ""))
