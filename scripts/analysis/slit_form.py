"""今節の調子・直近90日・F持ちがSTにどれだけ持ち越すか（notes/search/2026-12-09-slit-plan.md 追加分）。
    python scripts/analysis/slit_form.py OUTCSV
"""
import sqlite3, sys, numpy as np, pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; db = sqlite3.connect(ROOT / "data/boatrace.db")
r = pd.read_sql("""select hd, cast(jcd as int) jcd, cast(rno as int) rno, lane, position,
  cast(json_extract(data,'$.racer_number') as int) racer, cast(json_extract(data,'$.entrance_position') as int) course,
  json_extract(data,'$.st_timing') st from results where hd between '20230101' and '20261209'""", db)
r["st"] = pd.to_numeric(r.st, errors="coerce"); r["pos"] = pd.to_numeric(r.position, errors="coerce")
r["F"] = r.pos.isna() & r.st.isna() & r.course.between(1, 6)
r.loc[(r.st < -0.1) | (r.st > 1), "st"] = np.nan
r = r[r.course.between(1, 6)].copy()
r["d"] = pd.to_datetime(r.hd); r["dn"] = (r.d - pd.Timestamp("2023-01-01")).dt.days
cm = r.groupby("course").st.mean(); r["dev"] = r.st - r.course.map(cm)
r = r.sort_values(["racer", "dn", "rno"]).reset_index(drop=True)
# 前365日・前90日の偏差平均（その日より前）
out365, out90, fper = np.full(len(r), np.nan), np.full(len(r), np.nan), np.zeros(len(r), bool)
for rc, idx in r.groupby("racer").indices.items():
    g = r.iloc[idx]; dn = g.dn.values; dv = np.nan_to_num(g.dev.values); ok = (~np.isnan(g.dev.values)).astype(float)
    cs, cn = np.concatenate([[0], np.cumsum(dv)]), np.concatenate([[0], np.cumsum(ok)])
    lo365 = np.searchsorted(dn, dn - 365); lo90 = np.searchsorted(dn, dn - 90); hi = np.searchsorted(dn, dn)  # 当日を含まない
    n365 = cn[hi] - cn[lo365]; n90 = cn[hi] - cn[lo90]
    out365[idx] = np.where(n365 >= 30, (cs[hi] - cs[lo365]) / np.maximum(n365, 1), np.nan)
    out90[idx] = np.where(n90 >= 10, (cs[hi] - cs[lo90]) / np.maximum(n90, 1), np.nan)
    # 今期F持ち: 期首（5/1 か 11/1）以降、当日より前にFあり
    fd = g.d[g.F].values
    per0 = g.d.map(lambda x: pd.Timestamp(x.year, 11, 1) if x.month >= 11 else (pd.Timestamp(x.year, 5, 1) if x.month >= 5 else pd.Timestamp(x.year - 1, 11, 1))).values
    fper[idx] = [(len(fd) > 0) and bool(((fd >= p0) & (fd < dd)).any()) for p0, dd in zip(per0, g.d.values)]
r["b365"], r["b90"], r["fmochi"] = out365, out90, fper
# 節（同じ場で1日以内に続く日）と、その節でのそれまでの偏差平均
r = r.sort_values(["racer", "dn", "rno"]).reset_index(drop=True)
new = (r.racer != r.racer.shift()) | (r.jcd != r.jcd.shift()) | (r.dn - r.dn.shift() > 1)
r["meet"] = new.cumsum()
r["okd"] = r.dev.notna().astype(float); r["dv0"] = r.dev.fillna(0)
g = r.groupby("meet")
r["mn"] = g.okd.cumsum() - r.okd; r["ms"] = g.dv0.cumsum() - r.dv0
r["mdev"] = np.where(r.mn >= 3, r.ms / r.mn.clip(lower=1), np.nan)
# 回帰（2024-01〜）: y = dev − b365、x1 = mdev − b365、x2 = b90 − b365、x3 = F持ち
s = r[(r.hd >= "20240101") & r.dev.notna() & r.b365.notna() & r.mdev.notna() & r.b90.notna()].copy()
s["y"] = s.dev - s.b365; s["x1"] = s.mdev - s.b365; s["x2"] = s.b90 - s.b365; s["x3"] = s.fmochi.astype(float)
X = np.c_[np.ones(len(s)), s.x1, s.x2, s.x3]; beta, *_ = np.linalg.lstsq(X, s.y.values, rcond=None)
print(f"回帰 n={len(s):,}（2024-01〜2026-12-09、今節3走以上の後のレース）")
print(f"  切片 {beta[0]:+.4f}、今節の偏差 ×{beta[1]:.3f}、直近90日の偏差 ×{beta[2]:.3f}、F持ち {beta[3]:+.4f}秒")
for lab, m in [("前半", s.hd < "20250601"), ("後半", s.hd >= "20250601")]:
    b2, *_ = np.linalg.lstsq(X[m.values], s.y.values[m.values], rcond=None); print(f"  {lab}: 今節×{b2[1]:.3f} 90日×{b2[2]:.3f} F持ち{b2[3]:+.4f}")
# F持ちの効果を、F後の経過で分ける（同じ回帰に、期内でF後の走数を足す）
pd.DataFrame({"beta": beta}, index=["c", "meet", "d90", "fmochi"]).to_csv(sys.argv[1])
# 18人の今の値
ent = pd.read_sql("select rno,lane,racer_name,racer_no from entries where hd='20261210' and cast(jcd as int)=7 and rno between 9 and 11 order by rno,lane", db)
ent["racer_no"] = ent.racer_no.astype(int)
last = r[r.hd <= "20261209"].sort_values("dn").groupby("racer").tail(1).set_index("racer")
rows = []
for _, e in ent.iterrows():
    x = r[r.racer == e.racer_no]; xm = x[(x.jcd == 7) & (x.hd >= "20261206")]
    dv = x[x.dn > x.dn.max() - 365].dev; b365 = dv.mean(); b90 = x[x.dn > x.dn.max() - 90].dev.mean(); md = xm.dev.mean()
    fm = bool(x[(x.hd >= "20261101")].F.any())
    adj = beta[1] * (md - b365) + beta[2] * (b90 - b365) + beta[3] * fm
    rows.append(dict(race=e.rno, lane=e.lane, racer=e.racer_name, racer_no=e.racer_no, dev365=b365, dev90=b90, dev_meet=md, f_mochi=fm, adj_sec=adj))
A = pd.DataFrame(rows); print(A.round(4).to_string(index=False)); A.to_csv(sys.argv[1].replace(".csv", "_racers.csv"), index=False)
