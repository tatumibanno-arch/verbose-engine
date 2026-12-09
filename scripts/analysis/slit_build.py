"""スリット再現（notes/search/2026-12-09-slit-plan.md）。蒲郡G1準優 12/10 の18人。記述のみ。
    python scripts/analysis/slit_build.py
"""
import sqlite3, json, sys
import numpy as np, pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
D0, D1, D90, MEET, MOTOR0 = "20251210", "20261209", "20260910", "20261206", "20260811"
HD, JCD = "20261210", 7
db = sqlite3.connect(ROOT / "data/boatrace.db")

def J(s, k):
    try: return json.loads(s).get(k)
    except Exception: return None
r = pd.read_sql("select hd,jcd,rno,lane,position,data from results where hd between ? and ?", db, params=(D0, D1))
for k, c in [("racer_number", "racer"), ("entrance_position", "course"), ("st_timing", "st"), ("motor_number", "motor")]:
    r[c] = r.data.map(lambda s: J(s, k))
r = r.drop(columns="data"); r["jcd"] = r.jcd.astype(int)
for c in ["racer", "course", "st", "motor"]: r[c] = pd.to_numeric(r[c], errors="coerce")
r["pos"] = pd.to_numeric(r.position, errors="coerce")
r["F"] = r.pos.isna() & r.st.isna() & r.course.notna()
r.loc[(r.st < -0.1) | (r.st > 1), "st"] = np.nan
r = r[r.course.between(1, 6)]
key = ["hd", "jcd", "rno"]
r["strk"] = r.groupby(key).st.rank(method="min")
cs = r.set_index(key + ["course"]).st
r["st_in"] = [cs.get((a, b, c, d - 1), np.nan) for a, b, c, d in zip(r.hd, r.jcd, r.rno, r.course)]
r["st_out"] = [cs.get((a, b, c, d + 1), np.nan) for a, b, c, d in zip(r.hd, r.jcd, r.rno, r.course)]
r["d_in"] = r.st - r.st_in
r["nozoki"] = r.d_in <= -0.05
def hekomi(x):
    a = (x.st - x.st_in >= 0.05) if x.course > 1 else True
    b = (x.st - x.st_out >= 0.05) if x.course < 6 else True
    return bool(a and b) if not np.isnan(x.st) and not (x.course > 1 and np.isnan(x.st_in)) and not (x.course < 6 and np.isnan(x.st_out)) else np.nan
r["hekomi"] = r.apply(hekomi, axis=1)

o = pd.read_sql("select hd,cast(jcd as int) jcd,cast(rno as int) rno,lane,chokusen from oriten where hd between ? and ?", db, params=(D0, D1))
o["chokusen"] = pd.to_numeric(o.chokusen, errors="coerce"); o["chrk"] = o.groupby(key).chokusen.rank(method="min")
r = r.merge(o[key + ["lane", "chokusen", "chrk"]], on=key + ["lane"], how="left")
r["nobikaeshi"] = np.where(r.chrk.notna() & r.strk.notna(), (r.strk >= 4) & (r.chrk <= 2), np.nan)
b = pd.read_sql("select hd,cast(jcd as int) jcd,cast(rno as int) rno,lane,start_st,start_course from beforeinfo where hd between ? and ?", db, params=(D0, D1))
b["exst"] = pd.to_numeric(b.start_st, errors="coerce")
r = r.merge(b[key + ["lane", "exst"]], on=key + ["lane"], how="left")

ent = pd.read_sql("select rno,lane,racer_name,racer_no,motor_no from entries where hd=? and cast(jcd as int)=? and rno between 9 and 11 order by rno,lane", db, params=(HD, JCD))
ent["racer_no"] = ent.racer_no.astype(int); ent["motor_no"] = ent.motor_no.astype(int)
gm = r[(r.jcd == JCD) & (r.hd >= MOTOR0)]
rows = []
for _, e in ent.iterrows():
    x = r[r.racer == e.racer_no]; c = e.lane
    xc = x[x.course == c]; x90 = x[x.hd >= D90]; xm = x[(x.hd >= MEET) & (x.jcd == JCD)]
    fdays = x[x.F].hd.tolist(); lastF = max(fdays) if fdays else None
    m = gm[gm.motor == e.motor_no]
    rows.append(dict(R=e.rno, 枠=c, 選手=e.racer_name, n1年=int(x.st.notna().sum()), ST1年=x.st.mean(), SD=x.st.std(),
        コースn=int(xc.st.notna().sum()), コースST=xc.st.mean(), ST90=x90.st.mean(), 今節ST=xm.st.mean(),
        ST順位=xc.strk.mean(), 先行率=(xc.strk <= 2).mean(), 内差平均=xc.d_in.mean(), 内差中央=xc.d_in.median(),
        のぞき率=xc.nozoki[xc.d_in.notna()].mean(), へこみ率=pd.to_numeric(xc.hekomi, errors="coerce").mean(),
        展示差=(x.st - x.exst).mean(), 枠なり率=(x[x.lane == c].course == c).mean() if len(x[x.lane == c]) else np.nan,
        F=len(fdays), 最終F=lastF, F後ST=x[x.hd > lastF].st.mean() if lastF else np.nan,
        直線順位=x.chrk.mean(), 今節直線=xm.chrk.mean(), 伸び返し=pd.to_numeric(x.nobikaeshi, errors="coerce").mean(),
        機=e.motor_no, 機走=len(m), 機直線=m.chrk.mean(), 機ST順位=m.strk.mean()))
T = pd.DataFrame(rows)
pd.set_option("display.width", 300); pd.set_option("display.max_columns", 40)
print(T.round(3).to_string(index=False))
T.to_pickle(ROOT / "data/live/slit_semi_20261210.pkl") if False else None
T.to_csv(sys.argv[1] if len(sys.argv) > 1 else "/dev/null", index=False)
