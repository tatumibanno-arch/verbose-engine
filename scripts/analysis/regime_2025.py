"""2025年春を境に傾向が変わったか（notes/analysis/regime-2025-plan.md）。

    python scripts/analysis/regime_2025.py notes/analysis/regime-2025-result.csv
"""
import sys
from pathlib import Path
import duckdb, numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
P = ROOT / "data/parquet"
F, T = "20230101", "20261130"
c = duckdb.connect()
res = c.sql(f"""select hd, jcd, rno, lane, try_cast(position as int) pos,
  try_cast(json_extract(data,'$.st_timing') as double) st
  from '{P}/results_*.parquet' where hd between '{F}' and '{T}'""").df()
py = c.sql(f"""select hd, jcd, rno, ticket_type tt, combination cb, payout from '{P}/payouts_*.parquet'
  where hd between '{F}' and '{T}' and ticket_type in ('tansho','sanrensho')""").df()
en = c.sql(f"""select hd, jcd, rno, lane, grade from '{P}/entries_*.parquet' where hd between '{F}' and '{T}'""").df()
K = ["hd", "jcd", "rno"]
# 確定したレース（3連単の払戻が1つだけ）に限る
s3 = py[py.tt == "sanrensho"].drop_duplicates(K, keep=False)[K + ["cb", "payout"]]
tan = py[(py.tt == "tansho")].groupby(K).apply(lambda g: g.loc[g.cb == "1", "payout"].sum()).rename("tan1").reset_index()
w = s3.merge(tan, on=K, how="left").fillna({"tan1": 0})
w["m"] = w.hd.str[:6]
w["win1"] = w.cb.str[0] == "1"
w["p123"] = np.where(w.cb == "1-2-3", w.payout, 0)
w["p1h"] = np.where(w.win1, w.payout, 0)
st = res[res.st.between(0, 1)].assign(m=lambda d: d.hd.str[:6]).groupby("m").st.mean()
M = w.groupby("m").agg(n=("hd", "size"), win1=("win1", "mean"), tan1=("tan1", "mean"), p123=("p123", "mean"), p1h=("p1h", "mean"))
M["tan1"] /= 100; M["p123"] /= 100; M["p1h"] /= 2000
M["st"] = st
# 記事の条件
g = en.pivot_table(index=K, columns="lane", values="grade", aggfunc="first").reset_index()
A = lambda x: x.isin(["A1", "A2"]); B = lambda x: x.isin(["B1", "B2"])
art = g[(g.jcd.astype(str).str.zfill(2) == "23") & (g.rno.astype(int) == 1) & A(g[1]) & B(g[2]) & B(g[3]) & B(g[4]) & B(g[5]) & B(g[6])]
art = art[K].merge(w, on=K)
AM = art.groupby("m").agg(an=("hd", "size"), ah=("p123", lambda s: int((s > 0).sum())), ap=("p123", "sum"))
M = M.join(AM)
M["ar"] = M.ap / (M.an * 100)

pre = M.index <= "202503"; post = M.index >= "202504"
rng = np.random.default_rng(0)
print("指標 前 後 差 p")
out = []
for col in ["win1", "tan1", "p123", "p1h", "st"]:
    v = M[col].values; d = v[post].mean() - v[pre].mean()
    cnt = 0
    for _ in range(10000):
        z = rng.permutation(v); cnt += abs(z[post].mean() - z[pre].mean()) >= abs(d)
    yr = M.groupby(M.index.str[:4])[col].mean()
    out.append((col, v[pre].mean(), v[post].mean(), d, cnt / 10000, *yr.values))
    print(col, *np.round([v[pre].mean(), v[post].mean(), d, cnt / 10000], 4), "年:", yr.round(4).to_dict())
for lab, msk in [("前", pre), ("後", post)]:
    x = M[msk]; print("記事", lab, int(x.an.sum()), int(x.ah.sum()), round(x.ap.sum() / (x.an.sum() * 100), 3))
for y in ["2023", "2024", "2025", "2026"]:
    x = M[M.index.str[:4] == y]; print("記事", y, int(x.an.sum()), int(x.ah.sum()), round(x.ap.sum() / max(x.an.sum() * 100, 1), 3))
pd.set_option("display.width", 200)
print(M.round(3).to_string())
M.round(4).to_csv(sys.argv[1] if len(sys.argv) > 1 else "/dev/null")
