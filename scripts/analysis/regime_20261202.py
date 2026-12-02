"""境目探し（手順は notes/search/2026-12-02-regime-plan.md）。月ごとの指標と、指標ごとの一番大きい境目を出す。"""
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PQ = ROOT / "data" / "parquet"
YEARS = range(2021, 2027)
key = ["hd", "jcd", "rno"]

res = pd.concat([pd.read_parquet(PQ / f"results_{y}.parquet") for y in YEARS], ignore_index=True)
res = res[res.lane.between(1, 6)]
d = res.data.map(json.loads)
res["st"] = pd.to_numeric(d.map(lambda x: x.get("st_timing")), errors="coerce")
res["course"] = pd.to_numeric(d.map(lambda x: x.get("entrance_position")), errors="coerce")
res = res.drop(columns="data")
res["m"] = res.hd.str[:6]

ent = pd.concat([pd.read_parquet(PQ / f"entries_{y}.parquet", columns=["hd", "jcd", "rno", "lane", "grade", "data"]) for y in YEARS], ignore_index=True)
ent["wr"] = pd.to_numeric(ent.data.map(lambda s: json.loads(s).get("national_win_rate")), errors="coerce")
ent = ent.drop(columns="data")

pay = pd.concat([pd.read_parquet(PQ / f"payouts_{y}.parquet") for y in YEARS], ignore_index=True)

M = {}
win = res[res.position == 1].drop_duplicates(key)
win["m"] = win.hd.str[:6]
for L in range(1, 7):
    M[f"{L}号艇の1着率"] = win.groupby("m").lane.apply(lambda s: (s == L).mean())
top3 = res[res.position.between(1, 3)]
r1 = top3[top3.lane == 1].groupby("m").size() / win.groupby("m").size()
M["①の3着内率"] = r1
s3 = pay[pay.ticket_type == "sanrensho"].drop_duplicates(key).copy()
s3["m"] = s3.hd.str[:6]
M["1-2-3の決着率"] = s3.groupby("m").combination.apply(lambda s: (s == "1-2-3").mean())
M["3連単払戻の中央値"] = s3.groupby("m").payout.median()
M["3連単払戻の平均"] = s3.groupby("m").payout.mean()
M["万舟率"] = s3.groupby("m").payout.apply(lambda s: (s >= 10000).mean())
tn = pay[pay.ticket_type == "tansho"].drop_duplicates(key).copy()
tn["m"] = tn.hd.str[:6]
M["単勝払戻の中央値"] = tn.groupby("m").payout.median()
M["単勝150円以下の率"] = tn.groupby("m").payout.apply(lambda s: (s <= 150).mean())
e = ent.merge(win[key + ["lane"]].rename(columns={"lane": "wl"}), on=key)
e["m"] = e.hd.str[:6]
best = e.sort_values("wr", ascending=False).drop_duplicates(key)
M["全国勝率1位の1着率"] = best.groupby("m").apply(lambda g: (g.lane == g.wl).mean())
M["A1の割合"] = e.groupby("m").grade.apply(lambda s: (s == "A1").mean())
M["平均ST"] = res[res.st.between(-0.5, 1)].groupby("m").st.mean()
M["枠なり以外の進入率"] = res.dropna(subset=["course"]).groupby("m").apply(lambda g: (g.course != g.lane).mean())
km = pd.concat([pd.read_parquet(PQ / f"kimarite_{y}.parquet") for y in range(2023, 2027)], ignore_index=True)
km["m"] = km.hd.astype(str).str[:6]
for k in ["逃げ", "差し", "まくり", "まくり差し", "抜き", "恵まれ"]:
    M[f"決まり手:{k}"] = km.groupby("m").kimarite.apply(lambda s, k=k: (s == k).mean())

df = pd.DataFrame(M).sort_index()
df = df[(df.index >= "202101") & (df.index <= "202611")]
df.to_csv(ROOT / "notes" / "search" / "2026-12-02-regime-monthly.csv")
moy = df.index.str[4:]
ds = df - df.groupby(moy).transform("mean")  # 季節を除く

rows = []
for c in df.columns:
    s = ds[c].dropna()
    s = s[s.index >= "202201"] if c[:4] != "決まり手" else s
    v, idx = s.values, s.index
    bestb = None
    for i in range(6, len(v) - 5):
        a, b = v[:i], v[i:]
        t = (b.mean() - a.mean()) / np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
        if bestb is None or abs(t) > abs(bestb[1]):
            bestb = (idx[i], t)
    raw = df[c]
    p = raw[(raw.index >= "202405") & (raw.index <= "202504")].mean()
    q = raw[(raw.index >= "202505") & (raw.index <= "202604")].mean()
    rows.append(dict(指標=c, 一番大きい境目=bestb[0], t値=round(bestb[1], 1), 前年=p, 後年=q))
out = pd.DataFrame(rows)
pd.set_option("display.width", 200)
print(out.to_string(index=False, float_format=lambda x: f"{x:.4g}"))
out.to_csv(ROOT / "notes" / "search" / "2026-12-02-regime-breaks.csv", index=False)
