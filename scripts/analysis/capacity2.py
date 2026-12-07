"""予想屋の矛盾・追加（notes/analysis/capacity2-plan.md）"""
import sqlite3, numpy as np, pandas as pd, re, sys
c = sqlite3.connect("data/boatrace.db")
def pool(o, top=40):
    o = np.sort(np.asarray(o, float))[::-1][:top]
    if len(o) < 60 // 2 or o[0] <= 0: return np.nan
    step = np.where(o >= 1000, 1.0, 0.1)
    nts = np.arange(1, 800)[:, None, None]; fs = np.linspace(0, step[0]*0.999, 25)[None, :, None]
    u = (o[0]+fs)*nts; n = np.maximum(np.round(u/o), 1); v = u/n
    ok = ((v >= o-1e-6) & (v < o+step+1e-6)).mean(axis=2) >= 0.95
    idx = np.argwhere(ok)
    if len(idx) == 0: return np.nan
    i, j = idx[0]; return float(u[i, j, 0]*100/0.75)
od = pd.read_sql("select hd,jcd,rno,combination,odds from odds where ticket_type='sanrensho' and hd between '20251201' and '20261130'", c)
od = od[od.hd.astype(int) % 2 == 1]
g = od.groupby(["hd", "jcd", "rno"])
P = g.odds.apply(lambda s: pool(s.values)).rename("P").reset_index()
P = P.dropna()
ent = pd.read_sql("select hd,jcd,grade from entries where hd between '20251201' and '20261130'", c)
a1 = ent.assign(a=ent.grade.eq("A1")).groupby(["hd", "jcd"]).a.mean().rename("a1").reset_index()
P = P.merge(a1, on=["hd", "jcd"], how="left"); P["big"] = P.a1 >= 0.7
print("推定できたレース", len(P), "/", g.ngroups)
q = lambda s: f"{np.median(s)/1e4:,.0f}万（25%{np.percentile(s,25)/1e4:,.0f}・75%{np.percentile(s,75)/1e4:,.0f}）"
print("全体", q(P.P)); print("SG/G1", q(P[P.big].P), "n", P.big.sum()); print("一般など", q(P[~P.big].P))
for r in [1, 6, 11, 12]: print(f"{r}R", q(P[P.rno == r].P))
from common import VENUES
vm = P.groupby("jcd").P.median().sort_values()
print("場 少ない", [(VENUES.get(k, k), round(v/1e4)) for k, v in vm.head(3).items()])
print("場 多い", [(VENUES.get(k, k), round(v/1e4)) for k, v in vm.tail(3).items()])
print("最大", P.sort_values("P").tail(3)[["hd", "jcd", "rno", "P"]].assign(P=lambda d: (d.P/1e4).round()).values.tolist())
# 2) オッズ帯
m = od.merge(P[["hd", "jcd", "rno", "P"]], on=["hd", "jcd", "rno"]); m = m[m.odds > 0]
m["s"] = 0.75*m.P/m.odds
m["band"] = pd.cut(m.odds, [0, 5, 10, 20, 50, 100, 1000, 1e9], labels=["〜5倍", "5〜10", "10〜20", "20〜50", "50〜100", "100〜1000", "1000倍〜"])
# 配当が1割下がる X: 0.75(P+X)/(s+X) = 0.9*0.75P/s  → X = (0.9P/s - 1)... 解く
r = 0.9
m["X"] = (m.P*m.s*(1-r)) / (r*m.P - m.s)
for b, d in m.groupby("band", observed=True):
    print(f"{b:>9} 入っているお金 {np.median(d.s)/1e4:7.1f}万  1割下がるまで {np.median(d.X)/1000:7.0f}人(1,000円)")
for k in ["1-2-3"]:
    d = m[m.combination == k]; print(k, "入っているお金", round(np.median(d.s)/1e4), "万 オッズ", np.median(d.odds))
P.to_csv("notes/analysis/capacity2-pool.csv", index=False)
