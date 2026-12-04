import sys, numpy as np, pandas as pd
sys.path.insert(0, "/home/user/verbose-engine/scripts/analysis")
from motor_score import load, motor_score
from ana_paper import allocate
en, rs, py = load(); d, _ = motor_score(en, rs)
d = d[d.hd >= "20251101"][["hd", "jcd", "rno", "lane", "ms"]].copy()
d["jcd"] = d.jcd.astype(int); d["rno"] = d.rno.astype(int)
w = d.pivot_table(index=["hd", "jcd", "rno"], columns="lane", values="ms", aggfunc="first")
w.columns = [f"kms{int(l)}" for l in w.columns]; w = w.reset_index()
a = pd.read_parquet(sys.argv[1]); a["rno"] = a.rno.astype(int); a["jcd"] = a.jcd.astype(int)
f = lambda c: np.asarray(a[c].values, dtype=float)
ms = np.stack([f(f"kms{l}") for l in range(1, 7)], 1)
r = np.where(np.isnan(ms).any(1)[:, None], np.nan, ms.argsort(1).argsort(1) + 1)
p, mo1, er5, mo5 = f("p_H1"), f("mo1"), f("er5"), f("mo5")
r1, r5, ms1 = r[:, 0], r[:, 4], ms[:, 0]
five0 = (er5 <= 2) | (mo5 >= 40); five1 = (er5 <= 2) | (r5 <= 2)
V = {"元": (p >= .5) & (mo1 <= 25) & five0, "M1": (p >= .5) & (r1 >= 5) & five0, "M2": (p >= .5) & (ms1 >= .10) & five0,
     "M3": (p >= .5) & (r1 == 6) & five0, "M4": (p >= .5) & (mo1 <= 25) & five1, "M5": (p >= .5) & (r1 >= 5) & five1,
     "M6": (p >= .5) & (r1 >= 4) & five0}
tk = ["512", "513", "514"]; win = a.cb.str.replace("-", "")
pay = np.zeros(len(a)); ok = np.ones(len(a), bool)
for i in range(len(a)):
    q = a.loc[i, ["t_" + t for t in tk]].values.astype(float)
    if np.isnan(q).any(): ok[i] = False; continue
    u = allocate(q); pay[i] = u[tk.index(win[i])] * a.payout[i] if win[i] in tk else 0
hd = a.hd.astype(str)
per = {"発見25/11-26/04": (hd >= "20251101") & (hd <= "20260430"), "検証26/05-10": (hd >= "20260501") & (hd <= "20261031"), "前向き11/14-11/29": hd >= "20261114"}
for k, m in V.items():
    m = np.nan_to_num(m.astype(float)).astype(bool) & ok
    out = [k]
    for pn, pm in per.items():
        mm = m & pm.values; n = mm.sum()
        out.append(f"{pn}: {n}R 的中{(pay[mm]>0).sum()} 回収{pay[mm].sum()/(n*1000) if n else 0:.2f}")
    print(" | ".join(out))
