"""女子戦: 内隣よりSTが早くモーターが良い艇は、まくるか（前日までのデータだけで判定）。2025-01〜2026-12-25。"""
import collections, glob, sqlite3, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
import race_score as rs
c = sqlite3.connect(rs.DB, uri=True); fem = rs.females(c); R = rs.load(c, "20230601", "20261225"); S = rs.State()
K = {}
for f in glob.glob(str(rs.ROOT / "data/parquet/kimarite_*.parquet")):
    d = pd.read_parquet(f)
    for h, j, r, k in zip(d.hd.astype(str), d.jcd, d.rno, d.kimarite): K[(h, str(j).zfill(2), int(r))] = str(k)
T = collections.defaultdict(list); by = collections.defaultdict(list)
for k in R: by[k[0]].append(k)
for hd in sorted(by):
    ws = {k for k in by[hd] if len(R[k]) == 6 and all(v["no"] in fem for v in R[k].values())}
    if hd >= "20250101":
        for k in ws:
            r = R[k]; w = [l for l, v in r.items() if v.get("pos") == 1]
            if not w or k not in K: continue
            F = {l: rs.State.feat(S, hd, k[1], r[l], l) for l in r}; mk = "まくり" in K[k]
            for a in (3, 4, 5):
                st = F[a]["st"] - F[a - 1]["st"]; m = F[a]["m60"] - F[a - 1]["m60"]
                s = "ST早" if st >= .015 else "ST遅" if st <= -.015 else "ST同"; q = "機良" if m >= .05 else "機悪" if m <= -.05 else "機同"
                for key in [(a, "全体"), (a, s), (a, q), (a, s + q)]: T[key].append((w[0] == a and mk, w[0] == a, w[0] == 1, hd >= "20260301"))
    for k in by[hd]: S.add(k, R[k], k in ws)
print("| 枠 | 条件（内隣との比較） | R | まくり系で1着 | 1着 | ①1着 | まくり系 前半/後半 |\n|---|---|---|---|---|---|---|")
for a in (3, 4, 5):
    for q in ("全体", "ST早", "ST遅", "機良", "機悪", "ST早機良", "ST遅機悪"):
        x = np.array(T[(a, q)], float); o, n = x[x[:, 3] == 0], x[x[:, 3] == 1]
        print(f"| {a} | {q} | {len(x)} | {x[:,0].mean():.1%} | {x[:,1].mean():.1%} | {x[:,2].mean():.1%} | {o[:,0].mean():.1%}/{n[:,0].mean():.1%} |")
