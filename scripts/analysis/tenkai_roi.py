"""女子戦: 展開の条件ごとに、狙う3連単を全部100円ずつ買った回収率。前日までの率で判定。発見用 2025-01〜2025-12／検証用 2026-01〜12-25。払戻は確定。"""
import collections, sqlite3, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent)); import race_score as rs, tenkai as tk
c = sqlite3.connect(rs.DB, uri=True); fem = rs.females(c); R = rs.load(c, "20230601", "20261225"); K = tk.kimarite(2023, 2026); H = collections.defaultdict(list); S = rs.State()
pay = {}
for h, j, r, q, p in c.execute("select hd,jcd,rno,combination,payout from payouts where ticket_type='sanrensho' and hd>='20250101'"): pay.setdefault((h, j, r), (q, p))
by = collections.defaultdict(list); T = collections.defaultdict(list)
for k in R: by[k[0]].append(k)
A = [str(i) for i in range(1, 7)]
allh = lambda a: [f"{a}-{x}-{y}" for x in A for y in A if len({str(a), x, y}) == 3]
sh = lambda x, n, avg: (x + 15 * avg) / (n + 15)
for hd in sorted(by):
    ws = {k for k in by[hd] if len(R[k]) == 6 and all(v["no"] in fem for v in R[k].values())}
    if hd >= "20250101":
        for k in ws:
            if k not in pay: continue
            r = R[k]; F = {l: S.feat(hd, k[1], r[l], l) for l in r}; t = {l: tk.rates(H, r[l]["no"], hd, l) for l in r}
            q, p = pay[k]; ts = hd >= "20260101"; one = t[1]
            bm = sh(one["被まくり"] + one["被まくり差し"], one["n1"], .29); bs = sh(one["被差し"], one["n1"], .13)
            def buy(name, combos): T[name].append((ts, len(combos), p / 100 if q in combos else 0, hd[:6]))
            buy("基準: 全レースの③頭全部", allh(3)); buy("基準: 全レースの④頭全部", allh(4)); buy("基準: 全レースの2-1-全", [x for x in allh(2) if x[2] == "1"])
            for a, avg, inn in ((3, .10, .23), (4, .076, .13)):
                mk = sh(t[a]["枠まくり"] + t[a]["枠まくり差し"], t[a]["n"], avg) >= avg * 1.3; weak = sh(t[a-1]["枠被まくり系"], t[a-1]["n"], inn) >= inn * 1.1
                st = F[a]["st"] - F[a-1]["st"] >= .015; m = F[a]["m60"] - F[a-1]["m60"] >= .05; o = bm >= .32
                for nm, ok in (("まくる率高", mk), ("ST早・機良", st and m), ("まくる率高＋ST早", mk and st), ("まくる率高＋ST早・機良", mk and st and m), ("まくる率高＋①まくられ高", mk and o), ("まくる率高＋内隣まくられ高＋ST早", mk and weak and st)):
                    if ok: buy(f"{a}頭 {nm}", allh(a))
                if mk and st: buy(f"{a}-1-全 まくる率高＋ST早", [x for x in allh(a) if x[2] == "1"]); buy(f"{a}-{a+1}-全 まくる率高＋ST早", [x for x in allh(a) if x[2] == str(a+1)])
            s2 = sh(t[2]["枠差し"], t[2]["n"], .087) >= .11
            if s2 and bs >= .15: buy("2-1-全 差す率高＋①差され高", [x for x in allh(2) if x[2] == "1"])
            if s2: buy("2-1-全 差す率高", [x for x in allh(2) if x[2] == "1"])
            if bm >= .32: buy("①以外の頭 全部 ①まくられ高", sum([allh(z) for z in range(2, 7)], []))
    for k in by[hd]:
        S.add(k, R[k], k in ws)
        if k in ws and k in K: tk.add(H, k, R[k], K[k])
print("試した条件", len([k for k in T if not k.startswith("基準")])); print("| 条件 | 2025 R/的中/回収率 | 2026 R/的中/回収率 | 2026 最高払戻1本を除く | 2026 勝ち月 |\n|---|---|---|---|---|")
for n, x in T.items():
    f = lambda z: f"{len(z)}/{np.mean([a[2]>0 for a in z]):.0%}/{sum(a[2] for a in z)/sum(a[1] for a in z):.0%}" if z else "-"
    o, w = [a for a in x if not a[0]], [a for a in x if a[0]]; mo = collections.defaultdict(lambda: [0, 0])
    for a in w: mo[a[3]][0] += a[1]; mo[a[3]][1] += a[2]
    print(f"| {n} | {f(o)} | {f(w)} | {(sum(a[2] for a in w)-max(a[2] for a in w))/sum(a[1] for a in w):.0%} | {sum(v[1]>v[0] for v in mo.values())}/{len(mo)} |")
