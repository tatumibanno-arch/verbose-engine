"""総当たりで全場・全Rに残った形の詳しい数字（月別・上位抜き・直近12か月）"""
import runpy, sys, io, numpy as np
_o = sys.stdout; sys.stdout = io.StringIO()
src = open("scripts/analysis/makuri_grid.py").read().split("real = run(")[0]
g = {}; exec(src, g); sys.stdout = _o
df, BETS, m1r, m2r, ym = g["df"], g["BETS"], g["m1r"], g["m2r"], g["ym"]
CANDS = [(10, .15, .15, "2-34-1"), (10, .15, .20, "2-34-1"), (20, .175, .15, "2連単 2-4"), (10, .25, .15, "2連単 2-4"),
         (10, .05, .15, "2-34-34"), (10, 0, .15, "2-34-34"), (10, 0, .15, "2連単 2-4"), (10, 0, .15, "2-34-1"), (10, 0, .15, "単勝②")]
for mn, t1, t2, bn in CANDS:
    k, pay = BETS[bn]
    m = (df.n1.values >= mn) & (df.n2.values >= mn) & (m1r >= t1) & (m2r >= t2)
    print(f"\n出走{mn}以上 ①まくられ≥{t1} ②まくり≥{t2} {bn}（{k}点）")
    for per, lo, hi in (("探す 2024", "202401", "202412"), ("確かめる 2025-01〜2026-11", "202501", "202611"), ("直近12か月 2025-12〜2026-11", "202512", "202611")):
        mm = m & (ym >= lo) & (ym <= hi); n = mm.sum(); p = pay[mm]; tot = p.sum(); hit = (p > 0).sum()
        srt = np.sort(p)[::-1]
        months = sorted(set(ym[mm])); mr = [pay[mm & (ym == x)].sum() / ((mm & (ym == x)).sum() * k * 100) for x in months]
        print(f"  {per}: {n}R 的中{hit}（{hit/n:.1%}） 回収{tot/(n*k*100):.3f} 勝ち月{sum(r>1 for r in mr)}/{len(mr)} 最悪月{min(mr):.2f} 上位1抜き{(tot-srt[:1].sum())/(n*k*100):.3f} 上位3抜き{(tot-srt[:3].sum())/(n*k*100):.3f} 最高配当{int(srt[0])}")
        if per.startswith("確かめる"): print("   月別: " + " ".join(f"{x[2:]}:{r:.2f}" for x, r in zip(months, mr)))
