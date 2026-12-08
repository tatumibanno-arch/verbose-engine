"""①まくられ高×②まくり → 2-4-X（notes/search/2026-12-08-makuri24-plan.md）"""
import sys, io, numpy as np
_o = sys.stdout; sys.stdout = io.StringIO()
g = {}; exec(open("scripts/analysis/makuri_grid.py").read().split("real = run(")[0], g); sys.stdout = _o
df, BETS, m1r, m2r, ym, a, b, cc, p3 = (g[x] for x in ("df","BETS","m1r","m2r","ym","a","b","cc","p3"))
f24 = (a == "2") & (b == "4")
B3 = {"2-4-全": (4, np.where(f24, p3, 0)), "2-4-1": (1, np.where(f24 & (cc == "1"), p3, 0)), "2-4-3": (1, np.where(f24 & (cc == "3"), p3, 0)),
      "2-4-13": (2, np.where(f24 & cc.isin(["1", "3"]), p3, 0)), "2-4-135": (3, np.where(f24 & cc.isin(["1", "3", "5"]), p3, 0)),
      "2-4-5": (1, np.where(f24 & (cc == "5"), p3, 0)), "（比較）2連単 2-4": BETS["2連単 2-4"]}
for lab, mn, t1, t2 in (("A 出走10・①≥25%・②≥15%", 10, .25, .15), ("B 出走20・①≥17.5%・②≥15%", 20, .175, .15)):
    m = (df.n1.values >= mn) & (df.n2.values >= mn) & (m1r >= t1) & (m2r >= t2)
    print(f"\n=== {lab} ===")
    for bn, (k, pay) in B3.items():
        print(f"{bn}（{k}点）")
        for per, lo, hi in (("探す 2024", "202401", "202412"), ("確かめる 2025-01〜2026-11", "202501", "202611"), ("直近12か月", "202512", "202611")):
            mm = m & (ym >= lo) & (ym <= hi); n = mm.sum(); p = pay[mm]; tot = p.sum(); hit = (p > 0).sum(); srt = np.sort(p)[::-1]
            months = sorted(set(ym[mm])); mr = [pay[mm & (ym == x)].sum() / ((mm & (ym == x)).sum() * k * 100) for x in months]
            print(f"  {per}: {n}R 的中{hit}（{hit/n:.1%}） 回収{tot/(n*k*100):.3f} 勝ち月{sum(r>1 for r in mr)}/{len(mr)} 上位1抜き{(tot-srt[:1].sum())/(n*k*100):.3f} 上位3抜き{(tot-srt[:3].sum())/(n*k*100):.3f} 最高{int(srt[0])}")
