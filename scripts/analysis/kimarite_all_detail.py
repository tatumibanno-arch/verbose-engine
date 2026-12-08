"""kimarite_all の主なまとまりの詳しい数字（月別・上位抜き）"""
import sys, io, numpy as np
_o = sys.stdout; sys.stdout = io.StringIO(); _e = sys.stderr; sys.stderr = io.StringIO()
g = {}; exec(open("scripts/analysis/kimarite_all.py").read().split("real = run(None)")[0], g); sys.stdout = _o; sys.stderr = _e
n, WR, LR, O4R, VW, ym, bets, races = (g[k] for k in ("n", "WR", "LR", "O4R", "VW", "ym", "bets", "races"))

CANDS = [("P1 ②差し・①が1コースで弱い → 2連単 2-1", 2, "差し", 20, False, .6, .05, .05, "2連単 L-1"),
         ("P1' 同じ → 2-1-全", 2, "差し", 20, False, .6, .05, .05, "L-1-全"),
         ("P2 ②差し・イン弱8場 → 2-34-1", 2, "差し", 20, True, .5, .15, .05, "L-XY-1"),
         ("P3 ③まくり・②が2コースで弱い・イン弱8場 → 3-5-14", 3, "まくり", 10, True, .6, .175, .10, "L-Y-1X"),
         ("P4 ④まくり・③が3コースで弱い・イン弱8場 → 4-5-16", 4, "まくり", 20, True, .5, .175, .12, "L-X-1Y"),
         ("P4' 同じ → 2連単 4-5", 4, "まくり", 20, True, .5, .175, .12, "2連単 L-X")]
for lab, L, T, mn, weak, ti, t1, t2, bn in CANDS:
    k, pay = bets(L)[bn]; I = L - 1
    m = (n[:, 1] >= mn) & (n[:, L] >= mn) & (LR[T] >= t1) & (WR[T][:, L] >= t2) & (O4R[:, I] >= ti) & (n[:, I] >= 10)
    if weak: m &= VW
    print(f"\n{lab}（{k}点）")
    for per, lo, hi in (("探す 2024", "202401", "202412"), ("確かめる 2025-01〜2026-11", "202501", "202611"), ("直近12か月", "202512", "202611")):
        mm = m & (ym >= lo) & (ym <= hi); N_ = mm.sum(); p = pay[mm]; tot = p.sum(); srt = np.sort(p)[::-1]
        months = sorted(set(ym[mm])); mr = [pay[mm & (ym == x)].sum() / ((mm & (ym == x)).sum() * k * 100) for x in months]
        print(f"  {per}: {N_}R 的中{(p > 0).sum()}（{(p > 0).mean():.1%}） 回収{tot/(N_*k*100):.2f} 勝ち月{sum(r > 1 for r in mr)}/{len(mr)} 上位1抜き{(tot-srt[:1].sum())/(N_*k*100):.2f} 上位3抜き{(tot-srt[:3].sum())/(N_*k*100):.2f} 最高{int(srt[0]):,}")
    mm = m & (ym >= "202601"); print("  2026 月別: " + " ".join(f"{x[4:]}月{pay[mm & (ym == x)].sum() / ((mm & (ym == x)).sum() * k * 100):.0%}({(mm & (ym == x)).sum()})" for x in sorted(set(ym[mm]))))
