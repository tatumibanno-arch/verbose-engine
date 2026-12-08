"""②まくりの条件で点数を広げる（notes/search/2026-12-08-wide-plan.md）"""
import sys, io, numpy as np
_o = sys.stdout; sys.stdout = io.StringIO(); _e = sys.stderr; sys.stderr = io.StringIO()
g = {}; exec(open("scripts/analysis/kimarite_all.py").read().split("real = run(None)")[0], g); sys.stdout = _o; sys.stderr = _e
n, WR, LR, ym, races, N, c, A, B, C, p3 = (g[k] for k in ("n", "WR", "LR", "ym", "races", "N", "c", "A", "B", "C", "p3"))
fk = c.sql("select hd,jcd,rno,first(combination) cb,sum(payout) p from read_parquet('data/parquet/payouts_*.parquet',union_by_name=true) where ticket_type='sanrenfuku' and hd between '20240101' and '20261130' group by all").df()
fk = fk.merge(races[["hd", "jcd", "rno", "i"]], on=["hd", "jcd", "rno"])
FS = np.full(N, "", dtype=object); FS[fk.i.values] = fk.cb.values; FP = np.zeros(N); FP[fk.i.values] = fk.p.values
fset = [set(map(int, s.replace("=", "-").split("-"))) if s else set() for s in FS]
has24 = np.array([{2, 4} <= s for s in fset]); no1 = np.array([1 not in s for s in fset])
top3 = np.stack([A, B, C], 1); in3 = lambda x: (top3 == x).any(1)
isin = lambda v, s: np.isin(v, list(s))
BETS = {
 "比較 2-4-13": (2, np.where((A == 2) & (B == 4) & isin(C, (1, 3)), p3, 0)),
 "1 2-4-全": (4, np.where((A == 2) & (B == 4), p3, 0)),
 "2 2-45-全": (8, np.where((A == 2) & isin(B, (4, 5)), p3, 0)),
 "3 2-全-全": (20, np.where(A == 2, p3, 0)),
 "4 2-4-全＋4-2-全": (8, np.where(((A == 2) & (B == 4)) | ((A == 4) & (B == 2)), p3, 0)),
 "5 2と4が3着以内の全部": (24, np.where(in3(2) & in3(4), p3, 0)),
 "6 2-3456-3456": (20, np.where((A == 2) & (B != 1) & (C != 1), p3, 0)),
 "7 2-456-456": (6, np.where((A == 2) & isin(B, (4, 5, 6)) & isin(C, (4, 5, 6)), p3, 0)),
 "8 2-4-56": (2, np.where((A == 2) & (B == 4) & isin(C, (5, 6)), p3, 0)),
 "9 3連複 2=4=全": (4, np.where(has24, FP, 0)),
 "10 3連複 2=4=356": (3, np.where(has24 & no1, FP, 0)),
}
M = (n[:, 1] >= 20) & (n[:, 2] >= 20) & (LR["まくり"] >= .175) & (WR["まくり"][:, 2] >= .15)
for bn, (k, pay) in BETS.items():
    row = []
    for per, lo, hi in (("探す", "202401", "202412"), ("確かめる", "202501", "202611"), ("直近12", "202512", "202611")):
        mm = M & (ym >= lo) & (ym <= hi); nn = mm.sum(); p = pay[mm]; tot = p.sum(); srt = np.sort(p)[::-1]
        months = sorted(set(ym[mm])); mr = [pay[mm & (ym == x)].sum() / ((mm & (ym == x)).sum() * k * 100) for x in months]
        row.append(f"{per} {nn}R 的中{(p>0).mean():.0%} 回収{tot/(nn*k*100):.2f}（1抜{(tot-srt[:1].sum())/(nn*k*100):.2f}・3抜{(tot-srt[:3].sum())/(nn*k*100):.2f}・勝{sum(r>1 for r in mr)}/{len(mr)}・最高{int(srt[0]):,}）")
    print(f"{bn}（{k}点）\n   " + "\n   ".join(row))
