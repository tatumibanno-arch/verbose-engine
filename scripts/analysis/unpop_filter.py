"""残った形を「売れていない選手」に絞る（notes/search/2026-12-08-unpop-plan.md）"""
import sys, io, numpy as np, duckdb
_o = sys.stdout; sys.stdout = io.StringIO(); _e = sys.stderr; sys.stderr = io.StringIO()
g = {}; exec(open("scripts/analysis/kimarite_all.py").read().split("real = run(None)")[0], g); sys.stdout = _o; sys.stderr = _e
n, WR, LR, O4R, ym, bets, races, N, c = (g[k] for k in ("n", "WR", "LR", "O4R", "ym", "bets", "races", "N", "c"))
e = c.sql("""select hd,jcd,rno,lane, json_extract_string(data,'$.grade') gr, try_cast(json_extract_string(data,'$.national_win_rate') as double) wr
  from read_parquet('data/parquet/entries_*.parquet', union_by_name=true) where hd between '20240101' and '20261130'""").df()
e = e.merge(races[["hd", "jcd", "rno", "i"]], on=["hd", "jcd", "rno"]); e = e[e.lane.between(1, 6)]
GR = np.full((N, 7), "", dtype=object); GR[e.i.values, e.lane.values.astype(int)] = e.gr.fillna("").values
W = np.full((N, 7), np.nan); W[e.i.values, e.lane.values.astype(int)] = e.wr.values
Wf = np.where(np.isnan(W[:, 1:]), -1, W[:, 1:]); RK = np.zeros((N, 7), int); RK[:, 1:] = (-Wf).argsort(1).argsort(1) + 1
isB = lambda L: np.isin(GR[:, L], ["B1", "B2"]); isA = lambda L: np.isin(GR[:, L], ["A1", "A2"])
F = {"（足さない）": np.ones(N, bool), "1 ②がB級": isB(2), "2 ②勝率3位以下": RK[:, 2] >= 3, "3 ②勝率4位以下": RK[:, 2] >= 4,
     "4 ①がA級": isA(1), "5 ①勝率1位": RK[:, 1] == 1, "6 ②勝率＜①勝率": W[:, 2] < W[:, 1], "7 ④がB級": isB(4), "8 ④勝率4位以下": RK[:, 4] >= 4}
M = (n[:, 1] >= 20) & (n[:, 2] >= 20) & (LR["まくり"] >= .175) & (WR["まくり"][:, 2] >= .15)
P1 = (n[:, 1] >= 20) & (n[:, 2] >= 20) & (O4R[:, 1] >= .6) & (LR["差し"] >= .05) & (WR["差し"][:, 2] >= .05)
B2 = bets(2); import numpy as _np
p3 = g["p3"]; A, B, C = g["A"], g["B"], g["C"]
B2["2-4-13"] = (2, _np.where((A == 2) & (B == 4) & _np.isin(C, [1, 3]), p3, 0))
SETS = [("M ②まくり", M, ["2-4-13", "2連単 L-Y"], list(F)), ("P1 ②差し", P1, ["2連単 L-1", "L-1-全"], list(F)[:7])]
for lab, base, bl, fl in SETS:
    print(f"\n===== {lab} =====")
    for bn in bl:
        k, pay = B2[bn]; print(f"-- {bn.replace('L', '2').replace('2-Y', '2-4').replace('2連単 2-1', '2連単 2-1')}（{k}点）")
        for fn in fl:
            m = base & F[fn]; row = []
            for per, lo, hi in (("探す", "202401", "202412"), ("確かめる", "202501", "202611"), ("直近12", "202512", "202611")):
                mm = m & (ym >= lo) & (ym <= hi); nn = mm.sum()
                if not nn: row.append(f"{per} 0R"); continue
                p = pay[mm]; tot = p.sum(); srt = np.sort(p)[::-1]
                months = sorted(set(ym[mm])); mr = [pay[mm & (ym == x)].sum() / ((mm & (ym == x)).sum() * k * 100) for x in months]
                row.append(f"{per} {nn}R {tot/(nn*k*100):.2f}（3抜{(tot-srt[:3].sum())/(nn*k*100):.2f}・勝{sum(r>1 for r in mr)}/{len(mr)}）")
            print(f"   {fn}: " + " | ".join(row))
