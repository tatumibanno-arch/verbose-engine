"""DB の締切時オッズ（odds）が、確定払戻（payouts）と合うかを全レースで確かめる（オッズの並び順の解析ミスの検出）。
3連単・単勝・2連単: 的中組番のオッズ×100 ≈ 払戻（オッズは小数1桁で丸めて表示、払戻は10円単位）。
判定: |odds*100 − payout| <= max(10, payout*0.01)。出力: odds_vs_payout_summary.csv, odds_vs_payout_mismatch.csv"""
import sqlite3, pandas as pd
from pathlib import Path
OUT = Path(__file__).resolve().parent
con = sqlite3.connect("file:/home/user/verbose-engine/data/boatrace.db?mode=ro", uri=True)
S, M = [], []
for tt in ["sanrensho", "tansho", "nirensho"]:
    m = pd.read_sql_query(f"""select p.hd,p.jcd,p.rno,p.combination,p.payout,o.odds from payouts p left join odds o
        on o.hd=p.hd and o.jcd=p.jcd and o.rno=p.rno and o.ticket_type=p.ticket_type and o.combination=p.combination
        where p.ticket_type='{tt}' and p.hd between '20250301' and '20261130'""", con)
    has = m.odds.notna()
    tol = (m.payout * 0.01).clip(lower=10)
    bad = has & ((m.odds * 100 - m.payout).abs() > tol)
    # 他の組番のオッズの方が合うか（並び順ずれの検出）
    S.append({"ticket_type": tt, "payout_rows": len(m), "with_odds": int(has.sum()), "mismatch": int(bad.sum()), "rate": round(bad.sum() / max(has.sum(), 1), 5)})
    M.append(m[bad].assign(ticket_type=tt))
pd.DataFrame(S).to_csv(OUT / "odds_vs_payout_summary.csv", index=False); print(pd.DataFrame(S))
mm = pd.concat(M); mm.to_csv(OUT / "odds_vs_payout_mismatch.csv", index=False); print(mm.head(20)); print((mm.odds*100/mm.payout).describe())
