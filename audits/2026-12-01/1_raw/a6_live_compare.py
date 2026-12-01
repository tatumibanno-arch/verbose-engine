"""締切前に本番が取った値（data/live/log）と DB（夜の取り込み）を照合する。
- *_s0_oriten.csv（締切前のオリ展）と DB oriten：同じ hd,jcd,rno,lane で lap/mawari/chokusen が一致するか。
  1レースに複数回の取得がある場合は、最初と最後の両方で比べる。
- *_odds.csv / *_odds_early.csv（締切前のオッズ）と DB odds（締切時）：一致率と比（DB/締切前）の分布。
出力: live_oriten_compare.csv（不一致の行）, live_oriten_summary.csv, live_odds_summary.csv"""
import glob, sqlite3, pandas as pd, numpy as np
from pathlib import Path
OUT = Path(__file__).resolve().parent
LOG = "/home/user/verbose-engine/data/live/log/"
con = sqlite3.connect("file:/home/user/verbose-engine/data/boatrace.db?mode=ro", uri=True)
lv = pd.concat([pd.read_csv(f, dtype={"hd": str, "jcd": str}) for f in sorted(glob.glob(LOG + "*_s0_oriten.csv"))])
lv["jcd"] = lv.jcd.str.zfill(2)
db = pd.read_sql_query(f"select hd,jcd,rno,lane,lap,mawari,chokusen,lap_kind from oriten where hd between '{lv.hd.min()}' and '{lv.hd.max()}'", con)
S = []
for which in ["first", "last"]:
    t = lv.sort_values("checked_at").groupby(["hd", "jcd", "rno", "lane"]).agg(which).reset_index()
    m = t.merge(db, on=["hd", "jcd", "rno", "lane"], how="left", suffixes=("_live", "_db"), indicator=True)
    S.append({"which": which, "live_rows": len(t), "races": t.groupby(["hd", "jcd", "rno"]).ngroups, "no_db_row": int((m._merge == "left_only").sum())})
    mm = m[m._merge == "both"]
    bad_any = np.zeros(len(mm), bool)
    for c in ["lap", "mawari", "chokusen"]:
        a, b = mm[c + "_live"], mm[c + "_db"]
        diff = ~(((a - b).abs() < 1e-6) | (a.isna() & b.isna()))
        S[-1][f"{c}_mismatch"] = int(diff.sum()); S[-1][f"{c}_live_null_db_has"] = int((a.isna() & b.notna()).sum()); S[-1][f"{c}_live_has_db_null"] = int((a.notna() & b.isna()).sum())
        bad_any |= diff.values
    S[-1]["rows_any_mismatch"] = int(bad_any.sum()); S[-1]["races_any_mismatch"] = int(mm[bad_any].groupby(["hd", "jcd", "rno"]).ngroups)
    mm[bad_any].to_csv(OUT / f"live_oriten_mismatch_{which}.csv", index=False)
# 同じレースで締切前に値が変わったか（最初と最後の取得の差）
g = lv.groupby(["hd", "jcd", "rno", "lane"]).agg(n=("lap", "size"), lap_n=("lap", "nunique"), mw_n=("mawari", "nunique"), ch_n=("chokusen", "nunique"))
S.append({"which": "live_within_race_changes", "live_rows": len(g), "races": int((g.n > 1).sum()), "rows_any_mismatch": int(((g.lap_n > 1) | (g.mw_n > 1) | (g.ch_n > 1)).sum())})
pd.DataFrame(S).to_csv(OUT / "live_oriten_summary.csv", index=False); print(pd.DataFrame(S).T)

# オッズ
O = []
for pat in ["*_odds.csv", "*_odds_early.csv"]:
    lo = pd.concat([pd.read_csv(f, dtype={"hd": str, "jcd": str, "combination": str}) for f in sorted(glob.glob(LOG + pat))])
    lo["jcd"] = lo.jcd.str.zfill(2)
    lo = lo.sort_values("checked_at").groupby(["hd", "jcd", "rno", "ticket_type", "combination"]).last().reset_index()
    for tt, g in lo.groupby("ticket_type"):
        d = pd.read_sql_query(f"select hd,jcd,rno,combination,odds odds_db from odds where ticket_type='{tt}' and hd between '{g.hd.min()}' and '{g.hd.max()}'", con)
        m = g.merge(d, on=["hd", "jcd", "rno", "combination"], how="left")
        ok = m.odds_db.notna() & m.odds.notna() & (m.odds > 0)
        r = (m.odds_db[ok] / m.odds[ok])
        O.append({"log": pat, "ticket_type": tt, "rows": len(m), "races": m.groupby(["hd", "jcd", "rno"]).ngroups, "db_missing": int(m.odds_db.isna().sum()),
                  "exact_equal_rate": round(float((m.odds_db[ok] == m.odds[ok]).mean()), 4), "ratio_db_over_live_median": round(float(r.median()), 4),
                  "ratio_p10": round(float(r.quantile(.1)), 4), "ratio_p90": round(float(r.quantile(.9)), 4)})
pd.DataFrame(O).to_csv(OUT / "live_odds_summary.csv", index=False); print(pd.DataFrame(O).to_string())
