"""監査用: 締切前の実記録（data/live/log/ と log_work/ の *_lapone.csv・*_oriten.csv）から
 1) 判定した時刻（checked_at）が締切の何分前か、材料がそろわず判定できなかった件数
 2) 締切前に取ったオリ展（*_oriten.csv）と DB の oriten（レース後にまとめて取ったもの）が同じか
 3) 本番の判定記録（lapone）と、DB の生データを本番の関数に入れた判定（p2 の結果）が同じか
出力: live_timing_summary.csv, live_oriten_diff.csv, live_vs_db_judge.csv"""
import glob, sqlite3, pandas as pd, numpy as np, os
OUT = "/home/user/verbose-engine/audits/2026-12-01/2_3_leak_parity/"
SP = "/tmp/claude-0/-home-user-verbose-engine/968008a0-6ecf-5641-a3ff-006912b41722/scratchpad/audit23/"
LOG = "/home/user/verbose-engine/data/live/log/"
def rd(pat):
    fs = sorted(glob.glob(LOG + pat))
    return pd.concat([pd.read_csv(f, dtype=str).assign(file=os.path.basename(f)) for f in fs], ignore_index=True) if fs else pd.DataFrame()
lp = rd("*_lapone.csv")
lp["rno"] = lp.rno.astype(int); lp["jcd"] = lp.jcd.str.zfill(2)
def mins(r):
    c = pd.to_datetime(r.hd + " " + r.close); t = pd.to_datetime(r.hd + " " + r.checked_at)
    return (c - t).total_seconds() / 60
lp["left_min"] = lp.apply(mins, axis=1)
lp["rule"] = lp.result.str.extract(r"（(score4|score|ml)）")[0].fillna("lap")
lp.loc[lp.result == "材料が出そろわず", "rule"] = "-"
races = lp.drop_duplicates(["hd", "jcd", "rno"])
summ = []
for hd, g in lp.groupby("hd"):
    rr = g.drop_duplicates(["jcd", "rno"])
    judged = g[g.result != "材料が出そろわず"].drop_duplicates(["jcd", "rno"])
    summ.append(dict(hd=hd, レース=len(rr), 判定できた=len(judged), 材料がそろわず=int((g.result == "材料が出そろわず").sum()),
                     判定時刻_締切前の分_中央=round(judged.left_min.median(), 1), 最小=round(judged.left_min.min(), 1), 最大=round(judged.left_min.max(), 1),
                     締切12分超前=int((judged.left_min > 12.01).sum()), 締切3分未満=int((judged.left_min < 3).sum())))
S = pd.DataFrame(summ); S.to_csv(OUT + "live_timing_summary.csv", index=False); print(S.to_string())
print("判定時刻（締切の何分前）の分布", pd.cut(races[races.result != "材料が出そろわず"].left_min, [0, 2.5, 4, 6, 8, 10, 12, 13, 99]).value_counts().sort_index().to_dict())
# 2) 締切前のオリ展と DB
oc = rd("*_oriten.csv")
c = sqlite3.connect("file:/home/user/verbose-engine/data/boatrace.db?mode=ro", uri=True)
db = pd.read_sql("select hd,jcd,rno,lane,lap,mawari,chokusen from oriten where hd>='20261124'", c)
oc = oc[oc.lane.notna() & oc.rno.notna()].copy()  # 取れなかったレースは空行
oc["rno"] = oc.rno.astype(int); oc["lane"] = oc.lane.astype(int); oc["jcd"] = oc.jcd.str.zfill(2)
for q in ("lap", "mawari", "chokusen"): oc[q] = pd.to_numeric(oc[q], errors="coerce")
oc = oc.sort_values("checked_at").drop_duplicates(["hd", "jcd", "rno", "lane"], keep="first")
m = oc.merge(db, on=["hd", "jcd", "rno", "lane"], how="left", suffixes=("_live", "_db"))
diff = np.zeros(len(m), bool)
for q in ("lap", "mawari", "chokusen"):
    a, b = m[q + "_live"], m[q + "_db"]
    diff |= ~((a.isna() & b.isna()) | ((a - b).abs() < 1e-9))
m["diff"] = diff
m.to_csv(OUT + "live_oriten_diff.csv", index=False)
print("締切前オリ展", len(m), "艇 / DB に lap 無し", int(m.lap_db.isna().sum()), "値が違う艇", int(diff.sum()),
      "（うち DB の日付が無い 12/01 分）", int((m.hd == "20261201").sum()))
print(m[m["diff"] & (m.hd != "20261201")].groupby("hd").size().to_dict())
print(m[m["diff"] & (m.hd != "20261201")].head(15).to_string())
# 3) 本番の記録 vs DB で本番関数
pf = sorted(glob.glob(SP + "prod/2026*.parquet"))
if pf:
    P = pd.concat([pd.read_parquet(f) for f in pf]); P = P[P.hd >= "20261124"]
    J = lp[lp.rule != "-"].copy(); J["combo"] = J.combo.fillna("")
    rows = []
    for x in J.itertuples():
        p = P[(P.hd == x.hd) & (P.jcd == x.jcd) & (P.rno == x.rno)]
        dbv = p.iloc[0][x.rule] if len(p) else "（DBに無い）"
        rows.append(dict(hd=x.hd, jcd=x.jcd, rno=x.rno, rule=x.rule, live=x.combo, db=dbv, checked_at=x.checked_at, left_min=round(x.left_min, 1), result=x.result))
    V = pd.DataFrame(rows); V["same"] = V.live == V.db
    V.to_csv(OUT + "live_vs_db_judge.csv", index=False)
    print(V.groupby(["rule"]).same.agg(["size", "sum"]))
    print(V[~V.same].to_string())
