"""紙上の候補「②まくり 2-4-13」（makuri24-13-v1）の選定と記録。notes/decisions.md 2026-12-08。お金は使わない。

    python scripts/analysis/makuri_paper.py --date YYYYMMDD   # その日のレースを選んで記録し、結果の出た分を締める

条件（変えない。変えたら別の条件としてやり直す）:
- ①の選手: レース日の前日までの365日で、実際に1コースに入ったレース20回以上、そのうち決まり手「まくり」で負けた割合 17.5%以上
- ②の選手: 同じ365日で、実際に2コースに入ったレース20回以上、そのうち自分が1着・決まり手「まくり」の割合 15%以上
- 買い目: 3連単 2-4-1 と 2-4-3（1点100円で集計。1点1,000円の数字も併記）
- 材料は番組表と過去の成績・決まり手だけ（前夜に分かる）。決まり手は data/parquet/kimarite_*.parquet（毎晩 ingest_kimarite.py --lib で足す）。
"""
import argparse, json, sqlite3, sys
from datetime import datetime, timedelta
from pathlib import Path
import duckdb, pandas as pd
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "scripts"))
import common
PICKS = ROOT / "data/paper/makuri24_picks.csv"; MD = ROOT / "notes/bets/makuri-paper.md"
NAME = "makuri24-13-v1"; MIN_N, T1, T2 = 20, 0.175, 0.15; COMBOS = ["2-4-1", "2-4-3"]

def pick(d: str):
    db = sqlite3.connect(ROOT / "data/boatrace.db")
    ent = pd.read_sql("select jcd,rno,lane,racer_no from entries where hd=? and lane in (1,2)", db, params=(d,))
    if ent.empty: return pd.DataFrame()
    d0 = (datetime.strptime(d, "%Y%m%d") - timedelta(days=365)).strftime("%Y%m%d"); d1 = (datetime.strptime(d, "%Y%m%d") - timedelta(days=1)).strftime("%Y%m%d")
    res = pd.read_sql("select hd,jcd,rno,position,data from results where hd between ? and ?", db, params=(d0, d1))
    res["racer"] = res.data.map(lambda s: json.loads(s).get("racer_number")); res["course"] = res.data.map(lambda s: json.loads(s).get("entrance_position"))
    res = res.drop(columns="data"); res["jcd"] = res.jcd.astype(str).str.zfill(2)
    k = duckdb.sql(f"select hd, lpad(jcd::varchar,2,'0') jcd, rno::int rno, kimarite from read_parquet('{ROOT}/data/parquet/kimarite_*.parquet') where hd between '{d0}' and '{d1}'").df()
    kmax = k.hd.max() if len(k) else None
    h = res.merge(k, on=["hd", "jcd", "rno"])
    c1 = h[h.course == 1]; c2 = h[h.course == 2]
    s1 = c1.groupby("racer").agg(n1=("hd", "size"), m1=("kimarite", lambda x: (x == "まくり").sum()))
    c2 = c2.assign(w=(c2.position == 1) & (c2.kimarite == "まくり"))
    s2 = c2.groupby("racer").agg(n2=("hd", "size"), m2=("w", "sum"))
    ent["jcd"] = ent.jcd.astype(str).str.zfill(2); ent["racer_no"] = ent.racer_no.astype(int)
    a = ent[ent.lane == 1].merge(s1, left_on="racer_no", right_index=True, how="left")
    b = ent[ent.lane == 2].merge(s2, left_on="racer_no", right_index=True, how="left")
    r = a[["jcd", "rno", "n1", "m1"]].merge(b[["jcd", "rno", "n2", "m2"]], on=["jcd", "rno"]).fillna(0)
    r["r1"] = r.m1 / r.n1.where(r.n1 > 0, 1); r["r2"] = r.m2 / r.n2.where(r.n2 > 0, 1)
    sel = r[(r.n1 >= MIN_N) & (r.n2 >= MIN_N) & (r.r1 >= T1) & (r.r2 >= T2)].copy()
    sel["hd"] = d; sel["rule"] = NAME; sel["kimarite_to"] = kmax
    return sel[["hd", "jcd", "rno", "n1", "r1", "n2", "r2", "rule", "kimarite_to"]]

def settle(p: pd.DataFrame):
    db = sqlite3.connect(ROOT / "data/boatrace.db")
    out = []
    for _, x in p.iterrows():
        q = pd.read_sql("select combination, payout from payouts where hd=? and cast(jcd as int)=? and rno=? and ticket_type='sanrensho'", db, params=(x.hd, int(x.jcd), int(x.rno)))
        if q.empty: out.append((None, None)); continue
        win = q.combination.iloc[0]; pay = int(q[q.combination.isin(COMBOS)].payout.sum())
        out.append((win, pay))
    p = p.copy(); p["result"] = [o[0] for o in out]; p["pay100"] = [o[1] for o in out]; return p

def write_md(p: pd.DataFrame):
    V = common.VENUES; done = p[p.result.notna()]
    L = [f"# 紙上の候補 ②まくり→2-4-13（{NAME}）", "", "notes/decisions.md 2026-12-08 で固定（Ban「②まくりも紙上で記録始めて、Bで2-4-13」）。お金は使わない。",
         "条件: ①の1コースまくられ率17.5%以上・②の2コースまくり1着率15%以上（どちらも前日までの365日、20走以上）→ 3連単 2-4-1・2-4-3 の2点。確定配当。",
         "合格ライン: 直近12か月で通算回収1.0超え・勝ち月8以上（記録は 2026-12-09 から）。", "",
         "## 月ごと（1点100円）", "", "| 月 | レース | 的中 | 購入 | 払戻 | 回収 |", "|---|---|---|---|---|---|"]
    for ym, g in done.groupby(done.hd.str[:6]):
        b = len(g) * 200; pp = int(g.pay100.sum()); L.append(f"| {ym[:4]}-{ym[4:]} | {len(g)} | {(g.pay100 > 0).sum()} | {b:,} | {pp:,} | {pp / b:.0%} |")
    if len(done):
        b = len(done) * 200; pp = int(done.pay100.sum())
        L.append(f"| **通算** | {len(done)} | {(done.pay100 > 0).sum()} | {b:,} | {pp:,} | {pp / b:.0%} |")
        L += ["", f"1点1,000円なら 購入 {b * 10:,} / 払戻 {pp * 10:,} / 収支 {(pp - b) * 10:+,}"]
    L += ["", "## 明細（新しい順）", "", "| 日付 | 場・R | ①まくられ | ②まくり | 結果 | 払戻（100円） |", "|---|---|---|---|---|---|"]
    for _, x in p.sort_values(["hd", "jcd", "rno"], ascending=False).iterrows():
        res = x.result if isinstance(x.result, str) else "（未確定）"; pay = "" if pd.isna(x.pay100) else f"{int(x.pay100):,}"
        L.append(f"| {x.hd[:4]}-{x.hd[4:6]}-{x.hd[6:]} | {V.get(x.jcd, x.jcd)}{int(x.rno)}R | {x.r1:.0%}（{int(x.n1)}走） | {x.r2:.0%}（{int(x.n2)}走） | {res} | {pay} |")
    MD.write_text("\n".join(L) + "\n")

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--date", required=True); ap.add_argument("--dry", action="store_true"); a = ap.parse_args()
    new = pick(a.date)
    print(f"{a.date}: {len(new)}レース（決まり手は {new.kimarite_to.iloc[0] if len(new) else '-'} まで）")
    for _, x in new.iterrows(): print(f"  {common.VENUES.get(x.jcd, x.jcd)}{int(x.rno)}R ①まくられ {x.r1:.0%}（{int(x.n1)}） ②まくり {x.r2:.0%}（{int(x.n2)}）")
    if a.dry: return
    old = pd.read_csv(PICKS, dtype={"hd": str, "jcd": str}) if PICKS.exists() else pd.DataFrame()
    keep = old[old.hd != a.date] if len(old) else old
    allp = pd.concat([keep[[c for c in new.columns if c in keep.columns]] if len(keep) else keep, new]).sort_values(["hd", "jcd", "rno"])
    allp = settle(allp); allp.to_csv(PICKS, index=False); write_md(allp); print(MD)

if __name__ == "__main__":
    main()
