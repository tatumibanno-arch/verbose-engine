"""前の節で仕上がったモーターを次の選手が引き継ぐと走るか（notes/search/2026-12-07-motor-handover-plan.md）。

    python scripts/analysis/motor_handover.py notes/search/2026-12-07-motor-handover
"""
import sys, json
import duckdb, numpy as np, pandas as pd

OUT = sys.argv[1] if len(sys.argv) > 1 else "/tmp/mh"
P = "data/parquet"; c = duckdb.connect(); K = ["hd", "jcd", "rno"]
q = lambda s: c.sql(s).df()
e = q(f"""select hd, lpad(cast(jcd as varchar),2,'0') jcd, cast(rno as int) rno, cast(lane as int) lane, racer_no, grade, cast(motor_no as int) motor,
  try_cast(json_extract(data,'$.national_win_rate') as double) nw from '{P}/entries_*.parquet' where hd between '20250301' and '20261130'""")
r = q(f"""select hd, lpad(cast(jcd as varchar),2,'0') jcd, cast(rno as int) rno, cast(lane as int) lane, try_cast(position as int) pos
  from '{P}/results_*.parquet' where hd between '20250301' and '20261130'""")
b = q(f"""select hd, lpad(cast(jcd as varchar),2,'0') jcd, cast(rno as int) rno, cast(lane as int) lane, try_cast(exhibition_time as double) ex,
  cast(json_extract(data,'$.parts_changed') as varchar) parts from '{P}/beforeinfo_*.parquet' where hd between '20250301' and '20261130'""")
o = q(f"""select hd, lpad(cast(jcd as varchar),2,'0') jcd, cast(rno as int) rno, cast(combination as int) lane, odds
  from '{P}/odds_*.parquet' where ticket_type='tansho' and hd between '20250501' and '20261130'""")
pt = q(f"""select hd, lpad(cast(jcd as varchar),2,'0') jcd, cast(rno as int) rno, try_cast(combination as int) lane, payout
  from '{P}/payouts_*.parquet' where ticket_type='tansho' and hd between '20250501' and '20261130'""")
pt = pt.groupby(K + ["lane"]).payout.max().reset_index()
d = e.merge(r, on=K + ["lane"], how="left").merge(b, on=K + ["lane"], how="left")
d["win"] = (d.pos == 1).astype(float); d.loc[d.pos.isna(), "win"] = np.nan
d["top2"] = (d.pos <= 2).astype(float); d.loc[d.pos.isna(), "top2"] = np.nan
# 見込み1着率: 枠×勝率5区分
d["nb"] = pd.qcut(d.nw.rank(method="first"), 5, labels=False)
d["exp"] = d.groupby(["lane", "nb"]).win.transform("mean")
d["res"] = d.win - d.exp
d["exr"] = d.groupby(K).ex.rank(method="min")
pl = lambda s: json.loads(s) if isinstance(s, str) and s.startswith("[") else []
d["pl"] = d.parts.map(pl)
INTERNAL = ("リング", "ピストン", "シリンダ", "キャリボ", "シャフト")
d["chg"] = d.pl.map(len) > 0
d["chg_int"] = d.pl.map(lambda L: any(any(k in x for k in INTERNAL) for x in L))
# 節
days = d[["jcd", "hd"]].drop_duplicates().assign(dt=lambda x: pd.to_datetime(x.hd)).sort_values(["jcd", "dt"])
days["new"] = days.groupby("jcd").dt.diff().dt.days.ne(1); days["meet"] = days.new.cumsum()
days["day"] = days.groupby("meet").cumcount() + 1
d = d.merge(days[["jcd", "hd", "meet", "day", "dt"]], on=["jcd", "hd"])
d = d.sort_values(["jcd", "motor", "dt", "rno"])

# モーター×節のまとめ
def summ(g):
    g = g[g.win.notna()]
    if len(g) < 4: return None
    racer = g.racer_no.mode().iloc[0]; gr = g.grade.mode().iloc[0]
    out = {"racer": racer, "grade": gr, "n": len(g), "start": g.dt.min(), "end": g.dt.max(), "res": g.res.mean()}
    ch = np.where(g.chg.values)[0]
    out["H1"] = len(ch) > 0; out["H2"] = bool(g.chg_int.any()); out["H3"] = out["H1"] and gr == "A1"
    if len(ch):
        i = ch[0]; before, after = g.res.values[:i], g.res.values[i:]
        ok = len(before) >= 1 and len(after) >= 2
        out["H4"] = bool(ok and after.mean() - before.mean() > 0); out["H5"] = bool(out["H4"] and after.mean() > 0)
    else:
        out["H4"] = out["H5"] = False
    ex = g.exr.values; h = len(ex) // 2
    out["H7"] = bool(np.nanmean(ex[h:]) - np.nanmean(ex[:h]) <= -1) if h >= 2 else False
    return out
rows = []
for (j, m, mt), g in d.groupby(["jcd", "motor", "meet"], sort=False):
    s = summ(g)
    if s: rows.append({"jcd": j, "motor": m, "meet": mt, **s})
S = pd.DataFrame(rows).sort_values(["jcd", "motor", "start"])
S["H6"] = S.res >= S.res.quantile(.8); S["H8"] = S.H3 & S.H6
# 前の節をつなぐ
S["p_meet"] = S.groupby(["jcd", "motor"]).meet.shift(); S["p_end"] = S.groupby(["jcd", "motor"]).end.shift()
S["p_racer"] = S.groupby(["jcd", "motor"]).racer.shift()
H = ["H1", "H2", "H3", "H4", "H5", "H6", "H7", "H8"]
for h in H: S["p" + h] = S.groupby(["jcd", "motor"])[h].shift()
S = S[S.p_meet.notna() & ((S.start - S.p_end).dt.days <= 60) & (S.racer != S.p_racer)]
cur = d.merge(S[["jcd", "motor", "meet"] + ["p" + h for h in H]], on=["jcd", "motor", "meet"])
cur = cur[cur.hd >= "20250501"]
# 市場
o = o[o.odds > 0]; o["q"] = 1 / o.odds; o["mk"] = o.q / o.groupby(K).q.transform("sum")
cur = cur.merge(o[K + ["lane", "mk"]], on=K + ["lane"], how="inner").merge(pt, on=K + ["lane"], how="left")
cur = cur[cur.win.notna()]
cur["pay"] = np.where(cur.win == 1, cur.payout.fillna(0), 0)
cur["per"] = np.where(cur.hd < "20260101", "発見", "検証"); cur["mon"] = cur.hd.str[:6]
print("対象（前の節がつながる今節のレース）", len(cur), "うち1〜2日目", int((cur.day <= 2).sum()), flush=True)

def stat(x):
    m = x.groupby("mon").apply(lambda y: y.pay.sum() / (100 * len(y)))
    return pd.Series({"n": len(x), "1着率": x.win.mean(), "市場": x.mk.mean(), "差pt": 100 * (x.win.mean() - x.mk.mean()),
                      "2着内": x.top2.mean(), "単勝回収": x.pay.sum() / (100 * len(x)), "勝ち月": f"{int((m > 1).sum())}/{len(m)}"})
out = []
for scope, sub in [("1〜2日目", cur[cur.day <= 2]), ("節全体", cur)]:
    for name, mask in [("全部（基準）", np.ones(len(sub), bool))] + [(h, sub["p" + h].astype(bool).values) for h in H]:
        for per in ["発見", "検証"]:
            x = sub[mask & (sub.per == per).values]
            out.append({"範囲": scope, "印": name, "期間": per, **stat(x)})
T = pd.DataFrame(out)
pd.set_option("display.width", 200); pd.set_option("display.max_rows", 100)
print(T.round(3).to_string()); T.round(4).to_csv(OUT + ".csv", index=False)
# 判定
J = T.pivot_table(index=["範囲", "印"], columns="期間", values=["差pt", "単勝回収"], aggfunc="first")
J["合格"] = (J[("差pt", "発見")] >= 2) & (J[("差pt", "検証")] >= 2) & (J[("単勝回収", "発見")] > 1) & (J[("単勝回収", "検証")] > 1)
print(J.round(3).to_string())
# 鳴門12号機の確認
print(S[(S.jcd == "14") & (S.motor == 12)][["start", "racer", "grade", "n", "res", "H1", "H3", "H4", "H6"]].tail(4).to_string())
