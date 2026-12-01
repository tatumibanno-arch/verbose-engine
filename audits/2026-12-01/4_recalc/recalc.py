"""独立再計算（監査4）: lap・score・score4 の3連単1点。
既存の scripts/ のコードは import・exec・コピーしていない。README.md / README_signals.md の定義から新規に実装。
入力は rawexport/ と rawexport2/ の CSV だけ。出力は同じフォルダの races_*.csv と tables.md, summary.json。
使い方: python3 -I recalc.py <rawexport_dir> <rawexport2_dir> <out_dir>
"""
import sys, json
from pathlib import Path
import numpy as np
import pandas as pd

RAW, RAW2, OUT = map(Path, sys.argv[1:4])
EXCL5 = {"01", "02", "04", "07", "21"}
VEN = dict(zip([f"{i:02d}" for i in range(1, 25)], "桐生 戸田 江戸川 平和島 多摩川 浜名湖 蒲郡 常滑 津 三国 びわこ 住之江 尼崎 鳴門 丸亀 児島 宮島 徳山 下関 若松 芦屋 福岡 唐津 大村".split()))
RNG = np.random.default_rng(20261201)
NBOOT = 10000

# ---------------- 読み込み ----------------
b = pd.read_csv(RAW / "boats.csv", dtype={"hd": str, "jcd": str, "racer_no": str})
b = b.sort_values(["hd", "jcd", "rno", "lane"]).reset_index(drop=True)
assert (b.groupby(["hd", "jcd", "rno"]).size() == 6).all()
N = len(b) // 6
key = b.iloc[::6][["hd", "jcd", "rno"]].reset_index(drop=True)

# c2r: racer_course_stats の period_end < 開催日 の中で、その選手の一番新しい行
rcs = pd.read_csv(RAW2 / "racer_course_stats.csv", dtype={"racer_no": str})
rcs = rcs.sort_values("period_end")
bb = b[["hd", "racer_no", "lane"]].copy()
bb["hdi"] = bb.hd.astype(int)
bb["_i"] = np.arange(len(bb))
bb = bb.sort_values("hdi")
m = pd.merge_asof(bb, rcs, left_on="hdi", right_on="period_end", by="racer_no", allow_exact_matches=False, direction="backward")
m = m.sort_values("_i")
c2r = np.full(len(b), np.nan)
for k in range(1, 7):
    sel = (m.lane.values == k) & m.period_end.notna().values
    n = np.nan_to_num(m[f"c{k}_starts"].values.astype(float))
    t2 = np.nan_to_num(m[f"c{k}_pos1"].values.astype(float)) + np.nan_to_num(m[f"c{k}_pos2"].values.astype(float))
    c2r[sel] = ((t2 + 2) / (n + 5))[sel]
b["c2r"] = c2r

# 感度用: 期別成績を「period_end から45日後（発表の目安）より後」にだけ使う版
rcs2 = rcs.copy()
rcs2["avail"] = (pd.to_datetime(rcs2.period_end.astype(str)) + pd.Timedelta(days=45)).dt.strftime("%Y%m%d").astype(int)
rcs2 = rcs2.sort_values("avail")
m2 = pd.merge_asof(bb, rcs2, left_on="hdi", right_on="avail", by="racer_no", allow_exact_matches=False, direction="backward").sort_values("_i")
c2r_lag = np.full(len(b), np.nan)
for k in range(1, 7):
    sel = (m2.lane.values == k) & m2.avail.notna().values
    n = np.nan_to_num(m2[f"c{k}_starts"].values.astype(float))
    t2 = np.nan_to_num(m2[f"c{k}_pos1"].values.astype(float)) + np.nan_to_num(m2[f"c{k}_pos2"].values.astype(float))
    c2r_lag[sel] = ((t2 + 2) / (n + 5))[sel]
b["c2r_lag"] = c2r_lag


def mat(col):
    return b[col].values.astype(float).reshape(N, 6)


LAP, MAW, CHO, ET = mat("lap"), mat("mawari"), mat("chokusen"), mat("exhibition_time_results")
NW, MO, C2, C2L = mat("national_win_rate"), mat("motor_2ren_rate"), mat("c2r"), mat("c2r_lag")
POS = mat("position")


def avg_rank(x, high_good=False):
    """行ごとに平均順位（NaN は順位なし＝NaN）。"""
    v = -x if high_good else x
    out = np.full(x.shape, np.nan)
    for j in range(6):
        vj = v[:, [j]]
        ok = ~np.isnan(v)
        less = np.sum(ok & (v < vj), axis=1)
        eq = np.sum(ok & (v == vj), axis=1)  # 自分を含む
        r = less + (eq + 1) / 2.0
        r[np.isnan(v[:, j])] = np.nan
        out[:, j] = r
    return out


def filled(r, fill):
    return np.where(np.isnan(r), fill, r)


nlap = np.sum(~np.isnan(LAP), axis=1)
net = np.sum(~np.isnan(ET), axis=1)
LANES = np.arange(1, 7)


def second_third(a, bl, i):
    """a, bl は点数2位・3位の艇番。展示タイムが速い方が2着、同タイムは艇番の小さい方（README）。
    どちらかの展示タイムが無いときは README に定めが無いので本番 judge と同じ（3位の艇を2着）にして、件数を数える。"""
    ea, eb = ET[i, a - 1], ET[i, bl - 1]
    if np.isnan(ea) or np.isnan(eb):
        return (bl, a), "et_missing"
    if ea < eb:
        return (a, bl), ""
    if eb < ea:
        return (bl, a), ""
    s = (min(a, bl), max(a, bl))
    note = "et_tie_readme_ne_prod" if s != (a, bl) else "et_tie"
    return s, note


rows = []
# ---------- lap ----------
lapinf = np.where(np.isnan(LAP), np.inf, LAP)
ordl = np.argsort(lapinf, axis=1, kind="stable") + 1  # 艇番
for i in np.where(nlap >= 4)[0]:
    o = ordl[i]
    if o[0] != 1 or set(o[1:3]) != {2, 3}:
        continue
    g = LAP[i, o[3] - 1] - LAP[i, o[2] - 1]
    g_exact = round(LAP[i, o[3] - 1] * 100) - round(LAP[i, o[2] - 1] * 100)
    pass_float = g >= 0.4
    pass_exact = g_exact >= 40
    if not (pass_float or pass_exact):
        continue
    e2, e3 = ET[i, 1], ET[i, 2]
    if np.isnan(e2) or np.isnan(e3):
        rows.append(dict(i=i, signal="lap", combo=None, gap=g, note="et23_missing", pass_float=pass_float, pass_exact=pass_exact))
        continue
    sec, thr = (2, 3) if e2 <= e3 else (3, 2)
    rows.append(dict(i=i, signal="lap", combo=f"1-{sec}-{thr}", gap=g, note="", pass_float=pass_float, pass_exact=pass_exact))


# ---------- score / score4 ----------
def score_signal(name, parts, gapline):
    sc = sum(parts)
    ords = np.argsort(sc, axis=1, kind="stable") + 1
    elig = (nlap >= 5) & (net >= 5)
    for i in np.where(elig)[0]:
        o = ords[i]
        if o[0] != 1:
            continue
        g = sc[i, o[3] - 1] - sc[i, o[2] - 1]
        if g < gapline:
            continue
        (s2, s3), note = second_third(o[1], o[2], i)
        rows.append(dict(i=i, signal=name, combo=f"1-{s2}-{s3}", gap=g, note=note, pass_float=True, pass_exact=True,
                         **{f"score{k}": sc[i, k - 1] for k in LANES}))
    return sc


rl, rm, rc, re_ = avg_rank(LAP), avg_rank(MAW), avg_rank(CHO), avg_rank(ET)
rn, rmo, rc2 = avg_rank(NW, True), avg_rank(MO, True), avg_rank(C2, True)
SC7 = score_signal("score", [filled(rl, 0), filled(rm, 3.5), filled(rc, 3.5), filled(re_, 0), filled(rn, 0), filled(rmo, 0), filled(rc2, 0)], 10)
score_signal("score_c2rlag45", [filled(rl, 0), filled(rm, 3.5), filled(rc, 3.5), filled(re_, 0), filled(rn, 0), filled(rmo, 0), filled(avg_rank(C2L, True), 0)], 10)
SC4 = score_signal("score4", [filled(rl, 0), filled(rc, 3.5), filled(re_, 0), filled(rmo, 0)], 5.5)

P = pd.DataFrame(rows)
P = pd.concat([key.iloc[P.i.values].reset_index(drop=True), P.reset_index(drop=True)], axis=1)

# ---------------- 結果の突き合わせ ----------------
pay = pd.read_csv(RAW / "payouts.csv", dtype={"hd": str, "jcd": str, "combination": str})
pay = pay[pay.ticket_type == "sanrensho"][["hd", "jcd", "rno", "combination", "payout"]]
assert not pay.duplicated(["hd", "jcd", "rno"]).any()
pay = pay.rename(columns={"combination": "win_combo"})
P = P.merge(pay, on=["hd", "jcd", "rno"], how="left")

rc_ = pd.read_csv(RAW / "result_codes.csv", dtype={"hd": str, "jcd": str, "code": str})
rcmax = rc_.hd.max()
codes = rc_.pivot_table(index=["hd", "jcd", "rno"], columns="lane", values="code", aggfunc="first")
codes = codes.reindex(columns=range(1, 7))
codes.columns = [f"code{k}" for k in range(1, 7)]
P = P.merge(codes.reset_index(), on=["hd", "jcd", "rno"], how="left")
P["rc_has_race"] = P.set_index(["hd", "jcd", "rno"]).index.isin(codes.index)

# 着順（boats.csv の position）
for k in range(1, 7):
    P[f"pos{k}"] = POS[P.i.values, k - 1]
for k in range(1, 7):
    P[f"lap{k}"] = LAP[P.i.values, k - 1]
    P[f"et{k}"] = ET[P.i.values, k - 1]


def status(r):
    if r.combo is None or (isinstance(r.combo, float)):
        return "no_judge"
    boats = [int(x) for x in r.combo.split("-")]
    cs = [r[f"code{k}"] for k in boats]
    if any(isinstance(c, str) and c in ("K0", "K1") for c in cs):
        return "refund_K"
    if pd.isna(r.payout):
        return "no_payout"
    return "hit" if r.combo == r.win_combo else "miss"


P["status"] = P.apply(status, axis=1)
# 欠場コード以外の返還対象（実際の規則では F・L の艇を含む舟券も返還）。感度用。
def fl(r):
    if r.combo is None or isinstance(r.combo, float):
        return False
    return any(isinstance(r[f"code{k}"], str) and r[f"code{k}"] in ("F", "L0", "L1") for k in map(int, r.combo.split("-")))
P["has_FL"] = P.apply(fl, axis=1)
P["after_rc"] = P.hd > rcmax  # result_codes が無い日（欠場の確認ができない）
P["bet"] = np.where(P.status.isin(["hit", "miss"]), 100, 0)
P["ret"] = np.where(P.status == "hit", P.payout, 0).astype(float)

# オッズ（締切時・確定）。必要なキーだけ読む
need = P[P.combo.notna()][["hd", "jcd", "rno", "combo"]].drop_duplicates()
needk = set(zip(need.hd, need.jcd, need.rno, need.combo))
od = []
for ch in pd.read_csv(RAW / "odds_trifecta_final.csv", dtype={"hd": str, "jcd": str, "combination": str}, chunksize=2_000_000):
    ch = ch[ch.hd >= "20250301"]
    kk = pd.Series(list(zip(ch.hd, ch.jcd, ch.rno, ch.combination)), index=ch.index)
    od.append(ch[kk.isin(needk)])
od = pd.concat(od).rename(columns={"combination": "combo", "odds": "odds_final"})
P = P.merge(od, on=["hd", "jcd", "rno", "combo"], how="left")
P["venue"] = P.jcd.map(VEN)
P["ym"] = P.hd.str[:6]
P["excl5"] = P.jcd.isin(EXCL5)
P = P.sort_values(["hd", "rno", "jcd", "signal"]).reset_index(drop=True)

cols = ["hd", "jcd", "venue", "rno", "signal", "combo", "gap", "note", "pass_float", "pass_exact", "status", "bet", "ret", "win_combo", "payout",
        "odds_final", "excl5", "has_FL", "after_rc"] + [f"pos{k}" for k in LANES] + [f"code{k}" for k in LANES] + [f"lap{k}" for k in LANES] + \
       [f"et{k}" for k in LANES] + [f"score{k}" for k in LANES]
P[cols].to_csv(OUT / "races_all_candidates.csv", index=False)

# 本線の定義: lap は浮動小数で 0.4 以上（README・本番どおり）、判定不能を除く
MAIN = P[(P.combo.notna()) & (P.pass_float) & P.signal.isin(["lap", "score", "score4"])].copy()
MAIN[cols].to_csv(OUT / "races_signals.csv", index=False)

# 合算
g = MAIN.groupby(["hd", "jcd", "rno", "combo"])
COMB = g.agg(n=("signal", "size"), sigs=("signal", lambda s: "+".join(sorted(s))), status=("status", "first"), bet1=("bet", "first"),
             ret1=("ret", "first"), payout=("payout", "first"), win_combo=("win_combo", "first"), odds_final=("odds_final", "first"),
             excl5=("excl5", "first"), venue=("venue", "first"), ym=("ym", "first")).reset_index()
COMB.to_csv(OUT / "races_combined.csv", index=False)

# ---------------- 集計 ----------------
PER = {
    "全期間 2024-03〜2026-11": ("20240301", "20261130"),
    "2024年(3〜12月)": ("20240301", "20241231"),
    "2025年前半(1〜6月)": ("20250101", "20250630"),
    "2025年後半(7〜12月)": ("20250701", "20251231"),
    "2026年(1〜11月)": ("20260101", "20261130"),
    "開発期間 2025-06〜2026-11": ("20250601", "20261130"),
    "未使用期間 2024-03〜2025-05": ("20240301", "20250531"),
}


def metrics(d, w=None):
    """d: hd, rno, jcd, status, bet, ret, payout を持つ。w: 口数（None は1）。"""
    w = np.ones(len(d)) if w is None else np.asarray(w, float)
    o = np.lexsort((d.jcd.values, d.rno.values, d.hd.values))  # 日→R→場（同日内の実時刻順ではない）
    d, w = d.iloc[o], w[o]
    bet = d.bet.values * w
    ret = d.ret.values * w
    bought = bet > 0
    out = dict(signals=len(d), bets=int(bought.sum()), units=float(w[bought].sum()), hits=int((d.status == "hit").sum()),
               refund_K=int((d.status == "refund_K").sum()), no_payout=int((d.status == "no_payout").sum()),
               bet_total=float(bet.sum()), ret_total=float(ret.sum()))
    out["profit"] = out["ret_total"] - out["bet_total"]
    out["roi"] = out["ret_total"] / out["bet_total"] if out["bet_total"] else np.nan
    out["hit_rate"] = out["hits"] / out["bets"] if out["bets"] else np.nan
    hp = d.payout.values[(d.status == "hit").values]
    out["hit_pay_mean"] = float(np.mean(hp)) if len(hp) else np.nan
    out["hit_pay_median"] = float(np.median(hp)) if len(hp) else np.nan
    rets = np.sort(ret)[::-1]
    for t in (1, 3, 5, 10):
        out[f"roi_drop{t}"] = (out["ret_total"] - rets[:t].sum()) / out["bet_total"] if out["bet_total"] else np.nan
    # 連敗・ドローダウン（購入したものだけ、hd→R→場の順。同日内の実時刻順ではない）
    pr = (ret - bet)[bought]
    st = mx = 0
    for x, rr in zip(pr, ret[bought]):
        st = st + 1 if rr == 0 else 0
        mx = max(mx, st)
    out["max_losing_streak"] = mx
    cum = np.cumsum(pr)
    peak = np.maximum.accumulate(np.concatenate([[0], cum]))[1:]
    out["max_drawdown"] = float((peak - cum).max()) if len(cum) else 0.0
    # 月次
    mm = pd.DataFrame({"ym": d.hd.str[:6].values, "bet": bet, "ret": ret}).groupby("ym").sum()
    mm = mm[mm.bet > 0]
    out["months"] = len(mm)
    out["win_months"] = int((mm.ret > mm.bet).sum())
    out["worst_month_roi"] = float((mm.ret / mm.bet).min()) if len(mm) else np.nan
    # 日単位ブートストラップ
    dd = pd.DataFrame({"hd": d.hd.values, "bet": bet, "ret": ret}).groupby("hd").sum()
    dd = dd[dd.bet > 0]
    if len(dd) > 1:
        idx = RNG.integers(0, len(dd), size=(NBOOT, len(dd)))
        bs = dd.ret.values[idx].sum(1) / dd.bet.values[idx].sum(1)
        out["ci_lo"], out["ci_hi"] = np.percentile(bs, [2.5, 97.5])
        out["p_roi_le1"] = float((bs <= 1).mean())
        out["days"] = len(dd)
    else:
        out["ci_lo"] = out["ci_hi"] = out["p_roi_le1"] = np.nan
        out["days"] = len(dd)
    return out


def sel(d, a, z):
    return d[(d.hd >= a) & (d.hd <= z)]


SETS = {}
for s in ("lap", "score", "score4"):
    SETS[s] = (MAIN[MAIN.signal == s], None)
C = COMB.rename(columns={"bet1": "bet", "ret1": "ret"})
SETS["合算(1口)"] = (C, None)
SETS["合算(知らせ数=口数)"] = (C, "n")

summary = []
for vname, vfilt in (("全場", lambda d: d), ("除外5場なし", lambda d: d[~d.excl5])):
    for sname, (d0, wcol) in SETS.items():
        d0 = vfilt(d0)
        for pname, (a, z) in PER.items():
            d = sel(d0, a, z).reset_index(drop=True)
            w = d[wcol].values.astype(float) if wcol else None
            r = metrics(d, w)
            r.update(venues=vname, set=sname, period=pname)
            summary.append(r)
S = pd.DataFrame(summary)
S.to_csv(OUT / "summary_table.csv", index=False)

# 月別・場別
monthly = []
for sname, (d0, wcol) in SETS.items():
    for vname, vf in (("全場", lambda d: d), ("除外5場なし", lambda d: d[~d.excl5])):
        d = vf(d0).copy()
        w = d[wcol].values.astype(float) if wcol else np.ones(len(d))
        d["B"], d["R"] = d.bet * w, d.ret * w
        d["H"] = (d.status == "hit").astype(int)
        d["ym"] = d.hd.str[:6]
        mm = d.groupby("ym").agg(bets=("B", lambda x: int((x > 0).sum())), hits=("H", "sum"), bet=("B", "sum"), ret=("R", "sum")).reset_index()
        mm["set"], mm["venues"] = sname, vname
        monthly.append(mm)
M = pd.concat(monthly)
M["roi"] = M.ret / M.bet
M.to_csv(OUT / "monthly.csv", index=False)

venue = []
for sname, (d0, wcol) in SETS.items():
    for pname in ("全期間 2024-03〜2026-11", "開発期間 2025-06〜2026-11", "未使用期間 2024-03〜2025-05"):
        a, z = PER[pname]
        d = sel(d0, a, z).copy()
        w = d[wcol].values.astype(float) if wcol else np.ones(len(d))
        d["B"], d["R"], d["H"] = d.bet * w, d.ret * w, (d.status == "hit").astype(int)
        vv = d.groupby("jcd").agg(venue=("venue", "first"), bets=("B", lambda x: int((x > 0).sum())), hits=("H", "sum"), bet=("B", "sum"), ret=("R", "sum")).reset_index()
        vv["set"], vv["period"] = sname, pname
        venue.append(vv)
V = pd.concat(venue)
V["roi"] = V.ret / V.bet
V.to_csv(OUT / "venue.csv", index=False)

# ---------------- 定義の揺れの感度 ----------------
sens = {}
lapc = P[(P.signal == "lap") & P.combo.notna()]
for lab, d in (("lap 浮動小数で>=0.4（本線）", lapc[lapc.pass_float]), ("lap 小数2桁の正確な差で>=0.40", lapc[lapc.pass_exact]),
               ("lap 正確な差がちょうど0.40で浮動小数は落ちる分", lapc[lapc.pass_exact & ~lapc.pass_float]),
               ("lap 正確な差がちょうど0.40で浮動小数も通る分", lapc[lapc.pass_float & (np.round(lapc.gap * 100) == 40)])):
    for pname in ("開発期間 2025-06〜2026-11", "未使用期間 2024-03〜2025-05"):
        a, z = PER[pname]
        dd = sel(d, a, z)
        sens[f"{lab}｜{pname}"] = dict(bets=int((dd.bet > 0).sum()), hits=int((dd.status == "hit").sum()), roi=float(dd.ret.sum() / dd.bet.sum()) if dd.bet.sum() else None)
# F/L を返還とした場合
for s in ("lap", "score", "score4"):
    for pname in ("開発期間 2025-06〜2026-11", "未使用期間 2024-03〜2025-05"):
        a, z = PER[pname]
        dd = sel(MAIN[MAIN.signal == s], a, z)
        d2 = dd[~dd.has_FL]
        sens[f"{s} F・Lの艇を含む舟券も返還｜{pname}"] = dict(FL_bets=int(dd.has_FL.sum()), bets=int((d2.bet > 0).sum()), roi=float(d2.ret.sum() / d2.bet.sum()))
for pname in ("開発期間 2025-06〜2026-11", "未使用期間 2024-03〜2025-05"):
    a, z = PER[pname]
    dd = sel(P[(P.signal == "score_c2rlag45") & P.combo.notna()], a, z)
    sens[f"score 期別成績を period_end+45日後から使う版｜{pname}"] = dict(bets=int((dd.bet > 0).sum()), hits=int((dd.status == "hit").sum()), roi=float(dd.ret.sum() / dd.bet.sum()))
# 前向き（決めた 2026-11-24 より後）の分
for s_ in ("lap", "score", "score4"):
    dd = MAIN[(MAIN.signal == s_) & (MAIN.hd >= "20261125")]
    sens[f"{s_} 2026-11-25〜11-30（決めた後）"] = dict(bets=int((dd.bet > 0).sum()), hits=int((dd.status == "hit").sum()), bet=float(dd.bet.sum()), ret=float(dd.ret.sum()))
# 払戻とオッズの突き合わせ（的中でオッズがある分）
hh = MAIN[(MAIN.status == "hit") & MAIN.odds_final.notna()]
sens["的中の払戻とオッズ×100の不一致件数/対象"] = [int((np.round(hh.odds_final * 100) != hh.payout).sum()), len(hh)]
sens["オッズがある知らせの割合（2025-03以降）"] = float(MAIN[MAIN.hd >= "20250301"].odds_final.notna().mean())
# 展示タイムの同タイム・欠けの件数
for s in ("score", "score4"):
    dd = MAIN[MAIN.signal == s]
    sens[f"{s} 2・3着の展示タイム状況"] = dd.note.value_counts().to_dict()
# 2026-11-24以降（result_codes なし）
sens["result_codes の最終日"] = rcmax
sens["result_codes が無い日（>最終日）の知らせ件数"] = MAIN.groupby("signal").after_rc.sum().astype(int).to_dict()
# 不成立の中身
npay = MAIN[MAIN.status == "no_payout"]
sens["no_payout の行"] = npay[["hd", "jcd", "rno", "signal", "combo"] + [f"pos{k}" for k in LANES]].astype(str).to_dict("records")
# lap: et 欠けで判定しない件数
sens["lap ②③の展示タイム欠けで判定しない件数"] = int(((P.signal == "lap") & P.combo.isna()).sum())
# 重なり
sens["合算の重なり件数（n>=2）"] = COMB[COMB.n >= 2].sigs.value_counts().to_dict()
json.dump(sens, open(OUT / "sensitivity.json", "w"), ensure_ascii=False, indent=1, default=str)
print("done", len(MAIN), MAIN.signal.value_counts().to_dict())
