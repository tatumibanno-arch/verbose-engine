"""条件探しその6（手順 notes/search/2026-12-02-allperiod2-plan.md）。

使い方: python -I scripts/analysis/allperiod2_20261202.py <rawexport> --H 1,2 [--null SEED]
"""
import sys, itertools, pickle
from pathlib import Path
import numpy as np
import pandas as pd

RAW = Path(sys.argv[1])
OUT = Path(__file__).resolve().parents[2] / "notes" / "search"
SEED = int(sys.argv[sys.argv.index("--null") + 1]) if "--null" in sys.argv else None
HS = [int(x) for x in sys.argv[sys.argv.index("--H") + 1].split(",")]
P = ("20240301", "20261130")
BLOCKS = [("20240301", "20241231"), ("20250101", "20250630"), ("20250701", "20251231"), ("20260101", "20261130")]
FEATS = {"lap": 1, "mawari": 1, "chokusen": 1, "et": 1, "wr": -1, "motor": -1}
NAMES = {"lap": "一周", "mawari": "まわり足", "chokusen": "直線", "et": "展示", "wr": "全国勝率", "motor": "モーター"}

b = pd.read_csv(RAW / "boats.csv", dtype={"hd": str, "jcd": str})
b = b[(b.hd >= P[0]) & (b.hd <= P[1]) & b.lane.between(1, 6)]
b = b.rename(columns={"exhibition_time_results": "et", "national_win_rate": "wr", "motor_2ren_rate": "motor"})
key = ["hd", "jcd", "rno"]
races = b[key].drop_duplicates().sort_values(key).reset_index(drop=True)
races["i"] = np.arange(len(races))
b = b.merge(races, on=key)
R = len(races)
perm = None
if SEED is not None:
    perm = np.argsort(np.random.default_rng(SEED).random((R, 6)), axis=1)
val, full, rank = {}, {}, {}
for f in FEATS:
    a = np.full((R, 6), np.nan)
    a[b.i.values, b.lane.values - 1] = pd.to_numeric(b[f], errors="coerce").values
    if perm is not None:
        a = np.take_along_axis(a, perm, axis=1)
    val[f] = a * FEATS[f]
    full[f] = ~np.isnan(val[f]).any(axis=1)
    v = np.where(np.isnan(val[f]), np.inf, val[f])
    rank[f] = (v[:, None, :] < v[:, :, None]).sum(axis=2) + 1

p = pd.read_csv(RAW / "payouts.csv", dtype={"hd": str, "jcd": str, "combination": str})
import sqlite3
db = sqlite3.connect(f"file:{Path(__file__).resolve().parents[2] / 'data' / 'boatrace.db'}?mode=ro", uri=True)
p2 = pd.read_sql(f"select hd,jcd,rno,ticket_type,combination,payout from payouts where ticket_type='nirensho' and hd between '{P[0]}' and '{P[1]}'", db)
p = pd.concat([p[p.ticket_type.isin(["sanrensho", "tansho"])], p2], ignore_index=True).merge(races, on=key)
def combos(tt, k):
    s = p[p.ticket_type == tt].drop_duplicates("i")
    c = np.full((R, k), -1)
    pay = np.zeros(R)
    c[s.i.values] = s.combination.str.split("-", expand=True).astype(int).values[:, :k]
    pay[s.i.values] = s.payout.values
    return c, pay
s3c, s3p = combos("sanrensho", 3)
s2c, s2p = combos("nirensho", 2)
tan = np.zeros((R, 6))
t = p[p.ticket_type == "tansho"].copy()
t["l"] = pd.to_numeric(t.combination, errors="coerce")
t = t.dropna(subset=["l"])
t = t[t.l.between(1, 6)]
np.maximum.at(tan, (t.i.values, t.l.astype(int).values - 1), t.payout.values)

mi = pd.factorize(races.hd.str[:6], sort=True)[0]
NM = mi.max() + 1
bi = np.full(R, -1)
for k, (s, e) in enumerate(BLOCKS):
    bi[(races.hd.values >= s) & (races.hd.values <= e)] = k

rows, passed = 0, []
def test(name, m, ret, cost):
    """cost = 1レースあたりの購入（100円単位の点数）"""
    global rows
    rows += 1
    n = int(m.sum())
    if n < 300:
        return
    r = ret[m]
    tot = r.sum()
    if tot <= n * 100 * cost:
        return
    top3 = np.sort(r)[-3:].sum()
    if tot - top3 <= n * 100 * cost:
        return
    bs = np.bincount(bi[m], weights=r, minlength=4)
    bn = np.bincount(bi[m], minlength=4)
    if not (bs > bn * 100 * cost).all():
        return
    ms = np.bincount(mi[m], weights=r, minlength=NM)
    mn = np.bincount(mi[m], minlength=NM)
    wm = int((ms > mn * 100 * cost).sum())
    if wm * 2 < NM:
        return
    passed.append(dict(name=name, n=n, hits=int((r > 0).sum()), roi=tot / (n * 100 * cost), roi_top3=(tot - top3) / (n * 100 * cost),
                       win_m=wm, months=NM, **{f"b{k}": bs[k] / max(1, bn[k] * 100 * cost) for k in range(4)}, idx=np.flatnonzero(m)))

def topk(vals, H):
    v = np.where(np.isnan(vals), np.inf, vals.copy())
    v[:, H - 1] = np.inf
    return np.argsort(v + np.arange(6) * 1e-9, axis=1, kind="stable")[:, :2] + 1

ALL = np.ones(R, bool)
for H in HS:
    singles = []
    for f in FEATS:
        for lv, m in (("1位", rank[f][:, H - 1] == 1), ("2位以内", rank[f][:, H - 1] <= 2)):
            singles.append((f, f"{NAMES[f]}{lv}", full[f] & m))
    heads = [("", ALL)] + [(n, m) for _, n, m in singles]
    for k in (2, 3):
        for combo in itertools.combinations(singles, k):
            if len({c[0] for c in combo}) == k:
                m = ALL.copy()
                for c in combo:
                    m = m & c[2]
                if m.sum() >= 300:
                    heads.append(("・".join(c[1] for c in combo), m))
    w1 = [(f"・①{NAMES[f]}3位以下", full[f] & (rank[f][:, 0] >= 3)) for f in FEATS]
    weaks = [("", ALL)]
    if H > 1:
        weaks += w1 + [(n1 + n2, m1 & m2) for (n1, m1), (n2, m2) in itertools.combinations(w1, 2)]
    print(f"H={H} heads={len(heads)} weaks={len(weaks)}", flush=True)
    for (hn, hm), (wn, wm) in itertools.product(heads, weaks):
        hw = hm & wm
        if hw.sum() < 300:
            continue
        test(f"単勝 {H} 頭:{hn or 'なし'}{wn}", hw, tan[:, H - 1], 1)
    for g in FEATS:
        tk = topk(val[g], H)
        a, bb = tk[:, 0], tk[:, 1]
        ret3 = np.where((s3c[:, 0] == H) & (s3c[:, 1] == a) & (s3c[:, 2] == bb), s3p, 0.0)
        ret3b = np.where((s3c[:, 0] == H) & (np.sort(s3c[:, 1:], 1) == np.sort(tk, 1)).all(1), s3p, 0.0)
        ret2 = np.where((s2c[:, 0] == H) & (s2c[:, 1] == a), s2p, 0.0)
        hc3, hc2 = [("", ALL)], [("", ALL)]
        for h in FEATS:
            if h == g:
                continue
            th = topk(val[h], H)
            hc3.append((f"・相手が{NAMES[h]}でも上位", full[h] & (np.sort(th, 1) == np.sort(tk, 1)).all(1)))
            hc2.append((f"・相手が{NAMES[h]}でも1位", full[h] & (th[:, 0] == a)))
        for (hn, hm), (wn, wm) in itertools.product(heads, weaks):
            base = full[g] & hm & wm
            if base.sum() < 300:
                rows += 3 * len(hc3)
                continue
            for cn, cm in hc3:
                m = base & cm
                if m.sum() < 300:
                    rows += 2
                    continue
                test(f"3連単 {H}頭 相手={NAMES[g]}順 頭:{hn or 'なし'}{wn}{cn}", m, ret3, 1)
                test(f"3連単2点 {H}頭 相手={NAMES[g]}上位2 頭:{hn or 'なし'}{wn}{cn}", m, ret3b, 2)
            for cn, cm in hc2:
                test(f"2連単 {H}頭 相手={NAMES[g]}1位 頭:{hn or 'なし'}{wn}{cn}", base & cm, ret2, 1)

tag = ("real" if SEED is None else f"null{SEED}") + "-H" + "".join(map(str, HS))
print(tag, "試した", rows, "通った", len(passed), flush=True)
with open(Path(sys.argv[0]).parent / f"_ap2_{tag}.pkl" if False else OUT.parent.parent / "data" / f"_ap2_{tag}.pkl", "wb") as f:
    pickle.dump(dict(rows=rows, passed=passed), f)
