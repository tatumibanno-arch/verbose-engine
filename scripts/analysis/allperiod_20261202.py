"""条件探しその5（全期間でずっと勝つ条件。手順 notes/search/2026-12-02-allperiod-plan.md）。

使い方: python -I scripts/analysis/allperiod_20261202.py <rawexport> [--null SEED]
--null は各レースの材料を艇の間でまるごと入れ替えた「でたらめの世界」。
"""
import sys, itertools
from pathlib import Path
import numpy as np
import pandas as pd

RAW = Path(sys.argv[1])
OUT = Path(__file__).resolve().parents[2] / "notes" / "search"
SEED = int(sys.argv[sys.argv.index("--null") + 1]) if "--null" in sys.argv else None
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
    rng = np.random.default_rng(SEED)
    perm = np.argsort(rng.random((R, 6)), axis=1)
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


def check(m, ret):
    n = int(m.sum())
    if n < 300:
        return None
    r = ret[m]
    tot = r.sum()
    if tot <= n * 100:
        return None
    top3 = np.sort(r)[-3:].sum()
    if tot - top3 <= n * 100:
        return None
    bs = np.bincount(bi[m], weights=r, minlength=4)
    bn = np.bincount(bi[m], minlength=4)
    if not (bs > bn * 100).all():
        return None
    ms = np.bincount(mi[m], weights=r, minlength=NM)
    mn = np.bincount(mi[m], minlength=NM)
    wm = int((ms > mn * 100).sum())
    if wm * 2 < NM:
        return None
    return dict(n=n, hits=int((r > 0).sum()), roi=tot / (n * 100), roi_top3=(tot - top3) / (n * 100),
                win_m=wm, months=NM, **{f"b{k}": bs[k] / max(1, bn[k] * 100) for k in range(4)})


rows, passed = 0, []
def test(name, m, ret):
    global rows
    rows += 1
    c = check(m, ret)
    if c:
        passed.append(dict(name=name, **c))

# その1 の形
for L in range(1, 7):
    for fa in FEATS:
        for k in (1, 2):
            base = full[fa] & (rank[fa][:, L - 1] <= k)
            test(f"F1 単勝{L} {NAMES[fa]}{k}位以内", base, tan[:, L - 1])
            for fb in FEATS:
                if fb == fa:
                    continue
                test(f"F1 単勝{L} {NAMES[fa]}{k}位以内・{NAMES[fb]}2位以内", base & full[fb] & (rank[fb][:, L - 1] <= 2), tan[:, L - 1])
                test(f"F1 単勝{L} {NAMES[fa]}{k}位以内・{NAMES[fb]}4位以下", base & full[fb] & (rank[fb][:, L - 1] >= 4), tan[:, L - 1])
lanes = np.arange(6)
for g in FEATS:
    v = np.where(np.isnan(val[g][:, 1:]), np.inf, val[g][:, 1:])
    order = np.argsort(v + lanes[1:] * 1e-9, axis=1, kind="stable")
    a, bb = order[:, 0] + 2, order[:, 1] + 2
    ret = np.where((s3c[:, 0] == 1) & (s3c[:, 1] == a) & (s3c[:, 2] == bb), s3p, 0.0)
    conds = [("", np.ones(R, bool))]
    for f in FEATS:
        conds.append((f"・①{NAMES[f]}1位", full[f] & (rank[f][:, 0] == 1)))
        conds.append((f"・①{NAMES[f]}3位以下", full[f] & (rank[f][:, 0] >= 3)))
    hconds = [("", np.ones(R, bool))]
    for h in FEATS:
        if h == g:
            continue
        vh = np.where(np.isnan(val[h][:, 1:]), np.inf, val[h][:, 1:])
        oh = np.argsort(vh + lanes[1:] * 1e-9, axis=1, kind="stable")
        hconds.append((f"・2艇が{NAMES[h]}でも上位2", full[h] & (np.sort(oh[:, :2], 1) == np.sort(order[:, :2], 1)).all(1)))
    for (tc, mc), (th, mh) in itertools.product(conds, hconds):
        test(f"F2 3連単1-a-b a,b={NAMES[g]}上位2{tc}{th}", full[g] & mc & mh, ret)

# その2 の形
def topk(vals, H):
    v = np.where(np.isnan(vals), np.inf, vals.copy())
    v[:, H - 1] = np.inf
    return np.argsort(v + np.arange(6) * 1e-9, axis=1, kind="stable")[:, :2] + 1
ALL = np.ones(R, bool)
for H in range(1, 5):
    singles = []
    for f in FEATS:
        for lv, m in (("1位", rank[f][:, H - 1] == 1), ("2位以内", rank[f][:, H - 1] <= 2)):
            singles.append((f, f"{NAMES[f]}{lv}", full[f] & m))
    heads = [("", ALL)] + [(n, m) for _, n, m in singles]
    for (f1, n1, m1), (f2, n2, m2) in itertools.combinations(singles, 2):
        if f1 != f2:
            heads.append((f"{n1}・{n2}", m1 & m2))
    weaks = [("", ALL)] + ([(f"・①{NAMES[f]}3位以下", full[f] & (rank[f][:, 0] >= 3)) for f in FEATS] if H > 1 else [])
    for g in FEATS:
        tk = topk(val[g], H)
        a, bb = tk[:, 0], tk[:, 1]
        ret3 = np.where((s3c[:, 0] == H) & (s3c[:, 1] == a) & (s3c[:, 2] == bb), s3p, 0.0)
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
                rows += len(hc3) + len(hc2)
                continue
            for tt, ret, hcs in (("3連単", ret3, hc3), ("2連単", ret2, hc2)):
                for cn, cm in hcs:
                    test(f"{tt} {H}頭 相手={NAMES[g]}順 頭:{hn or 'なし'}{wn}{cn}", base & cm, ret)

tag = "real" if SEED is None else f"null{SEED}"
df = pd.DataFrame(passed)
print(tag, "試した", rows, "通った", len(df))
if len(df):
    df = df.sort_values("roi_top3", ascending=False)
    df.to_csv(OUT / f"2026-12-02-allperiod-{tag}.csv", index=False)
    print(df.head(15).to_string(index=False, float_format=lambda x: f"{x:.3f}"))
