"""その6の3本に条件を1つ足す（手順 notes/search/2026-12-02-addfilter-plan.md）。使い方: python -I <script> <rawexport>"""
import sys
from pathlib import Path
import numpy as np, pandas as pd, sqlite3
RAW = Path(sys.argv[1]); ROOT = Path(__file__).resolve().parents[2]
P = ("20240301", "20261130"); HALF = "20250501"
FEATS = {"lap": 1, "mawari": 1, "chokusen": 1, "et": 1, "wr": -1, "motor": -1}
NAMES = {"lap": "一周", "mawari": "まわり足", "chokusen": "直線", "et": "展示", "wr": "全国勝率", "motor": "モーター"}
b = pd.read_csv(RAW / "boats.csv", dtype={"hd": str, "jcd": str})
b = b[(b.hd >= P[0]) & (b.hd <= P[1]) & b.lane.between(1, 6)].rename(columns={"exhibition_time_results": "et", "national_win_rate": "wr", "motor_2ren_rate": "motor"})
key = ["hd", "jcd", "rno"]
races = b[key].drop_duplicates().sort_values(key).reset_index(drop=True); races["i"] = np.arange(len(races)); b = b.merge(races, on=key); R = len(races)
val, full, rank = {}, {}, {}
for f in FEATS:
    a = np.full((R, 6), np.nan); a[b.i.values, b.lane.values - 1] = pd.to_numeric(b[f], errors="coerce").values
    val[f] = a * FEATS[f]; full[f] = ~np.isnan(val[f]).any(1)
    v = np.where(np.isnan(val[f]), np.inf, val[f]); rank[f] = (v[:, None, :] < v[:, :, None]).sum(2) + 1
grade = np.full((R, 6), "", dtype=object); grade[b.i.values, b.lane.values - 1] = b.grade.fillna("").values
p = pd.read_csv(RAW / "payouts.csv", dtype={"hd": str, "jcd": str, "combination": str})
p = p[p.ticket_type == "sanrensho"].merge(races, on=key).drop_duplicates("i")
s3c = np.full((R, 3), -1); s3p = np.zeros(R); s3c[p.i.values] = p.combination.str.split("-", expand=True).astype(int).values; s3p[p.i.values] = p.payout.values
def topk(vals, H):
    v = np.where(np.isnan(vals), np.inf, vals.copy()); v[:, H - 1] = np.inf
    return np.argsort(v + np.arange(6) * 1e-9, axis=1, kind="stable")[:, :2] + 1
first = races.hd.values < HALF
rno = races.rno.values.astype(int)

def base(H, heads, weaks, g, h, two):
    m = full[g].copy()
    for f, k in heads: m &= full[f] & (rank[f][:, H - 1] <= k)
    for f in weaks: m &= full[f] & (rank[f][:, 0] >= 3)
    tk = topk(val[g], H)
    if h:
        th = topk(val[h], H); m &= full[h] & (np.sort(th, 1) == np.sort(tk, 1)).all(1)
    if two:
        ret = np.where((s3c[:, 0] == H) & (np.sort(s3c[:, 1:], 1) == np.sort(tk, 1)).all(1), s3p, 0.0) / 2
    else:
        ret = np.where((s3c[:, 0] == H) & (s3c[:, 1] == tk[:, 0]) & (s3c[:, 2] == tk[:, 1]), s3p, 0.0)
    used = {f for f, _ in heads} | {g} | ({h} if h else set())
    return m, ret, used, set(weaks)

def st(m, ret):
    r = ret[m]; n = len(r)
    if n == 0: return (0, 0, np.nan, np.nan)
    t3 = np.sort(r)[-3:].sum()
    return (n, int((r > 0).sum()), r.sum() / n / 100, (r.sum() - t3) / n / 100)

SETS = [("1本目 3連単②頭", (2, [("mawari", 1), ("motor", 2)], ["chokusen", "motor"], "lap", "mawari", False)),
        ("2本目 3連単2点④頭", (4, [("chokusen", 2), ("et", 1), ("wr", 1)], [], "lap", "mawari", True)),
        ("3本目 3連単③頭", (3, [("lap", 1), ("mawari", 1), ("et", 2)], ["et"], "wr", None, False))]
out = []
for nm, args in SETS:
    H = args[0]
    m0, ret, used, wk = base(*args)
    filt = [("なし", np.ones(R, bool))]
    filt += [("1〜4R", rno <= 4), ("5〜8R", (rno >= 5) & (rno <= 8)), ("9〜12R", rno >= 9)]
    filt += [(f"頭{g}", grade[:, H - 1] == g) for g in ("A1", "A2", "B1", "B2")]
    filt += [("①A1", grade[:, 0] == "A1"), ("①A1以外", grade[:, 0] != "A1")]
    for f in FEATS:
        if f not in used:
            filt += [(f"頭{NAMES[f]}1位", full[f] & (rank[f][:, H - 1] == 1)), (f"頭{NAMES[f]}2位以内", full[f] & (rank[f][:, H - 1] <= 2)), (f"頭{NAMES[f]}4位以下", full[f] & (rank[f][:, H - 1] >= 4))]
        if f not in wk:
            filt += [(f"①{NAMES[f]}3位以下", full[f] & (rank[f][:, 0] >= 3)), (f"①{NAMES[f]}4位以下", full[f] & (rank[f][:, 0] >= 4))]
    s0a, s0b = st(m0 & first, ret), st(m0 & ~first, ret)
    for fn, fm in filt:
        m = m0 & fm
        a, bb, al = st(m & first, ret), st(m & ~first, ret), st(m, ret)
        good = fn != "なし" and a[2] > s0a[2] and bb[2] > s0b[2] and a[3] > s0a[3] and bb[3] > s0b[3]
        out.append(dict(買い方=nm, 足す条件=fn, 本数=al[0], 的中=al[1], 回収=al[2], 抜き3=al[3], 前半本数=a[0], 前半回収=a[2], 後半本数=bb[0], 後半回収=bb[2],
                        判定=("良くなりそう" + ("（絞りすぎ）" if al[0] * 2 < m0.sum() else "")) if good else ""))
df = pd.DataFrame(out)
df.to_csv(ROOT / "notes" / "search" / "2026-12-02-addfilter-all.csv", index=False)
pd.set_option("display.width", 250)
for nm, _ in SETS:
    d = df[df.買い方 == nm]
    print("==", nm, "試した", len(d) - 1)
    print(d[(d.足す条件 == "なし") | (d.判定 != "")].drop(columns="買い方").to_string(index=False, float_format=lambda x: f"{x:.2f}"))
