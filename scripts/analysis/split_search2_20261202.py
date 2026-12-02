"""分けて確かめる条件探し その2（手順は notes/search/2026-12-02-split2-plan.md で実行前に固定）。

使い方: python -I scripts/analysis/split_search2_20261202.py <rawexport のフォルダ>
"""
import sys, itertools
from pathlib import Path
import numpy as np
import pandas as pd

RAW = Path(sys.argv[1])
OUT = Path(__file__).resolve().parents[2] / "notes" / "search"
DISC = ("20250501", "20261130")
CONF = ("20240301", "20250430")
REV = "--reverse" in sys.argv  # その3: 期間を入れ替える
if REV:
    DISC, CONF = CONF, DISC
if "--periods" in sys.argv:  # その4: 同じ時代の中で分ける（--periods 探す始 探す終 確かめる始 確かめる終 タグ）
    k = sys.argv.index("--periods")
    DISC, CONF, PTAG = tuple(sys.argv[k + 1:k + 3]), tuple(sys.argv[k + 3:k + 5]), sys.argv[k + 5]
else:
    PTAG = ""
TAG = "split2" + ("-rev" if REV else "") + (("-" + PTAG) if PTAG else "")
FEATS = {"lap": 1, "mawari": 1, "chokusen": 1, "et": 1, "wr": -1, "motor": -1}
NAMES = {"lap": "一周", "mawari": "まわり足", "chokusen": "直線", "et": "展示", "wr": "全国勝率", "motor": "モーター"}

b = pd.read_csv(RAW / "boats.csv", dtype={"hd": str, "jcd": str})
b = b[(b.hd >= min(CONF[0], DISC[0])) & (b.hd <= max(CONF[1], DISC[1]))]
b = b.rename(columns={"exhibition_time_results": "et", "national_win_rate": "wr", "motor_2ren_rate": "motor"})
b = b[b.lane.between(1, 6)]
key = ["hd", "jcd", "rno"]
races = b[key].drop_duplicates().sort_values(key).reset_index(drop=True)
races["i"] = np.arange(len(races))
b = b.merge(races, on=key)
R = len(races)
val, full, rank = {}, {}, {}
for f in FEATS:
    a = np.full((R, 6), np.nan)
    a[b.i.values, b.lane.values - 1] = pd.to_numeric(b[f], errors="coerce").values
    val[f] = a * FEATS[f]
    full[f] = ~np.isnan(val[f]).any(axis=1)
    v = np.where(np.isnan(val[f]), np.inf, val[f])
    rank[f] = (v[:, None, :] < v[:, :, None]).sum(axis=2) + 1

p = pd.read_csv(RAW / "payouts.csv", dtype={"hd": str, "jcd": str, "combination": str})
if not (p.ticket_type == "nirensho").any():  # 書き出しに2連単が無いので DB（同じ公式の成績から取り込んだもの）から読む
    import sqlite3
    db = sqlite3.connect(f"file:{Path(__file__).resolve().parents[2] / 'data' / 'boatrace.db'}?mode=ro", uri=True)
    p2 = pd.read_sql(f"select hd,jcd,rno,ticket_type,combination,payout from payouts where ticket_type='nirensho' "
                     f"and hd between '{min(CONF[0], DISC[0])}' and '{max(DISC[1], CONF[1])}'", db)
    p = pd.concat([p, p2], ignore_index=True)
p = p.merge(races, on=key)
def combos(tt, k):
    s = p[p.ticket_type == tt].drop_duplicates("i")
    c = np.full((R, k), -1)
    pay = np.zeros(R)
    c[s.i.values] = s.combination.str.split("-", expand=True).astype(int).values[:, :k]
    pay[s.i.values] = s.payout.values
    return c, pay
s3c, s3p = combos("sanrensho", 3)
s2c, s2p = combos("nirensho", 2)

hd = races.hd.values
month = races.hd.str[:6].values
inD = (hd >= DISC[0]) & (hd <= DISC[1])
inC = (hd >= CONF[0]) & (hd <= CONF[1])


def stats(mask, ret, per):
    m = mask & per
    n = int(m.sum())
    if n == 0:
        return dict(n=0, hits=0, roi=np.nan, roi_top3=np.nan, win_m=0, months=0)
    r = ret[m]
    tot = r.sum()
    top3 = np.sort(r)[-3:].sum()
    mdf = pd.DataFrame({"m": month[m], "r": r}).groupby("m").r.agg(["sum", "size"])
    return dict(n=n, hits=int((r > 0).sum()), roi=tot / (n * 100), roi_top3=(tot - top3) / (n * 100),
                win_m=int((mdf["sum"] > mdf["size"] * 100).sum()), months=len(mdf))


def topk(vals, H):
    v = np.where(np.isnan(vals), np.inf, vals.copy())
    v[:, H - 1] = np.inf
    return np.argsort(v + np.arange(6) * 1e-9, axis=1, kind="stable")[:, :2] + 1  # 艇番

ALL = np.ones(R, bool)
rows, keep = [], {}
for H in range(1, 5):
    heads = [("", ALL)]
    singles = []
    for f in FEATS:
        for lv, m in (("1位", rank[f][:, H - 1] == 1), ("2位以内", rank[f][:, H - 1] <= 2)):
            singles.append((f, f"{NAMES[f]}{lv}", full[f] & m))
    heads += [(n, m) for _, n, m in singles]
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
            for tt, ret, hcs in (("3連単", ret3, hc3), ("2連単", ret2, hc2)):
                for cn, cm in hcs:
                    m = base & cm
                    md = m & inD
                    n = int(md.sum())
                    s = ret[md].sum() if n else 0.0
                    name = f"{tt} {H}頭 相手={NAMES[g]}順 頭:{hn or 'なし'}{wn}{cn}"
                    rows.append((name, n, s / (n * 100) if n else np.nan))
                    if n >= 150 and s >= n * 100:
                        keep[name] = (m, ret)

allv = pd.DataFrame(rows, columns=["name", "d_n", "d_roi"])
allv.to_csv(OUT / ("2026-12-02-" + TAG + "-all.csv.gz"), index=False)
cand = []
for name, (m, ret) in keep.items():
    d = stats(m, ret, inD)
    if d["roi_top3"] >= 1.0 and d["win_m"] * 2 >= d["months"]:
        cand.append((d["roi_top3"], name))
cand.sort(reverse=True)
picked = []
for _, name in cand:
    m = keep[name][0] & inD
    if any((m & (keep[q][0] & inD)).sum() / max(1, (m | (keep[q][0] & inD)).sum()) > 0.5 for q in picked):
        continue
    picked.append(name)
    if len(picked) == 5:
        break

lines = ["# 分けて確かめる条件探し その2 の結果（2026-12-02）", "",
         "手順: notes/search/2026-12-02-split2-plan.md（実行前にコミット ac14f56）。コード: scripts/analysis/split_search2_20261202.py。",
         f"試した買い方: {len(rows)} 通り（計画の「約7万」は数え違いで、実際はこの数。中身は計画どおり）。全部の探す期間の成績は 2026-12-02-split2-all.csv.gz。",
         f"探す期間で 本数150以上・回収1.0以上: {len(keep)} 通り。さらに 上位3本抜き1.0以上・勝ち月半分以上: {len(cand)} 通り。", "",
         "| 候補 | 探す期間 本数 | 的中 | 回収 | 3本抜き | 勝ち月 | 確かめる期間 本数 | 的中 | 回収 | 3本抜き | 勝ち月 | 合格 |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
for name in picked:
    m, ret = keep[name]
    d, c = stats(m, ret, inD), stats(m, ret, inC)
    ok = c["n"] > 0 and c["roi"] > 1.0 and c["win_m"] * 2 >= c["months"]
    lines.append(f"| {name} | {d['n']} | {d['hits']} | {d['roi']:.3f} | {d['roi_top3']:.3f} | {d['win_m']}/{d['months']} | "
                 f"{c['n']} | {c['hits']} | {c['roi']:.3f} | {c['roi_top3']:.3f} | {c['win_m']}/{c['months']} | {'○' if ok else '×'} |")
(OUT / ("2026-12-02-" + TAG + "-result.md")).write_text("\n".join(lines) + "\n")
print("\n".join(lines))
