"""分けて確かめる条件探し（手順は notes/search/2026-12-02-split-plan.md で実行前に固定）。

使い方: python -I scripts/analysis/split_search_20261202.py <rawexport のフォルダ>
出力: notes/search/2026-12-02-split-all.csv（全バリアントの探す期間の成績）
      notes/search/2026-12-02-split-result.md（候補と確かめる期間の成績）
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
TAG = "split" + ("-rev" if REV else "") + (("-" + PTAG) if PTAG else "")
FEATS = {"lap": 1, "mawari": 1, "chokusen": 1, "et": 1, "wr": -1, "motor": -1}  # 1=小さいほど良い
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

val = {}
for f in FEATS:
    a = np.full((R, 6), np.nan)
    a[b.i.values, b.lane.values - 1] = pd.to_numeric(b[f], errors="coerce").values
    val[f] = a * FEATS[f]  # 小さいほど良いにそろえる
full = {f: ~np.isnan(val[f]).any(axis=1) for f in FEATS}
rank = {}
for f in FEATS:
    v = np.where(np.isnan(val[f]), np.inf, val[f])
    rank[f] = (v[:, None, :] < v[:, :, None]).sum(axis=2) + 1  # min 方式の順位

p = pd.read_csv(RAW / "payouts.csv", dtype={"hd": str, "jcd": str, "combination": str})
p = p.merge(races, on=key)
tan = np.zeros((R, 6))
t = p[p.ticket_type == "tansho"].copy()
t["l"] = pd.to_numeric(t.combination, errors="coerce")
t = t.dropna(subset=["l"])
t = t[t.l.between(1, 6)]
np.maximum.at(tan, (t.i.values, t.l.astype(int).values - 1), t.payout.values)
s3 = p[p.ticket_type == "sanrensho"].drop_duplicates("i")
s3c = np.full((R, 3), -1)
s3p = np.zeros(R)
cc = s3.combination.str.split("-", expand=True).astype(int).values
s3c[s3.i.values] = cc
s3p[s3.i.values] = s3.payout.values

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
    wm = int((mdf["sum"] > mdf["size"] * 100).sum())
    return dict(n=n, hits=int((r > 0).sum()), roi=tot / (n * 100), roi_top3=(tot - top3) / (n * 100),
                win_m=wm, months=len(mdf))


variants = []  # (名前, mask, ret)
lanes = np.arange(6)
# F1 単勝1点
for L in range(1, 7):
    for fa in FEATS:
        for k in (1, 2):
            base = full[fa] & (rank[fa][:, L - 1] <= k)
            opts = [("", base)]
            for fb in FEATS:
                if fb == fa:
                    continue
                opts.append((f"・{NAMES[fb]}{2}位以内", base & full[fb] & (rank[fb][:, L - 1] <= 2)))
                opts.append((f"・{NAMES[fb]}4位以下", base & full[fb] & (rank[fb][:, L - 1] >= 4)))
            for tag, m in opts:
                variants.append((f"F1 単勝{L} {NAMES[fa]}{k}位以内{tag}", m, tan[:, L - 1]))

# F2 3連単1点 1-a-b（a,b は②〜⑥の材料gの上位2艇を g の順に）
for g in FEATS:
    v = np.where(np.isnan(val[g][:, 1:]), np.inf, val[g][:, 1:])
    order = np.argsort(v + lanes[1:] * 1e-9, axis=1, kind="stable")  # 同値は艇番の小さい方
    a = order[:, 0] + 2
    bb = order[:, 1] + 2
    hit = (s3c[:, 0] == 1) & (s3c[:, 1] == a) & (s3c[:, 2] == bb)
    ret = np.where(hit, s3p, 0.0)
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
        same = np.sort(oh[:, :2], axis=1) == np.sort(order[:, :2], axis=1)
        hconds.append((f"・2艇が{NAMES[h]}でも上位2", full[h] & same.all(axis=1)))
    for (tc, mc), (th, mh) in itertools.product(conds, hconds):
        variants.append((f"F2 3連単1-a-b a,b={NAMES[g]}上位2{tc}{th}", full[g] & mc & mh, ret))

rows = []
for name, m, ret in variants:
    d = stats(m, ret, inD)
    rows.append(dict(name=name, **{f"d_{k}": v for k, v in d.items()}))
allv = pd.DataFrame(rows)
allv.to_csv(OUT / ("2026-12-02-" + TAG + "-all.csv"), index=False)

ok = allv[(allv.d_n >= 150) & (allv.d_roi >= 1.0) & (allv.d_roi_top3 >= 1.0) & (allv.d_win_m * 2 >= allv.d_months)]
ok = ok.sort_values("d_roi_top3", ascending=False)
masks = {name: m for name, m, _ in variants}
rets = {name: r for name, _, r in variants}
picked = []
for name in ok.name:
    m = masks[name] & inD
    if any((m & (masks[q] & inD)).sum() / max(1, (m | (masks[q] & inD)).sum()) > 0.5 for q in picked):
        continue
    picked.append(name)
    if len(picked) == 5:
        break

lines = ["# 分けて確かめる条件探しの結果（2026-12-02）", "",
         f"手順: notes/search/2026-12-02-split-plan.md（実行前にコミット c70a98d）。コード: scripts/analysis/split_search_20261202.py。",
         f"試した買い方: {len(variants)} 通り（全部の探す期間の成績は 2026-12-02-split-all.csv）。",
         f"探す期間の条件（本数150以上・回収1.0以上・上位3本抜き1.0以上・勝ち月半分以上）を満たした数: {len(ok)}", "",
         "| 候補 | 探す期間 本数 | 的中 | 回収 | 3本抜き | 勝ち月 | 確かめる期間 本数 | 的中 | 回収 | 3本抜き | 勝ち月 | 合格 |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
for name in picked:
    d = stats(masks[name], rets[name], inD)
    c = stats(masks[name], rets[name], inC)
    passed = c["n"] > 0 and c["roi"] > 1.0 and c["win_m"] * 2 >= c["months"]
    lines.append(f"| {name} | {d['n']} | {d['hits']} | {d['roi']:.3f} | {d['roi_top3']:.3f} | {d['win_m']}/{d['months']} | "
                 f"{c['n']} | {c['hits']} | {c['roi']:.3f} | {c['roi_top3']:.3f} | {c['win_m']}/{c['months']} | {'○' if passed else '×'} |")
(OUT / ("2026-12-02-" + TAG + "-result.md")).write_text("\n".join(lines) + "\n")
print("\n".join(lines))
print("races", R, "disc", int(inD.sum()), "conf", int(inC.sum()))
