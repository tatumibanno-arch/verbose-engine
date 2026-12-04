"""10万通りその2で残った8本（notes/analysis/grid100k-b-plan.md）の買い目を出す。紙上ボード用。

    python scripts/analysis/ex100k_rules.py 20250601 20261130   # 月ごとの内訳を表示
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "scripts/analysis"))
from fixed_ticket import build  # noqa: E402

K = ["hd", "jcd", "rno"]
# 名前: (頭, 買い方, 条件の説明)。X・Y＝頭以外で全国勝率の上位2艇（同率は艇番の小さい方）
RULES = {
    "ex100k-1-v1": (3, "XY", "④展示タイム1位 かつ ⑤一周2位以内 → 3連単 3-X-Y・3-Y-X（2点）"),
    "ex100k-2-v1": (6, "XY", "②直線5位以下 かつ ⑥直線1位 → 3連単 6-X-Y・6-Y-X（2点）"),
    "ex100k-3-v1": (3, "n2X", "④まわり足1位 かつ ⑥展示タイム1位 → 2連単 3-X（1点）"),
    "ex100k-4-v1": (5, "XY", "②展示タイム5位以下 かつ ⑤一周1位 → 3連単 5-X-Y・5-Y-X（2点）"),
    "ex100k-5-v1": (5, "n2X", "②一周5位以下 かつ ⑤一周1位 → 2連単 5-X（1点）"),
    "ex100k-6-v1": (3, "XY", "②直線1位 かつ ③直線1位（同タイム） → 3連単 3-X-Y・3-Y-X（2点）"),
    "ex100k-7-v1": (3, "XY", "①直線5位以下 かつ ③まわり足1位 → 3連単 3-X-Y・3-Y-X（2点）"),
    "ex100k-8-v1": (5, "tan", "③展示タイム1位 かつ ⑤まわり足1位 → 単勝5（1点）"),
}


def picks(f, t):
    w = build(f, t, True)
    w = w[np.all([pd.to_numeric(w[f"nw_{l}"], errors="coerce").notna() for l in range(1, 7)], axis=0)].reset_index(drop=True)
    if not len(w):
        return pd.DataFrame(columns=["cand", "hd", "jcd", "rno", "pts", "pay", "cb"])
    r = lambda a, l: pd.to_numeric(w[f"r_{a}_{l}"], errors="coerce").values
    nw = np.stack([pd.to_numeric(w[f"nw_{l}"], errors="coerce").values for l in range(1, 7)], 1)
    cond = {"ex100k-1-v1": (r("ex", 4) == 1) & (r("lap", 5) <= 2),
            "ex100k-2-v1": (r("chokusen", 2) >= 5) & (r("chokusen", 6) == 1),
            "ex100k-3-v1": (r("mawari", 4) == 1) & (r("ex", 6) == 1),
            "ex100k-4-v1": (r("ex", 2) >= 5) & (r("lap", 5) == 1),
            "ex100k-5-v1": (r("lap", 2) >= 5) & (r("lap", 5) == 1),
            "ex100k-6-v1": (r("chokusen", 2) == 1) & (r("chokusen", 3) == 1),
            "ex100k-7-v1": (r("chokusen", 1) >= 5) & (r("mawari", 3) == 1),
            "ex100k-8-v1": (r("ex", 3) == 1) & (r("mawari", 5) == 1)}
    s = [w.cb_sanrensho.str[i].values for i in (0, 2, 4)]
    n = [w.cb_nirensho.str[i].values for i in (0, 2)]
    rows = []
    for name, (h, kind, _) in RULES.items():
        o = np.argsort(-np.where(np.arange(6) == h - 1, -99, nw), axis=1, kind="stable") + 1
        X, Y, H = o[:, 0].astype(str), o[:, 1].astype(str), str(h)
        if kind == "XY":
            pts, hit, pay = 2, (s[0] == H) & (((s[1] == X) & (s[2] == Y)) | ((s[1] == Y) & (s[2] == X))), w.p_sanrensho.values
        elif kind == "n2X":
            pts, hit, pay = 1, (n[0] == H) & (n[1] == X), w.p_nirensho.values
        else:
            pts, hit, pay = 1, w.cb_tansho.astype(str).values == H, w.p_tansho.values
        m = cond[name]
        for i in np.where(m)[0]:
            rows.append((name, w.hd[i], w.jcd[i], int(w.rno[i]), pts, int(pay[i]) if hit[i] else 0, w.cb_sanrensho[i]))
    return pd.DataFrame(rows, columns=["cand", "hd", "jcd", "rno", "pts", "pay", "cb"])


if __name__ == "__main__":
    x = picks(sys.argv[1], sys.argv[2])
    x["m"] = x.hd.str[:6]; x["b"] = x.pts * 100
    days = x.hd.nunique()
    L = []
    for cn, (h, k, desc) in RULES.items():
        y = x[x.cand == cn]
        mm = y.groupby("m").agg(n=("b", "size"), h=("pay", lambda v: int((v > 0).sum())), b=("b", "sum"), p=("pay", "sum"))
        L += [f"### {cn}  {desc}", f"計 {len(y)}レース（1日平均 {len(y) / days:.1f}）的中 {(y.pay > 0).sum()} 購入 {y.b.sum():,} 払戻 {y.pay.sum():,} 回収 {y.pay.sum() / y.b.sum():.2f} 勝ち月 {(mm.p > mm.b).sum()}/{len(mm)}", "",
              "| 月 | レース | 的中 | 購入 | 払戻 | 回収 |", "|---|---|---|---|---|---|"]
        L += [f"| {m} | {r.n} | {r.h} | {r.b:,} | {r.p:,} | {r.p / r.b:.2f} |" for m, r in mm.iterrows()]
        L.append("")
    mm = x.groupby("m").agg(n=("b", "size"), h=("pay", lambda v: int((v > 0).sum())), b=("b", "sum"), p=("pay", "sum"))
    L += [f"### 8本合計", f"計 {len(x)}レース（1日平均 {len(x) / days:.1f}）購入 {x.b.sum():,} 払戻 {x.pay.sum():,} 回収 {x.pay.sum() / x.b.sum():.2f} 勝ち月 {(mm.p > mm.b).sum()}/{len(mm)}", "",
          "| 月 | レース | 的中 | 購入 | 払戻 | 回収 |", "|---|---|---|---|---|---|"]
    L += [f"| {m} | {r.n} | {r.h} | {r.b:,} | {r.p:,} | {r.p / r.b:.2f} |" for m, r in mm.iterrows()]
    print("\n".join(L))
