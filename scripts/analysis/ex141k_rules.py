"""10万通りその3（grid100k-c）で新しく残った7本。紙上ボード用（2026-12-06 から記録）。

条件の部品は scripts/analysis/grid100k_c.py の atoms()（a 一周1位 / b まわり足1位 / c 直線1位 / d 展示1位 / e 一周5位以下 /
f 展示5位以下 / g オリ展合計1位 / h A級 / i 勝率2位以内 / j 勝率5位以下 / k モーター1位 / l コース1着率1位、数字＝艇番）。
買い方は grid100k の TK（X・Y＝頭以外で全国勝率の上位2艇）。中身を変えたら別の名前で足す。
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "scripts/analysis"))

AT = "abcdefghijkl"
TK = ["tan", "n2t-all", "n2f-all", "s3t-all", "s3f-all", "n2t-X", "s3t-X-all", "s3t-XY", "wide-X"]
# 名前: (条件, 買い方, 説明)
RULES = {
    "ex141k-1-v1": ("c3&l3", "4:tan", "③直線1位・③のコース1着率1位 → 単勝4（1点）"),
    "ex141k-2-v1": ("k1&a5", "5:s3t-X-all", "①モーター2連率1位・⑤一周1位 → 3連単 5-X-全（4点）"),
    "ex141k-3-v1": ("e2&l3", "4:tan", "②一周5位以下・③のコース1着率1位 → 単勝4（1点）"),
    "ex141k-4-v1": ("j2&d5", "2:s3t-XY", "②全国勝率5位以下・⑤展示1位 → 3連単 2-X-Y・2-Y-X（2点）"),
    "ex141k-5-v1": ("l3&h4", "4:tan", "③のコース1着率1位・④A級 → 単勝4（1点）"),
    "ex141k-6-v1": ("k3&l3", "3:tan", "③モーター2連率1位・③のコース1着率1位 → 単勝3（1点）"),
    "ex141k-7-v1": ("g1&g2", "2:s3t-XY", "①②ともオリ展合計1位（同点） → 3連単 2-X-Y・2-Y-X（2点）"),
}
PTS = {"tan": 1, "n2t-all": 5, "n2f-all": 5, "s3t-all": 20, "s3f-all": 10, "n2t-X": 1, "s3t-X-all": 4, "s3t-XY": 2, "wide-X": 1}


def _ai(s):
    return (int(s[1:]) - 1) * 12 + AT.index(s[0])


def picks(f, t):
    """戻り値: cand, hd, jcd, rno, pts, pay, cb"""
    import grid100k_b as gb
    import grid100k_c as gc
    _, _, PM = gb.build(f, t)
    w, A = gc.atoms(f, t)
    rows = []
    for name, (cond, tk, _) in RULES.items():
        m = np.ones(len(w), bool)
        for a in cond.split("&"):
            m &= A[:, _ai(a)]
        h, k = tk.split(":")
        col = (int(h) - 1) * 9 + TK.index(k)
        x = w[m]
        rows.append(pd.DataFrame({"cand": name, "hd": x.hd.values, "jcd": x.jcd.values, "rno": x.rno.astype(int).values,
                                  "pts": PTS[k], "pay": PM[m, col].astype(int), "cb": x.cb_sanrensho.values}))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=["cand", "hd", "jcd", "rno", "pts", "pay", "cb"])


if __name__ == "__main__":
    f, t = (sys.argv[1], sys.argv[2]) if len(sys.argv) > 2 else ("20260101", "20261130")
    x = picks(f, t)
    x["b"] = x.pts * 100; x["m"] = x.hd.str[:6]
    g = x.groupby(["cand", "m"]).agg(n=("b", "size"), h=("pay", lambda s: int((s > 0).sum())), b=("b", "sum"), p=("pay", "sum"))
    g["r"] = (g.p / g.b).round(2)
    pd.set_option("display.max_rows", 500)
    print(g.to_string())
