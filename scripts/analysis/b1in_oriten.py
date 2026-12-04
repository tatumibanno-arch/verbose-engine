"""「B1でもイン実績が強い1号艇」×オリジナル展示の3連単100通り（notes/analysis/b1in-oriten-plan.md）を確定配当で採点する。

    python scripts/analysis/b1in_oriten.py notes/analysis/b1in-oriten-result.csv
"""
import sys
from pathlib import Path
import duckdb, numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "scripts/analysis"))
from b1in_grid import wide  # noqa: E402

P = ROOT / "data/parquet"
K = ["hd", "jcd", "rno"]
PER = {"発見2025-06〜12": ("20250601", "20251231"), "検証2026-01〜11": ("20260101", "20261129")}


def oriten(f, t):
    c = duckdb.connect()
    o = c.sql(f"""select hd, jcd, rno, lane, lap, mawari, chokusen from '{P}/oriten_*.parquet'
      where hd between '{f}' and '{t}' and status = 1""").df()
    for col in ["lap", "mawari", "chokusen"]:
        o[col] = pd.to_numeric(o[col], errors="coerce").where(lambda v: v > 0)
        o["r_" + col] = o.groupby(K)[col].rank(method="min")
    w = o.pivot_table(index=K, columns="lane", values=["r_lap", "r_mawari", "r_chokusen"], aggfunc="first")
    w.columns = [f"{a}_{l}" for a, l in w.columns]
    return w.reset_index()


def evaluate(w):
    g = lambda c: w[c] if c in w else pd.Series(np.nan, index=w.index)
    num = lambda c: pd.to_numeric(g(c), errors="coerce")
    base = np.ones(len(w), bool)
    for l in range(1, 7):
        base &= g(f"grade_{l}").notna().values
    base &= (g("grade_1") == "B1").values & (num("n1_1") >= 6).values & (num("w1_1") >= .55).values & (num("s1_1") <= .16).values
    for l in range(2, 7):
        base &= (g(f"grade_{l}") != "A1").values
    L1, M1, C1 = num("r_lap_1").values, num("r_mawari_1").values, num("r_chokusen_1").values
    L2 = num("r_lap_2").values
    tot = np.stack([num(f"r_lap_{l}").values + num(f"r_mawari_{l}").values + num(f"r_chokusen_{l}").values for l in range(1, 7)], axis=1)
    with np.errstate(invalid="ignore"):
        O = {
            "O0": base,
            "O1": base & (L1 == 1),
            "O2": base & (L1 <= 2),
            "O3": base & (M1 == 1),
            "O4": base & (M1 <= 2),
            "O5": base & (C1 <= 2),
            "O6": base & (L1 <= 3) & (M1 <= 3) & (C1 <= 3),
            "O7": base & (L2 >= 4),
            "O8": base & (L1 < L2),
            "O9": base & ~np.isnan(tot[:, 0]) & (tot[:, 0] <= np.nanmin(tot, axis=1)),
        }
    nwo = np.stack([num(f"nw_{l}").values for l in range(2, 7)], axis=1)
    order = np.argsort(-np.nan_to_num(nwo, nan=-9), axis=1) + 2
    X, Y, Z = order[:, 0], order[:, 1], order[:, 2]
    h = w.cb.str[0].astype(int).values; s = w.cb.str[2].astype(int).values; t = w.cb.str[4].astype(int).values
    one = h == 1; isin = np.isin
    T = {
        "T1": (4, one & (s == 2)), "T2": (4, one & (s == 3)), "T3": (8, one & isin(s, [2, 3])),
        "T4": (6, one & isin(s, [2, 3, 4]) & isin(t, [2, 3, 4])), "T5": (4, one & isin(s, [2, 3]) & isin(t, [2, 3, 4])),
        "T6": (20, one), "T7": (12, one & isin(s, [2, 3, 4, 5]) & isin(t, [2, 3, 4, 5])), "T8": (4, one & (s == X)),
        "T9": (2, one & (((s == X) & (t == Y)) | ((s == Y) & (t == X)))),
        "T10": (4, one & (((s == X) | (s == Y)) & ((t == X) | (t == Y) | (t == Z)))),
    }
    mon = w.hd.str[:6].values; pay = w.payout.values
    rows = []
    for ok, om in O.items():
        om = np.nan_to_num(om.astype(float)).astype(bool)
        for tk, (pts, hit) in T.items():
            n = int(om.sum())
            if n == 0:
                rows.append((ok, tk, 0, 0, 0.0, 0, 0)); continue
            p = np.where(hit & om, pay, 0)
            df = pd.DataFrame({"m": mon[om], "p": p[om]}).groupby("m").agg(n=("p", "size"), p=("p", "sum"))
            r = df.p / (df.n * pts * 100)
            rows.append((ok, tk, n, int((hit & om).sum()), p.sum() / (n * pts * 100), int((r > 1).sum()), len(r)))
    return pd.DataFrame(rows, columns=["O", "T", "races", "hits", "roi", "win", "months"])


if __name__ == "__main__":
    res = []
    for name, (f, t) in PER.items():
        w = wide(f, t).merge(oriten(f, t), on=K, how="inner")
        res.append(evaluate(w).set_index(["O", "T"])); print(name, "done", len(w), flush=True)
    out = res[0].join(res[1], rsuffix="_26")
    out["cand"] = (out.roi > 1) & (out.roi_26 > 1) & (out.races_26 >= 80) & (out.win_26 >= 6)
    out = out.sort_values("roi_26", ascending=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 200)
    print(out.round(3).to_string())
    out.round(3).to_csv(sys.argv[1] if len(sys.argv) > 1 else "/dev/null")
