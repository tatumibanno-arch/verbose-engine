"""「B1でもイン実績が強い1号艇」の3連単100通り（notes/analysis/b1in-grid-plan.md）を確定配当で採点する。

    python scripts/analysis/b1in_grid.py
"""
import sys
from pathlib import Path
import duckdb, numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "scripts/analysis"))
from blind_test import load  # noqa: E402

P = ROOT / "data/parquet"
K = ["hd", "jcd", "rno"]
PER = {"発見23-24": ("20230101", "20241231"), "検証2025": ("20250101", "20251231"), "参考2026": ("20260101", "20261129")}


def wide(f, t):
    en, py = load(f, t)
    c = duckdb.connect()
    mo = c.sql(f"""select hd, jcd, rno, lane, cast(json_extract(data,'$.motor_2ren_rate') as double) mo
      from '{P}/entries_*.parquet' where hd between '{f}' and '{t}'""").df()
    en = en.merge(mo, on=K + ["lane"], how="left")
    cols = ["grade", "nw", "lw", "mo", "n1", "w1", "s1", "n2", "s2"]
    w = en.pivot_table(index=K, columns="lane", values=cols, aggfunc="first")
    w.columns = [f"{a}_{l}" for a, l in w.columns]
    w = w.reset_index()
    s3 = py[py.tt == "sanrensho"].drop_duplicates(K, keep=False)[K + ["cb", "payout"]]
    return w.merge(s3, on=K, how="inner")


def evaluate(w):
    g = lambda c: w[c] if c in w else pd.Series(np.nan, index=w.index)
    num = lambda c: pd.to_numeric(g(c), errors="coerce")
    ok6 = np.ones(len(w), bool)
    for l in range(1, 7):
        ok6 &= g(f"grade_{l}").notna().values
    base = ok6 & (g("grade_1") == "B1").values & (num("n1_1") >= 6).values & (num("w1_1") >= .55).values & (num("s1_1") <= .16).values
    for l in range(2, 7):
        base &= (g(f"grade_{l}") != "A1").values
    nwo = np.stack([num(f"nw_{l}").values for l in range(2, 7)], axis=1)
    F = {
        "F0": base,
        "F1": base & (num("mo_1") >= 35).values,
        "F2": base & (num("lw_1") >= num("nw_1")).values,
        "F3": base & (np.nanmax(nwo, axis=1) < 6.00),
        "F4": base & (num("s1_1") <= .14).values,
        "F5": base & (num("w1_1") >= .65).values,
        "F6": base & ((num("s2_2") >= .17) | (num("n2_2").fillna(0) <= 2)).values,
        "F7": base & (num("nw_1") >= 5.00).values,
        "F8": base & (w.rno.astype(int) <= 6).values,
        "F9": base & (sum((g(f"grade_{l}") == "A2").astype(int) for l in range(2, 7)) <= 1).values,
    }
    order = np.argsort(-np.nan_to_num(nwo, nan=-9), axis=1) + 2  # ②〜⑥を全国勝率の高い順
    X, Y, Z = order[:, 0], order[:, 1], order[:, 2]
    h = w.cb.str[0].astype(int).values; s = w.cb.str[2].astype(int).values; t = w.cb.str[4].astype(int).values
    one = h == 1
    isin = lambda a, sset: np.isin(a, sset)
    T = {
        "T1": (4, one & (s == 2)),
        "T2": (4, one & (s == 3)),
        "T3": (8, one & isin(s, [2, 3])),
        "T4": (6, one & isin(s, [2, 3, 4]) & isin(t, [2, 3, 4])),
        "T5": (4, one & isin(s, [2, 3]) & isin(t, [2, 3, 4])),
        "T6": (20, one),
        "T7": (12, one & isin(s, [2, 3, 4, 5]) & isin(t, [2, 3, 4, 5])),
        "T8": (4, one & (s == X)),
        "T9": (2, one & (((s == X) & (t == Y)) | ((s == Y) & (t == X)))),
        "T10": (4, one & (((s == X) | (s == Y)) & ((t == X) | (t == Y) | (t == Z)))),
    }
    mon = w.hd.str[:6].values; pay = w.payout.values
    rows = []
    for fk, fm in F.items():
        fm = np.nan_to_num(fm.astype(float)).astype(bool)
        for tk, (pts, hit) in T.items():
            n = int(fm.sum())
            if n == 0:
                rows.append((fk, tk, 0, 0, 0.0, 0, 0)); continue
            p = np.where(hit & fm, pay, 0)
            df = pd.DataFrame({"m": mon[fm], "p": p[fm]}).groupby("m").agg(n=("p", "size"), p=("p", "sum"))
            r = df.p / (df.n * pts * 100)
            rows.append((fk, tk, n, int((hit & fm).sum()), p.sum() / (n * pts * 100), int((r > 1).sum()), len(r)))
    return pd.DataFrame(rows, columns=["F", "T", "races", "hits", "roi", "win", "months"])


if __name__ == "__main__":
    res = {}
    for name, (f, t) in PER.items():
        res[name] = evaluate(wide(f, t)).set_index(["F", "T"])
        print(name, "done", flush=True)
    a, b, c = res["発見23-24"], res["検証2025"], res["参考2026"]
    out = a.join(b, rsuffix="_25").join(c, rsuffix="_26")
    out["cand"] = (out.roi > 1) & (out.roi_25 > 1) & (out.races_25 >= 100) & (out.win_25 >= 7)
    out = out.sort_values("roi_25", ascending=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 200)
    print(out.round(3).to_string())
    out.round(3).to_csv(sys.argv[1] if len(sys.argv) > 1 else "/dev/null")
