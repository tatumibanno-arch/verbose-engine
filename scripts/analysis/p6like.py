"""p6 のような組み合わせ100通り（notes/analysis/p6like-plan.md）を確定配当で採点する。

    python scripts/analysis/p6like.py notes/analysis/p6like-result.csv
"""
import sys
from pathlib import Path
import duckdb, numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "scripts/analysis"))
from b1in_oriten import oriten  # noqa: E402

P = ROOT / "data/parquet"
K = ["hd", "jcd", "rno"]
PER = {"発見2025-06〜12": ("20250601", "20251231"), "検証2026-01〜11": ("20260101", "20261130")}


def load(f, t):
    c = duckdb.connect()
    o = oriten(f, t)
    b = c.sql(f"""select hd, jcd, rno, lane, try_cast(exhibition_time as double) ex from '{P}/beforeinfo_*.parquet'
      where hd between '{f}' and '{t}'""").df()
    b["ex"] = b.ex.where(b.ex > 0)
    b["r_ex"] = b.groupby(K).ex.rank(method="min")
    be = b.pivot_table(index=K, columns="lane", values="r_ex", aggfunc="first")
    be.columns = [f"r_ex_{l}" for l in be.columns]
    s3 = c.sql(f"""select hd, jcd, rno, combination cb, payout from '{P}/payouts_*.parquet'
      where ticket_type='sanrensho' and hd between '{f}' and '{t}'""").df().drop_duplicates(K, keep=False)
    w = o.merge(be.reset_index(), on=K).merge(s3, on=K)
    need = [f"r_{a}_{l}" for a in ["lap", "mawari", "chokusen", "ex"] for l in range(1, 7)]
    return w.dropna(subset=[c_ for c_ in need if c_ in w]).reset_index(drop=True)


def evaluate(w):
    R = {a: np.stack([w[f"r_{a}_{l}"].values for l in range(1, 7)], 1) for a in ["lap", "mawari", "chokusen", "ex"]}
    h = w.cb.str[0].astype(int).values; s = w.cb.str[2].astype(int).values; t = w.cb.str[4].astype(int).values
    mon = w.hd.str[:6].values; pay = w.payout.values
    rows = []
    for H in range(2, 7):
        i = H - 1
        HC = {"HC1": (R["mawari"][:, i] == 1) & (R["ex"][:, i] <= 2),
              "HC2": (R["lap"][:, i] == 1) & (R["chokusen"][:, i] <= 2),
              "HC3": (R["lap"][:, i] <= 2) & (R["mawari"][:, i] <= 2) & (R["chokusen"][:, i] <= 2),
              "HC4": (R["mawari"][:, i] == 1) & (R["mawari"][:, 0] >= 4)}
        lap = R["lap"].copy(); lap[:, i] = 99
        order = np.argsort(lap * 10 + np.arange(1, 7), axis=1) + 1
        a, b = order[:, 0], order[:, 1]
        hh = h == H
        PT = {"P1": (1, hh & (s == a) & (t == b)),
              "P2": (2, hh & (((s == a) & (t == b)) | ((s == b) & (t == a)))),
              "P3": (4, hh & (s == 1)),
              "P4": (20, hh),
              "P5": (4, hh & (s == a))}
        for hk, hm in HC.items():
            n = int(hm.sum())
            for pk, (pts, hit) in PT.items():
                if n == 0:
                    rows.append((H, hk, pk, 0, 0, 0.0, 0, 0)); continue
                p = np.where(hit & hm, pay, 0)
                df = pd.DataFrame({"m": mon[hm], "p": p[hm]}).groupby("m").agg(n=("p", "size"), p=("p", "sum"))
                r = df.p / (df.n * pts * 100)
                rows.append((H, hk, pk, n, int((hit & hm).sum()), p.sum() / (n * pts * 100), int((r > 1).sum()), len(r)))
    return pd.DataFrame(rows, columns=["H", "HC", "P", "races", "hits", "roi", "win", "months"]).set_index(["H", "HC", "P"])


if __name__ == "__main__":
    res = []
    for name, (f, t) in PER.items():
        w = load(f, t); res.append(evaluate(w)); print(name, len(w), "races", flush=True)
    out = res[0].join(res[1], rsuffix="_26")
    out["cand"] = (out.roi > 1) & (out.roi_26 > 1) & (out.races_26 >= 50) & (out.win_26 >= 6)
    out = out.sort_values("roi_26", ascending=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 200)
    print(out.round(3).to_string())
    out.round(3).to_csv(sys.argv[1] if len(sys.argv) > 1 else "/dev/null")
