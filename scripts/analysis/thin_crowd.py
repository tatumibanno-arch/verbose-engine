"""人の少ないところ 75通り（notes/analysis/thin-crowd-plan.md）を確定配当で採点する。

    python scripts/analysis/thin_crowd.py notes/analysis/thin-crowd-result.csv
"""
import sys
from pathlib import Path
import duckdb, numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
P = ROOT / "data/parquet"
K = ["hd", "jcd", "rno"]
PER = {"発見23-24": ("20230101", "20241231"), "検証2025": ("20250101", "20251231"), "参考2026": ("20260101", "20261129")}


def run(f, t):
    c = duckdb.connect()
    en = c.sql(f"""select hd, jcd, rno, lane, close_time ct, cast(json_extract(data,'$.national_win_rate') as double) nw
      from '{P}/entries_*.parquet' where hd between '{f}' and '{t}'""").df()
    py = c.sql(f"""select hd, jcd, rno, ticket_type tt, combination cb, payout from '{P}/payouts_*.parquet'
      where hd between '{f}' and '{t}' and ticket_type in ('tansho','nirensho','sanrensho')""").df()
    w = en.pivot_table(index=K, columns="lane", values="nw", aggfunc="first")
    w = w.dropna(subset=list(range(1, 7)))
    ct = en.groupby(K).ct.first()
    w = w.join(ct).reset_index()
    nw = w[[1, 2, 3, 4, 5, 6]].values.astype(float)
    order = np.argsort(-nw, axis=1, kind="stable") + 1
    w["top1"], w["top2"] = order[:, 0], order[:, 1]
    hhmm = w.ct.astype(str).str.replace(":", "").str[:4]
    hm = pd.to_numeric(hhmm, errors="coerce")
    w["tb"] = np.select([hm <= 1059, hm <= 1459, hm <= 1759, hm <= 2029, hm > 2029], list("ABCDE"), "?")
    r = w.rno.astype(int)
    w["rb"] = np.select([r <= 3, r <= 8], ["1-3R", "4-8R"], "9-12R")
    def first(tt):
        x = py[py.tt == tt].drop_duplicates(K, keep=False)[K + ["cb", "payout"]]
        return x.rename(columns={"cb": "cb_" + tt, "payout": "p_" + tt})
    for tt in ["tansho", "nirensho", "sanrensho"]:
        w = w.merge(first(tt), on=K, how="inner")
    tw = w.cb_tansho.astype(str)
    n1, n2 = w.cb_nirensho.str[0], w.cb_nirensho.str[2]
    s1, s2 = w.cb_sanrensho.str[0], w.cb_sanrensho.str[2]
    T = {"K1": (1, np.where(tw == "1", w.p_tansho, 0)),
         "K2": (5, np.where(n1 == "1", w.p_nirensho, 0)),
         "K3": (4, np.where((s1 == "1") & (s2 == "2"), w.p_sanrensho, 0)),
         "K4": (1, np.where(tw == w.top1.astype(str), w.p_tansho, 0)),
         "K5": (1, np.where((n1 == w.top1.astype(str)) & (n2 == w.top2.astype(str)), w.p_nirensho, 0))}
    rows = []
    mon = w.hd.str[:6]
    for (tb, rb), g in w.groupby(["tb", "rb"]):
        for k, (pts, pay) in T.items():
            p = pay[g.index]
            df = pd.DataFrame({"m": mon[g.index].values, "p": p}).groupby("m").agg(n=("p", "size"), p=("p", "sum"))
            rr = df.p / (df.n * pts * 100)
            rows.append((tb, rb, k, len(g), int((p > 0).sum()), p.sum() / (len(g) * pts * 100), int((rr > 1).sum()), len(rr)))
    return pd.DataFrame(rows, columns=["時間帯", "R", "K", "races", "hits", "roi", "win", "months"]).set_index(["時間帯", "R", "K"])


if __name__ == "__main__":
    res = [run(f, t) for f, t in PER.values()]
    out = res[0].join(res[1], rsuffix="_25").join(res[2], rsuffix="_26")
    out["cand"] = (out.roi > 1) & (out.roi_25 > 1) & (out.races_25 >= 200) & (out.win_25 >= 7)
    out = out.sort_values("roi_25", ascending=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 200)
    print(out.round(3).to_string())
    out.round(3).to_csv(sys.argv[1] if len(sys.argv) > 1 else "/dev/null")
