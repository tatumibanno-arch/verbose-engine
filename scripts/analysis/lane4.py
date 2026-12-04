"""④頭（カドまくり）の100通り（notes/analysis/lane4-plan.md）を確定配当で採点する。

    python scripts/analysis/lane4.py notes/analysis/lane4-result.csv
"""
import sys
from pathlib import Path
import duckdb, numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "scripts/analysis"))
from blind_test import load      # noqa: E402
from b1in_oriten import oriten   # noqa: E402

P = ROOT / "data/parquet"
K = ["hd", "jcd", "rno"]
PRE = {"発見": ("20230101", "20241231"), "検証": ("20250101", "20251231"), "参考": ("20260101", "20261130")}
POST = {"発見": ("20250601", "20251231"), "検証": ("20260101", "20261130")}


def build(f, t, post):
    en, _ = load(f, t)
    c = duckdb.connect()
    mo = c.sql(f"""select hd, jcd, rno, lane, cast(json_extract(data,'$.motor_2ren_rate') as double) mo
      from '{P}/entries_*.parquet' where hd between '{f}' and '{t}'""").df()
    en = en.merge(mo, on=K + ["lane"], how="left")
    cols = ["grade", "nw", "mo"] + [f"{a}{k}" for a in "nws" for k in range(1, 7)]
    w = en.pivot_table(index=K, columns="lane", values=cols, aggfunc="first")
    w.columns = [f"{a}_{l}" for a, l in w.columns]
    w = w.reset_index()
    w = w[np.all([w.get(f"grade_{l}", pd.Series(np.nan, index=w.index)).notna() for l in range(1, 7)], axis=0)]
    py = c.sql(f"""select hd, jcd, rno, ticket_type tt, combination cb, payout from '{P}/payouts_*.parquet'
      where hd between '{f}' and '{t}' and ticket_type in ('tansho','nirensho','sanrensho','sanrenfuku')""").df()
    for tt in ["tansho", "nirensho", "sanrensho", "sanrenfuku"]:
        x = py[py.tt == tt].drop_duplicates(K, keep=False)[K + ["cb", "payout"]]
        w = w.merge(x.rename(columns={"cb": "cb_" + tt, "payout": "p_" + tt}), on=K, how="inner")
    if post:
        o = oriten(f, t)
        b = c.sql(f"""select hd, jcd, rno, lane, try_cast(exhibition_time as double) ex from '{P}/beforeinfo_*.parquet'
          where hd between '{f}' and '{t}'""").df()
        b["ex"] = b.ex.where(b.ex > 0); b["r_ex"] = b.groupby(K).ex.rank(method="min")
        be = b.pivot_table(index=K, columns="lane", values="r_ex", aggfunc="first")
        be.columns = [f"r_ex_{l}" for l in be.columns]
        w = w.merge(o, on=K).merge(be.reset_index(), on=K)
        need = [f"r_{a}_{l}" for a in ["lap", "mawari", "chokusen", "ex"] for l in range(1, 7)]
        w = w.dropna(subset=[x for x in need if x in w])
    return w.reset_index(drop=True)


def evaluate(w, keys):
    num = lambda c_: pd.to_numeric(w[c_], errors="coerce").values if c_ in w else np.full(len(w), np.nan)
    gr = lambda l: w[f"grade_{l}"].values
    nw = np.stack([num(f"nw_{l}") for l in range(1, 7)], 1)
    mo = np.stack([num(f"mo_{l}") for l in range(1, 7)], 1)
    with np.errstate(invalid="ignore"):
        d3 = (num("s4_4") <= .15) & (num("s2_2") >= .17) & (num("s3_3") >= .17)
        D = {"D1": np.isin(gr(4), ["A1", "A2"]) & np.isin(gr(1), ["B1", "B2"]),
             "D2": nw[:, 3] > nw[:, 0],
             "D3": d3,
             "D4": mo[:, 3] >= np.nanmax(mo, 1),
             "D5": nw[:, 3] >= np.nanmax(nw, 1),
             "D10": (num("n4_4") >= 5) & (num("w4_4") >= .20)}
        if "r_lap_4" in w:
            d6 = num("r_chokusen_4") == 1
            D.update({"D6": d6, "D7": (num("r_lap_4") == 1) & (num("r_chokusen_3") >= 4),
                      "D8": (num("r_ex_4") == 1) & (num("r_ex_1") >= 4), "D9": d3 & d6})
    D = {k: v for k, v in D.items() if k in keys}
    oth = nw.copy(); oth[:, 3] = -9
    order = np.argsort(-np.nan_to_num(oth, nan=-8), axis=1, kind="stable") + 1
    a, b = order[:, 0], order[:, 1]
    tw = w.cb_tansho.astype(str).values
    n1, n2 = w.cb_nirensho.str[0].values, w.cb_nirensho.str[2].values
    s = [w.cb_sanrensho.str[i].values for i in (0, 2, 4)]
    S = lambda x: np.array([str(v) for v in x])
    h4 = s[0] == "4"
    T = {"T1": (1, tw == "4", w.p_tansho), "T2": (5, n1 == "4", w.p_nirensho),
         "T3": (2, (n1 == "4") & np.isin(n2, ["1", "5"]), w.p_nirensho),
         "T4": (20, h4, w.p_sanrensho), "T5": (4, h4 & (s[1] == "5"), w.p_sanrensho),
         "T6": (4, h4 & (s[1] == "1"), w.p_sanrensho), "T7": (8, h4 & np.isin(s[1], ["5", "6"]), w.p_sanrensho),
         "T8": (6, h4 & np.isin(s[1], ["1", "5", "6"]) & np.isin(s[2], ["1", "5", "6"]), w.p_sanrensho),
         "T9": (2, h4 & (((s[1] == S(a)) & (s[2] == S(b))) | ((s[1] == S(b)) & (s[2] == S(a)))), w.p_sanrensho),
         "T10": (10, w.cb_sanrenfuku.astype(str).str.contains("4").values, w.p_sanrenfuku)}
    mon = w.hd.str[:6].values
    rows = []
    for dk, dm in D.items():
        dm = np.nan_to_num(dm.astype(float)).astype(bool); n = int(dm.sum())
        for tk, (pts, hit, pay) in T.items():
            p = np.where(hit & dm, pay.values, 0)
            if n == 0:
                rows.append((dk, tk, 0, 0, 0.0, 0, 0)); continue
            df = pd.DataFrame({"m": mon[dm], "p": p[dm]}).groupby("m").agg(n=("p", "size"), p=("p", "sum"))
            r = df.p / (df.n * pts * 100)
            rows.append((dk, tk, n, int((hit & dm).sum()), p.sum() / (n * pts * 100), int((r > 1).sum()), len(r)))
    return pd.DataFrame(rows, columns=["D", "T", "races", "hits", "roi", "win", "months"]).set_index(["D", "T"])


if __name__ == "__main__":
    pre = ["D1", "D2", "D3", "D4", "D5", "D10"]; post = ["D6", "D7", "D8", "D9"]
    A = [evaluate(build(f, t, False), pre) for f, t in PRE.values()]; print("pre done", flush=True)
    B = [evaluate(build(f, t, True), post) for f, t in POST.values()]; print("post done", flush=True)
    a = A[0].join(A[1], rsuffix="_v").join(A[2], rsuffix="_ref")
    a["cand"] = (a.roi > 1) & (a.roi_v > 1) & (a.races_v >= 50) & (a.win_v >= 7)
    b = B[0].join(B[1], rsuffix="_v")
    b["cand"] = (b.roi > 1) & (b.roi_v > 1) & (b.races_v >= 50) & (b.win_v >= 6)
    out = pd.concat([a, b]).sort_values("roi_v", ascending=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 200)
    print(out.round(3).to_string())
    out.round(3).to_csv(sys.argv[1] if len(sys.argv) > 1 else "/dev/null")
