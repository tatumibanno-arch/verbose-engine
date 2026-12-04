"""買い目を先に固定する83通り（notes/analysis/fixed-ticket-plan.md）を確定配当で採点する。

    python scripts/analysis/fixed_ticket.py notes/analysis/fixed-ticket-result.csv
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
TT = ["tansho", "nirensho", "nirenfuku", "sanrensho", "sanrenfuku"]


def build(f, t, post):
    en, _ = load(f, t)
    c = duckdb.connect()
    mo = c.sql(f"""select hd, jcd, rno, lane, cast(json_extract(data,'$.motor_2ren_rate') as double) mo
      from '{P}/entries_*.parquet' where hd between '{f}' and '{t}'""").df()
    en = en.merge(mo, on=K + ["lane"], how="left")
    cols = ["grade", "nw", "mo"] + [f"{a}{k}" for a in "nwts" for k in range(1, 7)]
    w = en.pivot_table(index=K, columns="lane", values=cols, aggfunc="first")
    w.columns = [f"{a}_{l}" for a, l in w.columns]
    w = w.reset_index()
    w = w[np.all([w.get(f"grade_{l}", pd.Series(np.nan, index=w.index)).notna() for l in range(1, 7)], axis=0)]
    py = c.sql(f"""select hd, jcd, rno, ticket_type tt, combination cb, payout from '{P}/payouts_*.parquet'
      where hd between '{f}' and '{t}' and ticket_type in ({",".join(repr(x) for x in TT)})""").df()
    for tt in TT:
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


def conds(w, post):
    """戻り値: {(群, 条件): mask}"""
    num = lambda c_: pd.to_numeric(w[c_], errors="coerce").values if c_ in w else np.full(len(w), np.nan)
    gr = lambda l: w[f"grade_{l}"].values
    nw = np.stack([num(f"nw_{l}") for l in range(1, 7)], 1)
    mo = np.stack([num(f"mo_{l}") for l in range(1, 7)], 1)
    mor = pd.DataFrame(-mo).rank(axis=1, method="min").values
    C = {}
    with np.errstate(invalid="ignore"):
        d3 = (num("s4_4") <= .15) & (num("s2_2") >= .17) & (num("s3_3") >= .17)
        if not post:
            C.update({("A", "D1"): np.isin(gr(4), ["A1", "A2"]) & np.isin(gr(1), ["B1", "B2"]),
                      ("A", "D2"): nw[:, 3] > nw[:, 0], ("A", "D3"): d3,
                      ("A", "D4"): mo[:, 3] >= np.nanmax(mo, 1), ("A", "D5"): nw[:, 3] >= np.nanmax(nw, 1),
                      ("A", "D10"): (num("n4_4") >= 5) & (num("w4_4") >= .20)})
        else:
            d6 = num("r_chokusen_4") == 1
            C.update({("A", "D6"): d6, ("A", "D7"): (num("r_lap_4") == 1) & (num("r_chokusen_3") >= 4),
                      ("A", "D8"): (num("r_ex_4") == 1) & (num("r_ex_1") >= 4), ("A", "D9"): d3 & d6})
        for g, X, Y, W in [("B4", 4, 5, 3), ("B3", 3, 4, 2)]:
            e1 = (num(f"s{X}_{X}") <= .15) & (num(f"n{X}_{X}") >= 5)
            if not post:
                C[(g, "E1")] = e1; C[(g, "E2")] = nw[:, X - 1] > nw[:, 0]
                C[(g, "E3")] = e1 & (nw[:, Y - 1] >= 5.0); C[(g, "E4")] = e1 & (num(f"s{W}_{W}") >= .17)
            else:
                C[(g, "E5")] = num(f"r_chokusen_{X}") == 1
                C[(g, "E6")] = (num(f"r_ex_{X}") == 1) & (num(f"r_ex_{Y}") <= 3)
        if not post:
            C[("C", "F1")] = np.isin(gr(1), ["B1", "B2"]) & np.isin(gr(2), ["A1", "A2"])
            C[("C", "F2")] = (num("n2_2") >= 5) & (num("t2_2") >= .40)
            C[("C", "F3")] = num("s1_1") >= .18
            C[("C", "F4")] = (mor[:, 0] >= 5) & (mor[:, 1] <= 2)
        else:
            C[("C", "F5")] = (num("r_mawari_2") == 1) & (num("r_mawari_1") >= 3)
    return {k: np.nan_to_num(v.astype(float)).astype(bool) for k, v in C.items()}


def tickets(w):
    s = [w.cb_sanrensho.str[i].values for i in (0, 2, 4)]
    n = [w.cb_nirensho.str[i].values for i in (0, 2)]
    tw = w.cb_tansho.astype(str).values
    nf = w.cb_nirenfuku.astype(str).values; sf = w.cb_sanrenfuku.astype(str).values
    o4 = ["2", "3", "5", "6"]
    T = {"A": {"A-T1": (12, (s[0] == "1") & np.isin(s[1], o4) & np.isin(s[2], o4), w.p_sanrensho),
               "A-T2": (4, (n[0] == "1") & np.isin(n[1], o4), w.p_nirensho)},
         "C": {"C-T1": (4, (s[0] == "2") & (s[1] == "1"), w.p_sanrensho),
               "C-T2": (1, nf == "1-2", w.p_nirenfuku),
               "C-T3": (1, sf == "1-2-3", w.p_sanrenfuku)}}
    for g, X, Y in [("B4", "4", "5"), ("B3", "3", "4")]:
        T[g] = {"T1": (1, tw == Y, w.p_tansho), "T2": (1, (n[0] == Y) & (n[1] == X), w.p_nirensho),
                "T3": (4, (s[0] == Y) & (s[1] == X), w.p_sanrensho), "T4": (20, s[0] == Y, w.p_sanrensho)}
    return T


def evaluate(w, post):
    C = conds(w, post); T = tickets(w); mon = w.hd.str[:6].values
    rows = []
    for (g, ck), m in C.items():
        n = int(m.sum())
        for tk, (pts, hit, pay) in T[g].items():
            p = np.where(hit & m, pay.values, 0)
            if n == 0:
                rows.append((g, ck, tk, 0, 0, 0.0, 0, 0)); continue
            df = pd.DataFrame({"m": mon[m], "p": p[m]}).groupby("m").agg(n=("p", "size"), p=("p", "sum"))
            r = df.p / (df.n * pts * 100)
            rows.append((g, ck, tk, n, int((hit & m).sum()), p.sum() / (n * pts * 100), int((r > 1).sum()), len(r)))
    return pd.DataFrame(rows, columns=["群", "条件", "買い方", "races", "hits", "roi", "win", "months"]).set_index(["群", "条件", "買い方"])


if __name__ == "__main__":
    A = [evaluate(build(f, t, False), False) for f, t in PRE.values()]; print("pre done", flush=True)
    B = [evaluate(build(f, t, True), True) for f, t in POST.values()]; print("post done", flush=True)
    a = A[0].join(A[1], rsuffix="_v").join(A[2], rsuffix="_ref")
    a["cand"] = (a.roi > 1) & (a.roi_v > 1) & (a.races_v >= 50) & (a.win_v >= 7)
    b = B[0].join(B[1], rsuffix="_v")
    b["cand"] = (b.roi > 1) & (b.roi_v > 1) & (b.races_v >= 50) & (b.win_v >= 6)
    out = pd.concat([a, b]).sort_values("roi_v", ascending=False)
    print("通り数", len(out))
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 200)
    print(out.drop(columns=["hits", "hits_v", "hits_ref"]).round(3).to_string())
    out.round(3).to_csv(sys.argv[1] if len(sys.argv) > 1 else "/dev/null")
