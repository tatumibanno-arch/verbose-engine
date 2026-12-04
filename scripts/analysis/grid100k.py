"""10万通りの総当たり（notes/analysis/grid100k-plan.md）。偶然の目安（配当シャッフル）つき。

    python scripts/analysis/grid100k.py notes/analysis/grid100k-result.csv
"""
import sys
from itertools import combinations
from pathlib import Path
import duckdb, numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "scripts/analysis"))
from blind_test import load  # noqa: E402

P = ROOT / "data/parquet"
K = ["hd", "jcd", "rno"]
PER = {"d": ("20230101", "20241231"), "v": ("20250101", "20251231"), "h": ("20260101", "20261130")}
AT = list("abcdefghij")
PAIRS = [(i,) for i in range(60)] + list(combinations(range(60), 2))
TK = ["tan", "n2t-all", "n2f-all", "s3t-all", "s3f-all", "n2t-X", "s3t-X-all", "s3t-XY", "wide-X"]
PTS = np.array([1, 5, 5, 20, 10, 1, 4, 2, 1] * 6, float)


def build(f, t):
    en, _ = load(f, t)
    c = duckdb.connect()
    mo = c.sql(f"""select hd, jcd, rno, lane, cast(json_extract(data,'$.motor_2ren_rate') as double) mo
      from '{P}/entries_*.parquet' where hd between '{f}' and '{t}'""").df()
    en = en.merge(mo, on=K + ["lane"], how="left")
    cols = ["grade", "nw", "mo"] + [f"{a}{k}" for a in "nst" for k in range(1, 7)]
    w = en.pivot_table(index=K, columns="lane", values=cols, aggfunc="first")
    w.columns = [f"{a}_{l}" for a, l in w.columns]
    w = w.reset_index()
    w = w[np.all([w.get(f"grade_{l}", pd.Series(np.nan, index=w.index)).notna() for l in range(1, 7)], axis=0)]
    w = w[np.all([pd.to_numeric(w[f"nw_{l}"], errors="coerce").notna() for l in range(1, 7)], axis=0)].reset_index(drop=True)
    num = lambda c_: pd.to_numeric(w[c_], errors="coerce").values if c_ in w else np.full(len(w), np.nan)
    nw = np.stack([num(f"nw_{l}") for l in range(1, 7)], 1)
    mo = np.stack([num(f"mo_{l}") for l in range(1, 7)], 1)
    nwr = pd.DataFrame(-nw).rank(axis=1, method="min").values
    mor = pd.DataFrame(-mo).rank(axis=1, method="min").values
    A = []
    with np.errstate(invalid="ignore"):
        for l in range(1, 7):
            g = w[f"grade_{l}"].values; n = num(f"n{l}_{l}")
            A += [g == "A1", np.isin(g, ["A1", "A2"]), np.isin(g, ["B1", "B2"]),
                  nwr[:, l - 1] == 1, nwr[:, l - 1] <= 2, nwr[:, l - 1] >= 5,
                  mor[:, l - 1] <= 2, mor[:, l - 1] >= 5,
                  (num(f"s{l}_{l}") <= .15) & (n >= 5), (num(f"t{l}_{l}") >= .40) & (n >= 5)]
    A = np.nan_to_num(np.stack(A, 1).astype(float)).astype(bool)
    # 払戻行列
    py = c.sql(f"""select hd, jcd, rno, ticket_type tt, combination cb, payout from '{P}/payouts_*.parquet'
      where hd between '{f}' and '{t}' and ticket_type in ('tansho','nirensho','nirenfuku','sanrensho','sanrenfuku','wide')""").df()
    key = w[K].assign(i=np.arange(len(w)))
    py = py.merge(key, on=K)
    N = len(w); PM = np.zeros((N, 54))
    oth = lambda h: np.argsort(-np.where(np.arange(6) == h - 1, -99, np.nan_to_num(nw, nan=-50)), axis=1, kind="stable") + 1
    parts = py.cb.str.split("-")
    p0 = parts.str[0].values; p1 = parts.str[1].values; p2 = parts.str[2].values
    ii = py.i.values; pay = py.payout.values.astype(float); tt = py.tt.values
    for h in range(1, 7):
        H = str(h); o = oth(h); X = o[:, 0].astype(str)[ii]; Y = o[:, 1].astype(str)[ii]
        inn = lambda: (p0 == H) | (p1 == H) | (p2 == H)
        hits = [(tt == "tansho") & (p0 == H),
                (tt == "nirensho") & (p0 == H),
                (tt == "nirenfuku") & ((p0 == H) | (p1 == H)),
                (tt == "sanrensho") & (p0 == H),
                (tt == "sanrenfuku") & inn(),
                (tt == "nirensho") & (p0 == H) & (p1 == X),
                (tt == "sanrensho") & (p0 == H) & (p1 == X),
                (tt == "sanrensho") & (p0 == H) & (((p1 == X) & (p2 == Y)) | ((p1 == Y) & (p2 == X))),
                (tt == "wide") & (((p0 == H) & (p1 == X)) | ((p0 == X) & (p1 == H)))]
        for k, m in enumerate(hits):
            np.add.at(PM[:, (h - 1) * 9 + k], ii[m], pay[m])
    return w.hd.str[:6].values, A, PM


def masks(A):
    return np.concatenate([A] + [A[:, i:i + 1] & A[:, i + 1:] for i in range(59)], axis=1).astype(np.float32)


def score(mon, A, PM, rng=None):
    PM = PM.copy()
    if rng is not None:
        for m in np.unique(mon):
            ix = np.where(mon == m)[0]; PM[ix] = PM[rng.permutation(ix)]
    S = np.zeros((len(PAIRS), 54)); Nn = np.zeros(len(PAIRS)); W = np.zeros((len(PAIRS), 54))
    for m in np.unique(mon):
        ix = mon == m
        C = masks(A[ix]); s = C.T @ PM[ix].astype(np.float32); n = C.sum(0)
        S += s; Nn += n
        W += (n[:, None] > 0) & (s > n[:, None] * PTS[None, :] * 100)
    roi = S / np.maximum(Nn[:, None] * PTS[None, :] * 100, 1)
    return roi, Nn, W


def judge(R):
    (rd, nd, wd), (rv, nv, wv), (rh, nh, wh) = R
    ok = (rd > 1) & (rv > 1) & (nv[:, None] >= 100) & (wv >= 7)
    rest = ok & (rh > 1) & (wh >= 6)
    return ok, rest


if __name__ == "__main__":
    data = {k: build(*v) for k, v in PER.items()}; print("built", {k: len(v[0]) for k, v in data.items()}, flush=True)
    R = [score(*data[k]) for k in "dvh"]
    ok, rest = judge(R)
    print("本物: 通過", int(ok.sum()), "残り", int(rest.sum()), flush=True)
    for s in range(3):
        rng = np.random.default_rng(s)
        Rn = [score(*data[k], rng=rng) for k in "dvh"]
        okn, restn = judge(Rn)
        print(f"シャッフル{s}: 通過", int(okn.sum()), "残り", int(restn.sum()), flush=True)
    name = lambda p: "&".join(f"{AT[i % 10]}{i // 10 + 1}" for i in p)
    ci, ki = np.where(ok)
    rows = [(name(PAIRS[c]), f"{k // 9 + 1}:{TK[k % 9]}", R[0][1][c], R[0][0][c, k], R[0][2][c, k], R[1][1][c], R[1][0][c, k], R[1][2][c, k],
             R[2][1][c], R[2][0][c, k], R[2][2][c, k], bool(rest[c, k])) for c, k in zip(ci, ki)]
    out = pd.DataFrame(rows, columns=["条件", "買い方", "n_d", "roi_d", "win_d", "n_v", "roi_v", "win_v", "n_h", "roi_h", "win_h", "残り"])
    out = out.sort_values(["残り", "roi_v"], ascending=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 300)
    print(out.round(3).head(80).to_string())
    out.round(3).to_csv(sys.argv[1] if len(sys.argv) > 1 else "/dev/null", index=False)
