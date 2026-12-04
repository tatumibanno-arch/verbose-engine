"""10万通りの総当たり その2（notes/analysis/grid100k-b-plan.md）。オリジナル展示・展示タイムの部品。

    python scripts/analysis/grid100k_b.py notes/analysis/grid100k-b-result.csv
"""
import sys
from pathlib import Path
import duckdb, numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "scripts/analysis"))
from fixed_ticket import build as fbuild   # noqa: E402
from grid100k import score, PAIRS, TK      # noqa: E402

P = ROOT / "data/parquet"
K = ["hd", "jcd", "rno"]
PER = {"d": ("20250601", "20251231"), "v": ("20260101", "20260630"), "h": ("20260701", "20261130")}
AT = list("abcdefghij")


def build(f, t):
    w = fbuild(f, t, True)
    w = w[np.all([pd.to_numeric(w[f"nw_{l}"], errors="coerce").notna() for l in range(1, 7)], axis=0)].reset_index(drop=True)
    num = lambda c_: pd.to_numeric(w[c_], errors="coerce").values
    nw = np.stack([num(f"nw_{l}") for l in range(1, 7)], 1)
    nwr = pd.DataFrame(-nw).rank(axis=1, method="min").values
    A = []
    for l in range(1, 7):
        L, M, C, E = (num(f"r_{a}_{l}") for a in ["lap", "mawari", "chokusen", "ex"])
        A += [L == 1, L <= 2, L >= 5, M == 1, M >= 5, C == 1, C >= 5, E == 1, E >= 5, nwr[:, l - 1] <= 2]
    A = np.stack(A, 1).astype(bool)
    c = duckdb.connect()
    py = c.sql(f"""select hd, jcd, rno, ticket_type tt, combination cb, payout from '{P}/payouts_*.parquet'
      where hd between '{f}' and '{t}' and ticket_type in ('tansho','nirensho','nirenfuku','sanrensho','sanrenfuku','wide')""").df()
    py = py.merge(w[K].assign(i=np.arange(len(w))), on=K)
    N = len(w); PM = np.zeros((N, 54))
    parts = py.cb.str.split("-")
    p0 = parts.str[0].values; p1 = parts.str[1].values; p2 = parts.str[2].values
    ii = py.i.values; pay = py.payout.values.astype(float); tt = py.tt.values
    for h in range(1, 7):
        H = str(h)
        o = np.argsort(-np.where(np.arange(6) == h - 1, -99, nw), axis=1, kind="stable") + 1
        X = o[:, 0].astype(str)[ii]; Y = o[:, 1].astype(str)[ii]
        hits = [(tt == "tansho") & (p0 == H), (tt == "nirensho") & (p0 == H),
                (tt == "nirenfuku") & ((p0 == H) | (p1 == H)), (tt == "sanrensho") & (p0 == H),
                (tt == "sanrenfuku") & ((p0 == H) | (p1 == H) | (p2 == H)),
                (tt == "nirensho") & (p0 == H) & (p1 == X), (tt == "sanrensho") & (p0 == H) & (p1 == X),
                (tt == "sanrensho") & (p0 == H) & (((p1 == X) & (p2 == Y)) | ((p1 == Y) & (p2 == X))),
                (tt == "wide") & (((p0 == H) & (p1 == X)) | ((p0 == X) & (p1 == H)))]
        for k, m in enumerate(hits):
            np.add.at(PM[:, (h - 1) * 9 + k], ii[m], pay[m])
    return w.hd.str[:6].values, A, PM


def judge(R):
    (rd, nd, wd), (rv, nv, wv), (rh, nh, wh) = R
    ok = (rd > 1) & (rv > 1) & (nv[:, None] >= 60) & (wv >= 4)
    return ok, ok & (rh > 1) & (wh >= 3)


if __name__ == "__main__":
    data = {k: build(*v) for k, v in PER.items()}; print("built", {k: len(v[0]) for k, v in data.items()}, flush=True)
    R = [score(*data[k]) for k in "dvh"]
    ok, rest = judge(R)
    print("本物: 通過", int(ok.sum()), "残り", int(rest.sum()), flush=True)
    for s in range(3):
        rng = np.random.default_rng(s)
        okn, restn = judge([score(*data[k], rng=rng) for k in "dvh"])
        print(f"シャッフル{s}: 通過", int(okn.sum()), "残り", int(restn.sum()), flush=True)
    name = lambda p: "&".join(f"{AT[i % 10]}{i // 10 + 1}" for i in p)
    ci, ki = np.where(ok)
    rows = [(name(PAIRS[c]), f"{k // 9 + 1}:{TK[k % 9]}", R[0][1][c], R[0][0][c, k], R[0][2][c, k], R[1][1][c], R[1][0][c, k], R[1][2][c, k],
             R[2][1][c], R[2][0][c, k], R[2][2][c, k], bool(rest[c, k])) for c, k in zip(ci, ki)]
    out = pd.DataFrame(rows, columns=["条件", "買い方", "n_d", "roi_d", "win_d", "n_v", "roi_v", "win_v", "n_h", "roi_h", "win_h", "残り"])
    out = out.sort_values(["残り", "roi_h"], ascending=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 300)
    print(out.round(3).head(60).to_string())
    out.round(3).to_csv(sys.argv[1] if len(sys.argv) > 1 else "/dev/null", index=False)
