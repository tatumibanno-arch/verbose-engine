"""10万通りの総当たり その3（notes/analysis/grid100k-c-plan.md）。オリ展×前夜の情報、72部品。

    python scripts/analysis/grid100k_c.py notes/analysis/grid100k-c-result.csv
"""
import sys
from itertools import combinations
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "scripts/analysis"))
import grid100k_b as gb   # noqa: E402
from grid100k import PTS, TK   # noqa: E402
from fixed_ticket import build as fbuild   # noqa: E402

NA = 72
PAIRS = [(i,) for i in range(NA)] + list(combinations(range(NA), 2))
AT = list("abcdefghijkl")


def atoms(f, t):
    w = fbuild(f, t, True)
    w = w[np.all([pd.to_numeric(w[f"nw_{l}"], errors="coerce").notna() for l in range(1, 7)], axis=0)].reset_index(drop=True)
    num = lambda c_: pd.to_numeric(w[c_], errors="coerce").values if c_ in w else np.full(len(w), np.nan)
    st = lambda f_: np.stack([f_(l) for l in range(1, 7)], 1)
    rk_hi = lambda M: pd.DataFrame(-M).rank(axis=1, method="min").values
    rk_lo = lambda M: pd.DataFrame(M).rank(axis=1, method="min").values
    nwr = rk_hi(st(lambda l: num(f"nw_{l}")))
    mor = rk_hi(st(lambda l: num(f"mo_{l}")))
    cw = rk_hi(st(lambda l: np.where(num(f"n{l}_{l}") >= 5, num(f"w{l}_{l}"), np.nan)))
    tot = rk_lo(st(lambda l: num(f"r_lap_{l}") + num(f"r_mawari_{l}") + num(f"r_chokusen_{l}")))
    A = []
    for l in range(1, 7):
        L, M, C, E = (num(f"r_{a}_{l}") for a in ["lap", "mawari", "chokusen", "ex"])
        g = w[f"grade_{l}"].values
        A += [L == 1, M == 1, C == 1, E == 1, L >= 5, E >= 5, tot[:, l - 1] == 1,
              np.isin(g, ["A1", "A2"]), nwr[:, l - 1] <= 2, nwr[:, l - 1] >= 5, mor[:, l - 1] == 1, cw[:, l - 1] == 1]
    return w, np.stack(A, 1).astype(bool)


def masks(A):
    return np.concatenate([A] + [A[:, i:i + 1] & A[:, i + 1:] for i in range(NA - 1)], axis=1).astype(np.float32)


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
    return S / np.maximum(Nn[:, None] * PTS[None, :] * 100, 1), Nn, W


def build(f, t):
    mon, _, PM = gb.build(f, t)          # 同じレース・同じ並びで払戻行列を作る
    w, A = atoms(f, t)
    assert len(w) == len(mon)
    return mon, A, PM


if __name__ == "__main__":
    data = {k: build(*v) for k, v in gb.PER.items()}; print("built", {k: len(v[0]) for k, v in data.items()}, flush=True)
    R = [score(*data[k]) for k in "dvh"]
    ok, rest = gb.judge(R)
    print("本物: 通過", int(ok.sum()), "残り", int(rest.sum()), flush=True)
    for s in range(3):
        rng = np.random.default_rng(s)
        okn, restn = gb.judge([score(*data[k], rng=rng) for k in "dvh"])
        print(f"シャッフル{s}: 通過", int(okn.sum()), "残り", int(restn.sum()), flush=True)
    name = lambda p: "&".join(f"{AT[i % 12]}{i // 12 + 1}" for i in p)
    ci, ki = np.where(ok)
    rows = [(name(PAIRS[c]), f"{k // 9 + 1}:{TK[k % 9]}", R[0][1][c], R[0][0][c, k], R[0][2][c, k], R[1][1][c], R[1][0][c, k], R[1][2][c, k],
             R[2][1][c], R[2][0][c, k], R[2][2][c, k], bool(rest[c, k])) for c, k in zip(ci, ki)]
    out = pd.DataFrame(rows, columns=["条件", "買い方", "n_d", "roi_d", "win_d", "n_v", "roi_v", "win_v", "n_h", "roi_h", "win_h", "残り"])
    out = out.sort_values(["残り", "roi_h"], ascending=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 300)
    print(out.round(3).head(60).to_string())
    out.round(3).to_csv(sys.argv[1] if len(sys.argv) > 1 else "/dev/null", index=False)
