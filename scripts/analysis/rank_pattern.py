"""実力点・機力点の並びパターン144通り（notes/analysis/rank-pattern-plan.md）。

    python scripts/analysis/rank_pattern.py notes/analysis/rank-pattern-result.csv
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "scripts/analysis"))
from fixed_ticket import build  # noqa: E402

PER = {"発見": ("20250601", "20251231"), "検証": ("20260101", "20261130")}


def z(M):
    with np.errstate(invalid="ignore", divide="ignore"):
        r = (M - np.nanmean(M, 1, keepdims=True)) / np.nanstd(M, 1, keepdims=True)
    return np.nan_to_num(r, nan=0.0, posinf=0.0, neginf=0.0)


def evaluate(w):
    num = lambda c_: pd.to_numeric(w[c_], errors="coerce").values if c_ in w else np.full(len(w), np.nan)
    st = lambda f: np.stack([f(l) for l in range(1, 7)], 1)
    ok = lambda l: num(f"n{l}_{l}") >= 5
    nw = st(lambda l: num(f"nw_{l}"))
    cw = st(lambda l: np.where(ok(l), num(f"w{l}_{l}"), np.nan))
    cs = st(lambda l: np.where(ok(l), -num(f"s{l}_{l}"), np.nan))
    skill = (z(nw) + z(cw) + z(cs)) / 3
    mach = sum(z(st(lambda l, a=a: -num(f"r_{a}_{l}"))) for a in ["lap", "mawari", "chokusen", "ex"])
    mach = (mach + z(st(lambda l: num(f"mo_{l}")))) / 5
    tot = skill + mach
    order = np.argsort(-tot + np.arange(6) * 1e-9, axis=1, kind="stable") + 1
    a, b, c3 = order[:, 0], order[:, 1], order[:, 2]
    mrank = pd.DataFrame(-mach).rank(axis=1, method="first").values
    srank = pd.DataFrame(-skill).rank(axis=1, method="first").values
    m = mach.argmax(1) + 1
    zure = srank[np.arange(len(w)), m - 1] >= 3
    tm = np.where(a == m, b, a)
    S = lambda x: x.astype(str)
    tw = w.cb_tansho.astype(str).values
    n0, n1 = w.cb_nirensho.str[0].values, w.cb_nirensho.str[2].values
    s0, s1, s2 = (w.cb_sanrensho.str[i].values for i in (0, 2, 4))
    pt, pn, ps = w.p_tansho.values, w.p_nirensho.values, w.p_sanrensho.values
    mon = w.hd.str[:6].values
    rows = []
    def add(fam, pat, tk, pts, mask, hit, pay):
        n = int(mask.sum())
        if n == 0:
            rows.append((fam, pat, tk, 0, 0, 0.0, 0, 0)); return
        p = np.where(hit & mask, pay, 0)
        df = pd.DataFrame({"m": mon[mask], "p": p[mask]}).groupby("m").agg(n=("p", "size"), p=("p", "sum"))
        r = df.p / (df.n * pts * 100)
        rows.append((fam, pat, tk, n, int((hit & mask).sum()), p.sum() / (n * pts * 100), int((r > 1).sum()), len(r)))
    for i in range(1, 7):
        for j in range(1, 7):
            if i == j:
                continue
            mk = (a == i) & (b == j)
            add("総合", f"{i}-{j}", "単勝a", 1, mk, tw == str(i), pt)
            add("総合", f"{i}-{j}", "2連単a-b", 1, mk, (n0 == str(i)) & (n1 == str(j)), pn)
            add("総合", f"{i}-{j}", "3連単a-b-全", 4, mk, (s0 == str(i)) & (s1 == str(j)), ps)
            add("総合", f"{i}-{j}", "3連単a-b-c", 1, mk, (s0 == str(i)) & (s1 == str(j)) & (s2 == S(c3)), ps)
    for i in range(1, 7):
        mk = (m == i) & zure
        add("ずれ", f"{i}", "単勝m", 1, mk, tw == str(i), pt)
        add("ずれ", f"{i}", "2連単m-全", 5, mk, n0 == str(i), pn)
        add("ずれ", f"{i}", "3連単m-全-全", 20, mk, s0 == str(i), ps)
        add("ずれ", f"{i}", "3連単m-t-全", 4, mk, (s0 == str(i)) & (s1 == S(tm)), ps)
    return pd.DataFrame(rows, columns=["型", "並び", "買い方", "races", "hits", "roi", "win", "months"]).set_index(["型", "並び", "買い方"])


if __name__ == "__main__":
    R = [evaluate(build(f, t, True)) for f, t in PER.values()]
    out = R[0].join(R[1], rsuffix="_v")
    out["cand"] = (out.roi > 1) & (out.roi_v > 1) & (out.races_v >= 50) & (out.win_v >= 6)
    out = out.sort_values("roi_v", ascending=False)
    print("通り数", len(out), "候補", int(out.cand.sum()))
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 200)
    print(out.round(3).head(40).to_string())
    # 参考: 総合1位の艇の1着率（点数の効き目）
    out.round(3).to_csv(sys.argv[1] if len(sys.argv) > 1 else "/dev/null")
