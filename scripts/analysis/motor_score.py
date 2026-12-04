"""モーターの機力点（MS）と、公式2連率とのずれを狙う80通り（notes/analysis/motor-score-plan.md）。

    python scripts/analysis/motor_score.py notes/analysis/motor-score-result.csv
"""
import sys
from pathlib import Path
import duckdb, numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
P = ROOT / "data/parquet"
K = ["hd", "jcd", "rno"]
PER = {"発見23-24": ("20230101", "20241231"), "検証2025": ("20250101", "20251231"), "参考2026": ("20260101", "20261129")}
SHRINK = 30


def load():
    c = duckdb.connect()
    en = c.sql(f"""select hd, jcd, rno, lane, grade, cast(json_extract(data,'$.national_win_rate') as double) nw,
      cast(motor_no as int) mno, cast(json_extract(data,'$.motor_2ren_rate') as double) mo
      from '{P}/entries_*.parquet' where hd between '20200101' and '20261129'""").df()
    rs = c.sql(f"""select hd, jcd, rno, lane, try_cast(position as int) pos
      from '{P}/results_*.parquet' where hd between '20200101' and '20261129'""").df()
    py = c.sql(f"""select hd, jcd, rno, ticket_type tt, combination cb, payout
      from '{P}/payouts_*.parquet' where hd between '20230101' and '20261129'
      and ticket_type in ('tansho','nirensho','nirenfuku','sanrensho','wide','sanrenfuku')""").df()
    return en, rs, py


def motor_score(en, rs):
    d = en.merge(rs, on=K + ["lane"], how="left")
    d["pos"] = pd.to_numeric(d.pos, errors="coerce").astype(float)
    fit = d[(d.hd <= "20221231") & d.pos.between(1, 6) & d.nw.notna()]
    X = np.column_stack([np.ones(len(fit))] + [(fit.lane == l).astype(float) for l in range(2, 7)] + [fit.nw])
    beta = np.linalg.lstsq(X, fit.pos.astype(float), rcond=None)[0]
    Xa = np.column_stack([np.ones(len(d))] + [(d.lane == l).astype(float) for l in range(2, 7)] + [d.nw.fillna(d.nw.median())])
    d["exp"] = Xa @ beta
    d["res"] = np.where(d.pos.between(1, 6).fillna(False).values, d.pos - d.exp, np.nan)
    # モーターの期: その日の公式2連率の中央値が0の日を使用開始とする
    med = d.groupby(["jcd", "hd"]).mo.median().reset_index()
    starts = med[med.mo == 0][["jcd", "hd"]].rename(columns={"hd": "season"})
    d["dt"] = pd.to_datetime(d.hd, format="%Y%m%d")
    starts["sdt"] = pd.to_datetime(starts.season, format="%Y%m%d")
    d = d.sort_values("dt"); starts = starts.sort_values("sdt")
    d = pd.merge_asof(d, starts[["jcd", "sdt", "season"]], left_on="dt", right_on="sdt", by="jcd")
    d["season"] = d.season.fillna("0")
    day = d.groupby(["jcd", "season", "mno", "hd"]).res.agg(s="sum", n="count").reset_index().sort_values("hd")
    g = day.groupby(["jcd", "season", "mno"])
    day["cs"] = g.s.cumsum() - day.s; day["cn"] = g.n.cumsum() - day.n   # 前日まで
    d = d.merge(day[["jcd", "season", "mno", "hd", "cs", "cn"]], on=["jcd", "season", "mno", "hd"], how="left")
    d["ms"] = d.cs / (d.cn + SHRINK)
    return d, beta


def check1(d):
    x = d[(d.hd >= "20250101") & (d.hd <= "20251231") & d.res.notna() & d.mo.notna() & d.ms.notna()]
    x = x[x.cn >= 1]
    return dict(n=len(x), ms=x.ms.corr(x.res, method="spearman"), mo=x.mo.corr(x.res, method="spearman"))


def grid(d, py, f, t):
    x = d[(d.hd >= f) & (d.hd <= t)]
    w = x.pivot_table(index=K, columns="lane", values=["ms", "mo", "grade", "nw"], aggfunc="first")
    w = w.dropna(subset=[("ms", l) for l in range(1, 7)] + [("mo", l) for l in range(1, 7)])
    ms = np.stack([w[("ms", l)].values.astype(float) for l in range(1, 7)], 1)
    mo = np.stack([w[("mo", l)].values.astype(float) for l in range(1, 7)], 1)
    msr = ms.argsort(1).argsort(1) + 1                 # 1=最も良い（残りが小さい）
    mor = (-mo).argsort(1).argsort(1) + 1              # 1=公式2連率が最も高い
    T = ms.argmin(1) + 1
    T2 = ms[:, 1:].argmin(1) + 2
    idx = np.arange(len(w))
    tr = mor[idx, T - 1]; tms = ms[idx, T - 1]
    gr = np.stack([w[("grade", l)].values for l in range(1, 7)], 1); nw = np.stack([w[("nw", l)].values.astype(float) for l in range(1, 7)], 1)
    tg = gr[idx, T - 1]; tnw = nw[idx, T - 1]
    c1 = tr >= 4
    C = {"C1": (c1, T), "C2": (tr >= 3, T), "C3": (tr == 6, T), "C4": ((tms <= -.30) & c1, T),
         "C5": (c1 & (T <= 3), T), "C6": (c1 & (T >= 4), T), "C7": (c1 & np.isin(tg, ["A1", "A2"]), T),
         "C8": (c1 & (tnw >= 5.5), T), "C9": (c1 & (msr[:, 0] >= 4), T),
         "C10": ((mor[:, 0] <= 2) & (msr[:, 0] >= 5), T2)}
    keys = w.index.to_frame(index=False)
    py = py.merge(keys, on=K)
    pt = {tt: g for tt, g in py.groupby("tt")}
    def payout(tt, tg_arr, fn):
        g = pt.get(tt)
        out = np.zeros(len(w))
        if g is None:
            return out
        m = keys.assign(i=idx, T=tg_arr).merge(g, on=K)
        parts = m.cb.str.split("-")
        hit = np.array([fn(p, t_) for p, t_ in zip(parts, m["T"])])
        np.add.at(out, m.i.values[hit], m.payout.values[hit])
        return out
    S = lambda t_: str(t_)
    KS = {"K1": ("tansho", 1, lambda p, t_: p[0] == S(t_)), "K2": ("nirensho", 5, lambda p, t_: p[0] == S(t_)),
          "K3": ("nirensho", 5, lambda p, t_: p[1] == S(t_)), "K4": ("nirenfuku", 5, lambda p, t_: S(t_) in p),
          "K5": ("sanrensho", 20, lambda p, t_: p[0] == S(t_)), "K6": ("wide", 5, lambda p, t_: S(t_) in p),
          "K7": ("sanrenfuku", 10, lambda p, t_: S(t_) in p), "K8": ("sanrensho", 20, lambda p, t_: p[1] == S(t_))}
    mon = keys.hd.str[:6].values
    rows = []
    for ck, (cm, tg_arr) in C.items():
        cache = {}
        for kk, (tt, pts, fn) in KS.items():
            pay = payout(tt, tg_arr, fn)
            n = int(cm.sum())
            p = np.where(cm, pay, 0)
            df = pd.DataFrame({"m": mon[cm], "p": p[cm]}).groupby("m").agg(n=("p", "size"), p=("p", "sum"))
            r = df.p / (df.n * pts * 100)
            rows.append((ck, kk, n, int((p > 0).sum()), p.sum() / max(n * pts * 100, 1), int((r > 1).sum()), len(r)))
    return pd.DataFrame(rows, columns=["C", "K", "races", "hits", "roi", "win", "months"]).set_index(["C", "K"])


if __name__ == "__main__":
    en, rs, py = load(); print("loaded", flush=True)
    d, beta = motor_score(en, rs); print("beta", np.round(beta, 3), flush=True)
    print("check1", check1(d), flush=True)
    res = [grid(d, py, f, t) for f, t in PER.values()]
    out = res[0].join(res[1], rsuffix="_25").join(res[2], rsuffix="_26")
    out["cand"] = (out.roi > 1) & (out.roi_25 > 1) & (out.races_25 >= 100) & (out.win_25 >= 7)
    out = out.sort_values("roi_25", ascending=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 200)
    print(out.round(3).to_string())
    out.round(3).to_csv(sys.argv[1] if len(sys.argv) > 1 else "/dev/null")
