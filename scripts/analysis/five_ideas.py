"""新しい切り口5つ・1,721通り（notes/analysis/five-ideas-plan.md）を確定配当で採点する。

    python scripts/analysis/five_ideas.py <tide.parquet>
"""
import re, sys
from pathlib import Path
import duckdb, numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
P = ROOT / "data/parquet"
K = ["hd", "jcd", "rno"]
PER = {"発見": ("20230101", "20241231"), "検証": ("20250101", "20251231"), "参考": ("20260101", "20261130")}
PTS = np.array([1, 5, 20, 5, 20])
c = duckdb.connect()

en = c.sql(f"""select hd, jcd, cast(rno as int) rno, cast(lane as int) lane, grade,
  cast(json_extract(data,'$.national_win_rate') as double) nw, cast(json_extract(data,'$.motor_2ren_rate') as double) mo,
  json_extract_string(data,'$.series_results') sr, close_time ct
  from '{P}/entries_*.parquet' where hd between '20220701' and '20261130'""").df()
# モーターの期の始まり（場の出走表のモーター2連率の中央値が0の日）
med = en.groupby(["jcd", "hd"]).mo.median().reset_index()
st = med[med.mo == 0][["jcd", "hd"]].rename(columns={"hd": "season"})
en = en[en.hd >= "20230101"]
rs = c.sql(f"""select hd, jcd, cast(rno as int) rno, cast(lane as int) lane,
  try_cast(json_extract(data,'$.exhibition_time') as double) et
  from '{P}/results_*.parquet' where hd between '20230101' and '20261130'""").df()
en = en.merge(rs, on=K + ["lane"], how="left")


def sr_parse(s):
    s = s or ""
    v = [int(ch) if ch.isdigit() else 6 for ch in s if ch.isdigit() or ch in "FLKS"]
    v = [x for x in v if 1 <= x <= 6]
    return (np.mean(v) if len(v) >= 3 else np.nan, v[-1] if v else np.nan, len(s.strip()) == 0)


x = np.array([sr_parse(s) for s in en.sr.values], dtype=object)
en["sra"] = x[:, 0].astype(float); en["srl"] = x[:, 1].astype(float); en["sre"] = x[:, 2].astype(bool)
w = en.pivot_table(index=K, columns="lane", values=["nw", "mo", "et", "sra", "srl"], aggfunc="first")
w.columns = [f"{a}{l}" for a, l in w.columns]
g = en.pivot_table(index=K, columns="lane", values="grade", aggfunc="first"); g.columns = [f"g{l}" for l in g.columns]
e = en.groupby(K).agg(ct=("ct", "first"), allempty=("sre", "all"), n=("lane", "size"))
w = w.join(g).join(e).reset_index()
w = w[w.n == 6]

py = c.sql(f"""select hd, jcd, cast(rno as int) rno, ticket_type tt, combination cb, payout from '{P}/payouts_*.parquet'
  where hd between '20230101' and '20261130' and ticket_type in ('tansho','nirensho','sanrensho')""").df()
for tt in ["tansho", "nirensho", "sanrensho"]:
    q = py[py.tt == tt].drop_duplicates(K, keep=False)[K + ["cb", "payout"]].rename(columns={"cb": "c_" + tt, "payout": "p_" + tt})
    w = w.merge(q, on=K, how="inner")
w = w.sort_values(K).reset_index(drop=True)
N = len(w); mon = w.hd.str[:6].values
t1 = w.c_tansho.astype(str).values; n0, n1 = w.c_nirensho.str[0].values, w.c_nirensho.str[2].values
s0, s1 = w.c_sanrensho.str[0].values, w.c_sanrensho.str[2].values
PM = np.zeros((N, 30))
for l in range(1, 7):
    L = str(l); b = (l - 1) * 5
    PM[:, b + 0] = np.where(t1 == L, w.p_tansho, 0)
    PM[:, b + 1] = np.where(n0 == L, w.p_nirensho, 0)
    PM[:, b + 2] = np.where(s0 == L, w.p_sanrensho, 0)
    PM[:, b + 3] = np.where(n1 == L, w.p_nirensho, 0)
    PM[:, b + 4] = np.where(s1 == L, w.p_sanrensho, 0)
pidx = {n: (w.hd >= f).values & (w.hd <= t).values for n, (f, t) in PER.items()}
print("races", N, flush=True)

# ---- 特徴 ----
arr = lambda p: np.stack([w[f"{p}{l}"].values.astype(float) for l in range(1, 7)], 1)
rank_low = lambda M: pd.DataFrame(np.where(np.isnan(M), np.inf, M)).rank(axis=1, method="first").values  # 小さいほど1
rank_high = lambda M: pd.DataFrame(np.where(np.isnan(M), -np.inf, M)).rank(axis=1, method="first", ascending=False).values
ET, MO, NW, SRA, SRL = arr("et"), arr("mo"), arr("nw"), arr("sra"), arr("srl")
ex1 = np.where(np.isnan(ET).all(1), 0, np.nanargmin(np.where(np.isnan(ET), 99, ET), 1) + 1)
ex1 = np.where((ET > 0).sum(1) >= 5, ex1, 0)
mor, nwr = rank_high(MO), rank_high(NW)
ii = np.arange(N)
dt = pd.to_datetime(w.hd, format="%Y%m%d")
sd = st.assign(sdt=pd.to_datetime(st.season, format="%Y%m%d")).sort_values("sdt")
tmp = pd.merge_asof(pd.DataFrame({"dt": dt, "jcd": w.jcd, "i": ii}).sort_values("dt"), sd[["jcd", "sdt"]], left_on="dt", right_on="sdt", by="jcd").sort_values("i")
early = ((tmp.dt - tmp.sdt).dt.days <= 45).fillna(False).values
sb = np.where(np.isnan(SRA).all(1), 0, np.nanargmin(np.where(np.isnan(SRA), 99, SRA), 1) + 1)
day1 = w["allempty"].values.astype(bool)


def score(mask, X, ks, label, rows, PMx):
    X = np.broadcast_to(np.asarray(X), (N,))
    ok = mask & (X >= 1)
    for k in ks:
        col = (np.clip(X, 1, 6) - 1) * 5 + k
        pay = np.where(ok, PMx[ii, col], 0.0)
        r = [label, f"K{k + 1}"]
        for n, pm in pidx.items():
            m = ok & pm
            nr = int(m.sum()); bet = nr * PTS[k] * 100
            if nr == 0:
                r += [0, 0.0, 0, 0]; continue
            df = pd.DataFrame({"m": mon[m], "p": pay[m]}).groupby("m").agg(n=("p", "size"), p=("p", "sum"))
            r += [nr, pay[m].sum() / bet, int((df.p > df.n * PTS[k] * 100).sum()), len(df)]
        rows.append(r)


def run(PMx, tide):
    R = {1: [], 2: [], 3: [], 4: [], 5: []}
    K5 = range(5)
    m2 = mor[ii, np.clip(ex1, 1, 6) - 1] >= 4
    score(early & (ex1 > 0), ex1, K5, "E1", R[1], PMx)
    score(early & (ex1 > 0) & m2, ex1, K5, "E2", R[1], PMx)
    score(early & (ex1 > 0) & m2 & (ex1 <= 4), ex1, K5, "E3", R[1], PMx)
    score(~early & (ex1 > 0) & m2, ex1, K5, "E4", R[1], PMx)
    for (j, sti), msk in tide.items():
        for l in range(1, 7):
            score(msk, l, range(3), f"{j}-{sti}-{l}", R[2], PMx)
    nwx = nwr[ii, np.clip(sb, 1, 6) - 1] >= 4
    last = SRL[ii, np.clip(sb, 1, 6) - 1]
    score(sb > 0, sb, K5, "S1", R[3], PMx)
    score((sb > 0) & nwx, sb, K5, "S2", R[3], PMx)
    score((sb > 0) & nwx & (last <= 2), sb, K5, "S3", R[3], PMx)
    score(sb >= 2, sb, K5, "S4", R[3], PMx)
    m1 = np.argmax(mor == 1, axis=1) + 1
    score(day1 & (w.g1 == "A1").values, 1, K5, "D1", R[4], PMx)
    score(day1 & w.g1.isin(["B1", "B2"]).values, 1, K5, "D2", R[4], PMx)
    score(day1 & ~np.isnan(MO).any(1), m1, K5, "D3", R[4], PMx)
    score(day1 & (ex1 > 0), ex1, K5, "D4", R[4], PMx)
    score(~day1 & (ex1 > 0), ex1, K5, "D5", R[4], PMx)
    for j in sorted(w.jcd.unique()):
        for l in range(1, 7):
            score((w.jcd == j).values, l, range(4), f"{j}-{l}", R[5], PMx)
    cols = ["条件", "K"] + [f"{a}_{n}" for n in PER for a in ["races", "roi", "win", "months"]]
    out = {}
    for k, v in R.items():
        d = pd.DataFrame(v, columns=cols)
        d["cand"] = (d.roi_発見 > 1) & (d.roi_検証 > 1) & (d.races_検証 >= 100) & (d.win_検証 >= 7)
        out[k] = d
    return out


def tide_masks(path):
    td = pd.read_parquet(path)
    td = td[~td.jcd.isin(["12", "13", "23"])]
    lv = td.pivot_table(index=["jcd", "hd"], columns="hour", values="level", aggfunc="first")
    medd = lv.median(axis=1)
    hh = pd.to_numeric(w.ct.astype(str).str[:2], errors="coerce").fillna(-1).astype(int).values
    key = pd.MultiIndex.from_arrays([w.jcd.values, w.hd.values])
    L = lv.reindex(key).values; M = medd.reindex(key).values
    ok = (hh >= 0) & (hh <= 22) & ~np.isnan(M)
    h = np.clip(hh, 0, 22)
    a, b = L[ii, h], L[ii, h + 1]
    up, hi = b > a, a >= M
    S = {}
    for j in sorted(td.jcd.unique()):
        jm = (w.jcd == j).values & ok & ~np.isnan(a) & ~np.isnan(b)
        for nm, mm in [("満ち高", up & hi), ("満ち低", up & ~hi), ("引き高", ~up & hi), ("引き低", ~up & ~hi)]:
            S[(j, nm)] = jm & mm
    return S


if __name__ == "__main__":
    tide = tide_masks(sys.argv[1])
    real = run(PM, tide)
    names = {1: "新モーターの期の初め", 2: "潮", 3: "節の流れ", 4: "節の初日", 5: "場×艇"}
    rng = np.random.default_rng(1)
    shuf = {k: [] for k in names}
    for s in range(3):
        PMs = PM.copy()
        for m in np.unique(mon):
            ix = np.where(mon == m)[0]; PMs[ix] = PM[rng.permutation(ix)]
        r = run(PMs, tide)
        for k in names:
            shuf[k].append(int(r[k].cand.sum()))
        print("shuffle", s, flush=True)
    outdir = ROOT / "notes/analysis"
    L = ["# 新しい切り口5つ（結果の生データ）", ""]
    pd.set_option("display.width", 250)
    for k, nm in names.items():
        d = real[k]
        d.round(3).to_csv(outdir / f"five-ideas-{k}.csv", index=False)
        L += [f"## {k}. {nm}: {len(d)}通り、合格 本物 {int(d.cand.sum())} / でたらめ {shuf[k]}", ""]
        top = d.sort_values("roi_検証", ascending=False)
        top = pd.concat([top[top.cand], top[~top.cand].head(5)])
        L += ["```", top.round(3).to_string(index=False), "```", ""]
    (outdir / "five-ideas-raw.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))
