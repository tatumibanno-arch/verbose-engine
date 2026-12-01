"""監査 7_ml: 知らせ その4（t3-ml-one-v1）の独立ウォークフォワード再現（生データから新しく実装）。
- 本番 scripts/ml3t.py の build・FEATS・PARAMS・combos と同じ定義を、ここで書き直して使う（import は一致の確かめにだけ使う）。
- 既存の学習済みモデル（data/models/ml3t/）は使わない。
- 毎月「その月の1日より前」のデータだけで1着・2着・3着の3本を学び直し、その月を予測する。
使い方:
  python audits/2026-12-01/7_ml/wf_predict.py --variant A   # 学習は 2024-03〜（全部）、予測 2024-09〜2026-11
  python audits/2026-12-01/7_ml/wf_predict.py --variant B   # 学習は 2025-06〜（本番と同じ開始）、予測 2025-12〜2026-11
  python audits/2026-12-01/7_ml/wf_predict.py --variant C   # A と同じだが c2r を「期の最終日+46日 < 開催日」（発表後）にする（リーク感度）
出力: audits/2026-12-01/7_ml/pred_<variant>.csv（レース単位）
"""
from __future__ import annotations
import argparse, itertools, sys, time
from pathlib import Path
import numpy as np, pandas as pd, lightgbm as lgb

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RAW_DIR = Path("/tmp/claude-0/-home-user-verbose-engine/968008a0-6ecf-5641-a3ff-006912b41722/scratchpad/rawexport")
RAW2_DIR = Path("/tmp/claude-0/-home-user-verbose-engine/968008a0-6ecf-5641-a3ff-006912b41722/scratchpad/rawexport2")
KEY = ["hd", "jcd", "rno"]

# ---- 本番 ml3t.py と同じ定義（書き直し） ----
RAW = ["lap", "mawari", "chokusen", "et", "st", "nw", "mo", "c2r"]
LOW_GOOD = ["lap", "mawari", "chokusen", "et", "st"]
FEATS = ["lane"] + RAW + ["r_" + c for c in RAW] + [c + "_d" for c in RAW]
PERMS = list(itertools.permutations(range(6), 3))
PARAMS = dict(objective="binary", learning_rate=0.05, num_leaves=31, min_data_in_leaf=200, feature_fraction=0.8,
              bagging_fraction=0.8, bagging_freq=1, verbose=-1, num_threads=4, seed=1)
ROUNDS = 300
# この実行環境では num_threads=4 だと極端に遅い（30回で81秒、1本だと0.3秒）ので、実行時だけ 1 にする。他の設定は本番と同じ。
RUN_PARAMS = dict(PARAMS, num_threads=1)


def build(df):
    df = df.copy()
    for c in RAW:
        df[c] = pd.to_numeric(df[c], errors="coerce")
        low = c in LOW_GOOD
        g = df.groupby(KEY)[c]           # 順位・1位との差は同じレースの中だけ
        df["r_" + c] = g.rank(ascending=low, method="average")
        best = g.transform("min" if low else "max")
        df[c + "_d"] = (df[c] - best) if low else (best - df[c])
    for c in ["r_chokusen", "r_st", "r_mawari"]:
        df[c] = df[c].fillna(3.5)
    return df


def combos(s1, s2, s3):
    p1 = s1 / s1.sum(1, keepdims=True)
    out = np.zeros((len(s1), len(PERMS)))
    for t, (i, j, k) in enumerate(PERMS):
        out[:, t] = p1[:, i] * s2[:, j] / (s2.sum(1) - s2[:, i]) * s3[:, k] / (s3.sum(1) - s3[:, i] - s3[:, j])
    return out


# ---- データ ----
def load(c2r_lag_days=0):
    b = pd.read_csv(RAW_DIR / "boats.csv", dtype={"hd": str, "jcd": str})
    b["jcd"] = b.jcd.str.zfill(2)
    X = b[KEY + ["lane", "racer_no", "lap", "mawari", "chokusen"]].copy()
    X["et"] = b.exhibition_time_results          # 全期間ある（直前情報と同値）
    X["st"] = b.start_exhibition_st              # 2025-04-21 より前は欠け（補わない）
    X["nw"] = b.national_win_rate; X["mo"] = b.motor_2ren_rate
    # c2r: その艇の枠 k の (pos1+pos2+2)/(starts+5)、期の最終日 < 開催日 の一番新しい期
    rc = pd.read_csv(RAW2_DIR / "racer_course_stats.csv", dtype={"period_end": str})
    rc["avail"] = pd.to_datetime(rc.period_end) + pd.Timedelta(days=c2r_lag_days)
    X["d"] = pd.to_datetime(X.hd)
    X = X.sort_values("d")
    rc = rc.sort_values("avail")
    X = pd.merge_asof(X, rc.drop(columns=["period_from", "period_to"]), left_on="d", right_on="avail",
                      by="racer_no", allow_exact_matches=False)
    ln = X.lane.astype(int).values
    n = np.zeros(len(X)); t2 = np.zeros(len(X))
    for k in range(1, 7):
        m = ln == k
        n[m] = X.loc[m, f"c{k}_starts"].fillna(0).values
        t2[m] = (X.loc[m, f"c{k}_pos1"].fillna(0) + X.loc[m, f"c{k}_pos2"].fillna(0)).values
    X["c2r"] = (t2 + 2) / (n + 5)                # 期別成績が無い選手は 2/5（本番の学習フレームと同じ fillna(0)）
    X["c2r_found"] = X.period_end.notna()
    X["c2r_period_end"] = X.period_end
    X = X[KEY + ["lane", "racer_no", "lap", "mawari", "chokusen", "et", "st", "nw", "mo", "c2r", "c2r_found", "c2r_period_end"]]
    X = X.sort_values(KEY + ["lane"]).reset_index(drop=True)
    # 本番の学習フレームと同じく lap が5艇以上のレースだけ
    X = X[X.groupby(KEY).lap.transform("count") >= 5]
    X["et_n"] = X.groupby(KEY).et.transform("count")
    X = build(X)
    p = pd.read_csv(RAW_DIR / "payouts.csv", dtype={"hd": str, "jcd": str})
    p["jcd"] = p.jcd.str.zfill(2)
    p = p[p.ticket_type == "sanrensho"].drop_duplicates(KEY)[KEY + ["combination", "payout"]].rename(columns={"combination": "res"})
    X = X.merge(p, on=KEY, how="left")
    X["pos"] = [r.split("-").index(str(l)) + 1 if isinstance(r, str) and str(l) in r.split("-") else 9 for r, l in zip(X.res, X.lane)]
    X["ym"] = X.hd.str[:6]
    return X


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--variant", default="A"); a = ap.parse_args()
    v = a.variant
    X = load(46 if v == "C" else 0)
    print("rows", len(X), "races", X.groupby(KEY).ngroups, flush=True)
    tr_start = "20250601" if v == "B" else "20240301"
    first_pred = "202512" if v == "B" else "202409"
    months = sorted(m for m in X.ym.unique() if m >= first_pred)
    out = []; log = []
    lab = X[X.res.notna()]                        # 本番と同じく 3連単の払戻があるレースだけで学習
    for ym in months:
        t0 = time.time()
        start = ym + "01"
        tr = lab[(lab.hd >= tr_start) & (lab.hd < start)]
        assert tr.hd.max() < start
        te = X[X.ym == ym].sort_values(KEY + ["lane"]).copy()
        ms = {k: lgb.train(RUN_PARAMS, lgb.Dataset(tr[FEATS], (tr.pos == k).astype(int)), num_boost_round=ROUNDS) for k in (1, 2, 3)}
        for k in (1, 2, 3):
            te[f"s{k}"] = ms[k].predict(te[FEATS])
        # 学習期間の3連単の並びの頻度（キャリブレーションの比較用の素朴な基準）
        freq = tr.drop_duplicates(KEY).res.value_counts()
        freq = freq / freq.sum()
        g = te.groupby(KEY, sort=False)
        keys = g.size().reset_index()[KEY]
        S = {k: te[f"s{k}"].values.reshape(-1, 6) for k in (1, 2, 3)}
        pr = combos(S[1], S[2], S[3])
        names = [f"{i+1}-{j+1}-{k+1}" for i, j, k in PERMS]
        q = np.array([freq.get(nm, 0.0) for nm in names])
        bi = pr.argmax(1)
        o = keys.copy()
        o["ym"] = ym
        o["combo"] = [names[b] for b in bi]
        o["prob"] = pr.max(1)
        o["p2nd"] = np.sort(pr, 1)[:, -2]
        p1 = S[1] / S[1].sum(1, keepdims=True)
        for l in range(6):
            o[f"p1_{l+1}"] = p1[:, l]
        first = te.drop_duplicates(KEY)
        o["res"] = first.res.values; o["payout"] = first.payout.values; o["et_n"] = first.et_n.values
        o["lap_n"] = te.groupby(KEY, sort=False).lap.count().values
        o["st_n"] = te.groupby(KEY, sort=False).st.count().values
        idx = {nm: t for t, nm in enumerate(names)}
        ri = np.array([idx.get(r, -1) if isinstance(r, str) else -1 for r in o.res])
        has = ri >= 0
        o["p_res"] = np.where(has, pr[np.arange(len(pr)), np.clip(ri, 0, None)], np.nan)
        o["sum_p2"] = (pr ** 2).sum(1)
        o["q_res"] = np.where(has, q[np.clip(ri, 0, None)], np.nan)
        o["sum_q2"] = (q ** 2).sum()
        o["q_top"] = q[bi]                          # 学習期間でその並びが出た割合
        o["train_rows"] = len(tr); o["train_from"] = tr.hd.min(); o["train_to"] = tr.hd.max()
        out.append(o)
        log.append((ym, len(tr), tr.hd.min(), tr.hd.max(), len(o), round(time.time() - t0, 1)))
        print(log[-1], flush=True)
    R = pd.concat(out)
    R.to_csv(HERE / f"pred_{v}.csv", index=False)
    pd.DataFrame(log, columns=["ym", "train_rows", "train_from", "train_to", "pred_races", "sec"]).to_csv(HERE / f"trainlog_{v}.csv", index=False)


if __name__ == "__main__":
    main()
