"""監査 7_ml: ウォークフォワード予測（pred_*.csv）の集計。
購入の条件は本番と同じ: lap 5艇以上（予測の母集団）かつ 展示タイム 5艇以上（live の judge は5艇未満なら待ち）、一番確率の高い並びの確率 ≥ 0.16、その1点を100円。
返還: 3連単の払戻が無いレース（中止・不成立）と、買い目の艇に F・L0・L1・K0・K1 がある場合は返還（購入にも払戻にも数えない）。
result_codes は 2026-11-23 まで。11-24〜30 は返還を確かめられない（外れとして数える）。
出力: analysis.txt、bets_<variant>.csv（買ったレースだけ）、reliability.png
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent
RAW = Path("/tmp/claude-0/-home-user-verbose-engine/968008a0-6ecf-5641-a3ff-006912b41722/scratchpad/rawexport")
KEY = ["hd", "jcd", "rno"]; TH = 0.16; BAD = ["01", "02", "04", "07", "21"]
out = []
def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); out.append(s)

rc = pd.read_csv(RAW / "result_codes.csv", dtype=str)
rc["jcd"] = rc.jcd.str.zfill(2); rc["rno"] = rc.rno.astype(int); rc["lane"] = rc.lane.astype(int)
ref = rc[rc.code.isin(["F", "L0", "L1", "K0", "K1"])].groupby(KEY).lane.apply(set).to_dict()
RC_LAST = rc.hd.max()


def prep(v):
    R = pd.read_csv(HERE / f"pred_{v}.csv", dtype={"hd": str, "jcd": str, "ym": str})
    R["jcd"] = R.jcd.str.zfill(2); R["rno"] = R.rno.astype(int)
    R["hit"] = (R.res == R.combo).astype(int)
    R["ret"] = np.where(R.hit == 1, R.payout, 0.0)
    lanes = R.combo.str.split("-").apply(lambda x: {int(y) for y in x})
    R["refund"] = np.array([bool(ref.get((h, j, r), set()) & l) for h, j, r, l in zip(R.hd, R.jcd, R.rno, lanes)]) | R.res.isna().values
    R["head"] = R.combo.str[0]
    return R


def boot(q, n=10000, seed=0):
    if len(q) == 0: return (np.nan, np.nan)
    d = q.groupby("hd").agg(r=("ret", "sum"), n=("ret", "size"))
    r, c = d.r.values, d.n.values
    rng = np.random.default_rng(seed); idx = rng.integers(0, len(d), (n, len(d)))
    roi = r[idx].sum(1) / (100 * c[idx].sum(1))
    return tuple(np.percentile(roi, [2.5, 97.5]).round(2))


def stats(q):
    n = len(q)
    if n == 0: return dict(n=0)
    h = q.ret.sort_values(ascending=False)
    mo = q.groupby("ym").apply(lambda s: s.ret.sum() / (100 * len(s)))
    lo, hi = boot(q)
    return dict(n=n, hits=int(q.hit.sum()), hit_rate=round(q.hit.mean(), 3), roi=round(q.ret.sum() / (100 * n), 3),
                roi_ex1=round((q.ret.sum() - h.iloc[:1].sum()) / (100 * n), 3), roi_ex3=round((q.ret.sum() - h.iloc[:3].sum()) / (100 * n), 3),
                ci95=f"{lo}〜{hi}", win_m=f"{(mo > 1).sum()}/{len(mo)}", worst_m=round(mo.min(), 2),
                top3=list(h.iloc[:3].astype(int)), med_hit_pay=int(q[q.hit == 1].payout.median()) if q.hit.sum() else 0,
                profit=int(q.ret.sum() - 100 * n))


PER_CAL = [("2024(09-12)", "202409", "202412"), ("2025前半", "202501", "202506"), ("2025後半", "202507", "202512"), ("2026(01-11)", "202601", "202611")]
PER_ROLE = [("閾値・材料決めに未使用 2024-09〜2025-05", "202409", "202505"), ("本番の学習の最初・作るときの学習 2025-06〜2026-01", "202506", "202601"),
            ("確かめる 2026-02〜07（閾値を見た）", "202602", "202607"), ("最後 2026-08〜11（閾値を見た）", "202608", "202611")]


def table(B, pers, title):
    say(f"\n### {title}")
    say("| 期間 | 場 | 本数 | 的中 | 的中率 | 回収率 | 1本抜き | 3本抜き | 日ブートストラップ95% | 勝ち月 | 最悪月 | 当たり配当中央 | 上位3配当 | 収支(円) |")
    say("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for lab, a, b in pers:
        for vn, q in (("全場", B), ("5場除く", B[~B.jcd.isin(BAD)])):
            q = q[(q.ym >= a) & (q.ym <= b)]
            s = stats(q)
            if s["n"] == 0:
                say(f"| {lab} | {vn} | 0 | | | | | | | | | | | |"); continue
            say(f"| {lab} | {vn} | {s['n']} | {s['hits']} | {s['hit_rate']} | {s['roi']} | {s['roi_ex1']} | {s['roi_ex3']} | {s['ci95']} | {s['win_m']} | {s['worst_m']} | {s['med_hit_pay']} | {s['top3']} | {s['profit']:+,} |")


def main():
    for v in sys.argv[1:] or ["A"]:
        p = HERE / f"pred_{v}.csv"
        if not p.exists(): say(f"pred_{v}.csv が無い"); continue
        R = prep(v)
        U = R[R.et_n >= 5]
        say(f"\n## 変種 {v}: 予測レース {len(R)}（展示5艇以上 {len(U)}）、月 {R.ym.min()}〜{R.ym.max()}")
        B = U[(U.prob >= TH)]
        say(f"p≥{TH}: {len(B)} 本、うち返還 {int(B.refund.sum())} 本（中止 {int(B.res.isna().sum())}）。result_codes 最終日 {RC_LAST}、それより後の買い {int((B.hd > RC_LAST).sum())} 本は返還を確かめられない")
        B = B[~B.refund].copy()
        B.to_csv(HERE / f"bets_{v}.csv", index=False)
        say("頭の内訳", B["head"].value_counts().to_dict(), " 多い買い目", B.combo.value_counts().head(5).to_dict())
        table(B, PER_CAL, f"{v}: 期間別（暦）")
        table(B, PER_ROLE, f"{v}: 期間別（役割）")
        # 閾値の前後（閾値未使用の期間だけ。選び直すためではなく、0.16 が偶然の山かを見る）
        say(f"\n### {v}: 閾値の前後（感度。採用の材料にしない）")
        say("| 下限 | 未使用期間 本数 / 回収 | 2025-06〜2026-01 | 2026-02〜07 | 2026-08〜11 |"); say("|---|---|---|---|---|")
        Ux = U[~U.refund]
        for th in (0.12, 0.14, 0.16, 0.18, 0.20, 0.25):
            cells = []
            for lab, a, b in PER_ROLE:
                q = Ux[(Ux.prob >= th) & (Ux.ym >= a) & (Ux.ym <= b)]
                cells.append(f"{len(q)} / {q.ret.sum()/(100*max(1,len(q))):.2f}" if len(q) else "0 / -")
            say(f"| {th} | " + " | ".join(cells) + " |")
        # 月別
        say(f"\n### {v}: 月別（全場、p≥{TH}）")
        m = B.groupby("ym").agg(n=("ret", "size"), hits=("hit", "sum"), ret=("ret", "sum"))
        m["roi"] = (m.ret / (100 * m.n)).round(2)
        say("| 月 | 本数 | 的中 | 回収 |"); say("|---|---|---|---|")
        for ym, r in m.iterrows(): say(f"| {ym} | {int(r.n)} | {int(r.hits)} | {r.roi} |")
        if v == "A":
            calib(U[~U.refund & U.res.notna()])


def calib(U):
    say("\n## キャリブレーション（変種A、展示5艇以上、返還・中止を除く全レース）")
    bins = [0, .04, .06, .08, .10, .12, .14, .16, .18, .20, .25, .30, 1]
    for lab, a, b in [("閾値未使用 2024-09〜2025-05", "202409", "202505"), ("2025-06〜2026-11", "202506", "202611")]:
        q = U[(U.ym >= a) & (U.ym <= b)].copy()
        q["bin"] = pd.cut(q.prob, bins, right=False)
        say(f"\n### 一番確率の高い1点: 予測確率と実際の的中率（{lab}、{len(q)}レース）")
        say("| 予測の帯 | レース | 予測の平均 | 実際の的中率 | 95%（Wilson） | 回収率 |"); say("|---|---|---|---|---|---|")
        for bn, g in q.groupby("bin", observed=True):
            n = len(g); k = g.hit.sum(); ph = k / n; z = 1.96
            c = (ph + z*z/(2*n)) / (1 + z*z/n); hw = z*np.sqrt(ph*(1-ph)/n + z*z/(4*n*n)) / (1 + z*z/n)
            say(f"| {bn} | {n} | {g.prob.mean():.3f} | {ph:.3f} | {c-hw:.3f}〜{c+hw:.3f} | {g.ret.sum()/(100*n):.2f} |")
        bs = ((q.prob - q.hit) ** 2).mean(); bs0 = ((q.q_top - q.hit) ** 2).mean(); bsc = ((q.hit.mean() - q.hit) ** 2).mean()
        say(f"- 1点の Brier: モデル {bs:.4f} ／ 学習期間のその並びの出現率を確率にした場合 {bs0:.4f} ／ 全体の的中率一定 {bsc:.4f}")
        mb = (q.sum_p2 - 2 * q.p_res + 1).mean(); mb0 = (q.sum_q2 - 2 * q.q_res + 1).mean()
        ll = -np.log(np.clip(q.p_res, 1e-9, 1)).mean(); ll0 = -np.log(np.clip(q.q_res, 1e-9, 1)).mean()
        say(f"- 120通り全体: Brier モデル {mb:.4f} ／ 並びの出現率 {mb0:.4f}、対数損失 モデル {ll:.3f} ／ 出現率 {ll0:.3f}")
        say(f"- 予測確率の合計 {q.prob.sum():.1f} に対し実際の的中 {int(q.hit.sum())}（比 {q.hit.sum()/q.prob.sum():.2f}）")
        # 1着の確率（艇ごと）
        rows = []
        for l in range(1, 7):
            rows.append(pd.DataFrame({"p": q[f"p1_{l}"].values, "y": (q.res.str[0] == str(l)).astype(int).values}))
        P = pd.concat(rows); P["bin"] = pd.cut(P.p, [0, .05, .1, .2, .3, .4, .5, .6, .7, .8, 1.01], right=False)
        t = P.groupby("bin", observed=True).agg(n=("y", "size"), pred=("p", "mean"), act=("y", "mean"))
        ece = (t.n * (t.pred - t.act).abs()).sum() / t.n.sum()
        say(f"- 1着確率（艇ごと）: Brier {((P.p-P.y)**2).mean():.4f}、ECE {ece:.4f}。帯ごと（予測→実際）: " +
            "、".join(f"{r.pred:.2f}→{r.act:.2f}(n={r.n})" for _, r in t.iterrows()))
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(5, 5))
        for lab, a, b, col in [("2024-09〜2025-05", "202409", "202505", "#1f77b4"), ("2025-06〜2026-11", "202506", "202611", "#d62728")]:
            q = U[(U.ym >= a) & (U.ym <= b)].copy(); q["bin"] = pd.cut(q.prob, bins, right=False)
            t = q.groupby("bin", observed=True).agg(p=("prob", "mean"), h=("hit", "mean"), n=("hit", "size")); t = t[t.n >= 30]
            ax.plot(t.p, t.h, "o-", color=col, label=lab)
        ax.plot([0, .4], [0, .4], "k--", lw=1); ax.axvline(TH, color="gray", lw=.8)
        ax.set_xlabel("predicted prob of top combo"); ax.set_ylabel("actual hit rate"); ax.legend(); ax.set_title("t3-ml-one-v1 walk-forward reliability")
        fig.tight_layout(); fig.savefig(HERE / "reliability.png", dpi=110)
        say("\n（信頼度曲線: reliability.png、30レース未満の帯は省略）")
    except Exception as e:
        say("図は作れなかった", repr(e))


if __name__ == "__main__":
    main()
    (HERE / "analysis.txt").write_text("\n".join(out) + "\n")
