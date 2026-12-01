"""監査 7_ml: 前処理の一致とリークの確かめ。
1) この監査の build と本番 ml3t.build を同じ入力にかけて完全一致か
2) 本番の学習フレーム（ml3t.training_frame、DB から）と、この監査が生データから作った特徴量が同じか（2025-06〜2026-11 の重なり）
3) レース内の順位・差が他のレースの影響を受けないか（1レースずつ計算したものと全体で計算したものの一致）
4) c2r の期の最終日 < 開催日
5) 学習データの最終日 < 予測月の1日（trainlog から）
出力: leak_checks.txt
"""
import sys, os
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(ROOT / "scripts"))
import wf_predict as w
PK = "/tmp/claude-0/-home-user-verbose-engine/968008a0-6ecf-5641-a3ff-006912b41722/scratchpad/ml_audit_X.pkl"
out = []
def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); out.append(s)

X = pd.read_pickle(PK) if os.path.exists(PK) else w.load(0)
import ml3t
say("== 1) 定義の一致: FEATS", w.FEATS == ml3t.FEATS, "PARAMS", w.PARAMS == ml3t.PARAMS, "PERMS", w.PERMS == ml3t.PERMS)
base = X[w.KEY + ["lane"] + w.RAW].copy()
A = w.build(base); B = ml3t.build(base)
mx = max(float(np.nanmax(np.abs(A[c].values - B[c].values))) if A[c].notna().any() else 0 for c in w.FEATS)
nan_same = all((A[c].isna() == B[c].isna()).all() for c in w.FEATS)
say("   build の差の最大", mx, "欠けの位置も一致", nan_same)
rng = np.random.default_rng(0); s = rng.random((50, 6)); s2 = rng.random((50, 6)); s3 = rng.random((50, 6))
say("   combos の差の最大", float(np.abs(w.combos(s, s2, s3) - ml3t.combos(s, s2, s3)).max()),
    "120通りの和=1:", bool(np.allclose(w.combos(s, s2, s3).sum(1), 1)))

say("== 3) レース内だけで計算しているか（無作為200レースを1レースずつ build）")
ks = X.drop_duplicates(w.KEY).sample(200, random_state=1)[w.KEY]
sub = base.merge(ks, on=w.KEY)
one = pd.concat([w.build(g) for _, g in sub.groupby(w.KEY)]).sort_values(w.KEY + ["lane"]).reset_index(drop=True)
allb = A.merge(ks, on=w.KEY).sort_values(w.KEY + ["lane"]).reset_index(drop=True)
d = max(float(np.nanmax(np.abs(one[c].values - allb[c].values))) if one[c].notna().any() else 0 for c in w.FEATS)
say("   1レースずつ と 全体 の差の最大", d)

say("== 4) c2r の期")
pe = X.c2r_period_end.dropna().astype(str)
say("   期別成績が見つかった艇の割合", round(X.c2r_found.mean(), 5), " 期の最終日 >= 開催日 の行数", int((pe >= X.loc[pe.index, "hd"]).sum()))
lagd = (pd.to_datetime(X.hd) - pd.to_datetime(X.c2r_period_end)).dt.days
say("   開催日 − 期の最終日（日）: 最小", lagd.min(), " 46日以下（発表前の可能性）の割合", round((lagd <= 46).mean(), 3))

say("== 2) 本番の学習フレーム（DB）との一致（2025-06〜2026-11）")
try:
    os.chdir(ROOT)
    P, _ = ml3t.training_frame()
    P["jcd"] = P.jcd.astype(str).str.zfill(2); P["hd"] = P.hd.astype(str); P["rno"] = P.rno.astype(int); P["lane"] = P.lane.astype(int)
    M = X.merge(P, on=w.KEY + ["lane"], suffixes=("", "_p"))
    say("   本番フレームの行", len(P), " この監査と重なる行", len(M), f"（本番側の {len(M)/len(P):.4f}）")
    for c in w.FEATS + ["pos"]:
        if c == "lane": continue
        a, b = M[c].astype(float), M[c + "_p"].astype(float)
        both = a.notna() & b.notna()
        say(f"   {c:12s} 一致率 {(np.isclose(a[both], b[both], atol=1e-6)).mean():.5f}  差の最大 {float(np.abs(a[both]-b[both]).max()):.4f}  欠け(監査/本番) {int(a.isna().sum())}/{int(b.isna().sum())}  片方だけ欠け {int((a.isna()^b.isna()).sum())}")
    onlyP = P.merge(X[w.KEY + ["lane"]], on=w.KEY + ["lane"], how="left", indicator=True)
    say("   本番フレームにあって監査に無い行", int((onlyP._merge == "left_only").sum()))
    Xs = X[X.hd >= "20250601"]
    onlyX = Xs.merge(P[w.KEY + ["lane"]], on=w.KEY + ["lane"], how="left", indicator=True)
    say("   監査（払戻あり）にあって本番に無い行", int(((onlyX._merge == "left_only") & Xs.res.notna().values).sum()))
except Exception as e:
    say("   本番フレームを作れなかった:", repr(e))

say("== 5) 学習の最終日 < 予測月の1日")
for v in "ABC":
    f = HERE / f"trainlog_{v}.csv"
    if f.exists():
        t = pd.read_csv(f, dtype=str)
        ok = (t.train_to < t.ym + "01").all()
        say(f"   {v}: 月数 {len(t)} すべて満たす {ok}  学習開始 {t.train_from.min()}")
(HERE / "leak_checks.txt").write_text("\n".join(out) + "\n")
