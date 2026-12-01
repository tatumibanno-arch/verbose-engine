"""監査用: p8 で取り出した本番の判定時の表（ml3t.judge の build 結果、1レース6行・艇番順）に、本番モデル（data/models/ml3t/）で
まとめて予測をかけ、ml3t.judge と同じ計算（combos → argmax → 0.16 以上）で買い目を出す。予測は行ごとなので、
1レースずつ judge を呼ぶのと同じ結果になる（20261120 の全レースで judge を直接呼んだ結果と突き合わせて確かめる）。
出力 scratchpad/audit23/ml_serve_picks.parquet"""
import sys, glob, numpy as np, pandas as pd
sys.path.insert(0, "/home/user/verbose-engine/scripts")
import ml3t  # noqa: E402
SP = "/tmp/claude-0/-home-user-verbose-engine/968008a0-6ecf-5641-a3ff-006912b41722/scratchpad/audit23/"
S = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(SP + "mlf/serve_*.parquet"))]).sort_values(["hd", "jcd", "rno", "lane"])
models, meta = ml3t.load_models()
for k in (1, 2, 3):
    S[f"s{k}"] = models[k].predict(S[ml3t.FEATS])
g = S.groupby(["hd", "jcd", "rno"], sort=False)
assert (g.size() == 6).all()
keys = g.size().reset_index()[["hd", "jcd", "rno"]]
s = [S[f"s{k}"].values.reshape(-1, 6) for k in (1, 2, 3)]
pr = ml3t.combos(*s); i = pr.argmax(1)
keys["ml_prob_raw"] = pr.max(1)
keys["ml_best"] = [f"{ml3t.PERMS[x][0]+1}-{ml3t.PERMS[x][1]+1}-{ml3t.PERMS[x][2]+1}" for x in i]
keys["ml"] = np.where(keys.ml_prob_raw >= 0.16, keys.ml_best, "")
keys.to_parquet(SP + "ml_serve_picks.parquet")
print(len(keys), "races", (keys.ml != "").sum(), "picks")
t = pd.read_parquet(SP + "test.parquet")   # 20261120 を judge で直接（p2 の最初の版、下限 0.16 と 0）
m = t.merge(keys, on=["hd", "jcd", "rno"], suffixes=("_judge", "_batch"))
m = m[m.ml_judge != "wait"]
print("20261120 judge と一致: ml", (m.ml_judge == m.ml_batch).sum(), "/", len(m), " ml_best", (m.ml_best_judge == m.ml_best_batch).sum(),
      " prob 差の最大", float((m.ml_prob - m.ml_prob_raw.round(3)).abs().max()))
