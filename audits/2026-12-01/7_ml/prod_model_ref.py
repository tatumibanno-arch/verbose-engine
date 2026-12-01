"""監査 7_ml（参考のみ）: 本番の学習済みモデル data/models/ml3t/（2025-06〜2026-11-30 の全データで学習）を
同じ特徴量にかけたときの数字。2025-06〜2026-11 は学習に使った期間なので成績の証拠にならないことを示すためだけに出す。
モデルは読むだけ（変更しない）。出力: prod_model_ref.txt
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, lightgbm as lgb
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE)); import wf_predict as w
from analyze import ref, BAD
MD = ROOT / "data" / "models" / "ml3t"
meta = json.loads((MD / "meta.json").read_text())
M = {k: lgb.Booster(model_file=str(MD / f"m{k}.txt")) for k in (1, 2, 3)}
X = pd.read_pickle("/tmp/claude-0/-home-user-verbose-engine/968008a0-6ecf-5641-a3ff-006912b41722/scratchpad/ml_audit_X.pkl")
X = X[X.hd >= "20240901"].sort_values(w.KEY + ["lane"])
S = {k: M[k].predict(X[w.FEATS], num_threads=1).reshape(-1, 6) for k in (1, 2, 3)}
pr = w.combos(S[1], S[2], S[3]); names = [f"{i+1}-{j+1}-{k+1}" for i, j, k in w.PERMS]
f = X.drop_duplicates(w.KEY)[w.KEY + ["res", "payout", "et_n", "ym"]].reset_index(drop=True)
f["prob"] = pr.max(1); f["combo"] = [names[b] for b in pr.argmax(1)]
f["hit"] = (f.res == f.combo).astype(int); f["ret"] = np.where(f.hit == 1, f.payout, 0.0)
lanes = f.combo.str.split("-").apply(lambda x: {int(y) for y in x})
f["refund"] = np.array([bool(ref.get((h, j, r), set()) & l) for h, j, r, l in zip(f.hd, f.jcd, f.rno, lanes)]) | f.res.isna().values
B = f[(f.et_n >= 5) & (f.prob >= 0.16) & ~f.refund]
out = [f"本番モデル meta: trained_to={meta['trained_to']} rows={meta['rows']}", "| 期間 | 場 | 本数 | 的中率 | 回収率 | 1本抜き |", "|---|---|---|---|---|---|"]
for lab, a, b in [("2024-09〜2025-05（学習外・ST無し）", "202409", "202505"), ("2025-06〜2026-01（学習に使用）", "202506", "202601"),
                  ("2026-02〜07（学習に使用）", "202602", "202607"), ("2026-08〜11（学習に使用）", "202608", "202611")]:
    for vn, q in (("全場", B), ("5場除く", B[~B.jcd.isin(BAD)])):
        q = q[(q.ym >= a) & (q.ym <= b)]; n = len(q)
        if n == 0: out.append(f"| {lab} | {vn} | 0 | | | |"); continue
        out.append(f"| {lab} | {vn} | {n} | {q.hit.mean():.3f} | {q.ret.sum()/(100*n):.3f} | {(q.ret.sum()-q.ret.max())/(100*n):.3f} |")
print("\n".join(out)); (HERE / "prod_model_ref.txt").write_text("\n".join(out) + "\n")
