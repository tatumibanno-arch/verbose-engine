"""監査用: その4 の本番モデルが「今のコード＋今のデータ」で再現できるか、と、学習表の 11/24〜11/30 の欠け
（ob_ent.parquet が 11/23 までのため勝率・モーター・c2r が欠けたまま学習）を直すと買い目がいくつ変わるか。
 (1) ml3t.training_frame() の表で ml3t.fit（seed=1）→ 本番の判定表に予測 → data/models/ml3t の予測と比べる
 (2) 学習表の特徴量を本番の判定表（serve）に置き換えて fit → 同じく比べる
どちらも学習期間の中なので、回収率の評価には使わない（数だけ）。出力 ml_retrain.csv"""
import sys, glob, numpy as np, pandas as pd, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, "/home/user/verbose-engine/scripts")
import ml3t
SP = "/tmp/claude-0/-home-user-verbose-engine/968008a0-6ecf-5641-a3ff-006912b41722/scratchpad/audit23/"
K = ["hd", "jcd", "rno", "lane"]
S = pd.concat([pd.read_parquet(f) for f in glob.glob(SP + "mlf/serve_*.parquet")]).sort_values(K)
S["hd"] = S.hd.astype(str)
T, _ = ml3t.training_frame(); T["hd"] = T.hd.astype(str); T["jcd"] = T.jcd.astype(str); T["rno"] = T.rno.astype(int); T["lane"] = T.lane.astype(int)
T = T[T.hd <= "20261130"]
def picks(models):
    s = [models[k].predict(S[ml3t.FEATS]).reshape(-1, 6) for k in (1, 2, 3)]
    pr = ml3t.combos(*s); i = pr.argmax(1)
    return np.array([f"{ml3t.PERMS[x][0]+1}-{ml3t.PERMS[x][1]+1}-{ml3t.PERMS[x][2]+1}" for x in i]), pr.max(1)
base_c, base_p = picks(ml3t.load_models()[0])
rows = []
m1 = ml3t.fit(T); c1, p1 = picks(m1)
T2 = S.drop(columns=[c for c in S.columns if c in ("pos",)]).merge(T[K + ["pos"]], on=K)
m2 = ml3t.fit(T2); c2, p2 = picks(m2)
b = base_p >= 0.16
T3 = T.sort_values(K)   # 対照: 欠けは直さず、行の並びだけ (2) と同じにする（bagging は行の並びで変わるため）
m3 = ml3t.fit(T3); c3, p3 = picks(m3)
for lab, cc, pp in (("(1) 今の学習表で学び直し", c1, p1), ("(2) 学習表の欠けを直して学び直し", c2, p2), ("(3) 対照: 欠けは直さず行の並びだけ(2)と同じ", c3, p3)):
    nb = pp >= 0.16
    rows.append(dict(比較=lab, 学習の行=len(T2) if lab.startswith("(2)") else len(T), レース=len(cc), 最有力の並びが同じ=int((cc == base_c).sum()),
                     確率の差の最大=float(np.abs(pp - base_p).max()), 本番モデルの買う数=int(b.sum()), 学び直しの買う数=int(nb.sum()),
                     買う集合が同じ=int((b & nb & (cc == base_c)).sum()), 本番だけ買う=int((b & ~(nb & (cc == base_c))).sum()), 学び直しだけ買う=int((nb & ~(b & (cc == base_c))).sum())))
R = pd.DataFrame(rows); R.to_csv("ml_retrain.csv", index=False); print(R.to_string())
