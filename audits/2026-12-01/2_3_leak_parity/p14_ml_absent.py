"""監査用: その4（本番モデル・本番の判定表）の買い目に、オリ展も展示タイムも無い艇（欠場など）が入っていないか。
ml3t.judge は常に6艇の行を作るので、いない艇にも確率が付く。出力 ml_absent_lane.csv"""
import glob, pandas as pd, numpy as np
SP = "/tmp/claude-0/-home-user-verbose-engine/968008a0-6ecf-5641-a3ff-006912b41722/scratchpad/audit23/"
S = pd.concat([pd.read_parquet(f) for f in glob.glob(SP + "mlf/serve_*.parquet")])
absent = S[S.lap.isna() & S.et.isna()][["hd", "jcd", "rno", "lane"]]
M = pd.read_parquet(SP + "ml_serve_picks.parquet")
a = absent.groupby(["hd", "jcd", "rno"]).lane.apply(set).rename("absent").reset_index()
x = M.merge(a, on=["hd", "jcd", "rno"], how="left")
x["pick_has_absent"] = [isinstance(s, set) and any(int(ch) in s for ch in cb.split("-")) for s, cb in zip(x.absent, x.ml_best)]
print("オリ展・展示とも無い艇がいるレース", int(x.absent.notna().sum()), " その最有力の並びに入っている", int(x.pick_has_absent.sum()),
      " 0.16 以上（買う）で入っている", int((x.pick_has_absent & (x.ml != "")).sum()))
x[x.pick_has_absent].drop(columns="absent").to_csv("ml_absent_lane.csv", index=False)
print("その4 本番モデルの買う数（2025-06〜2026-11、学習に使った期間なので成績の評価には使えない）", int((M.ml != "").sum()), " 1日平均", round((M.ml != "").sum() / M.hd.nunique(), 2))
