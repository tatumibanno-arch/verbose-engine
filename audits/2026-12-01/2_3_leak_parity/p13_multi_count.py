"""監査用: 同じレースで複数の知らせが同じ買い目を出したときの口数。three_signals.py の合算（U=同じ買い目は1点）と、
本番 v20（live_alert.py 599〜613行: 買う知らせの数だけ口数）で合算の回収率がどう変わるか（lap・score・score4、バックテストの買い目）。出力 multi_count.csv"""
import numpy as np, pandas as pd
SP = "/tmp/claude-0/-home-user-verbose-engine/968008a0-6ecf-5641-a3ff-006912b41722/scratchpad/audit23/"
K = ["hd", "jcd", "rno"]; BAD = ["01", "02", "04", "07", "21"]
S = pd.read_parquet(SP + "bt_S.parquet"); S["pay"] = np.where(S.res == S.cb, S.payout, 0)
rows = []
for scope, s in (("全場", S), ("5場除く", S[~S.jcd.isin(BAD)])):
    U = s.drop_duplicates(K + ["cb"])            # v19 まで（1口）
    n = s.groupby(K + ["cb"]).size()
    for lab, x, w in (("同じ買い目は1口（three_signals の U）", U, None), ("知らせの数だけ口数（v20）", s, None)):
        mo = x.groupby(x.hd.str[:6]).apply(lambda q: q.pay.sum() / (100 * len(q)))
        rows.append(dict(範囲=scope, 数え方=lab, 口数=len(x), 回収=round(x.pay.sum() / (100 * len(x)), 4), 勝ち月=f"{(mo > 1).sum()}/{len(mo)}", 最悪月=round(mo.min(), 3),
                         重なった買い目=int((n > 1).sum()), うち3つ重なり=int((n > 2).sum())))
R = pd.DataFrame(rows); R.to_csv("multi_count.csv", index=False); print(R.to_string())
