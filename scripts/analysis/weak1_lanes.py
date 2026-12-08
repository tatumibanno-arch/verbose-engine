"""weak1 追加: ①が弱い条件で、単勝を艇ごとに見る（どの艇にお金が流れていないか）"""
import numpy as np, pandas as pd
SC = "/tmp/claude-0/-home-user-verbose-engine/968008a0-6ecf-5641-a3ff-006912b41722/scratchpad"
F = pd.read_pickle(f"{SC}/weak1.pkl"); ym = F.hd.str[:6]
tw = F.tw.astype(str).str.split("-").str[0].astype(int); dq = lambda c, q: F.loc[ym<="202412", c].quantile(q)
C = {"全レース": pd.Series(True, index=F.index),
     "①1コース1着率(365日) 下位20%": F["①1コース1着率(365日)"] <= dq("①1コース1着率(365日)", .2),
     "①1コース4着以下率 上位10%": F["①1コース4着以下率(365日)"] >= dq("①1コース4着以下率(365日)", .9),
     "他の最大勝率−① 上位10%": F["他の最大勝率−①"] >= dq("他の最大勝率−①", .9),
     "①期1コース1着率 下位10%": F["①期1コース1着率"] <= dq("①期1コース1着率", .1)}
for per, pm in (("探す2024", ym<="202412"), ("確かめる2025-01〜", ym>="202501")):
    print(f"■ {per}  単勝の回収率（艇ごと）と①の1着率")
    rows = []
    for nm, m in C.items():
        mm = m & pm; n = mm.sum()
        rows.append([nm, n, round((tw[mm]==1).mean(),3)] + [round(F.tp[mm & (tw==L)].sum()/(n*100),2) for L in range(1,7)])
    print(pd.DataFrame(rows, columns=["条件","R","①1着率","①","②","③","④","⑤","⑥"]).to_string(index=False)); print()
