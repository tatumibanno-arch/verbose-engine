"""監査用: バックテスト scripts/analysis/three_signals.py の "R=lambda s,col" より前をそのまま exec し、
知らせ1〜3 の該当レースと買い目（S1, S2, S3、払戻と結合する前）と材料表 X を保存する。中身は変えない。"""
import os, sys, pandas as pd
os.chdir("/home/user/verbose-engine")
SP = "/tmp/claude-0/-home-user-verbose-engine/968008a0-6ecf-5641-a3ff-006912b41722/scratchpad/audit23/"
src = open("scripts/analysis/three_signals.py").read().split("R=lambda s,col")[0]
g = {}
exec(src, g)
pd.concat([g["S1"], g["S2"], g["S3"]]).to_parquet(SP + "bt_sig.parquet")
g["X"].to_parquet(SP + "bt_X.parquet")
g["S"].to_parquet(SP + "bt_S.parquet")
print(g["S1"].shape, g["S2"].shape, g["S3"].shape, g["S"].shape, g["X"].shape)
