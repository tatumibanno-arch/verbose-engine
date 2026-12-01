"""配列版の判定が pandas 版（01_reproduce）と同じ買い目を出すかの確認。"""
import numpy as np, pandas as pd
from common_audit import *
B, R = base(); A = arrays(B, R)
S = pd.read_parquet(CACHE + 'signals.parquet')
ok = (A['n_lap'] >= 5) & (A['n_et'] >= 5)
for sig in ('score', 'score4'):
    r, g, cb = score_pick(A, SIG_DEF[sig], ok); m = g >= SIG_TH[sig]
    x = pd.DataFrame({'rid': r[m], 'cb2': np.array(COMBOS)[cb[m]]}).merge(S[S.sig == sig][['rid', 'cb']], on='rid', how='outer')
    print(sig, len(x), '一致', (x.cb == x.cb2).sum())
r, g, cb = lap_pick(A); m = g >= 0.4
x = pd.DataFrame({'rid': r[m], 'cb2': np.array(COMBOS)[cb[m]]}).merge(S[S.sig == 'lap'][['rid', 'cb']], on='rid', how='outer')
print('lap', len(x), '一致', (x.cb == x.cb2).sum())
