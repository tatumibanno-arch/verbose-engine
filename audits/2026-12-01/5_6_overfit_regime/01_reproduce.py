"""再現の確認: 3つのロジックの期間別成績（全場／5場除く）。これまでの記録（DEV: lap 824・1.11、score 665・1.16、score4 1,331・1.52、
OOS: lap 644・0.84、score 501・0.66、score4 1,014・0.76）と合うか。"""
import pandas as pd, numpy as np
from common_audit import *
B, R = base()
S = signals(B, R)
S.to_parquet(CACHE + 'signals.parquet')
rows = []
for sig in ('lap', 'score', 'score4'):
    for per in ('OOS', 'DEV', 'POST'):
        for v, m in (('全場', S.jcd.notna()), ('5場除く', ~S.jcd.isin(BAD5))):
            s = S[(S.sig == sig) & (S.per == per) & m]
            rows.append({'sig': sig, 'period': per, 'venues': v, **summ(s)})
T = pd.DataFrame(rows); T.to_csv(OUT + '01_reproduce.csv', index=False, float_format='%.4f')
print(T.to_string())
