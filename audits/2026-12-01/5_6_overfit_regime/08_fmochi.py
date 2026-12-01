"""(B) F持ち（今の期＝5/1〜10/31・11/1〜4/30 の中で、レース日より前にフライング（result_codes の code=F）がある選手）。
result_codes は 2024-03 から → 2024-03〜04 のレースは期の始め（2023-11）からのFが分からないので除く（2024-05 以降だけ）。
2025-04-01 のフライング罰則強化（notes/timeline.md）の前後で、(1) F持ちの割合・F持ちの本番ST、(2) 3つのロジック（5場除く）を
「①以外にF持ちがいるか」で分けた成績、を比べる。"""
import numpy as np, pandas as pd
from common_audit import *
pd.set_option('display.width', 250)
C = pd.read_csv(RAW + 'result_codes.csv', dtype={'hd': str, 'jcd': str, 'racer_no': str, 'code': str})
F = C[C.code == 'F'][['hd', 'racer_no']].copy()
def term_start(hd):
    y = hd.str[:4].astype(int); m = hd.str[4:6].astype(int)
    ys = np.where(m >= 11, y, np.where(m >= 5, y, y - 1)); ms = np.where((m >= 5) & (m <= 10), 5, 11)
    return pd.Series([f'{a}{b:02d}01' for a, b in zip(ys, ms)], index=hd.index)
F['ts'] = term_start(F.hd)
B, R = base()
B = B[B.hd >= '20240501'].copy(); B['ts'] = term_start(B.hd)
# 期ごとに、選手の F の日付の並び → レース日より前の数
F = F.sort_values('hd')
fd = F.groupby(['racer_no', 'ts']).hd.apply(list).to_dict()
import bisect
B['fcnt'] = [bisect.bisect_left(fd.get((r, t), []), h) for r, t, h in zip(B.racer_no.values, B.ts.values, B.hd.values)]
B['F'] = B.fcnt > 0
# (1) 全体
C['st'] = pd.to_numeric(C.st, errors='coerce')
Bs = B.merge(C[['hd', 'jcd', 'rno', 'lane', 'st']].assign(rno=lambda d: d.rno.astype(int)), on=['hd', 'jcd', 'rno', 'lane'], how='left', suffixes=('', '_race'))
Bs['era'] = np.where(Bs.hd < '20250401', 'pre(2024-05〜2025-03)', 'post(2025-04〜)')
g = Bs.groupby(['era', 'F']).agg(boats=('lane', 'size'), race_st_mean=('st_race', 'mean'), win=('position', lambda x: (x == 1).mean()))
print('== F持ちの艇（全レース）'); print(g.round(4).to_string())
print('F持ちの割合', Bs.groupby('era').F.mean().round(4).to_dict())
g.to_csv(OUT + '08_fmochi_overall.csv', float_format='%.4f')
# (2) ロジック × ①以外のF持ち
S = pd.read_parquet(CACHE + 'signals2.parquet')
oth = B[B.lane != 1].groupby('rid').F.sum().rename('f_other'); one = B[B.lane == 1].set_index('rid').F.rename('f_one')
S = S.merge(oth, left_on='rid', right_index=True, how='inner').merge(one, left_on='rid', right_index=True, how='left')
S = S[~S.jcd.isin(BAD5)]
S['era'] = np.where(S.hd < '20250501', 'pre(2024-05〜2025-04)', 'post(2025-05〜)')
S['grp'] = np.where(S.f_other > 0, '①以外にF持ちあり', '①以外にF持ちなし')
rows = []
for sig in ('lap', 'score', 'score4', 'all3'):
    s = S if sig == 'all3' else S[S.sig == sig]
    for (e, gname), x in s.groupby(['era', 'grp']):
        rows.append({'sig': sig, 'era': e, 'group': gname, **summ(x)})
T = pd.DataFrame(rows); T.to_csv(OUT + '08_fmochi_signals.csv', index=False, float_format='%.4f')
print(T[['sig', 'era', 'group', 'n', 'hit_rate', 'roi', 'roi_ex3', 'hit_pay_median']].round(3).to_string())
# F持ちありのレースの割合（ロジックの中で）
print('ロジックのレースで①以外にF持ちがいる割合', S.groupby(['sig', 'era']).f_other.apply(lambda x: (x > 0).mean()).round(3).to_dict())
