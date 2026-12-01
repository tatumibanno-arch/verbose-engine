"""(B) データ取得条件の違い: 場ごと・半年ごとに、オリ展の有無・欠け率・平均値、展示タイムの欠け、モーター2連率・枠の2連率の欠け。
前（2024-03〜2025-04）と後（2025-05〜）で中身が変わっていないか。"""
import numpy as np, pandas as pd
from common_audit import *
pd.set_option('display.width', 250)
B = load_boats()
B['h'] = np.where(B.hd < '20250501', 'pre', 'post')
g = B.groupby(['jcd', 'h']).agg(boats=('lane', 'size'), lap_ok=('lap', lambda x: x.notna().mean()), maw_ok=('mawari', lambda x: x.notna().mean()),
                                cho_ok=('chokusen', lambda x: x.notna().mean()), et_ok=('et', lambda x: x.notna().mean()),
                                c2_ok=('c2r', lambda x: x.notna().mean()), lap_mean=('lap', 'mean'), maw_mean=('mawari', 'mean'), cho_mean=('chokusen', 'mean'), et_mean=('et', 'mean'))
W = g.unstack('h'); W.to_csv(OUT + '10_data_by_venue.csv', float_format='%.4f')
print(W[[('lap_ok', 'pre'), ('lap_ok', 'post'), ('maw_ok', 'pre'), ('maw_ok', 'post'), ('cho_ok', 'pre'), ('cho_ok', 'post'), ('lap_mean', 'pre'), ('lap_mean', 'post'), ('maw_mean', 'pre'), ('maw_mean', 'post')]].round(3).to_string())
# 場ごとに「前後の平均の差」が大きいもの
d = (W['lap_mean']['post'] - W['lap_mean']['pre']).abs().sort_values(ascending=False)
print('一周の平均の前後差（秒、大きい順）', d.head(6).round(3).to_dict())
d = (W['maw_mean']['post'] - W['maw_mean']['pre']).abs().sort_values(ascending=False)
print('まわり足の平均の前後差（秒、大きい順）', d.head(6).round(3).to_dict())
# 判定に使えるレース（lap≥5 かつ 展示≥5）の割合、月別
B['ym'] = B.hd.str[:6]
r = B.groupby(['hd', 'jcd', 'rno', 'ym']).agg(nl=('lap', 'count'), n_et=('et', 'count')).reset_index()
r['usable'] = (r.nl >= 5) & (r.n_et >= 5)
u = r.groupby('ym').usable.mean(); u.to_csv(OUT + '10_usable_monthly.csv', float_format='%.4f')
print('判定できるレースの割合（月別）', u.round(3).to_dict())
