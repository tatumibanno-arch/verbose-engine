"""(B) オッズ市場の変化。確定（締切時）オッズは 2025-03 以降だけ。買う時点のオッズとは違う（確定オッズ）。
買い目の確定オッズ、売れ方から見た当たる確率 q（1/オッズを120通りで足して1にしたもの）、実際の的中を、
 前＝2025-03〜04（2か月だけ）／境＝2025-05／後＝2025-06〜2026-11 で比べる。ロジックの買い目と、線を緩めた広い母集団の両方。"""
import numpy as np, pandas as pd
from common_audit import *
B, R = base(); A = arrays(B, R)
z = np.load(CACHE + 'odds_dev.npz'); OD = z['od']; has = z['has']
inv = 1 / np.where(np.isnan(OD), np.inf, OD); over = inv.sum(1); q = inv / np.where(over > 0, over, 1)[:, None]
hd = R.hd.values; res_i = R.res_i.values
def per(h):
    return np.select([h < '20250301', h < '20250501', h < '20250601'], ['-', 'A 2025-03〜04', 'B 2025-05'], 'C 2025-06〜2026-11')
# 払戻と確定オッズの整合
hit_odds = OD[np.arange(len(R)), res_i] * 100
m = has; rat = R.payout.values[m] / hit_odds[m]
print('払戻 ÷（確定オッズ×100）: 中央値', np.median(rat).round(4), ' 0.9〜1.1 の割合', ((rat > .9) & (rat < 1.1)).mean().round(4), ' 件数', m.sum())
ok = (A['n_lap'] >= 5) & (A['n_et'] >= 5)
pools = {}
for nm, cols, ths in (('score', SIG_DEF['score'], (6.0, 10.0)), ('score4', SIG_DEF['score4'], (3.0, 5.5))):
    r, g, cb = score_pick(A, cols, ok)
    for th in ths:
        mm = g >= th; pools[f'{nm} 線{th}'] = (r[mm], cb[mm])
r, g, cb = lap_pick(A, 'et')
for th in (0.0, 0.4):
    mm = g >= th; pools[f'lap 線{th}'] = (r[mm], cb[mm])
rows = []
for nm, (r, cb) in pools.items():
    v = has[r] & ~np.isin(R.jcd.values[r], BAD5)
    r, cb = r[v], cb[v]
    d = pd.DataFrame({'per': per(hd[r]), 'q': q[r, cb], 'odds': OD[r, cb], 'hit': res_i[r] == cb, 'pay': np.where(res_i[r] == cb, R.payout.values[r], 0)})
    for p, x in d.groupby('per'):
        if p == '-':
            continue
        rows.append({'pool': nm, 'period': p, 'n': len(x), 'expected_hit(q)': x.q.mean(), 'actual_hit': x.hit.mean(), 'actual/expected': x.hit.mean() / x.q.mean(),
                     'odds_median': x.odds.median(), 'odds_mean': x.odds.mean(), 'odds_p25': x.odds.quantile(.25), 'odds_p75': x.odds.quantile(.75),
                     'roi': x.pay.sum() / (100 * len(x)), 'market_roi(Σq·odds)': (x.q * x.odds).mean()})
T = pd.DataFrame(rows); T.to_csv(OUT + '07_odds_prepost.csv', index=False, float_format='%.4f')
pd.set_option('display.width', 250); print(T.round(3).to_string())
# 市場全体: 1/オッズの合計（＝控除の逆）、月別
mo = pd.DataFrame({'ym': R.hd.str[:6].values[has], 'overround': over[has]}).groupby('ym').overround.median()
print('\n1/オッズの合計（中央値）月別', mo.round(4).to_dict())
mo.to_csv(OUT + '07_overround_monthly.csv', float_format='%.4f')
