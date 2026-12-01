"""(B) 変化の中身を、ロジックに選ばれたレースに限らず全レースで見る（選び方の偶然を受けない確かめ）。
 (1) ①が1着のレースで、2着と3着の艇のどちらが公式展示タイムが速いか → 「展示の速い方が先着」の割合（同タイムは除く）を月別に。
 (2) 同じく一周（lap）の速い方が先着する割合。
 (3) 一周1位の艇の1着率、①が一周1位のときの①1着率。
 (4) 「①が4項目点数1位・4位−3位の差≥線」の母集団で、選んだ2艇が2・3着に入る率（順不同）。
これらは結果側の性質なので、変化があれば「レースの中身／データ」の変化、無ければ「売れ方（配当）」側か偶然。"""
import numpy as np, pandas as pd
from common_audit import *
B, R = base(); A = arrays(B, R)
pos = np.full((len(R), 6), np.nan); pos[(B.rid.values, B.lane.values - 1)] = B.position.values
res = R.res.values
f1 = np.array([int(x[0]) for x in res]); f2 = np.array([int(x[2]) for x in res]); f3 = np.array([int(x[4]) for x in res])
rr = np.arange(len(R))
e2 = A['et'][rr, f2 - 1]; e3 = A['et'][rr, f3 - 1]; l2 = A['lap'][rr, f2 - 1]; l3 = A['lap'][rr, f3 - 1]
D = pd.DataFrame({'ym': R.hd.str[:6].values, 'jcd': R.jcd.values, 'h1': f1 == 1,
                  'et_ok': (~np.isnan(e2)) & (~np.isnan(e3)) & (e2 != e3), 'et_win': e2 < e3,
                  'lap_ok': (~np.isnan(l2)) & (~np.isnan(l3)) & (l2 != l3), 'lap_win': l2 < l3})
L = np.where(np.isnan(A['lap']), np.inf, A['lap']); o = np.argsort(L, 1, kind='stable'); haslap = A['n_lap'] >= 5
D['lap1_win'] = (o[:, 0] + 1 == f1); D['haslap'] = haslap; D['one_lap1'] = haslap & (o[:, 0] == 0)
ok = (A['n_lap'] >= 5) & (A['n_et'] >= 5)
r, g, cb = score_pick(A, SIG_DEF['score4'], ok)
pr = np.array(COMBOS)[cb]
D['s4_pop'] = False; D.loc[r[g >= 3.0], 's4_pop'] = True
D['s4_pair'] = False
pair_hit = np.array([(res[i][0] == '1') and (sorted(res[i][2::2]) == sorted(p[2::2])) for i, p in zip(r, pr)])
D.loc[r[(g >= 3.0) & pair_hit], 's4_pair'] = True
D['s4_order'] = False
D.loc[r[(g >= 3.0) & (res[r] == pr)], 's4_order'] = True
x = D[~D.jcd.isin(BAD5)]
M = pd.DataFrame({
    'races': x.groupby('ym').size(),
    '①1着': x.groupby('ym').h1.mean(),
    '展示の速い方が先着（①1着・2/3着）': x[x.h1 & x.et_ok].groupby('ym').et_win.mean(),
    'n_et': x[x.h1 & x.et_ok].groupby('ym').size(),
    '一周の速い方が先着（①1着・2/3着）': x[x.h1 & x.lap_ok].groupby('ym').lap_win.mean(),
    '一周1位の艇が1着': x[x.haslap].groupby('ym').lap1_win.mean(),
    '①一周1位のとき①1着': x[x.one_lap1].groupby('ym').h1.mean(),
    'score4母集団(線3)の本数': x[x.s4_pop].groupby('ym').size(),
    'score4母集団: 2艇が2・3着': x[x.s4_pop].groupby('ym').s4_pair.mean(),
    'score4母集団: 順番まで': x[x.s4_pop].groupby('ym').s4_order.mean(),
})
M.to_csv(OUT + '06_mechanism_monthly.csv', float_format='%.4f')
M['era'] = np.where(M.index < '202505', 'pre(〜2025-04)', 'post(2025-05〜)')
# 重みつきの前後
def wmean(col, ncol):
    return None
print(M.round(3).to_string())
agg = {}
for e, y in x.assign(era=np.where(x.ym < '202505', 'pre', 'post')).groupby('era'):
    agg[e] = {'①1着': y.h1.mean(), '展示の速い方が先着': y[y.h1 & y.et_ok].et_win.mean(), 'n展示': int((y.h1 & y.et_ok).sum()),
              '一周の速い方が先着': y[y.h1 & y.lap_ok].lap_win.mean(), '一周1位が1着': y[y.haslap].lap1_win.mean(),
              '①一周1位で①1着': y[y.one_lap1].h1.mean(), 'score4母集団 本数': int(y.s4_pop.sum()),
              'score4母集団 2艇が2・3着': y[y.s4_pop].s4_pair.mean(), 'score4母集団 順番まで': y[y.s4_pop].s4_order.mean()}
A2 = pd.DataFrame(agg).T; A2.to_csv(OUT + '06_mechanism_prepost.csv', float_format='%.4f'); print(A2.round(4).to_string())
