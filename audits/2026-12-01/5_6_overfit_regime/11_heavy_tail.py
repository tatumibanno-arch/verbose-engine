"""大当たり（50倍以上）の寄与。条件の仲間全体（線は開発期間で固定、04 と同じ 821 通り）で、払戻を50倍で頭打ちにしたときの前後。
3つのロジックの 50倍以上の本数・前後。"""
import numpy as np, pandas as pd
from common_audit import *
from family import build, evaluate
B, R = base(); A = arrays(B, R)
hd = R.hd.values; res = R.res_i.values.astype(np.int16); pay = R.payout.values.astype(float)
dev = (hd >= DEV[0]) & (hd <= DEV[1])
conds, E = build(A, R, dev)
seg = np.full(len(R), -1); seg[(hd >= OOS_A[0]) & (hd <= OOS_A[1])] = 0; seg[dev] = 1
out = {}
for nm, pp in (('そのまま', pay), ('50倍で頭打ち', np.minimum(pay, 5000)), ('30倍で頭打ち', np.minimum(pay, 3000))):
    n, p = evaluate(E, res, pp, seg, 2, len(conds))
    roi = p / (100 * np.maximum(n, 1)); ok = (n[:, 1] >= 150) & (n[:, 0] >= 100)
    out[nm] = {'未使用 平均': roi[ok, 0].mean(), '開発 平均': roi[ok, 1].mean(), '差': roi[ok, 1].mean() - roi[ok, 0].mean(),
               '開発>未使用 の割合': (roi[ok, 1] > roi[ok, 0]).mean(), '条件数': int(ok.sum())}
    for k, c in (('lap', 769), ('score', 814), ('score4', 328)):
        out[nm][f'{k} 未使用'] = roi[c, 0]; out[nm][f'{k} 開発'] = roi[c, 1]
T = pd.DataFrame(out).T; T.to_csv(OUT + '11_heavy_tail_family.csv', float_format='%.4f'); print(T.round(3).to_string())
S = pd.read_parquet(CACHE + 'signals.parquet')
S['big'] = S.pay >= 5000; S['era'] = np.where(S.hd < '20250501', 'pre', 'post')
x = S[~S.jcd.isin(BAD5)].groupby(['sig', 'era']).agg(n=('pay', 'size'), hits=('pay', lambda v: (v > 0).sum()), big50=('big', 'sum'),
                                                     big30=('pay', lambda v: (v >= 3000).sum()), max_pay=('pay', 'max'))
print(x.to_string()); x.to_csv(OUT + '11_big_hits.csv')
print(S[S.big].sort_values('hd')[['hd', 'jcd', 'rno', 'sig', 'cb', 'pay']].to_string())
