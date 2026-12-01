"""開発期間を選んだことによる見かけの向上の確かめ。
 (1) 逆向き: 未使用期間（2024-03〜2025-05）で同じ探索（F1+F2+F3、線は未使用期間の分布で決める）をして、選ばれた条件が開発期間でどうだったか。
 (2) 順向き: 開発期間で上位だった条件が未使用期間でどうだったか（04 の結果、線は開発期間で固定）。
 (3) 条件の仲間全体の回収率の前後（選ばなくても上がっているか）と、OOS と DEV の回収率の順位相関。"""
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from common_audit import *
from family import build, evaluate
pd.set_option('display.width', 250)
B, R = base(); A = arrays(B, R)
hd = R.hd.values; res = R.res_i.values.astype(np.int16); pay = R.payout.values.astype(float)
oos = (hd >= OOS_A[0]) & (hd <= OOS_A[1])
conds, E = build(A, R, oos)
nc = len(conds)
seg = np.full(len(R), -1)
seg[(hd >= '20240301') & (hd <= '20240930')] = 0; seg[(hd >= '20241001') & (hd <= '20250131')] = 1; seg[(hd >= '20250201') & (hd <= OOS_A[1])] = 2
seg[(hd >= DEV[0]) & (hd <= '20251231')] = 3; seg[(hd >= '20260101') & (hd <= '20260630')] = 4; seg[(hd >= '20260701') & (hd <= DEV[1])] = 5
n, p = evaluate(E, res, pay, seg, 6, nc)
conds['n_oos'] = n[:, :3].sum(1); conds['roi_oos'] = p[:, :3].sum(1) / (100 * np.maximum(conds.n_oos, 1))
for i in range(3):
    conds[f'roi_o{i+1}'] = p[:, i] / (100 * np.maximum(n[:, i], 1))
conds['n_dev'] = n[:, 3:].sum(1); conds['roi_dev'] = p[:, 3:].sum(1) / (100 * np.maximum(conds.n_dev, 1))
conds['pass3_oos'] = (conds.roi_o1 >= 1.05) & (conds.roi_o2 >= 1.0) & (conds.roi_o3 >= 1.0) & (conds.n_oos >= 150)
conds.to_csv(OUT + '09_reverse_conditions.csv', index=False, float_format='%.4f')
ok = conds[conds.n_oos >= 150]
print('== (1) 逆向き: 未使用期間で選んだ上位10（150本以上）→ 開発期間')
print(ok.sort_values('roi_oos', ascending=False).head(10)[['fam', 'desc', 'th', 'n_oos', 'roi_oos', 'roi_o1', 'roi_o2', 'roi_o3', 'n_dev', 'roi_dev']].round(3).to_string())
print('未使用期間の3段ふるい（2024-03〜09 ≥1.05 → 2024-10〜2025-01 ≥1.0 → 2025-02〜05 ≥1.0）を通った本数', int(conds.pass3_oos.sum()))
print(conds[conds.pass3_oos][['fam', 'desc', 'th', 'n_oos', 'roi_oos', 'n_dev', 'roi_dev']].round(3).to_string())
top = ok.sort_values('roi_oos', ascending=False)
for k in (1, 5, 10, 20):
    print(f'未使用期間の上位{k}: 未使用 平均 {top.head(k).roi_oos.mean():.3f} → 開発 平均 {top.head(k).roi_dev.mean():.3f}')
# 3つのロジック（同じ定義）が未使用期間の探索で何位だったか
for nm, f in (('score4', (conds.fam == 'F1') & (conds.desc == 'lap+cho+ex+mo|上位4%')),
              ('lap', (conds.fam == 'F2') & conds.desc.str.contains('順=et') & np.isclose(conds.th, 0.4)),
              ('score', (conds.fam == 'F3') & (conds.desc == 'lap+maw+cho+ex+nw+mo+c2') & (conds.th == 10))):
    r_ = conds[f].iloc[0]; rank = int((ok.roi_oos > r_.roi_oos).sum()) + 1
    print(f'{nm}: 未使用期間の探索での順位 {rank}/{len(ok)}（線={r_.th:.2f}、未使用 {r_.roi_oos:.3f}）')
# (2)(3) 開発期間で線を決めた 04 の表
F = pd.read_csv(OUT + '04_family_conditions.csv')
F = F[(F.n_dev >= 150) & (F.n_oos >= 100)]
print('\n== (2) 順向き: 開発期間の上位 → 未使用期間（線は開発期間で固定）')
t = F.sort_values('roi_dev', ascending=False)
for k in (1, 5, 10, 20, 50):
    print(f'開発期間の上位{k}: 開発 平均 {t.head(k).roi_dev.mean():.3f} → 未使用 平均 {t.head(k).roi_oos.mean():.3f}')
print('\n== (3) 仲間全体（線は開発期間で固定、両期間とも本数あり）', len(F), '通り')
for fam, x in F.groupby('fam'):
    print(f'{fam}: 未使用 平均 {x.roi_oos.mean():.3f} 中央 {x.roi_oos.median():.3f} | 開発 平均 {x.roi_dev.mean():.3f} 中央 {x.roi_dev.median():.3f} | 開発>未使用 の割合 {(x.roi_dev > x.roi_oos).mean():.2f} | 順位相関 {spearmanr(x.roi_oos, x.roi_dev)[0]:.3f}')
print(f'全体: 未使用 平均 {F.roi_oos.mean():.3f} | 開発 平均 {F.roi_dev.mean():.3f} | 順位相関 {spearmanr(F.roi_oos, F.roi_dev)[0]:.3f}')
