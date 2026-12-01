"""(A) 多数の条件を試すと偶然どの程度の回収率が出るか。
帰無の世界 N1: 3連単の結果（着順の組と払戻）を「同じ日・同じ場」のレースどうしで入れ替える（材料と結果のつながりを切る。払戻の分布・その日の荒れ方は残る）。
帰無の世界 N2: 締切時（確定）オッズの売れ方どおりに結果を引き直す（q ∝ 1/オッズ、払戻＝オッズ×100）。売れ方以上の当たりが無い世界。
どちらの世界でも、開発期間（2025-06-01〜2026-11-23）で同じ 823 通り前後の条件を試し、
 (1) 一番良い回収率（150本以上）、(2) score_search と同じ3段ふるい（探す 2025-06〜12 ≥1.05 → 確かめる 2026-01〜06 ≥1.0 → 最後 2026-07〜11-23 ≥1.0）を通る本数、
 (3) 3つのロジックそのもの（選ばず1本だけ見たとき）の回収率 を記録し、実際の値と比べる。"""
import sys, time, numpy as np, pandas as pd
from common_audit import *
from family import build, evaluate
NW = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
B, R = base(); A = arrays(B, R)
hd = R.hd.values
dev = (hd >= DEV[0]) & (hd <= DEV[1])
conds, E = build(A, R, dev)
nc = len(conds)
print('条件の数', nc, conds.fam.value_counts().to_dict(), '疎な表', len(E))
seg = np.full(len(R), -1); seg[(hd >= '20250601') & (hd <= '20251231')] = 0; seg[(hd >= '20260101') & (hd <= '20260630')] = 1; seg[(hd >= '20260701') & (hd <= DEV[1])] = 2
res = R.res_i.values.astype(np.int16); pay = R.payout.values.astype(float)
# 3つのロジックの cid
pick = {'lap': conds[(conds.fam == 'F2') & (conds.desc.str.contains('順=et')) & (np.isclose(conds.th, 0.4))].cid.iloc[0],
        'score': conds[(conds.fam == 'F3') & (conds.desc == 'lap+maw+cho+ex+nw+mo+c2') & (conds.th == 10)].cid.iloc[0],
        'score4': conds[(conds.fam == 'F1') & (conds.desc == 'lap+cho+ex+mo|上位4%')].cid.iloc[0]}
print('3つのロジック', pick, conds.loc[list(pick.values())].to_dict('records'))

def stats(n, p):
    N = n.sum(1); P = p.sum(1)
    roi = np.where(N > 0, P / (100 * np.maximum(N, 1)), np.nan)
    rs = p / (100 * np.maximum(n, 1))
    ok = N >= 150
    st3 = (rs[:, 0] >= 1.05) & (rs[:, 1] >= 1.0) & (rs[:, 2] >= 1.0) & ok
    d = {'max_roi': np.nanmax(np.where(ok, roi, np.nan)), 'n_ge_1_2': int(((roi >= 1.2) & ok).sum()), 'pass3': int(st3.sum()),
         'max_roi_pass3': np.nanmax(np.where(st3, roi, np.nan)) if st3.any() else np.nan,
         'max_minseg': np.nanmax(np.where(ok, rs.min(1), np.nan)), 'mean_roi': np.nanmean(np.where(ok, roi, np.nan))}
    for k, c in pick.items():
        d[f'roi_{k}'] = roi[c]
    return d, roi

n, p = evaluate(E, res, pay, seg, 3, nc)
real, roi_real = stats(n, p)
conds['n_dev'] = n.sum(1); conds['roi_dev'] = roi_real
for i, nm in enumerate(('dev1', 'dev2', 'dev3')):
    conds[f'roi_{nm}'] = p[:, i] / (100 * np.maximum(n[:, i], 1))
# 同じ線のまま未使用期間（2024-03〜2025-05）に当てる
segO = np.where((hd >= OOS_A[0]) & (hd <= OOS_A[1]), 0, -1)
nO, pO = evaluate(E, res, pay, segO, 1, nc)
conds['n_oos'] = nO[:, 0]; conds['roi_oos'] = pO[:, 0] / (100 * np.maximum(nO[:, 0], 1))
conds.to_csv(OUT + '04_family_conditions.csv', index=False, float_format='%.4f')
print('実際', {k: round(v, 3) if isinstance(v, float) else v for k, v in real.items()})

# ---- N1: 同じ日・同じ場でレースの結果を入れ替える ----
grp = pd.factorize(R.hd + R.jcd)[0]
order0 = np.argsort(grp, kind='stable')
rng = np.random.default_rng(20261201)
rows = []
t0 = time.time()
for w in range(NW):
    perm = np.argsort(grp + rng.random(len(grp)), kind='stable')
    res_p = np.empty_like(res); pay_p = np.empty_like(pay)
    res_p[order0] = res[perm]; pay_p[order0] = pay[perm]
    n_, p_ = evaluate(E, res_p, pay_p, seg, 3, nc)
    d, _ = stats(n_, p_); d['world'] = 'N1'; rows.append(d)
print('N1 済', round(time.time() - t0), '秒')

# ---- N2: 確定オッズの売れ方どおりに引き直す（オッズが120通りそろうレースだけ） ----
fo = CACHE + 'odds_dev.npz'
try:
    z = np.load(fo); OD = z['od']; has = z['has']
except FileNotFoundError:
    rid_map = R.set_index(KEY).rid
    OD = np.full((len(R), 120), np.nan, np.float32)
    for ch in pd.read_csv(RAW + 'odds_trifecta_final.csv', dtype={'hd': str, 'jcd': str, 'combination': str}, chunksize=2_000_000):
        ch = ch[ch.odds > 0]
        rr = rid_map.reindex(pd.MultiIndex.from_frame(ch[KEY])).values
        ci = ch.combination.map(CIDX).values
        v = ~np.isnan(rr) & ~pd.isna(ci)
        OD[rr[v].astype(int), ci[v].astype(int)] = ch.odds.values[v]
    has = (~np.isnan(OD)).sum(1) == 120
    np.savez(fo, od=OD, has=has)
segN2 = np.where(has, seg, -1)
inv = np.where(has[:, None], 1 / np.nan_to_num(OD, nan=np.inf), 0); q = inv / np.maximum(inv.sum(1, keepdims=True), 1e-12); cq = np.cumsum(q, 1)
rv = np.nonzero(has & (seg >= 0))[0]
n2, p2 = evaluate(E, res, pay, segN2, 3, nc)
real2, _ = stats(n2, p2)
print('N2 用の対象（オッズがそろう開発期間のレース）', len(rv), '/', int((seg >= 0).sum()), ' 実際（同じ対象）', {k: round(v, 3) if isinstance(v, float) else v for k, v in real2.items()})
t0 = time.time()
for w in range(NW):
    u = rng.random(len(rv))
    oi = (cq[rv] < u[:, None]).sum(1).clip(0, 119)
    res_p = res.copy(); pay_p = pay.copy()
    res_p[rv] = oi; pay_p[rv] = OD[rv, oi] * 100
    n_, p_ = evaluate(E, res_p, pay_p, segN2, 3, nc)
    d, _ = stats(n_, p_); d['world'] = 'N2'; rows.append(d)
print('N2 済', round(time.time() - t0), '秒')
W = pd.DataFrame(rows); W.to_csv(OUT + '04_null_worlds.csv', index=False, float_format='%.4f')
out = []
for wn, rl in (('N1', real), ('N2', real2)):
    w = W[W.world == wn]
    for k in ['max_roi', 'n_ge_1_2', 'pass3', 'max_roi_pass3', 'max_minseg', 'mean_roi', 'roi_lap', 'roi_score', 'roi_score4']:
        x = w[k].dropna()
        out.append({'world': wn, 'stat': k, 'real': rl[k], 'null_mean': x.mean(), 'null_p50': x.median(), 'null_p95': x.quantile(.95), 'null_p99': x.quantile(.99),
                    'p_null_ge_real': ((x >= rl[k]).sum() + 1) / (len(w) + 1), 'n_worlds': len(w), 'n_valid': len(x)})
O = pd.DataFrame(out); O.to_csv(OUT + '04_null_summary.csv', index=False, float_format='%.4f')
print(O.round(3).to_string())
