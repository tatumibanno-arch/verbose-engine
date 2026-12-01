"""監査 5・6（過学習・2025年5〜6月前後の変化）の共通部品。生データ（rawexport / rawexport2）だけから組み立てる。
本番のコード・DB は読まない（DB は使わない）。定義は rawexport2/README_signals.md と scripts/score_one.py・lap_one.py に合わせた。"""
from __future__ import annotations
import itertools, os
import numpy as np, pandas as pd

SCR = '/tmp/claude-0/-home-user-verbose-engine/968008a0-6ecf-5641-a3ff-006912b41722/scratchpad'
RAW = SCR + '/rawexport/'
RAW2 = SCR + '/rawexport2/'
CACHE = SCR + '/audit56/'
OUT = os.path.dirname(os.path.abspath(__file__)) + '/'
os.makedirs(CACHE, exist_ok=True)
KEY = ['hd', 'jcd', 'rno']
BAD5 = ['01', '02', '04', '07', '21']
COMBOS = [f'{a}-{b}-{c}' for a, b, c in itertools.permutations(range(1, 7), 3)]
CIDX = {c: i for i, c in enumerate(COMBOS)}

# 期間（開発＝ロジックを決めるときに見たデータ。決めた時点の DB は 2026-11-23 までの成績）
OOS_A = ('20240301', '20250531')   # 完全な未使用（2026-12-01 09:28 UTC に初めて取り込み、5場外し・その4 の決定より後）
DEV = ('20250601', '20261123')     # lap・score・score4 の開発（2026-11-24 に決定）
POST = ('20261124', '20261130')    # 3ロジックの決定後〜5場外しの決定（12-01）前。5場外しの決定には使われた


def period_of(hd: pd.Series) -> np.ndarray:
    return np.select([hd <= OOS_A[1], hd <= DEV[1]], ['OOS', 'DEV'], 'POST')


def load_boats() -> pd.DataFrame:
    f = CACHE + 'boats_feat.parquet'
    if os.path.exists(f):
        return pd.read_parquet(f)
    B = pd.read_csv(RAW + 'boats.csv', dtype={'hd': str, 'jcd': str, 'racer_no': str, 'grade': str})
    B['et'] = B.exhibition_time_results
    B['st'] = B.start_exhibition_st
    # その枠の2連率: period_end < 開催日 の最新期
    S = pd.read_csv(RAW2 + 'racer_course_stats.csv', dtype={'racer_no': str})
    S['d'] = pd.to_datetime(S.period_end.astype(str))
    B['d'] = pd.to_datetime(B.hd)
    B = B.sort_values('d')
    B = pd.merge_asof(B, S.sort_values('d').drop(columns=['period_from', 'period_to']), on='d', by='racer_no', allow_exact_matches=False)
    c2r = np.full(len(B), np.nan)
    for k in range(1, 7):
        m = (B.lane == k).values
        n = B[f'c{k}_starts'].values; t2 = B[f'c{k}_pos1'].values + B[f'c{k}_pos2'].values
        c2r[m] = ((t2 + 2) / (n + 5))[m]
    B['c2r'] = c2r
    B = B[['hd', 'jcd', 'rno', 'lane', 'racer_no', 'grade', 'national_win_rate', 'motor_2ren_rate', 'lap', 'mawari', 'chokusen',
           'et', 'st', 'position', 'c2r', 'period_end']].rename(columns={'national_win_rate': 'nw', 'motor_2ren_rate': 'mo'})
    B = B.sort_values(KEY + ['lane']).reset_index(drop=True)
    g = B.groupby(KEY)
    rk = lambda col, asc=True: g[col].rank(ascending=asc, method='average')
    B['r_lap'] = rk('lap'); B['r_maw'] = rk('mawari'); B['r_cho'] = rk('chokusen'); B['r_ex'] = rk('et'); B['r_st'] = rk('st')
    B['r_nw'] = rk('nw', False); B['r_mo'] = rk('mo', False); B['r_c2'] = rk('c2r', False)
    for q in ('r_maw', 'r_cho', 'r_st'):
        B[q] = B[q].fillna(3.5)       # 本番と同じ: まわり足・直線（・スタ展）が無い艇は 3.5
    for q in ('r_lap', 'r_ex', 'r_nw', 'r_mo', 'r_c2'):
        B[q] = B[q].fillna(0)         # 本番と同じ: その他の欠けは 0
    B['n_lap'] = g.lap.transform('count'); B['n_et'] = g.et.transform('count')
    B.to_parquet(f)
    return B


def load_races() -> pd.DataFrame:
    """1行1レース: 3連単の結果（combo, payout）。中止・不成立（払戻行なし）は入れない。"""
    f = CACHE + 'races.parquet'
    if os.path.exists(f):
        return pd.read_parquet(f)
    P = pd.read_csv(RAW + 'payouts.csv', dtype={'hd': str, 'jcd': str, 'combination': str})
    P = P[P.ticket_type == 'sanrensho'].drop_duplicates(KEY)[KEY + ['combination', 'payout']].rename(columns={'combination': 'res'})
    P = P[P.res.isin(CIDX)]
    P['res_i'] = P.res.map(CIDX).astype(np.int16)
    P['per'] = period_of(P.hd)
    P = P.sort_values(KEY).reset_index(drop=True)
    P.to_parquet(f)
    return P


def top4(B: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """点数＝cols の順位の合計。①が1位のレースの 2・3位（公式展示順）と 4位−3位の差。B は対象レースに絞った艇データ（KEY,lane順）。"""
    sc = B[cols].sum(1).values
    D = pd.DataFrame({'rid': B.rid.values, 'lane': B.lane.values, 'sc': sc, 'et': B.et.values})
    D = D.sort_values(['rid', 'sc', 'lane'], kind='mergesort')
    D['o'] = D.groupby('rid').cumcount() + 1
    D = D[D.o <= 4]
    T = D.pivot(index='rid', columns='o', values=['lane', 'sc', 'et'])
    T = T[(T[('lane', 1)] == 1) & T[('sc', 4)].notna()]
    a = T[('lane', 2)].astype(int).values; b = T[('lane', 3)].astype(int).values
    f = (T[('et', 2)] <= T[('et', 3)]).values      # NaN は False → b が2着（本番と同じ）
    sec = np.where(f, a, b); thi = np.where(f, b, a)
    out = pd.DataFrame({'rid': T.index.values, 'gap': (T[('sc', 4)] - T[('sc', 3)]).values,
                        'cb': [f'1-{x}-{y}' for x, y in zip(sec, thi)]})
    return out


def lap_table(B: pd.DataFrame) -> pd.DataFrame:
    """lap の並び（同タイムは艇番順）。4艇以上ある レース。g34 = 4位−3位（丸めない）。②③の展示タイム。"""
    L = B[B.lap.notna()][['rid', 'lane', 'lap']].sort_values(['rid', 'lap', 'lane'], kind='mergesort')
    L['o'] = L.groupby('rid').cumcount() + 1
    n = L.groupby('rid').size()
    W = L[L.o <= 4].pivot(index='rid', columns='o', values=['lane', 'lap'])
    W = W[n.reindex(W.index) >= 4]
    E = B.pivot(index='rid', columns='lane', values='et')
    M = B.pivot(index='rid', columns='lane', values='r_maw')
    out = pd.DataFrame({'rid': W.index.values, 'l1': W[('lane', 1)].values, 'l2': W[('lane', 2)].values, 'l3': W[('lane', 3)].values,
                        'g34': (W[('lap', 4)] - W[('lap', 3)]).values})
    out['e2'] = E.reindex(out.rid)[2].values; out['e3'] = E.reindex(out.rid)[3].values
    out['m2'] = M.reindex(out.rid)[2].values; out['m3'] = M.reindex(out.rid)[3].values
    return out


def base():
    """艇データ（rid つき）とレース表を揃えて返す。rid は races の行番号。"""
    B = load_boats(); R = load_races()
    R = R.reset_index(drop=True); R['rid'] = np.arange(len(R))
    B = B.merge(R[KEY + ['rid']], on=KEY, how='inner')
    return B, R


SIG_DEF = {
    'score': ['r_lap', 'r_maw', 'r_cho', 'r_ex', 'r_nw', 'r_mo', 'r_c2'],
    'score4': ['r_lap', 'r_cho', 'r_ex', 'r_mo'],
}
SIG_TH = {'lap': 0.4, 'score': 10.0, 'score4': 5.5}


def signals(B, R, th=None):
    """3つのロジックの買い目（閾値は th で上書き可）。返り値: DataFrame rid, sig, cb, gap。"""
    th = th or SIG_TH
    Bs = B[(B.n_lap >= 5) & (B.n_et >= 5)]
    out = []
    for s, cols in SIG_DEF.items():
        T = top4(Bs, cols); T = T[T.gap >= th[s]]; T['sig'] = s; out.append(T)
    L = lap_table(B)
    L = L[(L.l1 == 1) & (((L.l2 == 2) & (L.l3 == 3)) | ((L.l2 == 3) & (L.l3 == 2))) & (L.g34 >= th['lap']) & L.e2.notna() & L.e3.notna()]
    L = L.assign(cb=np.where(L.e2 <= L.e3, '1-2-3', '1-3-2'), sig='lap', gap=L.g34)[['rid', 'gap', 'cb', 'sig']]
    out.append(L)
    S = pd.concat(out, ignore_index=True)
    S = S.merge(R[['rid'] + KEY + ['res', 'payout', 'per']], on='rid')
    S['pay'] = np.where(S.res == S.cb, S.payout, 0)
    S['ym'] = S.hd.str[:6]
    return S


def summ(s: pd.DataFrame) -> dict:
    n = len(s)
    if n == 0:
        return {'n': 0}
    h = s.pay[s.pay > 0].sort_values(ascending=False)
    mo = s.groupby('ym').pay.agg(['sum', 'size'])
    mroi = mo['sum'] / (100 * mo['size'])
    return {'n': n, 'hits': len(h), 'hit_rate': len(h) / n, 'roi': s.pay.sum() / (100 * n),
            'roi_ex1': (s.pay.sum() - h.head(1).sum()) / (100 * n), 'roi_ex3': (s.pay.sum() - h.head(3).sum()) / (100 * n),
            'hit_pay_mean': h.mean() / 100 if len(h) else np.nan, 'hit_pay_median': h.median() / 100 if len(h) else np.nan,
            'win_months': int((mroi > 1).sum()), 'months': len(mroi), 'worst_month': mroi.min()}


# ---- 速い版（レース×6艇の配列）。総当たり・帰無の世界で使う ----
FEATS8 = ['r_lap', 'r_maw', 'r_cho', 'r_ex', 'r_st', 'r_nw', 'r_mo', 'r_c2']


def arrays(B, R):
    f = CACHE + 'arrays.npz'
    if os.path.exists(f):
        z = np.load(f)
        return {k: z[k] for k in z.files}
    nR = len(R)
    A = {}
    idx = (B.rid.values, B.lane.values - 1)
    pres = np.zeros((nR, 6), bool); pres[idx] = True; A['present'] = pres
    for col in FEATS8 + ['et', 'lap', 'mawari']:
        a = np.full((nR, 6), np.nan, np.float64 if col in ('lap', 'et', 'mawari') else np.float32); a[idx] = B[col].values; A[col] = a
    nl = np.zeros(nR, np.int8); ne = np.zeros(nR, np.int8)
    g = B.groupby('rid'); nl[g.n_lap.first().index] = g.n_lap.first().values; ne[g.n_et.first().index] = g.n_et.first().values
    A['n_lap'] = nl; A['n_et'] = ne
    np.savez(f, **A)
    return A


def combo_index(first, sec, thi):
    """艇番(1..6)の配列 → COMBOS の番号"""
    lut = np.full((7, 7, 7), -1, np.int16)
    for i, c in enumerate(COMBOS):
        a, b, d = map(int, c.split('-')); lut[a, b, d] = i
    return lut[first, sec, thi]


def score_pick(A, cols, race_ok):
    """点数＝cols の合計。返り値: (rid の配列, gap, combo番号)。①が点数1位で4艇以上のレースだけ。"""
    sc = np.zeros_like(A['r_lap'])
    for c in cols:
        sc = sc + np.nan_to_num(A[c], nan=0.0)
    sc = np.where(A['present'], sc, np.inf)
    o = np.argsort(sc, axis=1, kind='stable')       # 同点は艇番の小さい順
    ss = np.take_along_axis(sc, o, 1)
    ok = race_ok & (o[:, 0] == 0) & np.isfinite(ss[:, 3])
    r = np.nonzero(ok)[0]
    a = o[r, 1]; b = o[r, 2]
    ea = A['et'][r, a]; eb = A['et'][r, b]
    f = ea <= eb                                       # NaN は False
    sec = np.where(f, a, b) + 1; thi = np.where(f, b, a) + 1
    return r, (ss[r, 3] - ss[r, 2]).astype(np.float32), combo_index(np.ones_like(sec), sec, thi)


def lap_pick(A, order='et'):
    """①②③が lap 上位3（同タイムは艇番順）、4艇以上。返り値: rid, g34, combo（2・3着の順: et=公式展示, lap=一周, maw=まわり足）"""
    lap = A['lap']; L = np.where(np.isnan(lap), np.inf, lap)
    o = np.argsort(L, axis=1, kind='stable'); ls = np.take_along_axis(L, o, 1)
    ok = (A['n_lap'] >= 4) & (o[:, 0] == 0) & (((o[:, 1] == 1) & (o[:, 2] == 2)) | ((o[:, 1] == 2) & (o[:, 2] == 1)))
    if order == 'et':
        ok &= ~np.isnan(A['et'][:, 1]) & ~np.isnan(A['et'][:, 2])
    r = np.nonzero(ok)[0]
    g34 = (ls[r, 3] - ls[r, 2])
    if order == 'et':
        f = A['et'][r, 1] <= A['et'][r, 2]
    elif order == 'lap':
        f = o[r, 1] == 1
    else:  # まわり足（無ければ②が先）
        m2 = A['mawari'][r, 1]; m3 = A['mawari'][r, 2]; f = ~(m3 < m2)
    sec = np.where(f, 2, 3); thi = np.where(f, 3, 2)
    return r, g34.astype(np.float64), combo_index(np.ones_like(sec), sec, thi)
