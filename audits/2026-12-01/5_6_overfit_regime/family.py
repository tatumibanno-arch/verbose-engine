"""条件の仲間（ファミリー）を作る。記録に残っている探索を、生データで作り直したもの。
F1 score_search.py: 材料8つの組み合わせ255 × 線3つ（その探索期間の「①点数1位レースの 4位−3位の差」の上位2%・4%・8%）＝765。探索期間で150本未満は除く（元と同じ）。
F2 t3_one.py / lap_gap.py の lap 系: ①②③が一周上位3艇 × 3位と4位の差 0〜0.6（0.1刻み7つ）× 2・3着の順（公式展示・一周・まわり足）＝21。
F3 one_pick.py: 点数の作り方8通り × 差の線（元のコードの線そのまま、細かい線7つを含む）＝37。
線は「探索期間」の値で固定し、他の期間にはそのまま当てる。"""
import itertools, numpy as np, pandas as pd
from common_audit import *

ONE_PICK = [  # one_pick.py の run(...) そのまま
    (['r_ex'], [0, 1, 2]), (['r_maw'], [0, 1, 2]), (['r_lap', 'r_ex'], [0, 2, 3, 4]), (['r_lap', 'r_maw', 'r_cho'], [0, 3, 4, 5]),
    (['r_lap', 'r_maw', 'r_cho', 'r_ex'], [0, 4, 6, 8]), (['r_lap', 'r_maw', 'r_cho', 'r_ex', 'r_st'], [0, 4, 6, 8]),
    (['r_lap', 'r_maw', 'r_cho', 'r_ex', 'r_nw', 'r_mo', 'r_c2'], [0, 5, 8, 11, 7, 9, 10, 12, 13]), (['r_nw', 'r_mo', 'r_c2'], [0, 3, 5, 7])]


def build(A, R, search_mask, min_n=150):
    """返り値: conds（DataFrame: cid, fam, desc, th）と、疎な表 E（cid, rid, cb）。"""
    ok = (A['n_lap'] >= 5) & (A['n_et'] >= 5)
    conds, E = [], []
    cid = 0
    def add(fam, desc, th, r, cb):
        nonlocal cid
        conds.append({'cid': cid, 'fam': fam, 'desc': desc, 'th': float(th)})
        E.append(pd.DataFrame({'cid': np.full(len(r), cid, np.int32), 'rid': r.astype(np.int32), 'cb': cb.astype(np.int16)}))
        cid += 1
    sm = search_mask
    for k in range(1, 9):
        for sub in itertools.combinations(FEATS8, k):
            r, g, cb = score_pick(A, list(sub), ok)
            gs = g[sm[r]]
            for qn in (0.98, 0.96, 0.92):
                th = np.quantile(gs, qn)       # pandas の quantile（linear）と同じ
                m = g >= th
                if (m & sm[r]).sum() < min_n:
                    continue
                add('F1', '+'.join(s[2:] for s in sub) + f'|上位{int(round((1-qn)*100))}%', th, r[m], cb[m])
    for order in ('et', 'lap', 'maw'):
        r, g, cb = lap_pick(A, order)
        for th in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6):
            m = g >= th
            add('F2', f'lap ①②③上位3|順={order}', th, r[m], cb[m])
    for cols, gaps in ONE_PICK:
        r, g, cb = score_pick(A, cols, ok)
        for th in gaps:
            m = g >= th
            add('F3', '+'.join(s[2:] for s in cols), th, r[m], cb[m])
    return pd.DataFrame(conds), pd.concat(E, ignore_index=True)


def evaluate(E, res_i, pay, seg, nseg, ncond):
    """seg: レースごとの区分番号（-1=対象外）。返り値: (本数[ncond,nseg], 払戻合計[ncond,nseg])"""
    s = seg[E.rid.values]; v = s >= 0
    c = E.cid.values[v]; s = s[v]; r = E.rid.values[v]; cb = E.cb.values[v]
    hit = res_i[r] == cb
    idx = c * nseg + s
    n = np.bincount(idx, minlength=ncond * nseg).reshape(ncond, nseg)
    p = np.bincount(idx, weights=np.where(hit, pay[r], 0.0), minlength=ncond * nseg).reshape(ncond, nseg)
    return n, p
