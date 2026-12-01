"""(B) 2025年5〜6月前後の変化。3つのロジック（lap・score・score4、本番の線）。
前＝2024-03-01〜2025-04-30、後＝2025-05-01〜2026-11-30（切れ目 2025-05。2025-06 で切った版も出す）。"""
import numpy as np, pandas as pd
from common_audit import *
pd.set_option('display.width', 250)
S = pd.read_parquet(CACHE + 'signals.parquet')
B, R = base()
rng = np.random.default_rng(7)
MATCH_EX = ['09', '20', '03']   # 津（2025-06 より前のオリ展なし）・若松（前はまわり足が多く欠け）・江戸川（オリ展なし）
pre_v = set(S[S.hd < '20250501'].jcd); post_v = set(S[S.hd >= '20250601'].jcd)

def era(hd, cut='20250501'):
    return np.where(hd < cut, 'pre', 'post')

def boot_diff(s, cut, nb=2000):
    """日ごとのブロックで並べ直したときの（後−前）回収率の差の 2.5%〜97.5%。"""
    out = []
    for e in ('pre', 'post'):
        x = s[era(s.hd.values, cut) == e]
        d = x.groupby('hd').agg(p=('pay', 'sum'), n=('pay', 'size'))
        out.append((d.p.values, d.n.values))
    diffs = []
    for _ in range(nb):
        r = []
        for p, n in out:
            i = rng.integers(0, len(p), len(p)); r.append(p[i].sum() / (100 * n[i].sum()))
        diffs.append(r[1] - r[0])
    return np.quantile(diffs, [0.025, 0.5, 0.975])

def two_prop(h1, n1, h2, n2):
    p = (h1 + h2) / (n1 + n2); se = np.sqrt(p * (1 - p) * (1 / n1 + 1 / n2)); return ((h2 / n2) - (h1 / n1)) / se

rows = []
for sig in ('lap', 'score', 'score4', 'all3'):
    base_s = S if sig == 'all3' else S[S.sig == sig]
    for vname, vm in (('全場', base_s.jcd.notna()), ('5場除く', ~base_s.jcd.isin(BAD5)),
                      ('同じ場（津・若松を除き前後とも出た場）', base_s.jcd.isin(pre_v & post_v) & ~base_s.jcd.isin(MATCH_EX)),
                      ('同じ場かつ5場除く', base_s.jcd.isin(pre_v & post_v) & ~base_s.jcd.isin(MATCH_EX + BAD5))):
        s = base_s[vm]
        for cut in ('20250501', '20250601'):
            e = era(s.hd.values, cut)
            a, b = s[e == 'pre'], s[e == 'post']
            sa, sb = summ(a), summ(b)
            lo, md, hi = boot_diff(s, cut, 1000)
            rows.append({'sig': sig, 'venues': vname, 'cut': cut,
                         **{f'pre_{k}': v for k, v in sa.items()}, **{f'post_{k}': v for k, v in sb.items()},
                         'hit_z': two_prop(sa['hits'], sa['n'], sb['hits'], sb['n']),
                         'roi_diff_ci_lo': lo, 'roi_diff_ci_hi': hi,
                         'pre_roi_cap50': a.pay.clip(upper=5000).sum() / (100 * len(a)), 'post_roi_cap50': b.pay.clip(upper=5000).sum() / (100 * len(b))})
T = pd.DataFrame(rows); T.to_csv(OUT + '05a_pre_post.csv', index=False, float_format='%.4f')
cols = ['sig', 'venues', 'cut', 'pre_n', 'post_n', 'pre_hit_rate', 'post_hit_rate', 'hit_z', 'pre_hit_pay_median', 'post_hit_pay_median', 'pre_hit_pay_mean', 'post_hit_pay_mean',
        'pre_roi', 'post_roi', 'pre_roi_ex3', 'post_roi_ex3', 'pre_roi_cap50', 'post_roi_cap50', 'roi_diff_ci_lo', 'roi_diff_ci_hi']
print('== 5a 前後の比較'); print(T[cols].round(3).to_string())

# 5b 的中の分解: ①1着 → 選んだ2艇が2・3着（順不同）→ 順番まで当たる
S['r1'] = S.res.str[0] == '1'
S['pair'] = S.r1 & (S.res.str[2:].apply(lambda x: ''.join(sorted(x.split('-')))) == S.cb.str[2:].apply(lambda x: ''.join(sorted(x.split('-')))))
S['hit'] = S.res == S.cb
rows = []
for sig in ('lap', 'score', 'score4'):
    s = S[(S.sig == sig) & ~S.jcd.isin(BAD5)]
    for e in ('pre', 'post'):
        x = s[era(s.hd.values) == e]
        rows.append({'sig': sig, 'era': e, 'n': len(x), 'P(①1着)': x.r1.mean(), 'P(2艇が2・3着|①1着)': x.pair.sum() / x.r1.sum(),
                     'P(順番も当たる|2艇)': x.hit.sum() / x.pair.sum(), '的中': x.hit.mean(),
                     '2・3着に⑤⑥を含む買い目の割合': x.cb.str[2:].str.contains('5|6').mean()})
D = pd.DataFrame(rows); D.to_csv(OUT + '05b_hit_decomp.csv', index=False, float_format='%.4f')
print('\n== 5b 的中の分解（5場除く、前＝〜2025-04）'); print(D.round(3).to_string())

# 5c 季節: 同じ月どうし
seas = {'3〜5月': ['03', '04', '05'], '6〜11月': ['06', '07', '08', '09', '10', '11'], '12〜2月': ['12', '01', '02']}
rows = []
for sig in ('lap', 'score', 'score4', 'all3'):
    s = (S if sig == 'all3' else S[S.sig == sig]); s = s[~s.jcd.isin(BAD5)]
    for nm, ms in seas.items():
        for y in ('2024', '2025', '2026'):
            if nm == '12〜2月':
                x = s[((s.hd.str[:4] == y) & (s.hd.str[4:6] == '12')) | ((s.hd.str[:4] == str(int(y) + 1)) & s.hd.str[4:6].isin(['01', '02']))]
                lab = f'{y}-12〜{int(y)+1}-02'
            else:
                x = s[(s.hd.str[:4] == y) & s.hd.str[4:6].isin(ms)]; lab = f'{y} {nm}'
            if len(x):
                rows.append({'sig': sig, 'season': nm, 'span': lab, **summ(x)})
Ssn = pd.DataFrame(rows); Ssn.to_csv(OUT + '05c_season.csv', index=False, float_format='%.4f')
print('\n== 5c 同じ月どうし（5場除く）'); print(Ssn[['sig', 'span', 'n', 'hit_rate', 'hit_pay_median', 'roi', 'roi_ex3']].round(3).to_string())

# 5d 月別と、切れ目の位置（的中率・1本あたり収支の差が一番大きくなる月）
M = []
for sig in ('lap', 'score', 'score4', 'all3'):
    s = (S if sig == 'all3' else S[S.sig == sig]); s = s[~s.jcd.isin(BAD5)]
    g = s.groupby('ym').agg(n=('pay', 'size'), hits=('hit', 'sum'), pay=('pay', 'sum'))
    g['hit_rate'] = g.hits / g.n; g['roi'] = g.pay / (100 * g.n); g['sig'] = sig; M.append(g.reset_index())
    best = []
    yms = sorted(s.ym.unique())
    for k in yms[3:-3]:
        a = s[s.ym < k]; b = s[s.ym >= k]
        best.append((k, two_prop(a.hit.sum(), len(a), b.hit.sum(), len(b)), (b.pay.mean() - a.pay.mean()) / np.sqrt(b.pay.var() / len(b) + a.pay.var() / len(a))))
    bb = pd.DataFrame(best, columns=['ym', 'z_hit', 'z_ret'])
    print(f'\n== 5d {sig}: 切れ目の候補（z が最大の月） 的中率: {bb.loc[bb.z_hit.idxmax()].to_dict()} ／ 1本あたり収支: {bb.loc[bb.z_ret.idxmax()].to_dict()}')
pd.concat(M).to_csv(OUT + '05d_monthly.csv', index=False, float_format='%.4f')

# 5e 市場全体（払戻だけで出せる）: 全組を均等に買ったときの回収（＝控除の確認）、①頭20通りを均等に買ったとき、月別
Rm = R.copy(); Rm['ym'] = Rm.hd.str[:6]
Rm['h1'] = Rm.res.str[0] == '1'
mk = Rm.groupby('ym').agg(races=('payout', 'size'), all120=('payout', lambda x: x.sum() / (100 * 120 * len(x))),
                          head1_20=('payout', lambda x: (x * Rm.loc[x.index, 'h1']).sum() / (100 * 20 * len(x))),
                          p1win=('h1', 'mean'), pay_median=('payout', 'median'))
mk.to_csv(OUT + '05e_market_monthly.csv', float_format='%.4f')
mk['era'] = era((mk.index + '01').values)
print('\n== 5e 市場全体（月の平均の前後）'); print(mk.groupby('era')[['all120', 'head1_20', 'p1win', 'pay_median']].agg(['mean', 'min', 'max']).round(3).to_string())
S.to_parquet(CACHE + 'signals2.parquet')
