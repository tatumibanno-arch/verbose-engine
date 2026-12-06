"""SG・G1 の 1-2-3 に条件を足す総当たり（98,854通り）。計画: notes/search/2026-12-06-g1-123-grid-plan.md"""
import duckdb, numpy as np, pandas as pd, sys, itertools, json
c = duckdb.connect()
ent = c.sql("""select hd, lpad(cast(jcd as varchar),2,'0') jcd, rno, lane, grade, race_name, close_time,
  cast(json_extract(data,'$.national_win_rate') as double) nw, cast(json_extract(data,'$.local_win_rate') as double) lw,
  cast(json_extract(data,'$.motor_2ren_rate') as double) mo
  from read_parquet('data/parquet/entries_20*.parquet') where hd>='20180101' and hd<='20261130'""").df()
a1 = ent.groupby(['hd', 'jcd']).grade.apply(lambda s: (s == 'A1').mean())
gd = a1[a1 >= 0.7].reset_index()[['hd', 'jcd']]
ent = ent.merge(gd, on=['hd', 'jcd'])
pay = c.sql("""select hd, lpad(cast(jcd as varchar),2,'0') jcd, rno, combination cb, payout from read_parquet('data/parquet/payouts_20*.parquet')
  where ticket_type='sanrensho' and hd>='20180101' and hd<='20261130'""").df()
# 節の何日目
gd = gd.sort_values(['jcd', 'hd']); gd['d'] = pd.to_datetime(gd.hd)
gd['day'] = gd.groupby('jcd').d.transform(lambda s: s.diff().dt.days.ne(1).cumsum()); gd['day'] = gd.groupby(['jcd', 'day']).cumcount() + 1
for col in ['nw', 'lw', 'mo']:
    ent[col + '_r'] = ent.groupby(['hd', 'jcd', 'rno'])[col].rank(ascending=False, method='min')
W = ent.pivot_table(index=['hd', 'jcd', 'rno'], columns='lane', values=['nw', 'lw', 'mo', 'nw_r', 'lw_r', 'mo_r'])
W.columns = [f'{a}{b}' for a, b in W.columns]
meta = ent.groupby(['hd', 'jcd', 'rno']).agg(race_name=('race_name', 'first'), close=('close_time', 'first'))
R = W.join(meta).reset_index().merge(gd[['hd', 'jcd', 'day']], on=['hd', 'jcd']).merge(pay, on=['hd', 'jcd', 'rno'])
R = R.dropna(subset=[f'nw{l}' for l in range(1, 7)])
R['ret'] = np.where(R.cb == '1-2-3', R.payout, 0)
import os
if os.environ.get('PERM'):  # 偶然の目安: 確かめる期間の払戻をレース間で入れ替える（探す期間はそのまま）
    rng = np.random.default_rng(int(os.environ['PERM'])); vm = (R.hd >= '20231201').values
    R.loc[vm, 'ret'] = rng.permutation(R.loc[vm, 'ret'].values)
atoms, names = [], []
def add(n, m): names.append(n); atoms.append(np.asarray(m, bool))
for l in range(1, 7):
    add(f'{l}全国1位', R[f'nw_r{l}'] == 1); add(f'{l}全国2位内', R[f'nw_r{l}'] <= 2); add(f'{l}全国5位下', R[f'nw_r{l}'] >= 5)
    add(f'{l}当地1位', R[f'lw_r{l}'] == 1); add(f'{l}モ1位', R[f'mo_r{l}'] == 1); add(f'{l}モ5位下', R[f'mo_r{l}'] >= 5)
add('1-4R', R.rno <= 4); add('5-8R', R.rno.between(5, 8)); add('9-12R', R.rno >= 9)
for k in ['予選', '準優', '優勝戦', 'ドリーム']: add(k, R.race_name.fillna('').str.contains(k))
add('初日', R.day == 1); add('2日目', R.day == 2); add('3-4日目', R.day.between(3, 4)); add('5日目以降', R.day >= 5)
add('17時以降', R.close.fillna('') >= '17:00'); add('11時前', R.close.fillna('99') < '11:00')
mm = R.hd.str[4:6].astype(int); add('冬', mm.isin([12, 1, 2])); add('夏', mm.isin([6, 7, 8]))
for j in sorted(R.jcd.unique()): add(f'場{j}', R.jcd == j)
add('①全国7.0+', R.nw1 >= 7); add('①全国7.5+', R.nw1 >= 7.5); add('②全国7.0+', R.nw2 >= 7); add('③全国7.0+', R.nw3 >= 7)
add('①モ40+', R.mo1 >= 40); add('②モ40+', R.mo2 >= 40); add('③モ40+', R.mo3 >= 40); add('①当地7.0+', R.lw1 >= 7)
add('①②③全国3位内', (R.nw_r1 <= 3) & (R.nw_r2 <= 3) & (R.nw_r3 <= 3))
A = np.column_stack(atoms); K = A.shape[1]
print('races', len(R), 'atoms', K, file=sys.stderr)
D = (R.hd >= '20180101') & (R.hd <= '20231130'); V = (R.hd >= '20231201'); Hh = (R.hd >= '20251201')
def stats(mask):
    Ad = A[mask].astype(np.float32); r = R.ret.values[mask].astype(np.float32)
    n1 = Ad.sum(0); s1 = r @ Ad
    n2 = Ad.T @ Ad; s2 = Ad.T @ (Ad * r[:, None])
    return Ad, r, n1, s1, n2, s2
res = []
def run():
    Ad, rd, n1, s1, n2, s2 = stats(D.values)
    for i in range(K): res.append(((i,), n1[i], s1[i]))
    for i, j in itertools.combinations(range(K), 2): res.append(((i, j), n2[i, j], s2[i, j]))
    for i, j in itertools.combinations(range(K), 2):
        w = Ad[:, i] * Ad[:, j]
        if w.sum() < 200: continue
        n3 = w @ Ad; s3 = (w * rd) @ Ad
        for k in range(j + 1, K): res.append(((i, j, k), n3[k], s3[k]))
run()
total = K + K*(K-1)//2 + K*(K-1)*(K-2)//6
cand = [(t, n, s / (n * 100)) for t, n, s in res if n >= 200 and s / (n * 100) >= 1.10]
print('combos', total, 'cand', len(cand), file=sys.stderr)
months = R.hd.str[:6].values
out = []
for t, n, roi in cand:
    m = np.all(A[:, list(t)], axis=1)
    mv, mh = m & V.values, m & Hh.values
    nv = mv.sum()
    if nv == 0: out.append((t, n, roi, 0, 0, 0, 0, 0, False)); continue
    rv = R.ret.values[mv].sum() / (nv * 100); rh = R.ret.values[mh].sum() / (mh.sum() * 100) if mh.sum() else 0
    g = pd.DataFrame({'m': months[mv], 'r': R.ret.values[mv]}).groupby('m').r.agg(['size', 'sum'])
    wins = int((g['sum'] > g['size'] * 100).sum()); nm = len(g)
    ok = nv >= 100 and rv > 1 and rh > 1 and wins * 2 >= nm
    out.append((t, n, roi, nv, rv, mh.sum(), rh, f'{wins}/{nm}', ok))
df = pd.DataFrame(out, columns=['t', 'n_d', 'roi_d', 'n_v', 'roi_v', 'n_h', 'roi_h', 'win_v', 'ok'])
df['cond'] = df.t.apply(lambda t: ' & '.join(names[i] for i in t))
df.drop(columns='t').sort_values('roi_v', ascending=False).to_csv(sys.argv[1], index=False)
print('total', total, 'cand', len(df), 'v>1', int((df.roi_v > 1).sum()), 'v>1&n>=100', int(((df.roi_v > 1) & (df.n_v >= 100)).sum()), 'pass', int(df.ok.sum()))
print(df[df.ok].sort_values('roi_v', ascending=False).head(15)[['cond', 'n_d', 'roi_d', 'n_v', 'roi_v', 'n_h', 'roi_h', 'win_v']].to_string())
