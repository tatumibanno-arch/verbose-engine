"""SG・G1 で 展示・直前情報入りの 条件×買い方28通り（99,960通り）。計画: notes/search/2026-12-07-g1-grid-ex-plan.md
使い方: python scripts/analysis/g1_grid.py <出力csv> [偶然の目安の回数]"""
import duckdb, numpy as np, pandas as pd, sys, itertools
c = duckdb.connect()
ent = c.sql("""select hd, lpad(cast(jcd as varchar),2,'0') jcd, rno, lane, grade, race_name, close_time,
  cast(json_extract(data,'$.national_win_rate') as double) nw, cast(json_extract(data,'$.local_win_rate') as double) lw,
  cast(json_extract(data,'$.motor_2ren_rate') as double) mo
  from read_parquet('data/parquet/entries_20*.parquet') where hd>='20250601' and hd<='20261130'""").df()
a1 = ent.groupby(['hd', 'jcd']).grade.apply(lambda s: (s == 'A1').mean())
gd = a1[a1 >= 0.7].reset_index()[['hd', 'jcd']]
ent = ent.merge(gd, on=['hd', 'jcd'])
pay = c.sql("""select hd, lpad(cast(jcd as varchar),2,'0') jcd, rno, ticket_type tt, combination cb, payout from read_parquet('data/parquet/payouts_20*.parquet')
  where ticket_type in ('tansho','nirensho','sanrensho') and hd>='20250601' and hd<='20261130'""").df()
pw = pay.pivot_table(index=['hd', 'jcd', 'rno'], columns='tt', values=['cb', 'payout'], aggfunc='first')
pw.columns = [f'{a}_{b}' for a, b in pw.columns]; pw = pw.reset_index()
gd = gd.sort_values(['jcd', 'hd']); gd['d'] = pd.to_datetime(gd.hd)
gd['blk'] = gd.groupby('jcd').d.transform(lambda s: s.diff().dt.days.ne(1).cumsum()); gd['day'] = gd.groupby(['jcd', 'blk']).cumcount() + 1
for col in ['nw', 'lw', 'mo']:
    ent[col + '_r'] = ent.groupby(['hd', 'jcd', 'rno'])[col].rank(ascending=False, method='min')
bi = c.sql("""select hd, lpad(cast(jcd as varchar),2,'0') jcd, rno, lane, exhibition_time ex, start_course sc, start_st st
  from read_parquet('data/parquet/beforeinfo_202*.parquet') where hd>='20250601'""").df()
ot = c.sql("""select hd, lpad(cast(jcd as varchar),2,'0') jcd, rno, lane, lap, mawari, chokusen
  from read_parquet('data/parquet/oriten_202*.parquet') where hd>='20250601' and status='1'""").df()
ent = ent.merge(bi, on=['hd', 'jcd', 'rno', 'lane']).merge(ot, on=['hd', 'jcd', 'rno', 'lane'])
for col in ['ex', 'lap', 'mawari', 'chokusen', 'st']:
    ent[col + '_r'] = ent.groupby(['hd', 'jcd', 'rno'])[col].rank(ascending=True, method='min')
ent['off'] = (ent.sc != ent.lane).astype(float)
W = ent.pivot_table(index=['hd', 'jcd', 'rno'], columns='lane', values=['nw', 'lw', 'mo', 'nw_r', 'lw_r', 'mo_r', 'ex_r', 'lap_r', 'mawari_r', 'chokusen_r', 'st_r', 'off'])
W.columns = [f'{a}{b}' for a, b in W.columns]
meta = ent.groupby(['hd', 'jcd', 'rno']).agg(race_name=('race_name', 'first'), close=('close_time', 'first'))
R = W.join(meta).reset_index().merge(gd[['hd', 'jcd', 'day']], on=['hd', 'jcd']).merge(pw, on=['hd', 'jcd', 'rno'])
R = R.dropna(subset=[f'nw{l}' for l in range(1, 7)] + [f'lap_r{l}' for l in range(1, 7)] + [f'ex_r{l}' for l in range(1, 7)] + ['cb_sanrensho']).reset_index(drop=True)
# 部品（前回と同じ84個）
atoms, names = [], []
def add(n, m): names.append(n); atoms.append(np.asarray(m, bool))
for l in range(1, 7):
    add(f'{l}展示1位', R[f'ex_r{l}'] == 1); add(f'{l}展示5位下', R[f'ex_r{l}'] >= 5)
    add(f'{l}一周1位', R[f'lap_r{l}'] == 1); add(f'{l}一周5位下', R[f'lap_r{l}'] >= 5)
    add(f'{l}まわり1位', R[f'mawari_r{l}'] == 1); add(f'{l}直線1位', R[f'chokusen_r{l}'] == 1)
    add(f'{l}ST展示1位', R[f'st_r{l}'] == 1); add(f'{l}枠と違うコース', R[f'off{l}'] > 0)
for l in range(1, 7):
    add(f'{l}全国1位', R[f'nw_r{l}'] == 1); add(f'{l}全国2位内', R[f'nw_r{l}'] <= 2); add(f'{l}全国5位下', R[f'nw_r{l}'] >= 5)
    add(f'{l}当地1位', R[f'lw_r{l}'] == 1); add(f'{l}モ1位', R[f'mo_r{l}'] == 1); add(f'{l}モ5位下', R[f'mo_r{l}'] >= 5)
A = np.column_stack(atoms).astype(np.float32); K = A.shape[1]
# 買い方28通りの払戻（100円あたり）
nwm = R[[f'nw{l}' for l in range(1, 7)]].values
s3 = R.cb_sanrensho.astype(str).values; p3 = R.payout_sanrensho.fillna(0).values
s2 = R.cb_nirensho.astype(str).values; p2 = R.payout_nirensho.fillna(0).values
s1 = R.cb_tansho.astype(str).values; p1 = R.payout_tansho.fillna(0).values
TK, PT, RET = [], [], []
def tk(n, pts, ret): TK.append(n); PT.append(pts); RET.append(ret)
for h in range(1, 7):
    order = np.argsort(-np.where(np.arange(6) == h - 1, -1e9, nwm), axis=1, kind='stable') + 1  # 同率は艇番の小さい方
    X, Y = order[:, 0], order[:, 1]
    tk(f'単勝{h}', 1, np.where(s1 == str(h), p1, 0))
    tk(f'2連単{h}-X', 1, np.where(s2 == np.char.add(f'{h}-', X.astype(str)), p2, 0))
    a = np.char.add(np.char.add(f'{h}-', X.astype(str)), np.char.add('-', Y.astype(str)))
    b = np.char.add(np.char.add(f'{h}-', Y.astype(str)), np.char.add('-', X.astype(str)))
    tk(f'3連単{h}-XY', 2, np.where((s3 == a) | (s3 == b), p3, 0))
    tk(f'3連単{h}-X-全', 4, np.where(np.char.startswith(s3.astype('U'), np.char.add(f'{h}-', np.char.add(X.astype(str), '-'))), p3, 0))
tk('1-2-3', 1, np.where(s3 == '1-2-3', p3, 0)); tk('1-3-2', 1, np.where(s3 == '1-3-2', p3, 0))
tk('1-2-全', 4, np.where(np.char.startswith(s3.astype('U'), '1-2-'), p3, 0)); tk('1-全-全', 20, np.where(np.char.startswith(s3.astype('U'), '1-'), p3, 0))
RET = np.column_stack(RET).astype(np.float32); PT = np.array(PT, np.float32); T = len(TK)
D = (R.hd <= '20260228').values; V = (R.hd >= '20260301').values; Hh = V
months = R.hd.str[:6].values
combos = [(i,) for i in range(K)] + list(itertools.combinations(range(K), 2))
print('races', len(R), 'atoms', K, 'tickets', T, 'total', len(combos) * T, file=sys.stderr)
# 探す
Ad = A[D]; Rd = RET[D]
n1 = Ad.sum(0); n2 = Ad.T @ Ad
cand = []
for t in range(T):
    s1v = Rd[:, t] @ Ad; s2v = Ad.T @ (Ad * Rd[:, t:t + 1])
    for cb in combos:
        n = n1[cb[0]] if len(cb) == 1 else n2[cb]
        s = s1v[cb[0]] if len(cb) == 1 else s2v[cb]
        if n >= 100 and s / (n * PT[t] * 100) >= 1.10: cand.append((cb, t, int(n), s / (n * PT[t] * 100)))
masks = {cb: (A[:, list(cb)].min(1) > 0) for cb in set(x[0] for x in cand)}
def check(RETv):
    out = []
    for cb, t, n, rd in cand:
        m = masks[cb]; mv, mh = m & V, m & Hh; nv, nh = int(mv.sum()), int(mh.sum())
        rv = RETv[mv, t].sum() / (nv * PT[t] * 100) if nv else 0; rh = RETv[mh, t].sum() / (nh * PT[t] * 100) if nh else 0
        g = pd.DataFrame({'m': months[mv], 'r': RETv[mv, t]}).groupby('m').r.agg(['size', 'sum']) if nv else pd.DataFrame(columns=['size', 'sum'])
        wins, nm = int((g['sum'] > g['size'] * PT[t] * 100).sum()), len(g)
        ok = nv >= 50 and rv > 1 and wins * 2 >= nm
        out.append((' & '.join(names[i] for i in cb), TK[t], n, rd, nv, rv, nh, rh, f'{wins}/{nm}', ok))
    return pd.DataFrame(out, columns=['cond', 'ticket', 'n_d', 'roi_d', 'n_v', 'roi_v', 'n_h', 'roi_h', 'win_v', 'ok'])
df = check(RET)
df.sort_values('roi_v', ascending=False).to_csv(sys.argv[1], index=False)
print(f"total {len(combos)*T} cand {len(df)} v>1 {int((df.roi_v>1).sum())} pass {int(df.ok.sum())}")
nperm = int(sys.argv[2]) if len(sys.argv) > 2 else 0
rng = np.random.default_rng(1); vi = np.where(V)[0]
for k in range(nperm):
    P = RET.copy(); P[vi] = RET[rng.permutation(vi)]
    d = check(P); print(f"perm{k+1}: v>1 {int((d.roi_v>1).sum())} pass {int(d.ok.sum())}")
