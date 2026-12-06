"""ボート2連率の効き目と配当への反映（計画: notes/search/2026-12-06-boat-plan.md）"""
import duckdb, numpy as np, pandas as pd, sys


def logit(d, cols):
    """2着以内のロジスティック回帰（IRLS）。枠はダミー。係数と標準誤差を返す"""
    X = np.column_stack([np.ones(len(d))] + [(d.lane == l).astype(float) for l in range(2, 7)] + [d[c].values for c in cols])
    y = d.top2.values.astype(float); b = np.zeros(X.shape[1])
    for _ in range(25):
        mu = 1 / (1 + np.exp(-X @ b)); W = mu * (1 - mu)
        H = X.T @ (X * W[:, None]); b = b + np.linalg.solve(H, X.T @ (y - mu))
    se = np.sqrt(np.diag(np.linalg.inv(H)))
    n = 6
    return {c: (b[n + i], se[n + i]) for i, c in enumerate(cols)}

FROM, TO, RECENT = '20231201', '20261130', '20251201'
c = duckdb.connect()
ent = c.sql(f"""
select hd, lpad(cast(jcd as varchar),2,'0') jcd, rno, lane,
  cast(json_extract(data,'$.boat_2ren_rate') as double) boat,
  cast(json_extract(data,'$.motor_2ren_rate') as double) motor,
  cast(json_extract(data,'$.national_win_rate') as double) win
from read_parquet('data/parquet/entries_202[3-6].parquet')
where hd between '{FROM}' and '{TO}'""").df()
res = c.sql(f"""select hd, lpad(cast(jcd as varchar),2,'0') jcd, rno, lane, position
from read_parquet('data/parquet/results_202[3-6].parquet') where hd between '{FROM}' and '{TO}'""").df()
pay = c.sql(f"""select hd, lpad(cast(jcd as varchar),2,'0') jcd, rno, ticket_type, combination, payout
from read_parquet('data/parquet/payouts_202[3-6].parquet')
where hd between '{FROM}' and '{TO}' and ticket_type in ('tansho','fukusho')""").df()
k = ['hd','jcd','rno','lane']
df = ent.merge(res, on=k, how='inner')
df = df[(df.boat > 0) & (df.motor > 0) & df.win.notna()].copy()
df['pos'] = pd.to_numeric(df.position, errors='coerce')
df['top2'] = (df.pos <= 2).astype(int); df['win1'] = (df.pos == 1).astype(int)
pay['lane'] = pd.to_numeric(pay.combination, errors='coerce')
pay = pay.dropna(subset=['lane']); pay['lane'] = pay.lane.astype(int)
for t in ['tansho', 'fukusho']:
    p = pay[pay.ticket_type == t].groupby(k).payout.sum().rename(t)
    df = df.merge(p, left_on=k, right_index=True, how='left')
    df[t] = df[t].fillna(0)
# 払戻のないレース（不成立など）を除く
ok = pay[pay.ticket_type == 'tansho'][['hd','jcd','rno']].drop_duplicates()
df = df.merge(ok, on=['hd','jcd','rno'])
df['ym'] = df.hd.str[:6]
g = df.groupby(['jcd','ym'])
for col in ['boat','motor','win']:
    df[col+'_z'] = (df[col] - g[col].transform('mean')) / g[col].transform('std')
df['boat_q'] = g.boat.rank(pct=True).mul(5).apply(np.ceil).clip(1,5).astype(int)
df['motor_q'] = g.motor.rank(pct=True).mul(5).apply(np.ceil).clip(1,5).astype(int)
df = df.dropna(subset=['boat_z','motor_z','win_z'])

out = []
def p(s=''): out.append(s); print(s)
for name, d in [('3年', df), ('直近1年', df[df.hd >= RECENT])]:
    p(f'## {name}（{d.hd.min()}〜{d.hd.max()}、{len(d):,}艇）'); p()
    p('### 1. ボート2連率5段階（場×月の中で。5が上位）'); p()
    p('| 段階 | 艇数 | 2着以内 | 1着 | 単勝回収 | 複勝回収 |'); p('|---|---|---|---|---|---|')
    for q, x in d.groupby('boat_q'):
        p(f'| {q} | {len(x):,} | {x.top2.mean()*100:.1f}% | {x.win1.mean()*100:.1f}% | {x.tansho.sum()/len(x)/100:.3f} | {x.fukusho.sum()/len(x)/100:.3f} |')
    p()
    m = logit(d, ['win_z','motor_z','boat_z'])
    p('### 2. 揃えたうえで（ロジスティック回帰、2着以内。1標準偏差あたり）'); p()
    for v in ['win_z','motor_z','boat_z']:
        p(f'- {v}: 係数 {m[v][0]:.3f}（標準誤差 {m[v][1]:.3f}）')
    p(f'- ボート÷モーター = {m["boat_z"][0]/m["motor_z"][0]:.2f}'); p()
    # 3,4: 枠×モーター段階×全国勝率5段階 の層
    d = d.copy(); d['win_q'] = d.groupby(['jcd','ym']).win.rank(pct=True).mul(5).apply(np.ceil).clip(1,5).astype(int)
    hi, lo = d[d.boat_q == 5], d[d.boat_q == 1]
    s = ['lane','motor_q','win_q']
    a = hi.groupby(s).agg(n_h=('top2','size'), t2_h=('top2','mean'), ta_h=('tansho','mean'), fu_h=('fukusho','mean'))
    b = lo.groupby(s).agg(n_l=('top2','size'), t2_l=('top2','mean'), ta_l=('tansho','mean'), fu_l=('fukusho','mean'))
    j = a.join(b, how='inner'); j = j[(j.n_h >= 30) & (j.n_l >= 30)]
    w = np.minimum(j.n_h, j.n_l)
    avg = lambda c_: np.average(j[c_], weights=w)
    p('### 3・4. 同じ枠・同じモーター段階・同じ選手の強さ段階の中で、ボート上位2割 vs 下位2割'); p()
    p(f'- 層の数 {len(j)}（両方30艇以上）')
    p(f'- 2着以内: 上位 {avg("t2_h")*100:.1f}% / 下位 {avg("t2_l")*100:.1f}% / 差 {(avg("t2_h")-avg("t2_l"))*100:+.1f}ポイント')
    p(f'- 単勝回収: 上位 {avg("ta_h")/100:.3f} / 下位 {avg("ta_l")/100:.3f}')
    p(f'- 複勝回収: 上位 {avg("fu_h")/100:.3f} / 下位 {avg("fu_l")/100:.3f} / 差 {(avg("fu_h")-avg("fu_l"))/100:+.3f}')
    p()
open(sys.argv[1], 'w').write('\n'.join(out) + '\n')
