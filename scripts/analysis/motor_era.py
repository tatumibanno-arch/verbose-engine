"""新燃料（E30）・改造キャビテーションプレートの影響（2026-12-01、Ban の問い）。モーター入替日（その場の出走のモーター2連率が一斉に0付近になる日）を場ごとに検出し、
2025-09-05 以降の最初の入替＝改造プレート入り、E30 は e30_check.py の日付（試験: びわこ 2025-05、大村 2025-06）。3つの知らせ（5場除く）を場ごとの状態で分ける。"""
import sqlite3,pandas as pd,numpy as np,sys
sys.path.insert(0,'scripts'); from common import VENUES
c=sqlite3.connect('data/boatrace.db')
e=pd.read_sql("select hd,jcd,json_extract(data,'$.motor_2ren_rate') mo from entries where hd>='20240301'",c); e['mo']=pd.to_numeric(e.mo,errors='coerce')
d=e.groupby(['jcd','hd']).mo.apply(lambda s:(s<=1).mean()).reset_index(name='z')
rep={}
for j,g in d.groupby('jcd'):
    g=g.sort_values('hd'); prev=g.z.shift(1).fillna(0)
    rep[j]=list(g[(g.z>=0.6)&(prev<0.6)].hd)
plate={j:next((h for h in v if h>='20250905'),None) for j,v in rep.items()}
print('改造プレート入り（2025-09-05以降の最初の入替）:',{VENUES.get(j,j):h for j,h in plate.items()})
exec(open('scripts/analysis/e30_check.py').read().split("EST=")[0].split("CONF=")[1].join(["CONF=",""]) if False else "")
src=open('scripts/analysis/e30_check.py').read()
ns={}; exec([l for l in src.splitlines() if l.startswith('CONF=')][0],ns); exec([l for l in src.splitlines() if l.startswith('EST=')][0],ns); exec([l for l in src.splitlines() if l.startswith('EARLY=')][0],ns)
e30={**ns['CONF'],**ns['EST'],**ns['EARLY']}
a=pd.read_pickle('/tmp/claude-0/-home-user-verbose-engine/968008a0-6ecf-5641-a3ff-006912b41722/scratchpad/oos_all.pkl')
a=a[(a.sig!='⑤の形')&~a.jcd.isin(['07','04','21','02','01'])]
a['plate']=[ (plate.get(j) is not None and h>=plate[j]) for j,h in zip(a.jcd,a.hd)]
a['e30']=[ (e30.get(j) is not None and h>=e30[j]) for j,h in zip(a.jcd,a.hd)]
f=lambda s: f"{len(s)}本 回収{s.ret.sum()/(1000*max(1,len(s))):.2f} 3本抜き{(s.ret.sum()-s.ret.sort_values(ascending=False).iloc[:3].sum())/(1000*max(1,len(s))):.2f} 的中{(s.ret>0).mean()*100:.1f}%"
b=a[a.hd>='20250905']
print('== 2025-09-05以降で、改造プレート入りモーターの場・時期か')
print('  プレート入り:',f(b[b.plate])); print('  まだ旧モーター:',f(b[~b.plate]))
print('== E30（新燃料、試験含む）の場・時期か（2025-05以降）')
b=a[a.hd>='20250501']; print('  E30:',f(b[b.e30])); print('  E30まだ:',f(b[~b.e30]))
print('== 時期だけで（全場）'); 
for lab,x,y in [('2024-03〜2025-04','20240301','20250501'),('2025-05〜08（試験・罰則強化後・プレート前）','20250501','20250905'),('2025-09〜2026-03','20250905','20260401'),('2026-04〜11','20260401','20261201')]:
    print(' ',lab,f(a[(a.hd>=x)&(a.hd<y)]))
