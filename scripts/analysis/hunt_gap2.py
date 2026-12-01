"""score系以外 2回目（2026-12-01）。「何艇で決まりそうか」を足の差で見て、3連複・2連複・①抜きの組を買う。期間3つは hunt_gap.py と同じ。"""
import pandas as pd,numpy as np,itertools
S='/tmp/claude-0/-home-user-verbose-engine/968008a0-6ecf-5641-a3ff-006912b41722/scratchpad/'
import sqlite3
w=pd.read_pickle(S+'full2.pkl'); c=sqlite3.connect('data/boatrace.db')
P=pd.read_sql("select hd,jcd,rno,ticket_type t,combination cb,payout from payouts where hd>='20250601' and ticket_type in ('sanrenfuku','nirenfuku','wide','sanrensho')",c)
P['rno']=P.rno.astype(int); P['cb']=P.cb.str.replace('=','-').map(lambda x:'-'.join(sorted(x.split('-'))) if True else x)
key=['hd','jcd','rno']
ws=P[P.t=='wide'].groupby(key).apply(lambda g:dict(zip(g.cb,g.payout))).rename('wd').reset_index()
f3=P[P.t=='sanrenfuku'].groupby(key).agg(f3=('cb','first'),pf3=('payout','first')).reset_index()
f2=P[P.t=='nirenfuku'].groupby(key).agg(f2=('cb','first'),pf2=('payout','first')).reset_index()
w=w.merge(f3,on=key,how='left').merge(f2,on=key,how='left').merge(ws,on=key,how='left')
L=range(1,7)
S4=np.stack([w[f'L{l}_s4'].values for l in L],1).astype(float); LAP=np.stack([w[f'L{l}_lap'].values for l in L],1).astype(float)
def order(M):
    o=np.argsort(np.where(np.isnan(M),9e9,M),axis=1,kind='stable'); v=np.take_along_axis(M,o,1); return o+1,v
oS,vS=order(S4); oL,vL=order(LAP)
def box(o,k): return pd.Series(['-'.join(sorted(map(str,r[:k]))) for r in o],index=w.index)
C={}
for th in [3,5,7]:
    g=vS[:,3]-vS[:,2]
    C[f'E1 4項目で上位3艇と4位の差≥{th}（①含む含まない問わず）→ 3連複 上位3艇']=(g>=th,'f3',box(oS,3))
    C[f'E2 同・①が上位3艇に入らない → 3連複']=((g>=th)&~(oS[:,:3]==1).any(1),'f3',box(oS,3))
for th in [3,5,7]:
    g=vS[:,2]-vS[:,1]
    C[f'E3 4項目で上位2艇と3位の差≥{th} → 2連複 上位2艇']=(g>=th,'f2',box(oS,2))
for th in [0.2,0.3,0.4]:
    g=vL[:,3]-vL[:,2]
    C[f'E4 一周で上位3艇と4位の差≥{th} → 3連複']=(g>=th,'f3',box(oL,3))
    g2=vL[:,2]-vL[:,1]
    C[f'E5 一周で上位2艇と3位の差≥{th} → 2連複']=(g2>=th,'f2',box(oL,2))
# ワイド: 4項目上位2艇
for th in [3,5]:
    g=vS[:,2]-vS[:,1]
    C[f'E6 4項目上位2艇と3位の差≥{th} → ワイド 上位2艇']=(g>=th,'wd',box(oS,2))
per=[('探す','20250601','20260201'),('確かめる','20260201','20260801'),('最後','20260801','20261201')]
print('試した数',len(C))
for nm,(m,kind,tk) in C.items():
    m=pd.Series(m,index=w.index)
    if kind=='f3': ret=(w.f3==tk)*w.pf3.fillna(0)
    elif kind=='f2': ret=(w.f2==tk)*w.pf2.fillna(0)
    else: ret=pd.Series([d.get(t,0) if isinstance(d,dict) else 0 for d,t in zip(w.wd,tk)],index=w.index)
    out=[]
    for lab,a,b in per:
        mm=m&(w.hd>=a)&(w.hd<b); n=int(mm.sum()); s=ret[mm]
        out.append(f"{lab} n={n} 的中{(s>0).mean()*100:.0f}% 回収{s.sum()/(100*n):.2f} 1本抜き{(s.sum()-s.max())/(100*n):.2f}" if n else f'{lab} n=0')
    print(nm,'\n   ',' | '.join(out))
