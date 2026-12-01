"""2・3着の「順番」の売れ方のずれ（2026-12-01）。①が4項目1位のレースで、足の上位2艇 a,b について
「a が2着・b が3着」の売れ方の割合（3連単 1-a-b ÷（1-a-b ＋ 1-b-a））と、①1着で a,b が2・3着だったときの実際の割合を比べる。
a を いろんな物差しで「良い方」とした場合（展示・一周・まわり足・直線・スタ展・平均ST・勝率・モーター・内の艇番）。前（〜01）と後（02〜）。"""
import pandas as pd,numpy as np
S='/tmp/claude-0/-home-user-verbose-engine/968008a0-6ecf-5641-a3ff-006912b41722/scratchpad/'
w=pd.read_pickle(S+'full2.pkl')
o=pd.read_pickle(S+'odds3.pkl').set_index(['hd','jcd','rno','cb']).odds
L=range(1,7); n=len(w); idx=np.arange(n)
arr=lambda f: np.stack([w[f'L{l}_{f}'].values for l in L],1).astype(float)
S4=arr('s4'); S4[:,0]=np.inf; S4=np.where(np.isnan(S4),np.inf,S4)
oo=np.argsort(S4,1,kind='stable'); a=oo[:,0]+1; b=oo[:,1]+1
m=(w.L1_r_s4==1).values
d=pd.DataFrame({'hd':w.hd,'jcd':w.jcd,'rno':w.rno,'a':a,'b':b,'res':w.res3})[m].reset_index(drop=True)
k1=list(zip(d.hd,d.jcd,d.rno,'1-'+d.a.astype(str)+'-'+d.b.astype(str))); k2=list(zip(d.hd,d.jcd,d.rno,'1-'+d.b.astype(str)+'-'+d.a.astype(str)))
d['oab']=o.reindex(k1).values; d['oba']=o.reindex(k2).values
d=d.dropna(subset=['oab','oba']); d['mk']=(1/d.oab)/((1/d.oab)+(1/d.oba))
d['both']=(d.res==('1-'+d.a.astype(str)+'-'+d.b.astype(str)))|(d.res==('1-'+d.b.astype(str)+'-'+d.a.astype(str)))
d['ab']=d.res=='1-'+d.a.astype(str)+'-'+d.b.astype(str)
W=w[m].reset_index(drop=True).loc[d.index]
def val(f,i): return np.array([W[f'L{x}_{f}'].values[j] for j,x in enumerate(i)])
crit={'展示が速い':('et',True),'一周が速い':('lap',True),'まわり足が速い':('maw',True),'直線が速い':('cho',True),'スタ展が速い':('sst',True),'平均STが速い':('ast',True),'勝率が高い':('nw',False),'モーターが高い':('mo',False)}
d['per']=np.where(d.hd<'20260201','前','後')
print('①が4項目1位で、足の上位2艇が2・3着に来たレースだけ（両方の順のどちらか）')
for nm,(f,low) in crit.items():
    va=val(f,d.a.values); vb=val(f,d.b.values)
    aBetter=(va<vb) if low else (va>vb)
    good=np.where(aBetter,'ab','ba')
    share_mk=np.where(aBetter,d.mk,1-d.mk); won=np.where(aBetter,d.ab,~d.ab)
    z=pd.DataFrame({'per':d.per,'both':d.both,'mk':share_mk,'won':won})
    z=z[z.both & np.isfinite(va) & np.isfinite(vb)]
    r=z.groupby('per').agg(n=('won','size'),売れ方=('mk','mean'),実際=('won','mean'))
    r['差']=(r.実際-r.売れ方)*100
    print(f' 「{nm}方が2着」:',' | '.join(f"{p} n={int(r.loc[p,'n'])} 売れ方{r.loc[p,'売れ方']:.3f} 実際{r.loc[p,'実際']:.3f} 差{r.loc[p,'差']:+.1f}" for p in ['前','後']))
z=d[d.both]; inner=d.a<d.b
for p in ['前','後']:
    q=z[z.per==p]; ii=q.a<q.b
    print(f' 「内の艇番が2着」 {p}: 売れ方{np.where(ii,q.mk,1-q.mk).mean():.3f} 実際{np.where(ii,q.ab,~q.ab).mean():.3f}')
