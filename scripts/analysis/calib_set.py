"""「上位3艇で決まる」が売れ方より実際によく来る形を探す（2026-12-01）。
上位3艇（①を含む）を いろんな物差しで選び、その3艇の組（3連複）の売れ方（3連単オッズの6通りの合計）と実際を比べる。
物差し: 4項目・7項目・一周・展示・まわり足・直線・スタ展・平均ST・勝率・モーター。4番手との差の帯ごとに、実際÷売れ方 を前後で見る。"""
import pandas as pd,numpy as np
S='/tmp/claude-0/-home-user-verbose-engine/968008a0-6ecf-5641-a3ff-006912b41722/scratchpad/'
w=pd.read_pickle(S+'full2.pkl')
o=pd.read_pickle(S+'odds3.pkl'); o['inv']=1/o.odds; o['q']=o.inv/o.groupby(['hd','jcd','rno']).inv.transform('sum')
o['set']=o.cb.map(lambda x:''.join(sorted(x.split('-'))))
qs=o.groupby(['hd','jcd','rno','set']).q.sum().rename('qs').reset_index()
L=range(1,7); n=len(w)
for l in L: w[f'L{l}_s7']=w[[f'L{l}_r_{k}' for k in ['lap','maw','cho','et','nw','mo']]].sum(1)
arr=lambda f: np.stack([w[f'L{l}_{f}'].values for l in L],1).astype(float)
meas={'4項目':('s4',True),'6項目':('s7',True),'一周':('lap',True),'展示':('et',True),'まわり足':('maw',True),'直線':('cho',True),'スタ展':('sst',True),'平均ST':('ast',True),'勝率':('nw',False),'モーター':('mo',False)}
w['actset']=w.res3.map(lambda x:''.join(sorted(str(x).split('-'))))
w['per']=np.where(w.hd<'20260201','前','後')
out=[]
for nm,(f,low) in meas.items():
    M=arr(f); M=np.where(np.isnan(M),np.inf if low else -np.inf,M)
    o_=np.argsort(M if low else -M,1,kind='stable'); v=np.take_along_axis(M,o_,1)
    top=o_[:,:3]+1; has1=(top==1).any(1)
    gap=(v[:,3]-v[:,2]) if low else (v[:,2]-v[:,3])
    sc=np.std(gap[np.isfinite(gap)])
    d=pd.DataFrame({'hd':w.hd,'jcd':w.jcd,'rno':w.rno,'per':w.per,'set':[''.join(map(str,sorted(t))) for t in top],'has1':has1,'gz':gap/sc})
    d['hit']=(d.set==w.actset).astype(float)
    d=d.merge(qs,on=['hd','jcd','rno','set'],how='left'); d=d[d.has1&np.isfinite(d.gz)]
    d['band']=pd.qcut(d.gz.rank(method='first'),5,labels=['差小','2','3','4','差大'])
    g=d.groupby(['band','per'],observed=True).agg(n=('hit','size'),q=('qs','mean'),act=('hit','mean')).reset_index()
    g['比']=g.act/g.q; g['物差し']=nm; out.append(g)
R=pd.concat(out)
P=R.pivot_table(index=['物差し','band'],columns='per',values=['比','q','act'],observed=True).round(3)
pd.set_option('display.width',250); print(P.to_string())
