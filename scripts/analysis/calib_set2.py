"""②⑤の3着内のずれを「上位3艇の組」に重ねる（2026-12-01）。①が4項目1位のレースで、足の上位2艇 a,b と組 {1,a,b}。
組に「②が足1位（①以外で）」「②スタ展5〜6位」「⑤一周1位」「③一周1位」が入るかで分け、組の売れ方÷実際と、3連単1点（1-a-b 展示順）の回収を、
4番手との差（全部 / 3以上 / 5.5以上）ごとに見る。前〜2026-01 / 確かめる02〜07 / 最後08〜11。5場除く。"""
import pandas as pd,numpy as np
S='/tmp/claude-0/-home-user-verbose-engine/968008a0-6ecf-5641-a3ff-006912b41722/scratchpad/'
w=pd.read_pickle(S+'full2.pkl'); w=w[~w.jcd.isin(['07','04','21','02','01'])].reset_index(drop=True)
o=pd.read_pickle(S+'odds3.pkl'); o['inv']=1/o.odds; o['q']=o.inv/o.groupby(['hd','jcd','rno']).inv.transform('sum')
o['set']=o.cb.map(lambda x:''.join(sorted(x.split('-')))); qs=o.groupby(['hd','jcd','rno','set']).q.sum().rename('qs').reset_index()
L=range(1,7); n=len(w); idx=np.arange(n)
arr=lambda f: np.stack([w[f'L{l}_{f}'].values for l in L],1).astype(float)
S4=arr('s4'); ET=arr('et'); M=np.where(np.isnan(S4),np.inf,S4)
oo=np.argsort(M,1,kind='stable'); v=np.take_along_axis(M,oo,1)
top1=oo[:,0]+1; a=oo[:,1]+1; b=oo[:,2]+1; g=v[:,3]-v[:,2]
f=ET[idx,a-1]<=ET[idx,b-1]; s2=np.where(f,a,b); s3=np.where(f,b,a)
d=pd.DataFrame({'hd':w.hd,'jcd':w.jcd,'rno':w.rno,'cb':['1-%d-%d'%(x,y) for x,y in zip(s2,s3)],'set':[''.join(sorted(['1',str(x),str(y)])) for x,y in zip(a,b)],'g':g,'res':w.res3,'pay':w.pay3.fillna(0)})
d=d[top1==1]
lap=arr('lap'); lapr=np.argsort(np.where(np.isnan(lap),np.inf,lap),1)[:,0]+1
W=w.loc[d.index]
inset=lambda k: d.set.str.contains(str(k))
flags={'②が足1位で組に入る':inset(2)&(W.L2_r_s4==2).values,'②スタ展5〜6位で組に入る':inset(2)&(W.L2_r_sst>=5).values,
 '⑤一周1位(①以外で)で組に入る':inset(5)&(lapr[d.index]==5)|(inset(5)&(W.L5_r_lap<=2).values),'③一周2位内で組に入る':inset(3)&(W.L3_r_lap<=2).values,'どれでもない':None}
d=d.merge(qs,on=['hd','jcd','rno','set'],how='left'); d.index=W.index
d['sethit']=(d.res.map(lambda x:''.join(sorted(str(x).split('-'))))==d.set).astype(float); d['ret']=(d.res==d.cb)*d.pay
any_=np.zeros(len(d),bool)
for k,v_ in flags.items():
    if v_ is not None: any_|=np.asarray(v_)
flags['どれでもない']=~any_
per=[('前','20250601','20260201'),('確','20260201','20260801'),('後','20260801','20261201')]
for th in [0,3,5.5]:
    print(f'== 4番手との差 ≥ {th}')
    for k,v_ in flags.items():
        s=d[np.asarray(v_)&(d.g>=th).values]; o_=[]
        for lab,x,y in per:
            z=s[(s.hd>=x)&(s.hd<y)]; nn=len(z)
            o_.append(f"{lab} n={nn} 組{z.sethit.sum()/max(1e-9,z.qs.sum()):.2f}倍 回収{z.ret.sum()/(100*max(1,nn)):.2f} 1本抜き{(z.ret.sum()-(z.ret.max() if nn else 0))/(100*max(1,nn)):.2f}")
        print(f'  {k}:',' | '.join(o_))
print('== ⑤（一周2位内）が足の上位3艇の組に入る、線を動かして')
f5=np.asarray(inset(5)&(W.L5_r_lap<=2).values)
d['ym']=d.hd.str[:6]
for th in [0,1,2,3,4,5]:
    s=d[f5&(d.g>=th).values]; o_=[]
    for lab,x,y in per:
        z=s[(s.hd>=x)&(s.hd<y)]; nn=len(z)
        o_.append(f"{lab} n={nn} 回収{z.ret.sum()/(100*max(1,nn)):.2f} 1本抜き{(z.ret.sum()-(z.ret.max() if nn else 0))/(100*max(1,nn)):.2f}")
    mon=(s.ret-100).groupby(s.ym).sum()
    print(f'  差≥{th}:',' | '.join(o_),f' 勝ち月{(mon>0).sum()}/{len(mon)} 1日{len(s)/d.hd.nunique():.2f}本')
s=d[f5&(d.g>=3).values]; h=s[s.ret>0]; print('  差≥3の当たり配当(倍):',sorted((h.ret/100).round(1).tolist(),reverse=True)[:12])
print('== 内訳（差≥3、1本1,000円）')
s=d[f5&(d.g>=3).values].copy(); s['ret1000']=s.ret*10
g=s.groupby('ym').agg(本数=('ret','size'),的中=('ret',lambda r:int((r>0).sum())),払戻=('ret1000','sum'))
g['購入']=g.本数*1000; g['収支']=g.払戻-g.購入; g['回収率']=(g.払戻/g.購入*100).round(0).astype(int); g['累計']=g.収支.cumsum()
print(g[['本数','的中','購入','払戻','収支','回収率','累計']].astype(int).to_string())
print('合計 本数',len(s),'的中',int((s.ret>0).sum()),'的中率',round((s.ret>0).mean()*100,1),'%  収支',int(s.ret1000.sum()-1000*len(s)))
h=s[s.ret>0]; print('当たりの配当の内訳: 10倍未満',int((h.ret<1000).sum()),' 10〜30倍',int(((h.ret>=1000)&(h.ret<3000)).sum()),' 30〜100倍',int(((h.ret>=3000)&(h.ret<10000)).sum()),' 100倍以上',int((h.ret>=10000).sum()))
x=s.sort_values(['hd','jcd','rno']); c=(x.ret1000-1000).cumsum(); print('最大の沈み',int((c-c.cummax()).min()))
b=(x.ret>0).values; mx=cc=0
for v_ in b: cc=0 if v_ else cc+1; mx=max(mx,cc)
print('最長連敗',mx)
big=s[s.ret>=10000][['hd','jcd','rno','cb','ret']]; print('100倍以上の当たり',big.to_string(index=False))
