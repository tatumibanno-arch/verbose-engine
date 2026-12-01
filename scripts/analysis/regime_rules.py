"""今の時代（2025年夏〜）の売れ方のずれを狙う形（2026-12-01）。④の足が良いと買われすぎ、⑤⑥・①の足が良いと買われ残る。
期間: 参考 2024-03〜2025-05 / 今の時代の前半 2025-06〜2026-01 / 後半 2026-02〜11。5場除く。形は先にここに書いてから回す（12通り）。"""
import pandas as pd,numpy as np,sqlite3
S='/tmp/claude-0/-home-user-verbose-engine/968008a0-6ecf-5641-a3ff-006912b41722/scratchpad/'
X=pd.read_pickle(S+'X_all.pkl'); p=pd.read_pickle(S+'p_all.pkl'); K=['hd','jcd','rno']
c=sqlite3.connect('data/boatrace.db')
t=pd.read_sql("select hd,jcd,rno,combination w,payout pw from payouts where ticket_type='tansho' and hd>='20240301'",c).drop_duplicates(K); t['rno']=t.rno.astype(int)
X=X[~X.jcd.isin(['07','04','21','02','01'])]
X['s4']=X[['r_lap','r_cho','r_ex','r_mo']].sum(1); X['r_s4']=X.groupby(K).s4.rank(method='min')
cols=['r_lap','r_ex','r_nw','r_mo','r_s4','s4','et']
W=X.pivot_table(index=K,columns='lane',values=cols); W.columns=[f'{a}{b}' for a,b in W.columns]; W=W.reset_index().merge(p,on=K).merge(t,on=K,how='left')
n=len(W); idx=np.arange(n); ET=np.stack([W[f'et{l}'] for l in range(1,7)],1); S4=np.stack([W[f's4{l}'] for l in range(1,7)],1).astype(float)
def top2(excl):
    M=np.where(np.isnan(S4),np.inf,S4).copy()
    for e in excl: M[:,e-1]=np.inf
    o=np.argsort(M,1,kind='stable'); a,b=o[:,0],o[:,1]; f=ET[idx,a]<=ET[idx,b]
    return np.where(f,a,b)+1,np.where(f,b,a)+1
J=lambda h,a,b: np.array([f'{x}-{y}-{z}' for x,y,z in zip(h,a,b)])
one=np.ones(n,int)
a14,b14=top2([1,4]); a1,b1=top2([1])
def flow(h,second): return [np.array([f'{h}-{second}-{z}']*n) for z in '123456' if z not in (str(h),str(second))]
C={
 'S1 ⑤一周1位 → 5-1-流し':(W.r_lap5==1,flow(5,1)),
 'S2 ⑤足1位 → 5-1-流し':(W.r_s45==1,flow(5,1)),
 'S3 ⑤一周1位×①足2位内 → 1-5-流し':((W.r_lap5==1)&(W.r_s41<=2),flow(1,5)),
 'S4 ④足1位×①足2位 → ④を外して 1-次点-次々点':((W.r_s44==1)&(W.r_s41==2),[J(one,a14,b14)]),
 'S5 ④一周1位×①足3位内 → ④を外して 1-次点-次々点':((W.r_lap4==1)&(W.r_s41<=3),[J(one,a14,b14)]),
 'S6 ⑥勝率1位 → 6-1-流し':(W.r_nw6==1,flow(6,1)),
 'S7 ①足4位以下×⑥足2位内 → 6-1-流し':((W.r_s41>=4)&(W.r_s46<=2),flow(6,1)),
 'S8 ①モーター1位 → 1-足2位-3位（展示順）':(W.r_mo1==1,[J(one,a1,b1)]),
 'S9 ①モーター1位×①足1位 → 1-足2位-3位':((W.r_mo1==1)&(W.r_s41==1),[J(one,a1,b1)]),
 'S10 ⑤一周1位×①一周2位内 → 1-5-流し・5-1-流し':((W.r_lap5==1)&(W.r_lap1<=2),flow(1,5)+flow(5,1)),
 'S11 ⑤一周1位 → 単勝⑤':(W.r_lap5==1,None),
 'S12 ⑥足1位 → 単勝⑥':(W.r_s46==1,None),
}
per=[('2024参考','20240301','20250601'),('今の前半','20250601','20260201'),('今の後半','20260201','20261201')]
for nm,(m,tix) in C.items():
    m=np.asarray(m.fillna(False))
    if tix is None:
        k=nm.split('単勝')[1][0]; k={'⑤':'5','⑥':'6'}[k]; ret=(W.w.values==k)*W.pw.fillna(0).values; cost=100
    else:
        ret=np.zeros(n)
        for tk in tix: ret+=(tk==W.res.values)*W.payout.values
        cost=100*len(tix)
    o=[]
    for lab,a,b in per:
        mm=m&(W.hd>=a).values&(W.hd<b).values; k_=mm.sum(); r=ret[mm]
        o.append(f"{lab} n={k_} 回収{r.sum()/(cost*k_):.2f} 1本抜き{(r.sum()-r.max())/(cost*k_):.2f}")
    print(nm,'\n   ',' | '.join(o))
