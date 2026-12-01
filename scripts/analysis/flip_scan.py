"""2024-03〜2025-05 に勝っていて 2025-06〜 で効かなくなった買い方を探す（2026-12-01、Ban の案）。変化の中身の手がかりにする。
①頭1点（足・勝率などの順で2・3着、展示順）× ①の条件、外の艇の頭（単勝・頭-1-流し）× 条件、1-2-3 などの固定の目。5場除く。"""
import pandas as pd,numpy as np,itertools,sqlite3
S='/tmp/claude-0/-home-user-verbose-engine/968008a0-6ecf-5641-a3ff-006912b41722/scratchpad/'
X=pd.read_pickle(S+'X_all.pkl'); p=pd.read_pickle(S+'p_all.pkl'); K=['hd','jcd','rno']
c=sqlite3.connect('data/boatrace.db')
t=pd.read_sql("select hd,jcd,rno,combination w,payout pw from payouts where ticket_type='tansho' and hd>='20240301'",c).drop_duplicates(K); t['rno']=t.rno.astype(int)
X=X[~X.jcd.isin(['07','04','21','02','01'])]
X['s4']=X[['r_lap','r_cho','r_ex','r_mo']].sum(1); X['s7']=X[['r_lap','r_maw','r_cho','r_ex','r_nw','r_mo','r_c2']].sum(1)
X['r_s4']=X.groupby(K).s4.rank(method='min'); X['r_s7']=X.groupby(K).s7.rank(method='min')
cols=['r_lap','r_maw','r_cho','r_ex','r_nw','r_mo','r_c2','r_s4','r_s7','et']
W=X.pivot_table(index=K,columns='lane',values=cols); W.columns=[f'{a}{b}' for a,b in W.columns]; W=W.reset_index().merge(p,on=K).merge(t,on=K,how='left')
W['per']=np.where(W.hd<'20250601','前','後'); n=len(W); idx=np.arange(n)
ET=np.stack([W[f'et{l}'] for l in range(1,7)],1)
def pair(metric):
    M=np.stack([W[f'{metric}{l}'] for l in range(1,7)],1).astype(float); M[:,0]=np.inf; M=np.where(np.isnan(M),np.inf,M)
    o=np.argsort(M,1,kind='stable'); a,b=o[:,0],o[:,1]; f=ET[idx,a]<=ET[idx,b]
    return np.array([f'1-{x+1}-{y+1}' for x,y in zip(np.where(f,a,b),np.where(f,b,a))])
T={m:pair('r_'+m) for m in ['lap','maw','cho','ex','nw','mo','s4','s7']}
A={'①足1位':W.r_s41==1,'①足4位以下':W.r_s41>=4,'①一周1位':W.r_lap1==1,'①一周4位以下':W.r_lap1>=4,'①展示1位':W.r_ex1==1,'①勝率1位':W.r_nw1==1,'①勝率3位以下':W.r_nw1>=3,'①モーター1位':W.r_mo1==1,'①モーター4位以下':W.r_mo1>=4,'全部':pd.Series(True,index=W.index)}
rows=[]
def ev(nm,m,ret,cost):
    m=np.asarray(m.fillna(False) if hasattr(m,'fillna') else m)
    for per in ['前','後']:
        mm=m&(W.per.values==per); k=mm.sum()
        if k==0: return
    a=m&(W.per.values=='前'); b=m&(W.per.values=='後')
    rows.append((nm,a.sum(),ret[a].sum()/(cost*a.sum()),(ret[a].sum()-ret[a].max())/(cost*a.sum()),b.sum(),ret[b].sum()/(cost*b.sum())))
for tn,tk in T.items():
    ret=(tk==W.res.values)*W.payout.values
    for an,am in A.items(): ev(f'①頭1点 {tn}順 × {an}',am,ret,100)
for k in range(2,7):
    tan=(W.w.values==str(k))*W.pw.fillna(0).values
    k1=(W.res.str[:3].values==f'{k}-1')*W.payout.values
    for an,am in {'足1位':W[f'r_s4{k}']==1,'一周1位':W[f'r_lap{k}']==1,'展示1位':W[f'r_ex{k}']==1,'勝率1位':W[f'r_nw{k}']==1,'①足4位以下':(W.r_s41>=4)&(W[f'r_s4{k}']<=2)}.items():
        ev(f'{k}号艇の単勝 × {an}',am,tan,100); ev(f'{k}-1-流し × {an}',am,k1,400)
for cb in ['1-2-3','1-2-4','1-3-2','1-3-4','1-2-5','1-4-2','2-1-3','3-1-2','4-1-2']:
    ev(f'固定 {cb}',pd.Series(True,index=W.index),(W.res.values==cb)*W.payout.values,100)
R=pd.DataFrame(rows,columns=['買い方','n前','回収前','1本抜き前','n後','回収後']); R['差']=R.回収後-R.回収前
pd.set_option('display.width',220)
print('試した数',len(R))
print('== 前（2024-03〜2025-05）に勝っていた（回収1.05以上・1本抜き1.0以上・本数200以上）→ 後')
print(R[(R.回収前>=1.05)&(R['1本抜き前']>=1.0)&(R.n前>=200)].sort_values('差').round(2).to_string(index=False))
print('== 前から後で一番下がった10')
print(R[R.n前>=300].sort_values('差').head(10).round(2).to_string(index=False))
print('== 一番上がった10')
print(R[R.n前>=300].sort_values('差',ascending=False).head(10).round(2).to_string(index=False))
