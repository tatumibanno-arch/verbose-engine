"""年ごとに「勝てる買い方」は入れ替わるのか（2026-12-01、Ban の問い）。前夜に分かる情報だけの単純な3連単の買い方を約40通り、2010〜2026年の年ごとの回収率で見る。
前の年に良かった買い方が次の年も良いか（年どうしの相関、前の年の上位が次の年どうなるか）。"""
import sqlite3,pandas as pd,numpy as np,json
c=sqlite3.connect('data/boatrace.db')
e=pd.read_sql("select hd,jcd,rno,lane,grade,json_extract(data,'$.national_win_rate') nw,json_extract(data,'$.motor_2ren_rate') mo from entries where hd>='20100101'",c)
for k in ['nw','mo']: e[k]=pd.to_numeric(e[k],errors='coerce')
e['gr']=e.grade.map({'A1':4,'A2':3,'B1':2,'B2':1})
p=pd.read_sql("select hd,jcd,rno,combination res,payout from payouts where ticket_type='sanrensho' and hd>='20100101'",c).drop_duplicates(['hd','jcd','rno'])
K=['hd','jcd','rno']
e=e[e.groupby(K).lane.transform('count')==6]
e['r_nw']=e.groupby(K).nw.rank(ascending=False,method='first'); e['r_mo']=e.groupby(K).mo.rank(ascending=False,method='first')
W=e.pivot_table(index=K,columns='lane',values=['nw','mo','gr','r_nw','r_mo']); W.columns=[f'{a}{b}' for a,b in W.columns]; W=W.reset_index().merge(p,on=K)
W['y']=W.hd.str[:4]
def o(col): # ②〜⑥のうち col で上位2艇（勝率・モーター高い順）
    M=np.stack([W[f'{col}{l}'].values for l in range(2,7)],1); M=np.where(np.isnan(M),-1,M); s=np.argsort(-M,1,kind='stable')+2; return s[:,0],s[:,1]
a_nw,b_nw=o('nw'); a_mo,b_mo=o('mo')
R={}
def add(nm,mask,tix):
    hit=np.zeros(len(W))
    for t in tix: hit+=(t==W.res.values)*W.payout.values
    R[nm]=(np.asarray(mask),hit,100*len(tix))
J=lambda *xs: np.array(['-'.join(map(str,t)) for t in zip(*xs)])
one=np.ones(len(W),int)
for nm,m in {'全部':np.ones(len(W),bool),'①A1':W.gr1==4,'①B級':W.gr1<=2,'①勝率1位':W.r_nw1==1,'①勝率3位以下':W.r_nw1>=3,'①モーター1位':W.r_mo1==1,'①A1×勝率1位':(W.gr1==4)&(W.r_nw1==1),'①B級×②A1':(W.gr1<=2)&(W.gr2==4)}.items():
    add(f'{nm} 1-勝率2位-3位',m,[J(one,a_nw,b_nw)])
    add(f'{nm} 1-モーター2位-3位',m,[J(one,a_mo,b_mo)])
    add(f'{nm} 1-2-3',m,[np.array(['1-2-3']*len(W))])
    add(f'{nm} 1-2-全',m,[np.array([f'1-2-{z}']*len(W)) for z in '3456'])
    add(f'{nm} 2-1-全',m,[np.array([f'2-1-{z}']*len(W)) for z in '3456'])
rows=[]
for nm,(m,hit,cost) in R.items():
    for y in sorted(W.y.unique()):
        mm=m&(W.y.values==y); n=mm.sum()
        if n>=200: rows.append((nm,y,n,hit[mm].sum()/(cost*n)))
T=pd.DataFrame(rows,columns=['買い方','年','n','回収']); P=T.pivot(index='買い方',columns='年',values='回収')
ys=list(P.columns)
cors=[P[ys[i]].corr(P[ys[i+1]]) for i in range(len(ys)-1)]
print('買い方の数',len(P),' 年',ys[0],'〜',ys[-1])
print('前の年と次の年の回収率の相関（年ごと）:',[round(x,2) for x in cors])
# 前の年の上位5 → 次の年
out=[]
for i in range(len(ys)-1):
    top=P[ys[i]].nlargest(5).index; out.append((ys[i],round(P.loc[top,ys[i]].mean(),3),round(P.loc[top,ys[i+1]].mean(),3),round(P[ys[i+1]].mean(),3)))
print('年 / 前の年の上位5の回収 / その5つの次の年 / 次の年の全体平均'); [print(*r) for r in out]
print('1.0を超えた（買い方,年）の数',int((P>1).sum().sum()),'/',int(P.notna().sum().sum()))
print(P[(P>1).any(axis=1)].round(2).to_string())
