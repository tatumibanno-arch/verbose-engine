exec(open('scripts/analysis/three_signals.py').read().split("S=pd.concat([S1,S2,S3])")[0])
P=p.copy(); P['hd']=P.hd.astype(str)
def score(sub,th):
    T=picks(sub,th).merge(p,on=key); T['hd']=T.hd.astype(str); T['ret']=(T.res==T.cb)*T.payout; return T
def lap(g):
    W2=Lp.pivot_table(index=key,columns='o',values=['lane','lap'],aggfunc='first'); W2.columns=[f'{a}{b}' for a,b in W2.columns]; W2=W2.reset_index().merge(e[key+['e2','e3']],on=key)
    W2=W2[(W2.lane1==1)&W2[['lane2','lane3']].isin([2,3]).all(1)&((W2.lap4-W2.lap3)>=g)]; W2['cb']=np.where(W2.e2<=W2.e3,'1-2-3','1-3-2')
    T=W2[key+['cb']].merge(p,on=key); T['hd']=T.hd.astype(str); T['ret']=(T.res==T.cb)*T.payout; return T
def st(T,a,b):
    s=T[(T.hd>=a)&(T.hd<b)]; n=len(s)
    return n, (s.ret.sum()/(100*n) if n else np.nan), ((s.ret.sum()-s.ret.max())/(100*n) if n else np.nan)
subs={'7項目':['r_lap','r_maw','r_cho','r_ex','r_nw','r_mo','r_c2'],'4項目':['r_lap','r_cho','r_ex','r_mo'],'オリ展3':['r_lap','r_maw','r_cho'],'一周+展示':['r_lap','r_ex'],'6項目':['r_lap','r_maw','r_cho','r_ex','r_mo','r_nw'],'一周直線展示':['r_lap','r_cho','r_ex']}
rows=[]
for nm,sub in subs.items():
    for th in np.arange(2,14,0.5):
        T=score(sub,th); n,r,r1=st(T,'20250601','20260801')
        if n<300: continue
        rows.append(('score',nm,th,n,r,r1,*st(T,'20260801','20261201')))
for g in [0.1,0.2,0.3,0.4,0.5,0.6]:
    T=lap(g); n,r,r1=st(T,'20250601','20260801'); rows.append(('lap','一周',g,n,r,r1,*st(T,'20260801','20261201')))
R=pd.DataFrame(rows,columns=['型','点数','線','n_前','回収_前','1本抜き_前','n_後','回収_後','1本抜き_後'])
pd.set_option('display.width',200)
print('試した数',len(R))
print('7月までで選ぶ（1本抜きの回収が高い順・上位8）'); print(R.sort_values('1本抜き_前',ascending=False).head(8).round(2).to_string())
print('lap'); print(R[R.型=='lap'].round(2).to_string())
print('全候補の8-11月の平均回収',round(R.回収_後.mean(),2),' 7月までの上位10の8-11月平均',round(R.sort_values('1本抜き_前',ascending=False).head(10).回収_後.mean(),2))
