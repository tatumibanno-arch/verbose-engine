"""今の時代（2025-05〜）で、F持ちを軸に①頭1点を探す（2026-12-01）。探す 2025-05〜12 / 確かめる 2026-01〜11。5場除く。
作り方: 足の上位2艇（4項目・7項目・一周）を展示順で2・3着、3位と4位の差の線 0/2/3/4。条件: ①F無し×他にF持ち1人以上 / 他にF持ち2人以上 / 選んだ2・3着にF持ちがいる / いない。"""
import pandas as pd,numpy as np,itertools
S='/tmp/claude-0/-home-user-verbose-engine/968008a0-6ecf-5641-a3ff-006912b41722/scratchpad/'
X=pd.read_pickle(S+'X_all.pkl'); p=pd.read_pickle(S+'p_all.pkl'); K=['hd','jcd','rno']
X=X[(X.hd>='20250501')&~X.jcd.isin(['07','04','21','02','01'])]
rc=pd.read_parquet(S+'n2/result_codes.parquet'); rc['d']=pd.to_datetime(rc.hd)
term=lambda d: np.where(d.dt.month<=4,(d.dt.year-1).astype(str)+'B',np.where(d.dt.month<=10,d.dt.year.astype(str)+'A',d.dt.year.astype(str)+'B'))
rc['term']=term(rc.d); f=rc[rc.code=='F'][['racer_no','hd','term']]
ent=rc[['hd','jcd','rno','lane','racer_no','term']]
m=ent[['hd','racer_no','term']].drop_duplicates().merge(f.rename(columns={'hd':'hf'}),on=['racer_no','term'])
m=m[m.hf<m.hd].groupby(['hd','racer_no']).size().rename('fn').reset_index()
ent=ent.merge(m,on=['hd','racer_no'],how='left'); ent['fn']=ent.fn.fillna(0); ent['rno']=ent.rno.astype(int); ent['lane']=ent.lane.astype(int)
X=X.merge(ent[K+['lane','fn']],on=K+['lane'],how='left'); X['fn']=X.fn.fillna(0)
X=X[X.hd<='20261123']   # Fの記録がある所まで
fam={'4項目':['r_lap','r_cho','r_ex','r_mo'],'7項目':['r_lap','r_maw','r_cho','r_ex','r_nw','r_mo','r_c2'],'一周':['r_lap']}
rows=[]
for nm,sub in fam.items():
    Y=X.copy(); Y['sc']=Y[sub].sum(1); Y=Y.sort_values(K+['sc','lane']); Y['o']=Y.groupby(K).cumcount()+1
    T=Y[Y.o<=4].pivot_table(index=K,columns='o',values=['lane','sc','et','fn'],aggfunc='first'); T.columns=[f'{a}{b}' for a,b in T.columns]; T=T.reset_index()
    T=T[T.lane1==1].copy(); a,b=T.lane2.astype(int).astype(str),T.lane3.astype(int).astype(str); f_=T.et2<=T.et3
    T['cb']='1-'+np.where(f_,a,b)+'-'+np.where(f_,b,a); T['g']=T.sc4-T.sc3
    fo=X[X.lane>=2].groupby(K).fn.apply(lambda s:(s>=1).sum()).rename('fo').reset_index(); T=T.merge(fo,on=K,how='left')
    T=T.merge(p,on=K); T['ret']=(T.res==T.cb)*T.payout
    conds={'全部':T.g>-99,'①F無し×他にF持ち1人以上':(T.fn1==0)&(T.fo>=1),'他にF持ち2人以上':T.fo>=2,'2・3着にF持ち':(T.fn2>=1)|(T.fn3>=1),'2・3着にF持ちなし×他にF持ち':((T.fn2==0)&(T.fn3==0))&(T.fo>=1),'F持ちなし':T.fo==0}
    for th in [0,2,3,4]:
        for cn,cm in conds.items():
            s=T[cm&(T.g>=th)]; r={'作り方':nm,'線':th,'条件':cn}
            for lab,x,y in [('探す','20250501','20260101'),('確かめる','20260101','20261201')]:
                z=s[(s.hd>=x)&(s.hd<y)]; n=len(z)
                r[lab+'n']=n; r[lab]=z.ret.sum()/(100*n) if n else np.nan; r[lab+'3抜き']=(z.ret.sum()-z.ret.sort_values(ascending=False).iloc[:3].sum())/(100*n) if n>3 else np.nan
            rows.append(r)
R=pd.DataFrame(rows); pd.set_option('display.width',220)
print('試した数',len(R))
ok=R[(R.探すn>=150)&(R.確かめるn>=150)&(R.探す3抜き>=1.0)&(R.確かめる3抜き>=1.0)]
print('== 両方で3本抜き1.0以上（本数150以上）'); print(ok.sort_values('確かめる3抜き',ascending=False).round(2).to_string(index=False))
print('== 参考: 全部（条件なし）'); print(R[R.条件=='全部'].round(2).to_string(index=False))
print('== 確かめるの3本抜きが高い順（本数150以上）')
print(R[(R.探すn>=150)&(R.確かめるn>=150)].sort_values('確かめる3抜き',ascending=False).head(10).round(2).to_string(index=False))
