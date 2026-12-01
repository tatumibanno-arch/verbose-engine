"""①頭の3連単1点の大きな総当たり（2026-12-01、Ban「100%超えるの見つかるまで」）。
買い目の作り方6 × 条件（材料の印40から1つか2つ）。期間: 探す 2025-06〜2026-01 / 確かめる 2026-02〜07 / 最後 2026-08〜11（最後は全部終わってから1回だけ見る）。
合格: 探す・確かめるとも 本数100以上・回収1.15以上・1本抜き1.05以上・勝ち月が半分以上。"""
import pandas as pd,numpy as np,itertools,json,sqlite3,sys
S='/tmp/claude-0/-home-user-verbose-engine/968008a0-6ecf-5641-a3ff-006912b41722/scratchpad/'
w=pd.read_pickle(S+'full2.pkl')
L=range(1,7); n=len(w); idx=np.arange(n)
def arr(f): return np.stack([w[f'L{l}_{f}'].values for l in L],1).astype(float)
for l in L: w[f'L{l}_s6']=w[[f'L{l}_r_{k}' for k in ['lap','maw','cho','et','nw','mo']]].sum(1)
ET=arr('et')
def top2(M,low=True):
    M=M.copy(); M[:,0]=np.inf if low else -np.inf
    M=np.where(np.isnan(M),np.inf if low else -np.inf,M)
    o=np.argsort(M if low else -M,1,kind='stable'); a,b=o[:,0],o[:,1]
    f=ET[idx,a]<=ET[idx,b]; s,t=np.where(f,a,b)+1,np.where(f,b,a)+1
    return np.array([f'1-{x}-{y}' for x,y in zip(s,t)])
T={'4項目順':top2(arr('s4')),'6項目順':top2(arr('s6')),'一周順':top2(arr('lap')),'展示順':top2(arr('et')),'まわり足順':top2(arr('maw')),'勝率順':top2(arr('nw'),low=False)}
ml=pd.read_pickle(S+'mlpick_wf.pkl')[['hd','jcd','rno','cb','pb']]; ml['rno']=ml.rno.astype(int)
w=w.merge(ml,on=['hd','jcd','rno'],how='left')
T['機械学習の1位']=np.where(w.cb.fillna('').str.startswith('1-'),w.cb.fillna(''),'')
S4=arr('s4'); s4r=np.sort(np.where(np.isnan(S4),99,S4),1)
w['g34']=s4r[:,3]-s4r[:,2]; w['g12']=s4r[:,1]-s4r[:,0]
nwexp=-0.444*w.L1_nw+5.784; w['form']=w.L1_ser-nwexp
inv=['24','18','21','12','09','08','20','13','19']
A={'①足1位':w.L1_r_s4==1,'①足2位内':w.L1_r_s4<=2,'足3位と4位の差≥3':w.g34>=3,'足3位と4位の差≥5':w.g34>=5,'①と2位の差≥3':(w.L1_r_s4==1)&(w.g12>=3),
 '①一周1位':w.L1_r_lap==1,'①展示1位':w.L1_r_et==1,'①まわり1位':w.L1_r_maw==1,'①スタ展2位内':w.L1_r_sst<=2,'①スタ展4位以下':w.L1_r_sst>=4,'①平均ST2位内':w.L1_r_ast<=2,
 '①勝率1位':w.L1_r_nw==1,'①勝率3位以下':w.L1_r_nw>=3,'①A1':w.L1_gr==4,'①B級':w.L1_gr<=2,'①当地6未満':w.L1_lw<6,'①当地6.5以上':w.L1_lw>=6.5,
 '①節間2.5超':w.L1_ser>2.5,'①節間2.0以下':w.L1_ser<=2.0,'①調子ふつう':w.form.abs()<0.5,'①モーター2位内':w.L1_r_mo<=2,'①モーター4位以下':w.L1_r_mo>=4,
 '②足4位以下':w.L2_r_s4>=4,'④足2位内':w.L4_r_s4<=2,'⑤⑥足4位以下':(w.L5_r_s4>=4)&(w.L6_r_s4>=4),
 '風0〜2m':w.wind<=2,'風5m以上':w.wind>=5,'波0〜2cm':w.wave<=2,'波5cm以上':w.wave>=5,'1〜4R':w.rno<=4,'9〜12R':w.rno>=9,'インの強い場':w.jcd.isin(inv),
 '5場以外':~w.jcd.isin(['07','04','21','02','01']),'機械学習10%以上':w.pb>=0.10,'機械学習13%以上':w.pb>=0.13,'①体重52以上':w.L1_wt>=52,'①体重52未満':w.L1_wt<52,
 '①一周差0.1以上で1位':(w.L1_r_lap==1)&((np.sort(np.where(np.isnan(arr('lap')),99,arr('lap')),1)[:,1]-w.L1_lap)>=0.1),'全部':pd.Series(True,index=w.index)}
A={k:np.asarray(v.fillna(False) if hasattr(v,'fillna') else v,bool) for k,v in A.items()}
per=[('D',w.hd<'20260201'),('V',(w.hd>='20260201')&(w.hd<'20260801')),('F',w.hd>='20260801')]
per={k:np.asarray(v) for k,v in per}
ym=w.hd.str[:6].values; res=w.res3.values; pay=w.pay3.fillna(0).values
keys=list(A); combos=[(k,) for k in keys]+list(itertools.combinations(keys,2))
rows=[]
for tn,tk in T.items():
    hit=(tk==res)*pay; valid=tk!=''
    for cb in combos:
        m=valid.copy()
        for k in cb: m&=A[k]
        r={'買い目':tn,'条件':' × '.join(cb)}
        for pn,pm in per.items():
            mm=m&pm; c=int(mm.sum()); h=hit[mm]
            if c==0: r.update({pn+'n':0}); continue
            mon=pd.Series(h-100,index=ym[mm]).groupby(level=0).sum()
            r.update({pn+'n':c,pn+'roi':h.sum()/(100*c),pn+'r1':(h.sum()-h.max())/(100*c),pn+'win':(mon>0).mean()})
        rows.append(r)
R=pd.DataFrame(rows); R.to_pickle(S+'sweep_one.pkl')
print('試した数',len(R))
ok=lambda p,nmin: (R[p+'n']>=nmin)&(R[p+'roi']>=1.15)&(R[p+'r1']>=1.05)&(R[p+'win']>=0.5)
d=ok('D',150); v=ok('V',100)
print('探すで合格',int(d.sum()),' そのうち確かめるでも合格',int((d&v).sum()))
print('参考: 探すの合格と関係なく確かめるで合格する割合',round(v[R.Vn>=100].mean(),3),' 探すで合格した組の中での割合',round(v[d].mean(),3) if d.sum() else '-')
P=R[d&v].copy()
print('== 両方合格（最後の期間はまだ見ていない）'); print(P[['買い目','条件','Dn','Droi','Dr1','Vn','Vroi','Vr1']].round(2).sort_values('Vr1',ascending=False).to_string(index=False))
