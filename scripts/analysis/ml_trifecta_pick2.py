"""その4に材料を足した版（2026-12-01）: 節間平均着順・当地勝率・級・体重・風・波・場。
score系から離れた探し方（2026-12-01、Ban「とらわれすぎないで」）: 機械学習で3連単の並びの確率を出し、
確率が高いレースでその1点（頭はどこでもよい）を買う。オッズは使わない（選ぶ材料にも学習にも）。
1着・2着・3着の3つの LightGBM（各艇の材料＋レース内の差・順位）→ P(i,j,k)=P1(i)・P2(j|i)・P3(k|i,j)（残りの艇で正規化）。
学習は 2025-06〜2026-01 だけ。確かめる 2026-02〜07、最後 2026-08〜11。線（確率の下限）は確かめる期間までで見る。"""
import sqlite3,numpy as np,pandas as pd,lightgbm as lgb,itertools,warnings; warnings.filterwarnings('ignore')
exec(open('scripts/analysis/three_signals.py').read().split("S2=picks(")[0])
K=key
D=X.copy()
for f in ['lap','mawari','chokusen','et','st']:
    D[f+'_d']=D[f]-D.groupby(K)[f].transform('min')
for f in ['nw','mo','c2']:
    D[f+'_d']=D[f]-D.groupby(K)[f].transform('max')
import json as _j
_c=sqlite3.connect('data/boatrace.db')
_e=pd.read_sql("select hd,jcd,rno,lane,grade,json_extract(data,'$.series_results') sr,json_extract(data,'$.local_win_rate') lw,json_extract(data,'$.weight') wt from entries where hd>='20250601'",_c)
_e['rno']=_e.rno.astype(int)
_e['ser']=_e.sr.map(lambda s:np.mean([int(ch) for ch in (s or '') if ch in '123456']) if any(ch in '123456' for ch in (s or '')) else np.nan)
_e['gr']=_e.grade.map({'A1':4,'A2':3,'B1':2,'B2':1}); _e['lw']=pd.to_numeric(_e.lw,errors='coerce'); _e['wt']=pd.to_numeric(_e.wt,errors='coerce')
_b=pd.read_sql("select hd,jcd,rno,json_extract(data,'$.wind_speed') wind,json_extract(data,'$.wave_height') wave from beforeinfo where lane=1 and hd>='20250601'",_c); _b['rno']=_b.rno.astype(int)
for k in ['hd','jcd']: _e[k]=_e[k].astype(D[k].dtype); _b[k]=_b[k].astype(D[k].dtype)
D=D.merge(_e[K+['lane','ser','gr','lw','wt']],on=K+['lane'],how='left').merge(_b,on=K,how='left')
for f_ in ['wind','wave']: D[f_]=pd.to_numeric(D[f_],errors='coerce')
D['jc']=D.jcd.astype(int)
for f_ in ['ser','lw','gr']:
    D['r_'+f_]=D.groupby(K)[f_].rank(ascending=(f_=='ser'))
res=p[K+['res']].drop_duplicates(K)
D=D.merge(res,on=K)
D['pos']=[ (r.split('-').index(str(l))+1) if str(l) in r.split('-') else 9 for r,l in zip(D.res,D.lane)]
D['hd']=D.hd.astype(str)
feats=['ser','gr','lw','wt','wind','wave','jc','r_ser','r_lw','r_gr','lane','lap','mawari','chokusen','et','st','nw','mo','c2','r_lap','r_maw','r_cho','r_ex','r_st','r_nw','r_mo','r_c2','lap_d','mawari_d','chokusen_d','et_d','st_d','nw_d','mo_d','c2_d']
import sys
WF='--wf' in sys.argv   # 毎月その月より前で学習し直す（2026-02 以降）
P=dict(objective='binary',learning_rate=0.05,num_leaves=31,min_data_in_leaf=200,feature_fraction=0.8,bagging_fraction=0.8,bagging_freq=1,verbose=-1,num_threads=4)
D['ym']=D.hd.str[:6]
for k in [1,2,3]: D[f's{k}']=np.nan
tr=D[D.hd<'20260201']
for k in [1,2,3]:
    m=lgb.train(P,lgb.Dataset(tr[feats],(tr.pos==k).astype(int)),num_boost_round=300)
    D[f's{k}']=m.predict(D[feats])
if WF:
    for ym in sorted(D.ym.unique()):
        if ym<'202602': continue
        tr=D[D.ym<ym]; te=D.ym==ym
        for k in [1,2,3]:
            m=lgb.train(P,lgb.Dataset(tr[feats],(tr.pos==k).astype(int)),num_boost_round=300)
            D.loc[te,f's{k}']=m.predict(D.loc[te,feats])
D=D.sort_values(K+['lane'])
g=D.groupby(K)
races=[]; 
perms=list(itertools.permutations(range(6),3))
arr={k:np.stack(g[f's{k}'].apply(lambda s:np.pad(s.values,(0,6-len(s)),constant_values=0)).values) for k in [1,2,3]}
keys=g.size().reset_index()[K]
s1,s2,s3=arr[1],arr[2],arr[3]
p1=s1/s1.sum(1,keepdims=True)
best_p=np.zeros(len(keys)); best_c=['']*len(keys)
probs=np.zeros((len(keys),len(perms)))
for t,(i,j,k) in enumerate(perms):
    rem2=s2.sum(1)-s2[:,i]; pj=s2[:,j]/rem2
    rem3=s3.sum(1)-s3[:,i]-s3[:,j]; pk=s3[:,k]/rem3
    probs[:,t]=p1[:,i]*pj*pk
bi=probs.argmax(1); keys['pb']=probs.max(1); keys['cb']=[f'{perms[b][0]+1}-{perms[b][1]+1}-{perms[b][2]+1}' for b in bi]
keys['p2nd']=np.sort(probs,1)[:,-2]
keys=keys.merge(p[K+['res','payout']].drop_duplicates(K),on=K); keys['hd']=keys.hd.astype(str); keys['jcd']=keys.jcd.astype(str).str.zfill(2)
keys['ret']=(keys.res==keys.cb)*keys.payout; keys['head']=keys.cb.astype(str).str.slice(0,1)
S2_=picks(['r_lap','r_maw','r_cho','r_ex','r_nw','r_mo','r_c2'],10); S3_=picks(['r_lap','r_cho','r_ex','r_mo'],5.5)
sig=pd.concat([S2_[K],S3_[K]]).drop_duplicates(); sig['hd']=sig.hd.astype(str); sig['jcd']=sig.jcd.astype(str).str.zfill(2); sig['insig']=1
keys=keys.merge(sig,on=K,how='left'); keys['insig']=keys.insig.fillna(0)
bad=['07','04','21','02','01']
per=[('学習','20250601','20260201'),('確かめる','20260201','20260801'),('最後','20260801','20261201')]
def row(s):
    o=[]
    for lab,a,b in per:
        q=s[(s.hd>=a)&(s.hd<b)]; n=len(q)
        o.append(f"{lab} n={n} 的中{(q.ret>0).mean()*100:.0f}% 回収{q.ret.sum()/(100*n):.2f} 1本抜き{(q.ret.sum()-q.ret.max())/(100*n):.2f}" if n else f'{lab} n=0')
    return ' | '.join(o)
print('予測の当たり方（確かめる期間）: 予測確率の平均と実際の的中')
v=keys[(keys.hd>='20260201')&(keys.hd<'20260801')]
for a,b in [(0,.05),(.05,.08),(.08,.12),(.12,.16),(.16,.2),(.2,.3),(.3,1)]:
    q=v[(v.pb>=a)&(v.pb<b)]; print(f'  {a:.2f}〜{b:.2f}: n={len(q)} 予測{q.pb.mean():.3f} 実際{(q.ret>0).mean():.3f} 回収{q.ret.sum()/(100*max(1,len(q))):.2f}')
print('== 確率の下限ごと（全場 / 5場除く / 今の知らせと別のレースだけ）')
for t in [0.10,0.12,0.14,0.16,0.18,0.20,0.25]:
    s=keys[keys.pb>=t]
    print(f' p≥{t}:',row(s)); print('    5場除く:',row(s[~s.jcd.isin(bad)])); print('    知らせと別:',row(s[(s.insig==0)&~s.jcd.isin(bad)]))
print('== 頭ごと（p≥0.12、5場除く）')
for h in '123456':
    s=keys[(keys.pb>=0.12)&(keys.head==h)&~keys.jcd.isin(bad)]; print(f'  {h}頭:',row(s))
keys.to_pickle('/tmp/claude-0/-home-user-verbose-engine/968008a0-6ecf-5641-a3ff-006912b41722/scratchpad/mlpick'+('_wf' if WF else '')+'.pkl')
