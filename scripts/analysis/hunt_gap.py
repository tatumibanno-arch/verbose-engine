"""score系以外の新しい形を探す（2026-12-01、Ban「見つけるまで」）。軸は「評判（勝率・節間・当地）より今日の足が良い艇」。
期間3つ: 探す 2025-06〜2026-01 / 確かめる 2026-02〜07 / 最後 2026-08〜11。全部の形を先にここに書いてから回す。"""
import pandas as pd,numpy as np,sys
S='/tmp/claude-0/-home-user-verbose-engine/968008a0-6ecf-5641-a3ff-006912b41722/scratchpad/'
w=pd.read_pickle(S+'full2.pkl')
L=range(1,7)
def arr(f): return np.stack([w[f'L{l}_{f}'].values for l in L],1).astype(float)
ET=arr('et'); GAP=arr('gap'); S4=arr('s4'); LAP=arr('lap'); MAW=arr('maw'); RNW=arr('r_nw'); SER=arr('ser')
def pick2(score,mask_lanes,higher=True):
    """②〜⑥(mask)から score の上位2艇（艇番）"""
    sc=np.where(mask_lanes,score if higher else -score,-np.inf)
    o=np.argsort(-sc,axis=1,kind='stable'); return o[:,0]+1,o[:,1]+1
def by_et(a,b):
    ea=ET[np.arange(len(w)),a-1]; eb=ET[np.arange(len(w)),b-1]; f=ea<=eb
    return np.where(f,a,b),np.where(f,b,a)
outer=np.zeros((len(w),6),bool); outer[:,1:]=True
def t3(h,a,b): return pd.Series([f'{x}-{y}-{z}' for x,y,z in zip(h,a,b)],index=w.index)
one=np.ones(len(w),int)
a_s4,b_s4=pick2(-S4,outer); a_s4,b_s4=by_et(a_s4,b_s4)
a_g,b_g=pick2(GAP,outer); a_g,b_g=by_et(a_g,b_g)
a_l,b_l=pick2(-LAP,outer); a_l,b_l=by_et(a_l,b_l)
a_m,b_m=pick2(-MAW,outer); a_m,b_m=by_et(a_m,b_m)
r=w
C={}
C['A1 ①足1位・勝率3位以下 → 1-足次点-次々点']=( (r.L1_r_s4==1)&(r.L1_r_nw>=3), [t3(one,a_s4,b_s4)],'sanrensho')
C['A2 ①足2位内 → 1-評判ずれ上位2艇']=( (r.L1_r_s4<=2), [t3(one,a_g,b_g)],'sanrensho')
C['A2b ①足1位 → 1-評判ずれ上位2艇']=( (r.L1_r_s4==1), [t3(one,a_g,b_g)],'sanrensho')
C['A3 ①一周1位・節間2.5超 → 1-一周次点-次々点']=( (r.L1_r_lap==1)&(r.L1_ser>2.5), [t3(one,a_l,b_l)],'sanrensho')
C['A4 ①一周1位・当地勝率6未満 → 1-一周次点-次々点']=( (r.L1_r_lap==1)&(r.L1_lw<6), [t3(one,a_l,b_l)],'sanrensho')
C['A5 ①まわり足1位・B級 → 1-まわり次点-次々点']=( (r.L1_r_maw==1)&(r.L1_gr<=2), [t3(one,a_m,b_m)],'sanrensho')
C['A6 ①足1位・節間3超・当地6未満 → 1-足次点-次々点']=( (r.L1_r_s4==1)&(r.L1_ser>3)&(r.L1_lw<6), [t3(one,a_s4,b_s4)],'sanrensho')
# 外の頭
for k in [2,3,4]:
    C[f'B{k} ⓚ足1位・勝率4位以下・①足4位以下 → 単勝{k}']=( (r[f'L{k}_r_s4']==1)&(r[f'L{k}_r_nw']>=4)&(r.L1_r_s4>=4), [pd.Series(str(k),index=w.index)],'tansho')
    C[f'B{k}b 同 → {k}-1-流し']=( (r[f'L{k}_r_s4']==1)&(r[f'L{k}_r_nw']>=4)&(r.L1_r_s4>=4), [pd.Series(f'{k}-1-{z}',index=w.index) for z in range(2,7) if z!=k],'sanrensho')
C['B5 外の艇が一周1位・節間3超・①一周3位以下 → 単勝その艇']=None
# 2連単・3連複
C['D1 ①足1位 → 2連単 1-評判ずれ1位']=( (r.L1_r_s4==1), [pd.Series([f'1-{x}' for x in a_g],index=w.index)],'nirensho')
C['D2 ①足1位・勝率3位以下 → 2連単 1-足次点']=( (r.L1_r_s4==1)&(r.L1_r_nw>=3), [pd.Series([f'1-{x}' for x in a_s4],index=w.index)],'nirensho')
# 外の頭 B5
lap1=np.argmin(np.where(np.isnan(LAP),9e9,LAP),1)+1
b5=(lap1>=2)&(SER[np.arange(len(w)),lap1-1]>3)&(r.L1_r_lap>=3)
C['B5 外の艇が一周1位・節間3超・①一周3位以下 → 単勝その艇']=(b5,[pd.Series(lap1.astype(str),index=w.index)],'tansho')
col={'tansho':('res1','pay1'),'nirensho':('res2','pay2'),'sanrensho':('res3','pay3')}
per=[('探す','20250601','20260201'),('確かめる','20260201','20260801'),('最後','20260801','20261201')]
print('試した数',len(C))
for nm,(m,tix,tt) in C.items():
    m=pd.Series(m,index=w.index).fillna(False).astype(bool)
    rc,pc=col[tt]; hit=pd.concat([(t==w[rc]) for t in tix],axis=1).any(axis=1); ret=hit*w[pc]; cost=100*len(tix)
    out=[]
    for lab,a,b in per:
        mm=m&(w.hd>=a)&(w.hd<b); n=int(mm.sum()); s=ret[mm]
        out.append(f"{lab} n={n} 回収{s.sum()/(cost*n):.2f} 1本抜き{(s.sum()-s.max())/(cost*n):.2f}" if n else f'{lab} n=0')
    print(nm,'\n   ',' | '.join(out))
