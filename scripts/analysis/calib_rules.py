"""calib_scan.py で見つかった「売れ方より来る」を使う単純な形（2026-12-01）。決める数字は1〜2個まで。3期間（探す〜01 / 確かめる02〜07 / 最後08〜11）。
R1 ①スタ展5〜6位 × ①足(4項目)1位 → 1-足2位-足3位（展示順）
R2 ①足2位内 × ②足1位 → 1-2-足の次点 と 2-1-足の次点（2点）／ 1-2-次点 だけ
R3 ①足1位 × ⑤一周1位 → 1-5-足の次点 と 1-足の次点-5（2点）
R4 ①スタ展5〜6位 × ①一周1位 → 1-一周2位-一周3位（展示順）
R5 ①足1位 × ②足2位（①②が抜けている）→ 1-2-足3位
5場は除く。"""
import pandas as pd,numpy as np
S='/tmp/claude-0/-home-user-verbose-engine/968008a0-6ecf-5641-a3ff-006912b41722/scratchpad/'
w=pd.read_pickle(S+'full2.pkl'); w=w[~w.jcd.isin(['07','04','21','02','01'])].reset_index(drop=True)
n=len(w); idx=np.arange(n); L=range(1,7)
arr=lambda f: np.stack([w[f'L{l}_{f}'].values for l in L],1).astype(float)
ET=arr('et'); S4=arr('s4'); LAP=arr('lap')
def order(M,excl):
    M=np.where(np.isnan(M),np.inf,M).copy()
    for e in excl: M[:,e-1]=np.inf
    return np.argsort(M,1,kind='stable')+1
def by_et(a,b):
    f=ET[idx,a-1]<=ET[idx,b-1]; return np.where(f,a,b),np.where(f,b,a)
o4=order(S4,[1]); a4,b4=by_et(o4[:,0],o4[:,1])
oL=order(LAP,[1]); aL,bL=by_et(oL[:,0],oL[:,1])
o4x12=order(S4,[1,2]); o4x15=order(S4,[1,5])
J=lambda *xs: ['-'.join(map(str,t)) for t in zip(*xs)]
one=np.ones(n,int); two=2*one; five=5*one
C={
 'R1 ①スタ展遅い×①足1位 → 1-足2位-3位':((w.L1_r_sst>=5)&(w.L1_r_s4==1),[J(one,a4,b4)]),
 'R1b 同（①スタ展4位以下）':((w.L1_r_sst>=4)&(w.L1_r_s4==1),[J(one,a4,b4)]),
 'R2 ①足2位内×②足1位 → 1-2-次点・2-1-次点':((w.L1_r_s4<=2)&(w.L2_r_s4==1),[J(one,two,o4x12[:,0]),J(two,one,o4x12[:,0])]),
 'R2b 同 1-2-次点だけ':((w.L1_r_s4<=2)&(w.L2_r_s4==1),[J(one,two,o4x12[:,0])]),
 'R3 ①足1位×⑤一周1位 → 1-5-次点・1-次点-5':((w.L1_r_s4==1)&(w.L5_r_lap==1),[J(one,five,o4x15[:,0]),J(one,o4x15[:,0],five)]),
 'R4 ①スタ展遅い×①一周1位 → 1-一周2位-3位':((w.L1_r_sst>=5)&(w.L1_r_lap==1),[J(one,aL,bL)]),
 'R5 ①足1位×②足2位 → 1-2-足3位':((w.L1_r_s4==1)&(w.L2_r_s4==2),[J(one,two,o4x12[:,0])]),
 '参考 ①足1位 → 1-足2位-3位':((w.L1_r_s4==1),[J(one,a4,b4)]),
}
per=[('探す','20250601','20260201'),('確かめる','20260201','20260801'),('最後','20260801','20261201')]
for nm,(m,tix) in C.items():
    m=np.asarray(m.fillna(False)); T=np.array(tix).T
    bad=np.array([len(set(x for t in row for x in t.split('-')))<3 for row in T])
    hit=np.zeros(n)
    for k in range(T.shape[1]): hit+=(T[:,k]==w.res3.values)*w.pay3.fillna(0).values
    cost=100*T.shape[1]; o=[]
    for lab,a,b in per:
        mm=m&~bad&(w.hd>=a).values&(w.hd<b).values; c=mm.sum(); h=hit[mm]
        o.append(f"{lab} n={c} 的中{(h>0).mean()*100:.0f}% 回収{h.sum()/(cost*c):.2f} 1本抜き{(h.sum()-h.max())/(cost*c):.2f}")
    print(nm,'\n   ',' | '.join(o))
