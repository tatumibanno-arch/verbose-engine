"""「オッズより実際によく来るもの」探し（2026-12-01、score4 を見つけたときと同じ手順の1歩目）。
3連単の確定オッズから、各艇の「1着の売れ方」「3着内の売れ方」を出し、実際の1着・3着内と比べる（差＝実際−売れ方、ポイント）。
材料ごと・艇番ごとに帯で分け、前（2025-06〜2026-01）と後（2026-02〜11）の両方で同じ向きに大きいものを並べる。"""
import pandas as pd,numpy as np,sqlite3
S='/tmp/claude-0/-home-user-verbose-engine/968008a0-6ecf-5641-a3ff-006912b41722/scratchpad/'
o=pd.read_pickle(S+'odds3.pkl'); o['inv']=1/o.odds
o['q']=o.inv/o.groupby(['hd','jcd','rno']).inv.transform('sum')
parts=o.cb.str.split('-',expand=True)
q1=o.assign(l=parts[0]).groupby(['hd','jcd','rno','l']).q.sum()
q3=pd.concat([o.assign(l=parts[k])[['hd','jcd','rno','l','q']] for k in range(3)]).groupby(['hd','jcd','rno','l']).q.sum()
Q=pd.concat([q1.rename('q1'),q3.rename('q3')],axis=1).reset_index(); Q['lane']=Q.l.astype(int)
w=pd.read_pickle(S+'full2.pkl')
items=['r_lap','r_maw','r_cho','r_et','r_sst','r_ast','r_mo','r_nw','r_lw','gr','ser','wt','r_s4','gap','lw','nw']
rows=[]
for L in range(1,7):
    d=w[['hd','jcd','rno','rno','wind','wave','res3']].iloc[:, [0,1,2,4,5,6]].copy() if False else w[['hd','jcd','rno','wind','wave','res3']].copy()
    d['lane']=L
    for it in items:
        c=f'L{L}_{it}'
        if c in w: d[it]=w[c]
    d['ser1']=w['L1_ser']; d['r_s4_1']=w['L1_r_s4']
    rows.append(d)
D=pd.concat(rows); D=D.merge(Q[['hd','jcd','rno','lane','q1','q3']],on=['hd','jcd','rno','lane'])
t=D.res3.str.split('-',expand=True)
D['w1']=(t[0]==D.lane.astype(str)).astype(float); D['w3']=((t[0]==D.lane.astype(str))|(t[1]==D.lane.astype(str))|(t[2]==D.lane.astype(str))).astype(float)
D['form']=D.ser-(-0.444*D.nw+5.784)
D['per']=np.where(D.hd<'20260201','前','後')
bins={'r_lap':[0,1,2,3,4.5,7],'r_maw':[0,1,2,3,4.5,7],'r_cho':[0,1,2,3,4.5,7],'r_et':[0,1,2,3,4.5,7],'r_sst':[0,1,2,3,4.5,7],'r_ast':[0,1,2,3,4.5,7],
 'r_mo':[0,1,2,3,4.5,7],'r_nw':[0,1,2,3,4.5,7],'r_lw':[0,1,2,3,4.5,7],'gr':[0,1.5,2.5,3.5,5],'ser':[0,1.5,2.5,3.5,4.5,7],'wt':[0,50,52,54,70],
 'r_s4':[0,1,2,3,4.5,7],'form':[-9,-1,-0.5,0.5,1,9],'lw':[0,4,5,6,7,12],'wind':[-1,2,4,6,20],'wave':[-1,2,4,6,50],'ser1':[0,1.5,2.5,3.5,7]}
out=[]
for it,b in bins.items():
    D['bin']=pd.cut(D[it],b)
    g=D.groupby(['lane','bin','per'],observed=True).agg(n=('w1','size'),q1=('q1','mean'),w1=('w1','mean'),q3=('q3','mean'),w3=('w3','mean')).reset_index()
    g['d1']=(g.w1-g.q1)*100; g['d3']=(g.w3-g.q3)*100
    p=g.pivot_table(index=['lane','bin'],columns='per',values=['n','d1','d3','q1','w1'],observed=True)
    p.columns=[f'{a}_{b}' for a,b in p.columns]; p=p.reset_index(); p['材料']=it
    out.append(p)
R=pd.concat(out); R=R[(R.n_前>=1500)&(R.n_後>=1500)]
R['d1min']=np.where(np.sign(R.d1_前)==np.sign(R.d1_後),np.minimum(R.d1_前.abs(),R.d1_後.abs())*np.sign(R.d1_前),0)
R['d3min']=np.where(np.sign(R.d3_前)==np.sign(R.d3_後),np.minimum(R.d3_前.abs(),R.d3_後.abs())*np.sign(R.d3_前),0)
pd.set_option('display.width',250)
print('試した帯の数',len(R))
print('== 1着: 売れ方より実際によく来る（両期間とも、小さい方の差が大きい順）')
print(R.sort_values('d1min',ascending=False).head(15)[['材料','lane','bin','n_前','n_後','q1_後','w1_後','d1_前','d1_後']].round(3).to_string(index=False))
print('== 1着: 売れ方より来ない（買われすぎ）')
print(R.sort_values('d1min').head(8)[['材料','lane','bin','q1_後','w1_後','d1_前','d1_後']].round(3).to_string(index=False))
print('== 3着内: 売れ方より実際によく来る')
print(R.sort_values('d3min',ascending=False).head(15)[['材料','lane','bin','n_前','n_後','d3_前','d3_後']].round(2).to_string(index=False))
R.to_pickle(S+'calib.pkl')
