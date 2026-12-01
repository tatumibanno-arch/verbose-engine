"""初見のデータ（2024-03〜2025-05）で今の知らせを採点する（2026-12-01）。知らせはすべて 2025-06 以降のデータで作ったもの。
材料は本番・バックテストと同じ: オリ展（oriten）、公式展示タイム（beforeinfo、無い日は results の exhibition_time）、全国勝率・モーター2連率（entries）、
その枠の2連率（期別成績、レース日より前の期）。5場（桐生・戸田・平和島・蒲郡・芦屋）を除いた数字も出す。"""
import sqlite3,json,numpy as np,pandas as pd,warnings; warnings.filterwarnings('ignore')
c=sqlite3.connect('data/boatrace.db'); key=['hd','jcd','rno']; A,B='20240301','20250531'
o=pd.read_sql(f"select hd,jcd,rno,lane,lap,mawari,chokusen from oriten where hd between '{A}' and '{B}'",c)
r=pd.read_sql(f"select hd,jcd,rno,lane,data from results where hd between '{A}' and '{B}'",c)
r['et']=pd.to_numeric(r.data.map(lambda s:json.loads(s).get('exhibition_time')),errors='coerce'); r=r.drop(columns='data')
b=pd.read_sql(f"select hd,jcd,rno,lane,exhibition_time et2 from beforeinfo where hd between '{A}' and '{B}'",c)
e=pd.read_sql(f"select hd,jcd,rno,lane,racer_no,json_extract(data,'$.national_win_rate') nw,json_extract(data,'$.motor_2ren_rate') mo from entries where hd between '{A}' and '{B}'",c)
s=pd.read_sql("select hd shd,racer_no,data from racer_stats where hd>='20230101'",c); j=s.data.apply(json.loads)
for k in range(1,7):
    s[f'c{k}n']=j.apply(lambda x:x.get(f'c{k}_starts') or 0); s[f'c{k}t2']=j.apply(lambda x:(x.get(f'c{k}_pos1') or 0)+(x.get(f'c{k}_pos2') or 0))
s=s.drop(columns='data'); e['d']=pd.to_datetime(e.hd); s['d']=pd.to_datetime(s.shd)
e=pd.merge_asof(e.sort_values('d'),s.sort_values('d'),on='d',by='racer_no',allow_exact_matches=False)
e['c2r']=[(getattr(x,f'c{x.lane}t2')+2)/(getattr(x,f'c{x.lane}n')+5) if not pd.isna(getattr(x,f'c{x.lane}n')) else np.nan for x in e.itertuples()]
for q in ('nw','mo'): e[q]=pd.to_numeric(e[q],errors='coerce')
for z in (o,r,b,e): z['rno']=z.rno.astype(int); z['lane']=z.lane.astype(int)
X=o.merge(r,on=key+['lane'],how='left').merge(b,on=key+['lane'],how='left').merge(e[key+['lane','nw','mo','c2r']],on=key+['lane'],how='left')
X['et']=X.et2.fillna(X.et)
X=X[X.groupby(key).lap.transform('count')>=5]
rk=lambda col,asc=True: X.groupby(key)[col].rank(ascending=asc,method='average')
X['r_lap']=rk('lap'); X['r_maw']=rk('mawari'); X['r_cho']=rk('chokusen'); X['r_ex']=rk('et'); X['r_nw']=rk('nw',False); X['r_mo']=rk('mo',False); X['r_c2']=rk('c2r',False)
for q in ('r_cho','r_maw'): X[q]=X[q].fillna(3.5)
for q in ('r_ex','r_nw','r_mo','r_c2','r_lap'): X[q]=X[q].fillna(0)
p=pd.read_sql(f"select hd,jcd,rno,combination res,payout from payouts where ticket_type='sanrensho' and hd between '{A}' and '{B}'",c).drop_duplicates(key); p['rno']=p.rno.astype(int)
def picks(sub,th):
    Y=X.copy(); Y['sc']=Y[sub].sum(1); Y=Y.sort_values(key+['sc','lane']); Y['o']=Y.groupby(key).cumcount()+1
    T=Y[Y.o<=4].pivot_table(index=key,columns='o',values=['lane','sc','et'],aggfunc='first'); T.columns=[f'{a}{b}' for a,b in T.columns]; T=T.reset_index()
    T=T[(T.lane1==1)&((T.sc4-T.sc3)>=th)]; a,b_=T.lane2.astype(int).astype(str),T.lane3.astype(int).astype(str); f=T.et2<=T.et3
    T['cb']='1-'+np.where(f,a,b_)+'-'+np.where(f,b_,a); return T[key+['cb']]
S2=picks(['r_lap','r_maw','r_cho','r_ex','r_nw','r_mo','r_c2'],10).assign(sig='score')
S3=picks(['r_lap','r_cho','r_ex','r_mo'],5.5).assign(sig='score4')
Lp=X[key+['lane','lap','et']].dropna(subset=['lap']).sort_values(key+['lap','lane']); Lp['o']=Lp.groupby(key).cumcount()+1
W=Lp.pivot_table(index=key,columns='o',values=['lane','lap'],aggfunc='first'); W.columns=[f'{a}{b}' for a,b in W.columns]; W=W.reset_index()
ee=X.pivot_table(index=key,columns='lane',values='et').reset_index(); ee.columns=key+[f'e{k}' for k in range(1,7)]; W=W.merge(ee[key+['e2','e3']],on=key)
W=W[(W.lane1==1)&W[['lane2','lane3']].isin([2,3]).all(1)&((W.lap4-W.lap3)>=0.4)]; W['cb']=np.where(W.e2<=W.e3,'1-2-3','1-3-2'); S1=W[key+['cb']].assign(sig='lap')
# ⑤の形: ①4項目1位・4番手との差≥3・⑤一周2位内で上位3艇に入る
Y=X.copy(); Y['sc']=Y[['r_lap','r_cho','r_ex','r_mo']].sum(1); Y=Y.sort_values(key+['sc','lane']); Y['o']=Y.groupby(key).cumcount()+1
T=Y[Y.o<=4].pivot_table(index=key,columns='o',values=['lane','sc','et'],aggfunc='first'); T.columns=[f'{a}{b}' for a,b in T.columns]; T=T.reset_index()
l5=X[X.lane==5][key+['r_lap']].rename(columns={'r_lap':'l5'}); T=T.merge(l5,on=key,how='left')
T=T[(T.lane1==1)&((T.sc4-T.sc3)>=3)&((T.lane2==5)|(T.lane3==5))&(T.l5<=2)]
a,b_=T.lane2.astype(int).astype(str),T.lane3.astype(int).astype(str); f=T.et2<=T.et3; T['cb']='1-'+np.where(f,a,b_)+'-'+np.where(f,b_,a)
S5=T[key+['cb']].assign(sig='⑤の形')
Sx=pd.concat([S1,S2,S3,S5]).merge(p,on=key); Sx['ret']=(Sx.res==Sx.cb)*Sx.payout*10; Sx['m']=Sx.hd.str[:6]
bad=['07','04','21','02','01']
def show(lab,s):
    if len(s)==0: print(lab,'0本'); return
    mon=(s.ret-1000).groupby(s.m).sum(); srt=s.ret.sort_values(ascending=False)
    print(f"{lab}: {len(s)}本 的中{(s.ret>0).mean()*100:.1f}% 回収{s.ret.sum()/(1000*len(s)):.2f} 1本抜き{(s.ret.sum()-srt.iloc[0])/(1000*len(s)):.2f} 3本抜き{(s.ret.sum()-srt.iloc[:3].sum())/(1000*len(s)):.2f} 勝ち月{(mon>0).sum()}/{len(mon)} 収支{int(mon.sum()):,}")
print('レース数（オリ展あり）',X[key].drop_duplicates().shape[0],' 期間',X.hd.min(),X.hd.max())
for sg in ['lap','score','score4','⑤の形']:
    s=Sx[Sx.sig==sg]; show(f'{sg} 全場',s); show(f'{sg} 5場除く',s[~s.jcd.isin(bad)])
u=Sx[Sx.sig!='⑤の形']; u=u[~u.jcd.isin(bad)]
show('3つの知らせ合計（5場除く）',u)
print('月別（3つ合計・5場除く、1本1000円）',(u.ret-1000).groupby(u.m).sum().astype(int).to_dict())
Sx.to_pickle('/tmp/claude-0/-home-user-verbose-engine/968008a0-6ecf-5641-a3ff-006912b41722/scratchpad/oos2024.pkl')
