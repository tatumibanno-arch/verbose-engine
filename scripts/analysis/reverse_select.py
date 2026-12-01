"""初見のデータ（2024-03〜2025-05）で今の知らせを採点する（2026-12-01）。知らせはすべて 2025-06 以降のデータで作ったもの。
材料は本番・バックテストと同じ: オリ展（oriten）、公式展示タイム（beforeinfo、無い日は results の exhibition_time）、全国勝率・モーター2連率（entries）、
その枠の2連率（期別成績、レース日より前の期）。5場（桐生・戸田・平和島・蒲郡・芦屋）を除いた数字も出す。"""
import sqlite3,json,numpy as np,pandas as pd,warnings; warnings.filterwarnings('ignore')
c=sqlite3.connect('data/boatrace.db'); key=['hd','jcd','rno']; A,B='20240301','20261130'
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

fam={'7項目':['r_lap','r_maw','r_cho','r_ex','r_nw','r_mo','r_c2'],'4項目':['r_lap','r_cho','r_ex','r_mo'],'6項目':['r_lap','r_maw','r_cho','r_ex','r_mo','r_nw'],'オリ展3':['r_lap','r_maw','r_cho'],'一周+展示':['r_lap','r_ex'],'一周直線展示':['r_lap','r_cho','r_ex']}
bad=['07','04','21','02','01']; rows=[]
for nm,sub in fam.items():
    for th in np.arange(2,14,0.5):
        T=picks(sub,th).merge(p,on=key); T=T[~T.jcd.isin(bad)]; T['ret']=(T.res==T.cb)*T.payout
        a=T[T.hd<'20250601']; b=T[T.hd>='20250601']
        if len(a)<150: continue
        f=lambda z:(len(z),z.ret.sum()/(100*len(z)) if len(z) else np.nan,(z.ret.sum()-z.ret.max())/(100*len(z)) if len(z) else np.nan)
        rows.append((nm,th,*f(a),*f(b)))
R=pd.DataFrame(rows,columns=['点数','線','n前','回収前','1本抜き前','n後','回収後','1本抜き後'])
print('試した数',len(R))
print('== 2024-03〜2025-05 で選んだ上位10（1本抜きの高い順）→ 2025-06〜2026-11')
print(R.sort_values('1本抜き前',ascending=False).head(10).round(2).to_string(index=False))
print('全部の平均: 前',round(R.回収前.mean(),2),' 後',round(R.回収後.mean(),2))
print('今の score4(4項目5.5)・score(7項目10):'); print(R[((R.点数=='4項目')&(R.線==5.5))|((R.点数=='7項目')&(R.線==10))].round(2).to_string(index=False))
