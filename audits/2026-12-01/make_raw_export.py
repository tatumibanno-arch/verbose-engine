import sqlite3,pandas as pd,json,numpy as np
OUT='/tmp/claude-0/-home-user-verbose-engine/968008a0-6ecf-5641-a3ff-006912b41722/scratchpad/rawexport/'
c=sqlite3.connect('data/boatrace.db'); A,B='20240301','20261130'; K=['hd','jcd','rno']
e=pd.read_sql(f"select hd,jcd,rno,lane,racer_no,grade,json_extract(data,'$.national_win_rate') national_win_rate,json_extract(data,'$.motor_2ren_rate') motor_2ren_rate,json_extract(data,'$.motor_no') motor_no from entries where hd between '{A}' and '{B}'",c)
o=pd.read_sql(f"select hd,jcd,rno,lane,lap,mawari,chokusen from oriten where hd between '{A}' and '{B}'",c)
b=pd.read_sql(f"select hd,jcd,rno,lane,exhibition_time as exhibition_time_beforeinfo,start_st as start_exhibition_st from beforeinfo where hd between '{A}' and '{B}'",c)
r=pd.read_sql(f"select hd,jcd,rno,lane,position,data from results where hd between '{A}' and '{B}'",c)
d=r.data.map(json.loads); r['exhibition_time_results']=d.map(lambda x:x.get('exhibition_time')); r['race_st']=d.map(lambda x:x.get('st_timing')); r['course']=d.map(lambda x:x.get('entrance_position')); r=r.drop(columns='data')
for z in (e,o,b,r): z['rno']=z.rno.astype(int); z['lane']=z.lane.astype(int)
X=e.merge(o,on=K+['lane'],how='left').merge(b,on=K+['lane'],how='left').merge(r,on=K+['lane'],how='left')
X['has_oriten']=X.lap.notna()|X.mawari.notna()|X.chokusen.notna()
X=X.sort_values(K+['lane'])
X.to_csv(OUT+'boats.csv',index=False)
p=pd.read_sql(f"select hd,jcd,rno,ticket_type,combination,payout from payouts where ticket_type in ('sanrensho','tansho') and hd between '{A}' and '{B}'",c); p['rno']=p.rno.astype(int)
p.sort_values(K+['ticket_type']).to_csv(OUT+'payouts.csv',index=False)
od=pd.read_sql(f"select hd,jcd,rno,combination,odds from odds where ticket_type='sanrensho' and hd between '{A}' and '{B}'",c); od['rno']=od.rno.astype(int)
od.sort_values(K+['combination']).to_csv(OUT+'odds_trifecta_final.csv',index=False)
import os
rc=pd.read_parquet('/tmp/claude-0/-home-user-verbose-engine/968008a0-6ecf-5641-a3ff-006912b41722/scratchpad/n2/result_codes.parquet')
rc=rc[(rc.hd>=A)&(rc.hd<=B)]; rc.to_csv(OUT+'result_codes.csv',index=False)
print('boats',len(X),'races',X[K].drop_duplicates().shape[0],'oriten races',X[X.has_oriten][K].drop_duplicates().shape[0],'payouts',len(p),'odds',len(od),'odds races',od[K].drop_duplicates().shape[0],'codes',len(rc))
print('欠け率',X[['lap','mawari','chokusen','exhibition_time_beforeinfo','exhibition_time_results','motor_2ren_rate','position']].isna().mean().round(3).to_dict())
