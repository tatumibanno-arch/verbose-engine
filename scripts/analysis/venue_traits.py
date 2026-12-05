"""場の特徴（蒲郡 jcd07 を他23場と比べる、2023-12〜2026-11、1着の進入コース・決まり手・3連単配当・風・波）。note 記事用。
    python scripts/analysis/venue_traits.py"""
import duckdb, pandas as pd, numpy as np
c=duckdb.connect()
F,T='20231201','20261130'
w=c.sql(f"""select hd,jcd,cast(rno as int) rno, cast(json_extract(data,'$.entrance_position') as int) cs
 from 'data/parquet/results_*.parquet' where hd between '{F}' and '{T}' and cast(json_extract(data,'$.result_position') as int)=1""").df()
k=c.sql(f"select hd,lpad(cast(jcd as varchar),2,'0') jcd,cast(rno as int) rno,kimarite,wind_speed,wave from 'data/parquet/kimarite_*.parquet' where hd between '{F}' and '{T}'").df()
p=c.sql(f"select hd,jcd,cast(rno as int) rno,combination cb,payout from 'data/parquet/payouts_*.parquet' where hd between '{F}' and '{T}' and ticket_type='sanrensho'").df().drop_duplicates(['hd','jcd','rno'],keep=False)
d=w.merge(k,on=['hd','jcd','rno']).merge(p,on=['hd','jcd','rno'])
d['wind_speed']=pd.to_numeric(d.wind_speed,errors='coerce'); d['wave']=pd.to_numeric(d.wave,errors='coerce')
f={}
for i in range(1,7): f[f'{i}コース1着']=d.cs==i
for km in ['逃げ','差し','まくり','まくり差し','抜き','恵まれ']: f[f'決まり手:{km}']=d.kimarite==km
f['万舟']=d.payout>=10000; f['3連単1000円未満']=d.payout<1000
f['1-2-3']=d.cb=='1-2-3'
f['2コース差し']=(d.cs==2)&(d.kimarite=='差し'); f['2コースまくり']=(d.cs==2)&(d.kimarite=='まくり')
f['3コースまくり']=(d.cs==3)&(d.kimarite=='まくり'); f['3コースまくり差し']=(d.cs==3)&(d.kimarite=='まくり差し')
f['4コースまくり']=(d.cs==4)&(d.kimarite=='まくり'); f['4コース差し']=(d.cs==4)&(d.kimarite=='差し')
f['5・6コース1着']=d.cs>=5
X=pd.DataFrame({k_:v for k_,v in f.items()}); X['jcd']=d.jcd
X['風速']=d.wind_speed; X['波']=d.wave; X['3連単平均']=d.payout; X['3連単中央']=d.payout
g=X.groupby('jcd').agg({**{c_:'mean' for c_ in f}, '風速':'mean','波':'mean','3連単平均':'mean','3連単中央':'median'})
r=g.rank(ascending=False)
out=pd.DataFrame({'蒲郡':g.loc['07'],'他23場平均':g.drop('07').mean(),'順位(高い順)':r.loc['07']})
for c_ in f: out.loc[c_,['蒲郡','他23場平均']]*=100
print(out.round(2).to_string()); print(len(d[d.jcd=='07']), len(g))
d['grp']=pd.cut(d.rno,[0,4,8,12],labels=['1-4R','5-8R','9-12R'])
print((d[d.jcd=='07'].groupby('grp',observed=True).cs.apply(lambda s:(s==1).mean()*100)).round(1))
print((d[d.jcd!='07'].groupby('grp',observed=True).cs.apply(lambda s:(s==1).mean()*100)).round(1))
