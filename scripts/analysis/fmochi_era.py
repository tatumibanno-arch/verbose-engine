"""フライング罰則の強化（2025-04-01）の前後で、F持ち選手の走り方と、3つの知らせの成績が F持ちで変わるか（2026-12-01、Ban の案）。
F持ち＝今の期（5/1〜10/31、11/1〜4/30）にレース日より前にFをした選手。Fの記録は scratchpad/n2/result_codes.parquet（2023-05〜2026-11-23）。"""
import pandas as pd,numpy as np,sqlite3
S='/tmp/claude-0/-home-user-verbose-engine/968008a0-6ecf-5641-a3ff-006912b41722/scratchpad/'
rc=pd.read_parquet(S+'n2/result_codes.parquet'); rc['d']=pd.to_datetime(rc.hd)
term=lambda d: np.where(d.dt.month<=4,(d.dt.year-1).astype(str)+'B',np.where(d.dt.month<=10,d.dt.year.astype(str)+'A',d.dt.year.astype(str)+'B'))
rc['term']=term(rc.d)
f=rc[rc.code=='F'][['racer_no','hd','term']]
fd=f.groupby(['racer_no','term','hd']).size().rename('n').reset_index()
e=rc[['hd','jcd','rno','lane','racer_no','st','code','pos_raw','d','term']].copy()
m=e[['hd','racer_no','term']].drop_duplicates().merge(fd,on=['racer_no','term'],how='left',suffixes=('','_f'))
m=m[m.hd_f.notna()&(m.hd_f<m.hd)].groupby(['hd','racer_no']).n.sum().rename('fn').reset_index()
e=e.merge(m,on=['hd','racer_no'],how='left'); e['fn']=e.fn.fillna(0)
e['era']=np.where(e.hd<'20250401','強化前(2023-05〜2025-03)','強化後(2025-04〜)')
e['stc']=pd.to_numeric(e.st,errors='coerce').clip(lower=0)
print('== 本番の平均ST（F持ちかどうか × 時期）')
print(e.groupby(['era',np.where(e.fn>=2,'F2以上',np.where(e.fn==1,'F1','F無し'))]).stc.agg(['mean','size']).round(3).to_string())
print('== F持ちの割合',e.groupby('era').apply(lambda s:(s.fn>=1).mean()).round(3).to_dict())
# 4号艇がF持ちのときの④の1着率・①の1着率
e['win']=(e.pos_raw.astype(str).str.strip().isin(['01','1']))
four=e[e.lane==4][['hd','jcd','rno','fn']].rename(columns={'fn':'f4'})
one=e[e.lane==1][['hd','jcd','rno','win','fn']].rename(columns={'win':'w1','fn':'f1'})
w4=e[e.lane==4][['hd','jcd','rno','win']].rename(columns={'win':'w4'})
R=one.merge(four,on=['hd','jcd','rno']).merge(w4,on=['hd','jcd','rno']); R['era']=np.where(R.hd<'20250401','強化前','強化後')
print('== ④がF持ちのとき（①・④の1着率）'); print(R.groupby(['era',R.f4>=1]).agg(n=('w1','size'),one_win=('w1','mean'),four_win=('w4','mean')).round(3).to_string())
# 3つの知らせ（5場除く）を、他の艇にF持ちがいるか・①がF持ちかで
a=pd.read_pickle(S+'oos_all.pkl'); a=a[(a.sig!='⑤の形')&~a.jcd.isin(['07','04','21','02','01'])]
a['rno']=a.rno.astype(int); e['rno']=e.rno.astype(int)
fx=e.groupby(['hd','jcd','rno']).apply(lambda s: pd.Series({'f1':int(s[s.lane==1].fn.sum()>=1),'fo':int((s[s.lane>=2].fn>=1).sum())})).reset_index()
a=a.merge(fx,on=['hd','jcd','rno'],how='left'); a['era']=np.where(a.hd<'20250601','2024〜2025-05','2025-06〜')
f_=lambda s: f"{len(s)}本 回収{s.ret.sum()/(1000*max(1,len(s))):.2f} 3本抜き{(s.ret.sum()-s.ret.sort_values(ascending=False).iloc[:3].sum())/(1000*max(1,len(s))):.2f}"
print('== 3つの知らせ（5場除く）')
for lab,m_ in [('①F持ち',a.f1==1),('①F無し',a.f1==0),('他にF持ち0人',a.fo==0),('他にF持ち1人以上',a.fo>=1)]:
    print(f'  {lab}:',' | '.join(f"{er} {f_(a[m_&(a.era==er)])}" for er in ['2024〜2025-05','2025-06〜']))
