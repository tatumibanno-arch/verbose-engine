"""hypotheses.md ネタ5ほか: score4・score を1つの材料で2〜3つに分ける（手あたり次第、2026-12-01）。
材料: ①の1コース1着率・1コース平均ST（期別、前期）、①の級、①の体重、風速、波、R番号、場のイン強さ、①の当地勝率、モーター2連率、レースの種類×節間。
線は先に決めた（中央値・常識的な境目）。7月まで | 8〜11月。"""
src=open('scripts/analysis/newinfo_score.py').read().split("print('== 土台")[0]
exec(src)
import json
rs=pd.read_sql("select hd as shd,racer_no,data from racer_stats where hd>='20240101'",c)
dj=rs.data.map(json.loads)
rs['c1w']=[d.get('c1_pos1',0)/d['c1_starts'] if d.get('c1_starts') else np.nan for d in dj]
rs['c1st']=[d.get('c1_avg_st') or np.nan for d in dj]; rs.loc[rs.c1st<=0,'c1st']=np.nan
rs=rs.drop(columns='data'); rs['shd']=pd.to_datetime(rs.shd)
e1=pd.read_sql("select hd,jcd,rno,racer_no,grade,json_extract(data,'$.weight') wt,json_extract(data,'$.local_win_rate') lw,json_extract(data,'$.motor_2ren_rate') m2 from entries where lane=1 and hd>='20250601'",c)
e1['d']=pd.to_datetime(e1.hd)
e1=pd.merge_asof(e1.sort_values('d'),rs.sort_values('shd'),left_on='d',right_on='shd',by='racer_no',allow_exact_matches=False)
for k in ['hd','jcd']: e1[k]=e1[k].astype(X[k].dtype)
e1['rno']=e1.rno.astype(int)
bw=pd.read_sql("select hd,jcd,rno,json_extract(data,'$.wind_speed') wind,json_extract(data,'$.wave_height') wave from beforeinfo where lane=1 and hd>='20250601'",c)
for k in ['hd','jcd']: bw[k]=bw[k].astype(X[k].dtype)
bw['rno']=bw.rno.astype(int)
# 場のイン強さ（2024年の①1着率、前の年）
iw=pd.read_sql("select jcd,avg(position=1) w from results where lane=1 and hd>='20240101' and hd<'20250101' group by jcd",c)
iw['jcd']=iw.jcd.astype(X['jcd'].dtype)
def ev(T):
    T=T.merge(p,on=key); T['hd']=T.hd.astype(str); T['ret']=(T.res==T.cb)*T.payout; o=[]
    for a,b in [('20250601','20260801'),('20260801','20261201')]:
        s=T[(T.hd>=a)&(T.hd<b)]; n=len(s)
        o.append(f"n={n} 回収{s.ret.sum()/(100*n):.2f} 1本抜き{(s.ret.sum()-s.ret.max())/(100*n):.2f}" if n>0 else 'n=0')
    return ' | '.join(o)
base4=['r_lap','r_cho','r_ex','r_mo']; base7=['r_lap','r_maw','r_cho','r_ex','r_nw','r_mo','r_c2']
cnt=0
for nm,B in [('score4',picks(base4,5.5)),('score',picks(base7,10))]:
    b=B.merge(e1[key+['grade','wt','lw','m2','c1w','c1st']],on=key,how='left').merge(bw,on=key,how='left').merge(iw,on='jcd',how='left').merge(race[key+['s1']],on=key,how='left')
    for col in ['wt','lw','m2','wind','wave']: b[col]=pd.to_numeric(b[col],errors='coerce')
    print('==',nm)
    splits={
     '①1コース1着率':[('55%未満',b.c1w<0.55),('55〜70%',(b.c1w>=0.55)&(b.c1w<0.7)),('70%以上',b.c1w>=0.7)],
     '①1コース平均ST':[('.15未満(速い)',b.c1st<0.15),('.15以上',b.c1st>=0.15)],
     '①の級':[('A1',b.grade=='A1'),('A2',b.grade=='A2'),('B級',b.grade.isin(['B1','B2']))],
     '①体重':[('52kg未満',b.wt<52),('52kg以上',b.wt>=52)],
     '①当地勝率':[('6未満',b.lw<6),('6以上',b.lw>=6)],
     '①モーター2連率':[('35%未満',b.m2<35),('35%以上',b.m2>=35)],
     '風速':[('0〜2m',b.wind<=2),('3〜4m',(b.wind>=3)&(b.wind<=4)),('5m以上',b.wind>=5)],
     '波':[('0〜2cm',b.wave<=2),('3cm以上',b.wave>=3)],
     'R番号':[('1〜4R',b.rno<=4),('5〜8R',(b.rno>=5)&(b.rno<=8)),('9〜12R',b.rno>=9)],
     '場のイン強さ(前年)':[('55%未満',b.w<0.55),('55%以上',b.w>=0.55)],
    }
    for k,v in splits.items():
        for lab,m in v:
            cnt+=1; print(f'  {k} {lab}:',ev(b[m.fillna(False)][key+['cb']]))
print('試した数',cnt)
