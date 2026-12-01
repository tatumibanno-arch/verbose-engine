"""ネタ18（2026-12-01）: ①の選手の「割安さ」（その月より前24か月の、①のときの単勝回収率と全コースの単勝回収率）で、
score4・score・lap・その4(ml) を分ける。割安さは前の月までのデータだけで出す（後出しなし）。三つの帯（低い1/3・真ん中・高い1/3、線は全選手の分布で先に決める）。
7月まで | 8〜11月。5場は除く（今の運用に合わせる）。"""
import sqlite3,pandas as pd,numpy as np
c=sqlite3.connect('data/boatrace.db')
ent=pd.read_sql("select hd,jcd,rno,lane,racer_no from entries where hd>='20230601'",c)
t=pd.read_sql("select hd,jcd,rno,combination w,payout from payouts where ticket_type='tansho' and hd>='20230601'",c).drop_duplicates(['hd','jcd','rno'])
x=ent.merge(t,on=['hd','jcd','rno']); x['ret']=(x.w==x.lane.astype(str))*x.payout; x['ym']=x.hd.str[:6]
months=sorted(x.ym.unique())
def trailing(sub,lab):
    m=sub.groupby(['racer_no','ym']).ret.agg(['sum','count']).reset_index()
    out=[]
    for i,ym in enumerate(months):
        if ym<'202506': continue
        prev=months[max(0,i-24):i]
        w=m[m.ym.isin(prev)].groupby('racer_no')[['sum','count']].sum()
        w=w[w['count']>=20]; w[lab]=w['sum']/(100*w['count']); w['ym']=ym
        out.append(w[[lab,'ym']].reset_index())
    return pd.concat(out)
v1=trailing(x[x.lane==1],'v1')   # ①のときの単勝回収率
va=trailing(x,'va')               # 全コース
exec(open('scripts/analysis/three_signals.py').read().split("R=lambda s,col")[0])
d=S.copy(); d['hd']=d.hd.astype(str); d['jcd']=d.jcd.astype(str).str.zfill(2); d['rno']=d.rno.astype(int)
ml=pd.read_pickle('/tmp/claude-0/-home-user-verbose-engine/968008a0-6ecf-5641-a3ff-006912b41722/scratchpad/mlpick_wf.pkl')
ml=ml[ml.pb>=0.16].rename(columns={'cb':'cb'})[['hd','jcd','rno','cb','res','payout']].assign(sig='その4')
ml['hd']=ml.hd.astype(str); ml['jcd']=ml.jcd.astype(str).str.zfill(2); ml['rno']=ml.rno.astype(int)
d=pd.concat([d[['hd','jcd','rno','cb','res','payout','sig']],ml])
d=d[~d.jcd.isin(['07','04','21','02','01'])]
r1=ent[ent.lane==1][['hd','jcd','rno','racer_no']]; r1['rno']=r1.rno.astype(int)
d=d.merge(r1,on=['hd','jcd','rno'],how='left'); d['ym']=d.hd.str[:6]
d=d.merge(v1,on=['racer_no','ym'],how='left').merge(va,on=['racer_no','ym'],how='left')
d['ret']=(d.res==d.cb)*d.payout
# 線: 全選手（①20回以上）の v1 の三分位
q=v1.v1.quantile([1/3,2/3]).values; qa=va.va.quantile([1/3,2/3]).values
print('①単勝回収率の三分位の線',q.round(3),' 全コース',qa.round(3))
def f(s):
    o=[]
    for a,b in [('20250601','20260801'),('20260801','20261201')]:
        z=s[(s.hd>=a)&(s.hd<b)]; n=len(z)
        o.append(f"n={n} 回収{z.ret.sum()/(100*n):.2f} 1本抜き{(z.ret.sum()-z.ret.max())/(100*n):.2f}" if n else 'n=0')
    return ' | '.join(o)
cnt=0
for sg,s in d.groupby('sig'):
    print('==',sg)
    for lab,col,qq in [('①の単勝回収率（①のとき）','v1',q),('全コースの単勝回収率','va',qa)]:
        for nm,m in [('低い',s[col]<qq[0]),('真ん中',(s[col]>=qq[0])&(s[col]<qq[1])),('高い（割安）',s[col]>=qq[1]),('データ不足',s[col].isna())]:
            cnt+=1; print(f'  {lab} {nm}:',f(s[m]))
print('試した数',cnt)
