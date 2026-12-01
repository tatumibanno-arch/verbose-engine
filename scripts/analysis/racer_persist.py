"""選手ごとの回収率は続くか（2026-12-01、Ban「選手で100%超えるのない？」）。
単勝（その選手の艇の単勝を毎回100円）と、①のときの単勝で、選手ごとの回収率を 前（2019〜2022）と 後（2023〜2026-11）で比べる。
前で上位の選手が後でも上か（偶然なら後は全体平均に戻る）。"""
import sqlite3,pandas as pd,numpy as np
c=sqlite3.connect('data/boatrace.db')
e=pd.read_sql("select hd,jcd,rno,lane,racer_no from entries where hd>='20190101'",c)
t=pd.read_sql("select hd,jcd,rno,combination w,payout from payouts where ticket_type='tansho' and hd>='20190101'",c)
t=t.drop_duplicates(['hd','jcd','rno'])  # 同着は1つ目
x=e.merge(t,on=['hd','jcd','rno']); x['ret']=(x.w==x.lane.astype(str))*x.payout
x['per']=np.where(x.hd<'20230101','前','後')
for lab,s in [('全コース',x),('1コース(①)',x[x.lane==1]),('4〜6コース',x[x.lane>=4])]:
    g=s.groupby(['racer_no','per']).ret.agg(['sum','count']).unstack()
    g=g[(g[('count','前')]>=150)&(g[('count','後')]>=150)]
    roi=(g['sum']/(100*g['count']))
    print(f'== {lab}: 選手{len(g)}人 全体 前{s[s.per=="前"].ret.sum()/(100*(s.per=="前").sum()):.3f} 後{s[s.per=="後"].ret.sum()/(100*(s.per=="後").sum()):.3f}  前後の相関{roi["前"].corr(roi["後"]):.2f}')
    r=roi.sort_values('前',ascending=False)
    for k in [20,50,100]:
        top=r.head(k).index; n=g.loc[top,('count','後')].sum(); sm=g.loc[top,('sum','後')].sum()
        print(f'   前の上位{k}人: 前{r.head(k)["前"].mean():.2f} → 後{sm/(100*n):.3f}（{int(n)}回）')
    bot=r.tail(50).index; print(f'   前の下位50人 → 後{g.loc[bot,("sum","後")].sum()/(100*g.loc[bot,("count","後")].sum()):.3f}')
