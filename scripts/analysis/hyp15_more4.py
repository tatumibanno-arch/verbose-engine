"""ネタ14・15（2026-12-01）: score4 の本数を増やせるか。
15: 線の手前（4.0〜5.5）の帯を、①節間平均2.0超 / 波0〜2cm のときだけ。 14: 2着固定で3着を広げる（1-a-全 4点、1-a-b＋1-a-c 2点）。
5場（桐生・戸田・平和島・蒲郡・芦屋）は除く（今の運用に合わせる）。7月まで | 8〜11月。"""
src=open('scripts/analysis/newinfo_score.py').read().split("print('== 土台")[0]
exec(src)
bw=pd.read_sql("select hd,jcd,rno,json_extract(data,'$.wave_height') wave from beforeinfo where lane=1 and hd>='20250601'",c)
for k in ['hd','jcd']: bw[k]=bw[k].astype(X[k].dtype)
bw['rno']=bw.rno.astype(int); bw['wave']=pd.to_numeric(bw.wave,errors='coerce')
base4=['r_lap','r_cho','r_ex','r_mo']; bad=['07','04','21','02','01']
Yy=X.copy(); Yy['sc']=Yy[base4].sum(1); Yy=Yy.sort_values(key+['sc','lane']); Yy['o']=Yy.groupby(key).cumcount()+1
T=Yy[Yy.o<=4].pivot_table(index=key,columns='o',values=['lane','sc','et'],aggfunc='first'); T.columns=[f'{a}{b}' for a,b in T.columns]; T=T.reset_index()
T=T[T.lane1==1].copy(); T['g']=T.sc4-T.sc3
a,b=T.lane2.astype(int).astype(str),T.lane3.astype(int).astype(str); f=T.et2<=T.et3
T['A']=np.where(f,a,b); T['B']=np.where(f,b,a); T['C']=T.lane4.astype(int).astype(str)
T=T.merge(race[key+['s1']],on=key,how='left').merge(bw,on=key,how='left')
T=T[~T.jcd.astype(str).str.zfill(2).isin(bad)]
P3=pd.read_sql("select hd,jcd,rno,combination cb,payout from payouts where ticket_type='sanrensho' and hd>='20250601'",c); P3['rno']=P3.rno.astype(int)
for k in ['hd','jcd']: P3[k]=P3[k].astype(X[k].dtype)
P3=P3.groupby(key+['cb']).payout.sum().reset_index()
def ev(s,tix):
    rows=[(h,j,r,t) for h,j,r,tl in zip(s.hd,s.jcd,s.rno,tix) for t in tl]
    bb=pd.DataFrame(rows,columns=key+['cb']).merge(P3,on=key+['cb'],how='left'); bb['payout']=bb.payout.fillna(0)
    rr=bb.groupby(key).agg(ret=('payout','sum'),k=('cb','count')).reset_index(); rr['hd']=rr.hd.astype(str)
    o=[]
    for x,y in [('20250601','20260801'),('20260801','20261201')]:
        q=rr[(rr.hd>=x)&(rr.hd<y)]; cost=100*q.k.sum()
        o.append(f"n={len(q)} 回収{q.ret.sum()/cost:.2f} 1本抜き{(q.ret.sum()-q.ret.max())/cost:.2f}" if len(q) else 'n=0')
    return ' | '.join(o)
one=lambda s:[[f'1-{x}-{y}'] for x,y in zip(s.A,s.B)]
print('== 参考: 今の score4（5場除く）'); print('  ',ev(T[T.g>=5.5],one(T[T.g>=5.5])))
print('== 15: 線の手前 4.0〜5.5 の帯')
band=T[(T.g>=4)&(T.g<5.5)]
for lab,m in [('帯ぜんぶ',band.g>0),('①節間2.0超',band.s1>2.0),('①節間2.0以下',~(band.s1>2.0)),('波0〜2cm',band.wave<=2),('波3cm以上',band.wave>=3),('①節間2.0超かつ波0〜2cm',(band.s1>2.0)&(band.wave<=2))]:
    s=band[m.fillna(False)]; print(f'  {lab}:',ev(s,one(s)))
print('== 14: 2着固定・3着を広げる（線5.5以上）')
s=T[T.g>=5.5]
print('  1-a-b（今）:',ev(s,one(s)))
print('  1-a-b と 1-a-c（2点）:',ev(s,[[f'1-{x}-{y}',f'1-{x}-{z}'] for x,y,z in zip(s.A,s.B,s.C)]))
print('  1-a-全（4点）:',ev(s,[[f'1-{x}-{z}' for z in '23456' if z!=x] for x in s.A]))
print('  1-a-b と 1-b-a（2点）:',ev(s,[[f'1-{x}-{y}',f'1-{y}-{x}'] for x,y in zip(s.A,s.B)]))
