exec(open('scripts/analysis/three_signals.py').read().split("S=pd.concat([S1,S2,S3])")[0])
import json,re
print(X[key].dtypes.to_dict())
en=pd.read_sql("select hd,jcd,rno,lane,data from entries where hd>='20250601'",c)
def ser(s):
    s=json.loads(s).get('series_results') or ''
    d=[int(ch) for ch in s if ch in '123456']
    bad=sum(1 for ch in s if ch in 'FLKS転落妨失欠')
    return (np.mean(d) if d else np.nan, len(d), int(d[-1]) if d else np.nan)
z=en.data.map(ser); en['ser_avg']=z.map(lambda t:t[0]); en['ser_n']=z.map(lambda t:t[1]); en['ser_last']=z.map(lambda t:t[2])
bi=pd.read_sql("select hd,jcd,rno,lane,tilt,start_course,data from beforeinfo where hd>='20250601'",c)
bj=bi.data.map(json.loads); bi['parts']=bj.map(lambda d:len(d.get('parts_changed') or [])>0).astype(int); bi['prop']=bj.map(lambda d:d.get('propeller')=='新').astype(int)
bi['moved']=(bi.start_course!=bi.lane).astype(int)
F=en[['hd','jcd','rno','lane','ser_avg','ser_n','ser_last']].merge(bi[['hd','jcd','rno','lane','tilt','parts','prop','moved']],on=['hd','jcd','rno','lane'],how='left')
for k in ['jcd']: F[k]=F[k].astype(X[k].dtype) if X[k].dtype!=object else F[k].astype(str)
F['hd']=F.hd.astype(X.hd.dtype); F['rno']=F.rno.astype(X.rno.dtype); F['lane']=F.lane.astype(X.lane.dtype)
# 当日の①逃げ率（同じ場・前のレースまで）
rs=pd.read_sql("select hd,jcd,rno,position from results where lane=1 and hd>='20250601'",c)
rs['win']=(rs.position==1).astype(float); rs=rs.sort_values(['hd','jcd','rno'])
g=rs.groupby(['hd','jcd']).win
rs['day_n']=g.cumcount(); rs['day_w']=g.cumsum()-rs.win; rs['day_rate']=rs.day_w/rs.day_n.replace(0,np.nan)
for k in ['hd','jcd','rno']: rs[k]=rs[k].astype(X[k].dtype)
Y=X.merge(F,on=key+['lane'],how='left')
Y['r_ser']=Y.groupby(key).ser_avg.rank(method='min')  # 小さいほど良い
Y['r_ser']=Y.r_ser.fillna(3.5)
one=Y[Y.lane==1][key+['ser_avg','parts','prop','tilt']].rename(columns={'ser_avg':'s1','parts':'p1','prop':'pr1','tilt':'t1'})
race=Y.groupby(key).agg(moved_any=('moved','max'),parts23=('parts','sum')).reset_index().merge(one,on=key,how='left').merge(rs[key+['day_n','day_rate']],on=key,how='left')
X0=X
def run_picks(sub,th,Xs):
    global X
    X=Xs; T=picks(sub,th); X=X0; return T
def ev(T):
    T=T.merge(p,on=key); T['hd']=T.hd.astype(str); T['ret']=(T.res==T.cb)*T.payout
    out=[]
    for a,b in [('20250601','20260801'),('20260801','20261201')]:
        s=T[(T.hd>=a)&(T.hd<b)]; n=len(s)
        out.append(f"n={n} 回収{s.ret.sum()/(100*n):.2f} 1本抜き{(s.ret.sum()-s.ret.max())/(100*n):.2f}" if n else 'n=0')
    return ' | '.join(out)
base4=['r_lap','r_cho','r_ex','r_mo']; base7=['r_lap','r_maw','r_cho','r_ex','r_nw','r_mo','r_c2']
B4=picks(base4,5.5); B7=picks(base7,10)
print('== 土台  （7月まで | 8〜11月）'); print('score4',ev(B4)); print('score ',ev(B7))
print('== 順位の合計に「節間の調子」を足す（線は7月までで選ぶ）')
for nm,sub,ths in [('score4+節間',base4+['r_ser'],np.arange(5,10.5,0.5)),('score+節間',base7+['r_ser'],np.arange(8,14.5,0.5))]:
    best=None
    for th in ths:
        T=run_picks(sub,th,Y); r=T.merge(p,on=key); r['hd']=r.hd.astype(str); r=r[r.hd<'20260801']
        if len(r)<300: continue
        rr=((r.res==r.cb)*r.payout); v=(rr.sum()-rr.max())/(100*len(r))
        if best is None or v>best[0]: best=(v,th)
    print(nm,'線',best[1],ev(run_picks(sub,best[1],Y)))
print('== score4 / score に足す「見送り」')
for nm,base in [('score4',B4),('score',B7)]:
    b=base.merge(race,on=key,how='left')
    for lab,m in [('進入が動いたら見送り',b.moved_any!=1),('①部品交換なら見送り',b.p1!=1),('①新プロペラなら見送り',b.pr1!=1),('①チルト0.5以上なら見送り',~(b.t1>=0.5)),
                  ('①節間平均2.5超なら見送り',~(b.s1>2.5)),('①節間平均2.0以下だけ',b.s1<=2.0),
                  ('当日①逃げ率40%未満なら見送り(前3R以上)',~((b.day_n>=3)&(b.day_rate<0.4))),('当日①逃げ率60%以上だけ(前3R以上)',(b.day_n>=3)&(b.day_rate>=0.6))]:
        print(f' {nm} {lab}:',ev(b[m.fillna(True)][key+['cb']]))
print('== ①の節間が悪いときだけ（線を動かして確認）')
L1=S1[key+['cb']]
for nm,base in [('score4',B4),('score',B7),('lap',L1)]:
    b=base.merge(race,on=key,how='left')
    for th in [2.0,2.5,3.0,3.5]:
        print(f' {nm} ①節間平均>{th}:',ev(b[b.s1>th][key+['cb']]),' / それ以外:',ev(b[~(b.s1>th)][key+['cb']]))
print('== 月別（1本1000円）')
days=X.hd.astype(str).nunique()
for nm,base,th in [('score4 ①節間>2.0',B4,2.0),('score4 ①節間>2.5',B4,2.5),('score ①節間>2.0',B7,2.0),('score4 そのまま',B4,-1)]:
    b=base.merge(race,on=key,how='left'); b=b[b.s1>th] if th>0 else b
    t=b[key+['cb']].merge(p,on=key); t['hd']=t.hd.astype(str); t['ret']=(t.res==t.cb)*t.payout*10; t['m']=t.hd.str[:6]
    mon=(t.ret-1000).groupby(t.m).sum()
    cum=(t.sort_values(key).ret-1000).cumsum()
    print(nm,'本数',len(t),'1日',round(len(t)/days,2),'回収',round(t.ret.sum()/(1000*len(t)),2),'勝ち月',(mon>0).sum(),'/',len(mon),'最悪月',int(mon.min()),'最大の沈み',int((cum-cum.cummax()).min()),'合計',int(mon.sum()))
    print('   ',mon.astype(int).to_dict())
print('== 仕組みの確認: ①単勝の回収（2025-06〜）、①の足（4項目の順位合計で1位）×節間')
t=pd.read_sql("select hd,jcd,rno,combination l,payout from payouts where ticket_type='tansho' and hd>='20250601'",c).groupby(['hd','jcd','rno']).agg(l=('l','first'),pay=('payout','first')).reset_index()
Z=Y.copy(); Z['s4']=Z[base4].sum(1); Z['r4']=Z.groupby(key).s4.rank(method='min')
o=Z[Z.lane==1][key+['r4','ser_avg']].merge(t.astype({'rno':Z.rno.dtype}),on=key)
o['ret']=(o.l=='1')*o.pay
for a,b in [(1,1),(2,3),(4,6)]:
    for lab,m in [('節間2.0以下',o.ser_avg<=2.0),('2.0〜3.0',(o.ser_avg>2)&(o.ser_avg<=3)),('3.0超',o.ser_avg>3)]:
        g=o[(o.r4>=a)&(o.r4<=b)&m]; print(f' ①の4項目順位{a}-{b} {lab}: n={len(g)} 1着率{(g.l=="1").mean():.3f} 単勝回収{g.ret.sum()/(100*len(g)):.3f}')
