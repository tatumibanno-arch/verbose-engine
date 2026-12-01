"""hypotheses.md ネタ1・2・6: score4・score の 2・3着の並べ方、券種、レースの種類（2026-12-01）。
先に決めた線: 並べ方 = 展示順(今)/一周順/まわり足順/スタ展順/順位合計順/両方(2点)。券種 = 3連単1点(今)/3連複1点/2連単1-次点/2連単 1-次点・1-次々点(2点)。
レースの種類 = race_name に 予選/準優/優勝/女子/進入固定 を含むか。期間は 7月まで | 8〜11月。"""
exec(open('scripts/analysis/three_signals.py').read().split("S2=picks(")[0])
c2=sqlite3.connect('data/boatrace.db')
P=pd.read_sql("select hd,jcd,rno,ticket_type t,combination cb,payout from payouts where hd>='20250601' and ticket_type in ('sanrensho','sanrenfuku','nirensho')",c2)
P['rno']=P.rno.astype(int); P['cb']=P.cb.str.replace('=','-')
P.loc[P.t=='sanrenfuku','cb']=P.loc[P.t=='sanrenfuku','cb'].map(lambda x:'-'.join(sorted(x.split('-'))))
P=P.groupby(key+['t','cb']).payout.sum().reset_index()
for k in ['hd','jcd']: P[k]=P[k].astype(X[k].dtype)
rn=pd.read_sql("select distinct hd,jcd,rno,race_name from entries where hd>='20250601'",c2); rn['rno']=rn.rno.astype(int)
for k in ['hd','jcd']: rn[k]=rn[k].astype(X[k].dtype)
def top3(sub,th):
    Y=X.copy(); Y['sc']=Y[sub].sum(1); Y=Y.sort_values(key+['sc','lane']); Y['o']=Y.groupby(key).cumcount()+1
    T=Y[Y.o<=4].pivot_table(index=key,columns='o',values=['lane','sc','et','lap','mawari','st'],aggfunc='first'); T.columns=[f'{a}{b}' for a,b in T.columns]; T=T.reset_index()
    return T[(T.lane1==1)&((T.sc4-T.sc3)>=th)].copy()
def ev(T,t,cols):
    b=T[key+cols].melt(id_vars=key,value_name='cb').dropna()
    b=b.merge(P[P.t==t],on=key+['cb'],how='left'); b['payout']=b.payout.fillna(0); b['hd']=b.hd.astype(str)
    r=b.groupby(key).agg(ret=('payout','sum'),n=('cb','count')).reset_index(); r['hd']=r.hd.astype(str)
    o=[]
    for a,z in [('20250601','20260801'),('20260801','20261201')]:
        s=r[(r.hd>=a)&(r.hd<z)]; cost=100*s.n.sum()
        o.append(f"n={len(s)} 回収{s.ret.sum()/cost:.2f} 1本抜き{(s.ret.sum()-s.ret.max())/cost:.2f}")
    return ' | '.join(o)
def order(T,col,asc=True):
    a=T.lane2.astype(int).astype(str); b=T.lane3.astype(int).astype(str)
    f=(T[col+'2']<=T[col+'3']) if asc else (T[col+'2']>=T[col+'3'])
    return '1-'+np.where(f,a,b)+'-'+np.where(f,b,a)
for nm,sub,th in [('score4',['r_lap','r_cho','r_ex','r_mo'],5.5),('score',['r_lap','r_maw','r_cho','r_ex','r_nw','r_mo','r_c2'],10)]:
    T=top3(sub,th); print('==',nm,len(T))
    a=T.lane2.astype(int).astype(str); b=T.lane3.astype(int).astype(str)
    T['o_et']=order(T,'et'); T['o_lap']=order(T,'lap'); T['o_maw']=order(T,'mawari'); T['o_st']=order(T,'st'); T['o_sc']='1-'+a+'-'+b
    T['o_rev']=np.where(T.o_et=='1-'+a+'-'+b,'1-'+b+'-'+a,'1-'+a+'-'+b)
    for lab,cols in [('展示順（今）',['o_et']),('一周順',['o_lap']),('まわり足順',['o_maw']),('スタ展順',['o_st']),('順位合計順',['o_sc']),('展示順の逆',['o_rev']),('両方2点',['o_et','o_rev'])]:
        print(f'  3連単 {lab}:',ev(T,'sanrensho',cols))
    T['fuku']=['-'.join(sorted(['1',x,y])) for x,y in zip(a,b)]
    T['n1']='1-'+T.o_et.str[2]; T['n2']='1-'+T.o_et.str[4]
    print('  3連複1点:',ev(T,'sanrenfuku',['fuku']))
    print('  2連単 1-展示の良い方:',ev(T,'nirensho',['n1']))
    print('  2連単 1-両方(2点):',ev(T,'nirensho',['n1','n2']))
    R=T.merge(rn,on=key,how='left'); nmz=R.race_name.fillna('')
    for lab,m in [('予選',nmz.str.contains('予選')),('準優',nmz.str.contains('準優')),('優勝戦',nmz.str.contains('優勝')),('一般(選抜・特選など)',~nmz.str.contains('予選|準優|優勝')),('女子',nmz.str.contains('女子|レディース|ヴィーナス')),('進入固定',nmz.str.contains('進入固定'))]:
        print(f'  種類 {lab}:',ev(R[m],'sanrensho',['o_et']))
