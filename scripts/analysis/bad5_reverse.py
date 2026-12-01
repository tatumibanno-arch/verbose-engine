"""5場（桐生・戸田・平和島・蒲郡・芦屋）で知らせが出たとき、実際に何が起きているか・逆に使えるか（2026-12-01、Ban の案）。
先に決めた見方: ①の1着率、2・3着の艇が来た率、買い方5通り（並び逆 / 3連複 / 2・3着の艇の頭で ①2着 / ①2・3着流し / ①抜き）。前半〜2026-02 | 後半 2026-03〜。"""
exec(open('scripts/analysis/three_signals.py').read().split("R=lambda s,col")[0])
c3=sqlite3.connect('data/boatrace.db')
P=pd.read_sql("select hd,jcd,rno,ticket_type t,combination cb,payout from payouts where hd>='20250601' and ticket_type in ('sanrensho','sanrenfuku','nirensho','tansho')",c3)
P['rno']=P.rno.astype(int); P['cb']=P.cb.str.replace('=','-'); P.loc[P.t=='sanrenfuku','cb']=P.loc[P.t=='sanrenfuku','cb'].map(lambda x:'-'.join(sorted(x.split('-'))))
P=P.groupby(['hd','jcd','rno','t','cb']).payout.sum().reset_index()
d=S.copy(); d['hd']=d.hd.astype(str); d['jcd']=d.jcd.astype(str).str.zfill(2); d['rno']=d.rno.astype(int)
d=d.drop_duplicates(['hd','jcd','rno','cb'])
bad=['07','04','21','02','01']; d['grp']=np.where(d.jcd.isin(bad),'5場','他の場'); d['h']=np.where(d.hd<'20260301','前半','後半')
d['a']=d.cb.str[2]; d['b']=d.cb.str[4]
d['w']=d.res.str[0]; d['top3']=d.res.str.split('-')
print('== 何が起きているか（知らせ1本単位）')
for (g,h),s in d.groupby(['grp','h']):
    print(f" {g} {h}: n={len(s)} ①1着{(s.w=='1').mean():.2f} 選んだ2艇が両方3着内{np.mean([(x in t and y in t) for x,y,t in zip(s.a,s.b,s.top3)]):.2f} 3連複的中{np.mean([set(t)=={'1',x,y} for x,y,t in zip(s.a,s.b,s.top3)]):.2f} 3連単的中{(s.res==s.cb).mean():.2f} 1着が選んだ2艇{np.mean([w in (x,y) for w,x,y in zip(s.w,s.a,s.b)]):.2f} 1着が他の艇{np.mean([w not in ('1',x,y) for w,x,y in zip(s.w,s.a,s.b)]):.2f}")
def bet(s,t,tix):
    rows=[]
    for i,(k,cbs) in enumerate(zip(s[['hd','jcd','rno']].itertuples(index=False),tix)):
        for cb in cbs: rows.append((k.hd,k.jcd,k.rno,cb))
    b=pd.DataFrame(rows,columns=['hd','jcd','rno','cb']).merge(P[P.t==t],on=['hd','jcd','rno','cb'],how='left'); b['payout']=b.payout.fillna(0)
    return b.payout.sum()/(100*len(b)), len(b)
print('== 5場で、逆に買ったら（前半 | 後半）')
for nm,t,f in [('並び逆 1-b-a','sanrensho',lambda s:[[f'1-{y}-{x}'] for x,y in zip(s.a,s.b)]),
               ('3連複 1・a・b','sanrenfuku',lambda s:[['-'.join(sorted(['1',x,y]))] for x,y in zip(s.a,s.b)]),
               ('a-1-b と b-1-a（2点）','sanrensho',lambda s:[[f'{x}-1-{y}',f'{y}-1-{x}'] for x,y in zip(s.a,s.b)]),
               ('2連単 a-1 と b-1（2点）','nirensho',lambda s:[[f'{x}-1',f'{y}-1'] for x,y in zip(s.a,s.b)]),
               ('単勝 a と b（2点）','tansho',lambda s:[[x,y] for x,y in zip(s.a,s.b)]),
               ('今の買い目（参考）','sanrensho',lambda s:[[c] for c in s.cb])]:
    o=[]
    for h in ['前半','後半']:
        s=d[(d.grp=='5場')&(d.h==h)]; r,n=bet(s,t,f(s)); o.append(f'{n}点 回収{r:.2f}')
    print(' ',nm,':',' | '.join(o))
