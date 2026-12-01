"""ネタ13（2026-12-01）: score4 の形を①以外の頭に。4項目（一周・直線・展示・モーター）の順位合計で並べ、
1位の艇（②〜④、⑤⑥も参考）が頭、2・3着は2位・3位の艇を展示順、3位と4位の差 ≥ 線。線は 7月までで選ぶ（3〜8、0.5刻み）。
5場（桐生・戸田・平和島・蒲郡・芦屋）を除いた数字も出す。7月まで | 8〜11月。"""
exec(open('scripts/analysis/three_signals.py').read().split("S2=picks(")[0])
sub=['r_lap','r_cho','r_ex','r_mo']
Y=X.copy(); Y['sc']=Y[sub].sum(1); Y=Y.sort_values(key+['sc','lane']); Y['o']=Y.groupby(key).cumcount()+1
T=Y[Y.o<=4].pivot_table(index=key,columns='o',values=['lane','sc','et'],aggfunc='first'); T.columns=[f'{a}{b}' for a,b in T.columns]; T=T.reset_index()
a,b=T.lane2.astype(int).astype(str),T.lane3.astype(int).astype(str); f=T.et2<=T.et3
T['cb']=T.lane1.astype(int).astype(str)+'-'+np.where(f,a,b)+'-'+np.where(f,b,a)
T['g']=T.sc4-T.sc3; T['g12']=T.sc2-T.sc1
T=T.merge(p,on=key); T['hd']=T.hd.astype(str); T['ret']=(T.res==T.cb)*T.payout; T['jcd']=T.jcd.astype(str).str.zfill(2)
bad=['07','04','21','02','01']
def st(s):
    n=len(s); return (n, s.ret.sum()/(100*n) if n else np.nan, (s.ret.sum()-s.ret.max())/(100*n) if n else np.nan)
def fmt(s): n,r,r1=st(s); return f"n={n} 回収{r:.2f} 1本抜き{r1:.2f}" if n else 'n=0'
cnt=0
for heads,lab in [([2],'②頭'),([3],'③頭'),([4],'④頭'),([2,3,4],'②〜④頭'),([5,6],'⑤⑥頭')]:
    best=None
    for th in np.arange(3,8.5,0.5):
        s=T[T.lane1.isin(heads)&(T.g>=th)&(T.hd<'20260801')]; cnt+=1
        if len(s)<100: continue
        n,r,r1=st(s)
        if best is None or r1>best[0]: best=(r1,th)
    if best is None: print(lab,'100本以上の線なし'); continue
    th=best[1]; m=T.lane1.isin(heads)&(T.g>=th)
    print(f'{lab} 線{th}（7月までで選んだ）: 全場 {fmt(T[m&(T.hd<"20260801")])} | {fmt(T[m&(T.hd>="20260801")])}')
    m2=m&~T.jcd.isin(bad)
    print(f'      5場を除く: {fmt(T[m2&(T.hd<"20260801")])} | {fmt(T[m2&(T.hd>="20260801")])}')
    # 線を動かしても同じ向きか
    print('      線ごと(7月まで回収/8〜11月回収):',' '.join(f"{t}:{st(T[T.lane1.isin(heads)&(T.g>=t)&(T.hd<'20260801')])[1]:.2f}/{st(T[T.lane1.isin(heads)&(T.g>=t)&(T.hd>='20260801')])[1]:.2f}" for t in [3,4,5,6,7]))
print('試した線の数',cnt)
