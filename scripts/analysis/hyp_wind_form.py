"""2026-12-01: (1) 場ごとの「①に不利な風向き」（2025-06〜2026-01 の①1着率で決める、風3m以上）で score4・score・lap・その4 を分ける。
(2) ①の節間の調子のずれ（節間平均着順 − 全国勝率から見込む平均着順）で分ける。見込みは 2025-06〜2026-01 の全選手で直線で当てはめる。
確かめるのは 2026-02〜07 と 08〜11。5場除く。"""
import sqlite3,json,pandas as pd,numpy as np
c=sqlite3.connect('data/boatrace.db')
bi=pd.read_sql("select hd,jcd,rno,json_extract(data,'$.wind_speed') ws,json_extract(data,'$.wind_direction') wd from beforeinfo where lane=1 and hd>='20250601'",c)
rs=pd.read_sql("select hd,jcd,rno,position from results where lane=1 and hd>='20250601'",c)
for z in (bi,rs): z['rno']=z.rno.astype(int)
w=bi.merge(rs,on=['hd','jcd','rno']); w['ws']=pd.to_numeric(w.ws,errors='coerce'); w['win']=(w.position==1).astype(float)
disc=w[(w.hd<'20260201')&(w.ws>=3)]
base=w[w.hd<'20260201'].groupby('jcd').win.mean()
g=disc.groupby(['jcd','wd']).win.agg(['mean','count']).reset_index(); g=g[g['count']>=30]
g['diff']=g['mean']-g.jcd.map(base)
bad=set(map(tuple,g[g['diff']<=-0.08][['jcd','wd']].values))   # ①1着率がその場の平均より8ポイント以上低い風向き
print('①に不利な（場,風向き）の数',len(bad))
w['badwind']=[(j,d) in bad and s>=3 for j,d,s in zip(w.jcd,w.wd,w.ws)]
# 節間の調子のずれ
en=pd.read_sql("select hd,jcd,rno,json_extract(data,'$.series_results') sr,json_extract(data,'$.national_win_rate') nw from entries where lane=1 and hd>='20250601'",c); en['rno']=en.rno.astype(int)
en['ser']=en.sr.map(lambda s:np.mean([int(ch) for ch in (s or '') if ch in '123456']) if any(ch in '123456' for ch in (s or '')) else np.nan)
en['nw']=pd.to_numeric(en.nw,errors='coerce')
allen=pd.read_sql("select hd,json_extract(data,'$.series_results') sr,json_extract(data,'$.national_win_rate') nw from entries where hd>='20250601' and hd<'20260201'",c)
allen['ser']=allen.sr.map(lambda s:np.mean([int(ch) for ch in (s or '') if ch in '123456']) if any(ch in '123456' for ch in (s or '')) else np.nan)
allen['nw']=pd.to_numeric(allen.nw,errors='coerce'); allen=allen.dropna(subset=['ser','nw'])
a,b=np.polyfit(allen.nw,allen.ser,1); print('見込み平均着順 =',round(a,3),'×勝率 +',round(b,3))
en['form']=en.ser-(a*en.nw+b)   # プラス=見込みより悪い（不調）、マイナス=好調
exec(open('scripts/analysis/three_signals.py').read().split("R=lambda s,col")[0])
d=S.copy(); d['hd']=d.hd.astype(str); d['jcd']=d.jcd.astype(str).str.zfill(2); d['rno']=d.rno.astype(int)
ml=pd.read_pickle('/tmp/claude-0/-home-user-verbose-engine/968008a0-6ecf-5641-a3ff-006912b41722/scratchpad/mlpick_wf.pkl'); ml=ml[ml.pb>=0.16][['hd','jcd','rno','cb','res','payout']].assign(sig='その4')
ml['hd']=ml.hd.astype(str); ml['jcd']=ml.jcd.astype(str).str.zfill(2); ml['rno']=ml.rno.astype(int)
d=pd.concat([d[['hd','jcd','rno','cb','res','payout','sig']],ml]); d=d[~d.jcd.isin(['07','04','21','02','01'])]
d=d.merge(w[['hd','jcd','rno','badwind']],on=['hd','jcd','rno'],how='left').merge(en[['hd','jcd','rno','form']],on=['hd','jcd','rno'],how='left')
d['ret']=(d.res==d.cb)*d.payout
def f(s):
    o=[]
    for x,y in [('20260201','20260801'),('20260801','20261201')]:
        z=s[(s.hd>=x)&(s.hd<y)]; n=len(z)
        o.append(f"n={n} 回収{z.ret.sum()/(100*n):.2f} 1本抜き{(z.ret.sum()-z.ret.max())/(100*n):.2f}" if n else 'n=0')
    return ' | '.join(o)
print('（2026-02〜07 | 08〜11）')
for sg,s in d.groupby('sig'):
    print('==',sg)
    print('  ①に不利な風:',f(s[s.badwind==True])); print('  それ以外:',f(s[s.badwind!=True]))
    print('  ①が不調（見込みより0.5以上悪い）:',f(s[s.form>=0.5])); print('  ふつう:',f(s[(s.form>-0.5)&(s.form<0.5)])); print('  ①が好調（0.5以上良い）:',f(s[s.form<=-0.5]))
