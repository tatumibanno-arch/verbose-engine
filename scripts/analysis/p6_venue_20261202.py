import sys, runpy, io, contextlib
sys.argv=["x",sys.argv[1]]; sys.path.insert(0,"scripts")
with contextlib.redirect_stdout(io.StringIO()):
    g=runpy.run_path("scripts/analysis/addfilter_20261202.py")
import numpy as np, pandas as pd
from common import VENUES
races=g["races"]; out=[]
for nm,args in g["SETS"]:
    m,ret,_,_=g["base"](*args); cost=100
    d=pd.DataFrame({"jcd":races.jcd.values[m],"r":ret[m],"h":races.hd.values[m]<"20250501"})
    t=d.groupby("jcd").agg(n=("r","size"),hit=("r",lambda s:(s>0).sum()),pay=("r","sum"))
    t["roi"]=t.pay/t.n/100
    f=d[d.h].groupby("jcd").r.agg(["size","sum"]); s=d[~d.h].groupby("jcd").r.agg(["size","sum"])
    t["前半"]=f["sum"]/f["size"]/100; t["後半"]=s["sum"]/s["size"]/100
    t["買い方"]=nm; out.append(t.reset_index())
df=pd.concat(out); df["場"]=df.jcd.map(lambda j:VENUES.get(j,VENUES.get(str(j).zfill(2),j)))
p=df.pivot_table(index="場",columns="買い方",values=["n","roi"],sort=False)
pd.set_option("display.width",250); print(p.round(2).to_string())
# 前半・後半とも1未満の場
bad=df[(df.前半<1)&(df.後半<1)]
print("前半後半とも1未満:"); print(bad[["買い方","場","n","roi","前半","後半"]].round(2).to_string(index=False))
# 偶然の目安: 全体の回収率のまま、場ごとの本数で並べ替えたときに1未満になる場の割合
for nm,args in g["SETS"]:
    m,ret,_,_=g["base"](*args); r=ret[m]; j=races.jcd.values[m]
    real=(df[df.買い方==nm].roi<1).sum(); rng=np.random.default_rng(0); sims=[]
    for _ in range(500):
        jj=rng.permutation(j); s=pd.Series(r).groupby(jj).mean()/100; sims.append((s<1).sum())
    print(nm,"1未満の場 実際",real,"でたらめに並べた場合の平均",np.mean(sims).round(1),"90%範囲",np.percentile(sims,[5,95]))
