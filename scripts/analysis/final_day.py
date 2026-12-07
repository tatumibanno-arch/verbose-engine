"""優勝戦の日（notes/search/2026-12-07-final-day-plan.md）"""
import sqlite3, pandas as pd, numpy as np
c = sqlite3.connect("data/boatrace.db")
F, T = "20231201", "20261130"
e = pd.read_sql(f"select hd,jcd,rno,race_name from entries where lane=1 and hd between '{F}' and '{T}'", c)
res = pd.read_sql(f"select hd,jcd,rno,lane from results where position=1 and hd between '{F}' and '{T}'", c)
pay = pd.read_sql(f"select hd,jcd,rno,ticket_type,combination,payout from payouts where ticket_type in ('tansho','sanrensho') and hd between '{F}' and '{T}'", c)
d = e.merge(res.groupby(["hd","jcd","rno"]).lane.min().rename("win").reset_index(), on=["hd","jcd","rno"])
d["yusho"] = d.race_name.fillna("").str.endswith("優勝戦") & ~d.race_name.fillna("").str.contains("準優")
fd = d.groupby(["hd","jcd"]).yusho.any().rename("fday").reset_index()
d = d.merge(fd, on=["hd","jcd"])
t = pay[pay.ticket_type=="tansho"].groupby(["hd","jcd","rno"]).apply(lambda x: x.loc[x.combination=="1","payout"].sum()).rename("tan1")
s = pay[pay.ticket_type=="sanrensho"]
s1 = s[s.combination.str.startswith("1-")].groupby(["hd","jcd","rno"]).payout.sum().rename("t1")
s123 = s[s.combination=="1-2-3"].groupby(["hd","jcd","rno"]).payout.sum().rename("t123")
has = s.groupby(["hd","jcd","rno"]).size().rename("has3")
d = d.set_index(["hd","jcd","rno"]).join([t, s1, s123, has]).reset_index().fillna({"tan1":0,"t1":0,"t123":0})
d = d[d.has3.notna()]
d["m"] = d.hd.str[:6]; d["fday"] = d.fday.astype(bool); d["yusho"] = d.yusho.astype(bool)
G = {"A 優勝戦の日 全R": d[d.fday], "B 優勝戦そのもの": d[d.yusho], "C それ以外の日": d[~d.fday]}
def roi(x): return pd.Series({"単勝①":x.tan1.sum()/(100*len(x)), "3連単1-全-全":x.t1.sum()/(2000*len(x)), "1-2-3":x.t123.sum()/(100*len(x))})
for name, x in G.items():
    print(f"\n== {name}  レース {len(x):,}  1コース1着 {np.mean(x.win==1)*100:.1f}%")
    for lab, q in [("全期間", x), ("前半(発見)", x[x.hd<"20250601"]), ("後半(確認)", x[x.hd>="20250601"]), ("直近1年", x[x.hd>="20251201"])]:
        r = roi(q); print(f"  {lab:8} n={len(q):6,}  " + "  ".join(f"{k} {v*100:5.1f}%" for k,v in r.items()))
    if name[0] in "AB":
        mm = x.groupby("m").apply(roi)
        print("  勝ち月(36か月中): " + "  ".join(f"{k} {(mm[k]>1).sum()}" for k in mm.columns) + "   最悪月: " + "  ".join(f"{k} {mm[k].min()*100:.0f}%" for k in mm.columns))
