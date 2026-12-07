"""知らせの目に M 人が1,000円ずつ足したら配当がどれだけ下がるか（notes/analysis/capacity-plan.md）。"""
import sqlite3, glob, csv, numpy as np
c = sqlite3.connect("data/boatrace.db")
def pool(o, top=40):
    o = np.sort(np.array(o))[::-1][:top]; step = np.where(o >= 1000, 1.0, 0.1)
    for nt in range(1, 800):
        for f in np.linspace(0, step[0]*0.999, 25):
            u = (o[0]+f)*nt; n = np.maximum(np.round(u/o), 1); v = u/n
            if ((v >= o-1e-6) & (v < o+step+1e-6)).mean() >= 0.95: return u*100/0.75
    return None
rows = []
for f in sorted(glob.glob("data/live/log/*_s0_lapone.csv")):
    for r in csv.DictReader(open(f)):
        if r.get("sent") != "1": continue
        hd, j, rn = r["hd"], r["jcd"].zfill(2), int(r["rno"])
        od = dict(c.execute("select combination,odds from odds where hd=? and jcd=? and rno=? and ticket_type='sanrensho'", (hd, j, rn)).fetchall())
        if not od: continue
        P = pool(list(od.values()))
        for combo in r["combo"].replace("・", ",").split(","):
            combo = combo.strip()
            if P and combo in od: rows.append((hd, j, rn, combo, P, od[combo]))
print("知らせの目", len(rows), "レース", len({x[:3] for x in rows}))
P = np.array([x[4] for x in rows]); O = np.array([x[5] for x in rows])
print("3連単売上（万円） 中央値 %.0f 下位25%% %.0f 上位25%% %.0f" % tuple(np.percentile(P, [50, 25, 75])/1e4))
print("知らせの目のオッズ 中央値 %.1f" % np.median(O))
s = 0.75*P/O
print("知らせの目に入っている金額（万円） 中央値 %.1f" % (np.median(s)/1e4))
for M in [1, 10, 30, 50, 100, 300, 1000]:
    X = 1000*M; k = (0.75*(P+X)/(s+X))/O
    print(f"M={M:5d}  配当の残り 中央値 {np.median(k)*100:5.1f}%  下位25% {np.percentile(k,25)*100:5.1f}%  平均 {k.mean()*100:5.1f}%")
