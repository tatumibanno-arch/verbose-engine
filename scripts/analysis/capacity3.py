"""12月の実購入（33本・35,000円、払戻48,900円）を M 人が同じく買っていたら（capacity2-plan.md の3・4）"""
import sqlite3, numpy as np, requests, sys
sys.path.insert(0, "scripts")
import scrape_web as sw
def pool(o, top=40):
    o = np.sort(np.asarray(o, float))[::-1][:top]; step = np.where(o >= 1000, 1.0, 0.1)
    nts = np.arange(1, 800)[:, None, None]; fs = np.linspace(0, step[0]*0.999, 25)[None, :, None]
    u = (o[0]+fs)*nts; n = np.maximum(np.round(u/o), 1); v = u/n
    idx = np.argwhere(((v >= o-1e-6) & (v < o+step+1e-6)).mean(axis=2) >= 0.95)
    return float(u[idx[0][0], idx[0][1], 0]*100/0.75) if len(idx) else np.nan
c = sqlite3.connect("data/boatrace.db"); S = requests.Session()
hits = [("20261201","06",11,"1-3-4",4700),("20261202","20",4,"1-2-3",12200),("20261205","12",5,"1-3-2",7800),
        ("20261206","08",2,"1-2-3",14600),("20261207","24",3,"1-2-3",8600)]
bet, refund = 35000, 1000
base = sum(h[4] for h in hits) + refund
info = []
for hd, j, r, cb, pay in hits:
    od = dict(c.execute("select combination,odds from odds where hd=? and jcd=? and rno=? and ticket_type='sanrensho'", (hd, j, r)).fetchall())
    if not od: od = {x[1]: x[2] for x in sw.parse_odds3t(sw.fetch("odds3t", hd, j, r, S))}
    P = pool(list(od.values())); s = 0.75*P/od[cb]
    info.append((hd, j, r, cb, pay, P, s, od[cb])); print(hd, j, r, cb, "締切オッズ", od[cb], "売上推定 %.0f万" % (P/1e4), "その目 %.0f万" % (s/1e4))
print(f"実際 購入{bet:,} 払戻{base:,} 回収{base/bet*100:.0f}%")
for M in [10, 50, 100, 300, 1000, 3000]:
    X = 1000*M
    pay = sum(p*(0.75*(P+X)/(s+X))/(0.75*P/s) for _, _, _, _, p, P, s, _ in info) + refund
    print(f"M={M:5d}  払戻 {pay:9,.0f}  回収 {pay/bet*100:5.1f}%")
print("1人で大きく買うと（12月の的中5本の平均の配当の残り）")
for Y in [10_000, 100_000, 1_000_000, 10_000_000]:
    k = np.mean([(0.75*(P+Y)/(s+Y))/(0.75*P/s) for *_, P, s, _ in info])
    print(f"  {Y:>10,}円 → {k*100:.1f}%")
