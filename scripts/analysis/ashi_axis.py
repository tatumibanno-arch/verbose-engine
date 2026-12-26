"""女子戦: ①頭＋足の良い艇（②〜⑥で一周・まわり足とも1位）を軸に 1-x-全／1-全-x。確定オッズ・確定払戻、1点100円。前半 2025-06〜2026-02／後半 2026-03〜12-25。"""
import collections, json, sqlite3, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent)); import race_score as rs
c = sqlite3.connect(rs.DB, uri=True); fem = rs.females(c); R = rs.load(c, "20250601", "20261225"); E = rs.before(c, "20250601", "20261225"); T = collections.defaultdict(list)
pay = {}
for h, j, n, q, p in c.execute("select hd,jcd,rno,combination,payout from payouts where ticket_type='sanrensho' and hd>='20250601'"): pay.setdefault((h, j, n), (q, p))
A = "123456"
for k, r in R.items():
    if len(r) != 6 or k not in pay or k not in E or not all(v["no"] in fem for v in r.values()): continue
    e = E[k]; ok = all(e.get(l, {}).get("lap") and e.get(l, {}).get("maw") for l in range(1, 7))
    if not ok: continue
    o = dict(c.execute("select combination,odds from odds where hd=? and jcd=? and rno=? and ticket_type='sanrensho' and odds>0", k))
    if len(o) < 100: continue
    s = sum(1 / v for v in o.values()); x = min(range(2, 7), key=lambda l: e[l]["lap"])
    if e[x]["maw"] > min(e[l]["maw"] for l in range(2, 7)): continue
    x = str(x); two = sum(1 / v for q, v in o.items() if q[:3] == f"1-{x}") / s; head1 = sum(1 / v for q, v in o.items() if q[0] == "1") / s; share = two / head1   # ①頭の中で x が2着に売れている割合
    laps = [e[l]["lap"] for l in range(1, 7)]; r1 = 1 + sum(v < laps[0] for v in laps); q, p = pay[k]
    a2 = [f"1-{x}-{z}" for z in A if z not in ("1", x)]; a3 = [f"1-{z}-{x}" for z in A if z not in ("1", x)]
    def buy(n, cs): T[n].append((k[0] >= "20260301", len(cs), p / 100 if q in cs else 0))
    buy("① 1-足-全（全部）", a2); buy("② 1-足-全＋1-全-足（全部）", a2 + a3)
    if share < .15: buy("③ 1-足-全（2着で売れていない15%未満）", a2); buy("④ ③＋1-全-足", a2 + a3)
    if share < .15 and r1 <= 2: buy("⑤ ③で①の一周が2位以内", a2); buy("⑥ ④で①の一周が2位以内", a2 + a3)
    if share >= .30: buy("⑦ 参考: 1-足-全（売れている30%以上）", a2)
print("| 買い方 | 前半 R/的中/回収率 | 後半 R/的中/回収率 | 全体の回収率 | 上位3本を除く |\n|---|---|---|---|---|")
for n, x in sorted(T.items()):
    f = lambda z: f"{len(z)}/{np.mean([a[2]>0 for a in z]):.1%}/{sum(a[2] for a in z)/sum(a[1] for a in z):.0%}" if z else "-"
    g = sorted((a[2] for a in x), reverse=True); b = sum(a[1] for a in x); print(f"| {n} | {f([a for a in x if not a[0]])} | {f([a for a in x if a[0]])} | {sum(g)/b:.0%} | {sum(g[3:])/b:.0%} |")
