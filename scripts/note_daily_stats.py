"""毎晩の「今日のボートレース数字」（note と X 用）。使い方: python scripts/note_daily_stats.py YYYYMMDD
全場の結果・払戻（data/boatrace.db）から、その日の1コース1着率・万舟・最高配当などを出し、
過去3年の平均（Parquet）と並べる。買い方の材料は使わない（結果の数字だけ）。"""
import sqlite3, json, sys, duckdb
sys.path.insert(0, "scripts")
from common import VENUES
hd = sys.argv[1]
c = sqlite3.connect("data/boatrace.db")
rows = c.execute("select jcd, rno, position, data from results where hd=?", (hd,)).fetchall()
if not rows: sys.exit(f"{hd} の結果がまだ入っていません")
win = {}  # (jcd,rno) -> 1着の進入コース
for jcd, rno, pos, d in rows:
    if str(pos) == "1":
        win[(jcd, rno)] = json.loads(d).get("entrance_position")
pay = {(j, r): (cb, p) for j, r, cb, p in c.execute(
    "select jcd, rno, combination, payout from payouts where hd=? and ticket_type='sanrensho'", (hd,))}
n = len(pay); c1 = sum(1 for k in pay if win.get(k) == 1)
man = [k for k, (cb, p) in pay.items() if p >= 10000]
top = max(pay.items(), key=lambda x: x[1][1])
low = min(pay.items(), key=lambda x: x[1][1])
n123 = sum(1 for cb, p in pay.values() if cb == "1-2-3")
c6 = sum(1 for k in pay if win.get(k) == 6)
by = {}
for (j, r), (cb, p) in pay.items():
    v = by.setdefault(j, [0, 0, 0]); v[0] += 1; v[1] += win.get((j, r)) == 1; v[2] += p >= 10000
# 過去3年の平均
q = duckdb.connect()
base = q.sql(f"""select avg((payout>=10000)::int), avg((combination='1-2-3')::int), avg(payout)
 from read_parquet('data/parquet/payouts_202[3-6].parquet') where ticket_type='sanrensho' and hd<'{hd}' and hd>=strftime(cast(strptime('{hd}','%Y%m%d') as date) - interval 3 year,'%Y%m%d')""").fetchall()[0]
b1 = q.sql(f"""select avg((cast(json_extract(data,'$.entrance_position') as int)=1)::int)
 from read_parquet('data/parquet/results_202[3-6].parquet') where position='1' and hd<'{hd}' and hd>=strftime(cast(strptime('{hd}','%Y%m%d') as date) - interval 3 year,'%Y%m%d')""").fetchall()[0][0]
vn = lambda j: VENUES.get(j, VENUES.get(int(j), j)) if isinstance(VENUES, dict) else j
md = f"{int(hd[4:6])}月{int(hd[6:])}日"
hi_c1 = max(by.items(), key=lambda x: (x[1][1] / x[1][0], x[1][0]))
lo_c1 = min(by.items(), key=lambda x: (x[1][1] / x[1][0], -x[1][0]))
hi_man = max(by.items(), key=lambda x: x[1][2])
out = f"""## {md}のボートレース数字（全{len(by)}場・{n}レース）

- 1コースの1着: {c1}/{n}（{c1/n*100:.0f}%）。ふだん（過去3年）は {b1*100:.0f}%
- 万舟（3連単1万円以上）: {len(man)}本（{len(man)/n*100:.0f}%）。ふだんは {base[0]*100:.0f}%
- いちばん高い配当: {vn(top[0][0])}{top[0][1]}R {top[1][0]} {top[1][1]:,}円
- いちばん安い配当: {vn(low[0][0])}{low[0][1]}R {low[1][0]} {low[1][1]:,}円
- 1-2-3 で決まったレース: {n123}本（ふだんは1日 {base[1]*n:.1f}本くらい）
- 6コースの1着: {c6}本
- イン最強の場: {vn(hi_c1[0])}（{hi_c1[1][1]}/{hi_c1[1][0]}）、イン最弱の場: {vn(lo_c1[0])}（{lo_c1[1][1]}/{lo_c1[1][0]}）
- 万舟がいちばん出た場: {vn(hi_man[0])}（{hi_man[1][2]}本）

### X 用（そのまま貼れる）
{md}のボートレース
全{n}レース、1コース1着は{c1/n*100:.0f}%（ふだん{b1*100:.0f}%）
万舟{len(man)}本、最高は{vn(top[0][0])}{top[0][1]}R {top[1][1]:,}円
{"荒れた1日" if c1/n < b1 - 0.05 else ("インが強い1日" if c1/n > b1 + 0.05 else "ほぼいつもどおりの1日")}

#ボートレース #競艇
"""
print(out)
