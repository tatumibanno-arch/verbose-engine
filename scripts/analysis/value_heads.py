"""その日の各レースで「そのコースでの1着率（直近1年）」と「市場の頭の割合」を比べ、売れていない頭を探す（運用者の遊び用）。

  python scripts/analysis/value_heads.py 20261206 18 [--from 6]
比＝コース1着率 ÷ 市場の頭%。1.5以上で、5走以上のものを出す。進入は枠なり想定。オッズは締切前のもの。
"""
import sys, sqlite3, argparse
from pathlib import Path
import requests
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import scrape_web as sw

ap = argparse.ArgumentParser(); ap.add_argument('date'); ap.add_argument('jcd'); ap.add_argument('--from', dest='frm', type=int, default=1)
a = ap.parse_args(); D, J = a.date, a.jcd
c = sqlite3.connect('data/boatrace.db'); S = requests.Session()
start = str(int(D) - 10000)
for rno in range(a.frm, 13):
    E = c.execute("select lane,racer_no,racer_name,close_time from entries where hd=? and jcd=? and rno=? order by lane", (D, J, rno)).fetchall()
    if not E: continue
    odds = {k: v for _, k, v, _ in sw.parse_odds3t(sw.fetch('odds3t', D, J, rno, S) or '') if v}
    if not odds: print(f'{rno}R オッズ無し'); continue
    inv = sum(1 / v for v in odds.values())
    line = []
    for lane, rn, nm, ct in E:
        ps = [p for (p,) in c.execute("""select r.position from entries e join results r using(hd,jcd,rno,lane)
             where e.racer_no=? and e.hd>=? and e.hd<? and cast(json_extract(r.data,'$.entrance_position') as int)=?""", (rn, start, D, lane))]
        n = len(ps); w = sum(1 for p in ps if p == 1) / n if n else 0
        mk = sum(1 / v for k, v in odds.items() if k[0] == str(lane)) / inv
        if lane > 1 and n >= 5 and mk > 0 and w / mk >= 1.5:
            line.append(f'{lane}{nm[:4]} {lane}C1着{w:.0%}({n}走) 市場{mk:.0%} 比{w/mk:.1f}')
    print(f'{rno}R {E[0][3]} ' + (' / '.join(line) if line else '－'))
