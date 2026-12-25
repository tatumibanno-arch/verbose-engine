"""女子戦（6人全員が女子のレース）でのコース別成績。
使い方: python scripts/analysis/women_course.py --from 20241226 --to 20261225 [--racers 4番号,...] [--jcd 12] [--out file]
性別は racer_stats.data.sex（2=女子）。進入コースは results.data.entrance_position。
"""
import argparse, json, sqlite3, collections
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
ap = argparse.ArgumentParser()
ap.add_argument('--from', dest='frm', required=True); ap.add_argument('--to', required=True)
ap.add_argument('--racers'); ap.add_argument('--jcd'); ap.add_argument('--out')
a = ap.parse_args()
c = sqlite3.connect(ROOT / 'data/boatrace.db')
fem = set()
for no, d in c.execute("select racer_no, data from racer_stats"):
    try:
        if json.loads(d).get('sex') in (2, '2'): fem.add(int(no))
    except Exception: pass
q = "select hd,jcd,rno,lane,racer_no,position,data from results r join entries e using(hd,jcd,rno,lane) where hd between ? and ?"
args = [a.frm, a.to]
if a.jcd: q += " and jcd=?"; args.append(a.jcd)
races = collections.defaultdict(list)
for hd, jcd, rno, lane, no, pos, d in c.execute(q.replace("results r join entries e using(hd,jcd,rno,lane)", "results r join entries e using(hd,jcd,rno,lane)").replace("select hd,jcd,rno,lane,racer_no,position,data", "select r.hd,r.jcd,r.rno,r.lane,e.racer_no,r.position,r.data"), args):
    races[(hd, jcd, rno)].append((int(no), pos, json.loads(d)))
wr = {k: v for k, v in races.items() if len(v) == 6 and all(x[0] in fem for x in v)}
# 全体のコース別
tot = collections.defaultdict(lambda: [0, 0, 0, 0])
per = collections.defaultdict(lambda: collections.defaultdict(lambda: [0, 0, 0, 0, []]))
want = set(int(x) for x in a.racers.split(',')) if a.racers else None
for k, v in wr.items():
    for no, pos, d in v:
        co = d.get('entrance_position')
        if not co: continue
        p = int(pos) if pos is not None else 9
        t = tot[co]; t[0] += 1; t[1] += p == 1; t[2] += p <= 2; t[3] += p <= 3
        if want and no in want:
            s = per[no][co]; s[0] += 1; s[1] += p == 1; s[2] += p <= 2; s[3] += p <= 3
            if d.get('st_timing') is not None: s[4].append(d['st_timing'])
lines = [f"# 女子戦のコース別成績 {a.frm}〜{a.to}" + (f" jcd{a.jcd}" if a.jcd else " 全国"), "",
         f"女子戦 {len(wr)} レース（6人全員が女子）。", "", "| コース | 走 | 1着 | 2連 | 3連 |", "|---|---|---|---|---|"]
for co in range(1, 7):
    t = tot[co]
    if t[0]: lines.append(f"| {co} | {t[0]} | {t[1]/t[0]:.0%} | {t[2]/t[0]:.0%} | {t[3]/t[0]:.0%} |")
if want:
    names = {}
    for no, nm in c.execute("select racer_no, racer_name from entries where hd between ? and ?", (a.frm, a.to)):
        names[int(no)] = nm.replace('\u3000', '').replace(' ', '')
    lines += ["", "## 選手別（女子戦・進入コース別。1着率／2連率（走数）、平均ST）", "",
              "| 選手 | 1 | 2 | 3 | 4 | 5 | 6 |", "|---|---|---|---|---|---|---|"]
    for no in want:
        row = [names.get(no, str(no))]
        for co in range(1, 7):
            s = per[no][co]
            if s[0]:
                st = sum(s[4]) / len(s[4]) if s[4] else float('nan')
                row.append(f"{s[1]/s[0]:.0%}／{s[2]/s[0]:.0%}（{s[0]}）ST{st:.2f}")
            else: row.append('-')
        lines.append('| ' + ' | '.join(row) + ' |')
out = '\n'.join(lines) + '\n'
print(out)
if a.out: Path(a.out).write_text(out)
