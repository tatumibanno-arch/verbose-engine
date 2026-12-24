"""QCシリーズの穴レース候補（前夜に分かる情報だけ）。

条件（過去12回のQCシリーズ 768R で万舟率が高かった形）:
  ①がB1（万舟25%）または ①のモーター公式2連率が6艇中5位以下（27%）。全体は21%。
QCのレース（出走6人が全員トライアル出場者）は除く。トライアル出場者は、その節でトライアルの番組がある選手。
使い方: python scripts/analysis/qc_ana.py YYYYMMDD JCD [--from 節初日] [--out file]
"""
import argparse, json, sqlite3, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
ap = argparse.ArgumentParser()
ap.add_argument('date'); ap.add_argument('jcd'); ap.add_argument('--from', dest='frm')
ap.add_argument('--out')
a = ap.parse_args()
c = sqlite3.connect(ROOT / 'data/boatrace.db')
frm = a.frm or a.date
mem = set(r[0] for r in c.execute("select racer_no from entries where jcd=? and hd between ? and ? and race_name like '%トライアル%'", (a.jcd, frm, a.date)))
rows = []
for (rno,) in c.execute("select distinct rno from entries where hd=? and jcd=? order by rno", (a.date, a.jcd)).fetchall():
    e = c.execute("select lane,racer_name,grade,motor_no,race_name,data from entries where hd=? and jcd=? and rno=? order by lane", (a.date, a.jcd, rno)).fetchall()
    if len(e) != 6: continue
    if mem and set(r[0] for r in c.execute("select racer_no from entries where hd=? and jcd=? and rno=?", (a.date, a.jcd, rno))) <= mem:
        continue
    d = {x[0]: json.loads(x[5]) for x in e}
    m = sorted([(d[l].get('motor_2ren_rate') or 0) for l in d], reverse=True)
    one = e[0]; m1 = d[1].get('motor_2ren_rate') or 0; r1 = m.index(m1) + 1
    reasons = []
    if one[2] == 'B1': reasons.append('①B1')
    if r1 >= 5: reasons.append(f'①モーター{r1}位（{m1}%・{one[3]}号機）')
    if not reasons: continue
    w = sorted([(d[l].get('national_win_rate') or 0, l) for l in d], reverse=True)
    best_m = max(d, key=lambda l: d[l].get('motor_2ren_rate') or 0)
    line = f"- {rno}R {one[4].strip()}｜①{one[1]}({one[2]}・勝率{d[1].get('national_win_rate')})｜" + '、'.join(reasons) \
        + f"｜勝率1位 {w[0][1]}号艇 {[x[1] for x in e if x[0]==w[0][1]][0]}({w[0][0]})｜モーター1位 {best_m}号艇（{d[best_m].get('motor_2ren_rate')}%）"
    rows.append(line)
head = f"# QCシリーズ 穴レース候補 {a.date} jcd{a.jcd}\n\n条件: ①がB1、または①のモーター公式2連率が6艇中5位以下（過去12回のQCシリーズで万舟24%、全体21%、①A1は16%）。買い目は出さない。①は消さずに2・3着に置き、頭を広げる形が合う。\n\n"
out = head + ('\n'.join(rows) if rows else '該当なし') + '\n'
print(out)
if a.out: Path(a.out).write_text(out)
