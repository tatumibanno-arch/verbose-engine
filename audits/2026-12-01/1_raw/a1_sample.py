"""照合用の無作為標本を選ぶ（読み取りだけ）。
2024-03〜2026-11 の各月から4レース。場は全期間で偏らないよう、乱数で並べた24場を順番に割り当て、
その月に開催が無ければ次の場に回す。レースは entries にある（番組表のある）レースから一様に選ぶ。
seed=20261201 固定。出力: sample_races.csv
"""
import random, sqlite3, csv
from pathlib import Path
OUT = Path(__file__).resolve().parent
con = sqlite3.connect("file:/home/user/verbose-engine/data/boatrace.db?mode=ro", uri=True)
rng = random.Random(20261201)
months = [f"{y}{m:02d}" for y in (2024, 2025, 2026) for m in range(1, 13)]
months = [m for m in months if "202403" <= m <= "202611"]
venues = [f"{i:02d}" for i in range(1, 25)]
order = venues[:]; rng.shuffle(order); vi = 0
rows = []
for ym in months:
    races = con.execute("select distinct hd,jcd,rno from entries where hd like ? order by hd,jcd,rno", (ym + "%",)).fetchall()
    byv = {}
    for h, j, r in races: byv.setdefault(j, []).append((h, j, r))
    picked = 0; tries = 0
    while picked < 4 and tries < 48:
        v = order[vi % 24]; vi += 1; tries += 1
        if v not in byv: continue
        h, j, r = rng.choice(byv[v]); rows.append((h, j, r)); picked += 1
with open(OUT / "sample_races.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["hd", "jcd", "rno"]); w.writerows(rows)
print(len(rows), "races;", "venues:", len({j for _, j, _ in rows}), "months:", len({h[:6] for h, _, _ in rows}))
from collections import Counter; print(sorted(Counter(j for _, j, _ in rows).items()))
