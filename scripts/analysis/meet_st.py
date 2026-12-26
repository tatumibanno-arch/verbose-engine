"""今節の平均ST（公式の結果ページから。その日の終わったレースまで）。
  python scripts/analysis/meet_st.py --jcd 12 --from 20261226 --date 20261226 [--rno 6]   # rno を付けるとその出走者だけ、枠順に
"""
import argparse, collections, json, pickle, re, sqlite3, subprocess
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
ap = argparse.ArgumentParser(); ap.add_argument("--jcd", required=True); ap.add_argument("--from", dest="a", required=True); ap.add_argument("--date", required=True); ap.add_argument("--rno", type=int); A = ap.parse_args()
def get(k):
    h, r = k
    t = subprocess.run(["curl", "-s", "-m", "20", "-A", "Mozilla/5.0", f"https://www.boatrace.jp/owpc/pc/race/raceresult?rno={r}&jcd={A.jcd}&hd={h}"], capture_output=True).stdout.decode("utf-8", "replace")
    t = re.sub(r"<script.*?</script>|<style.*?</style>", "", t, flags=re.S); t = re.sub(r"[\s　]+", " ", re.sub(r"<[^>]+>", " ", t).replace("&nbsp;", " "))
    i, j = t.find("着 枠 ボートレーサー"), t.find("スタート情報")
    if i < 0 or j < 0: return k, []
    lane = {int(l): int(n) for l, n in re.findall(r" (\d) (\d{4}) ", t[i:j])}
    pos = {int(l): p for p, l in re.findall(r" (\S) (\d) \d{4} ", t[i:j])}
    st = re.findall(r"(?<![\d.])([1-6]) (F|L)?(\.\d\d)", t[j:j + 220])
    return k, [(n, l, c + 1, (-float(x) if f == "F" else float(x)), pos.get(l), f) for c, (l, f, x) in enumerate(st) for n in [lane.get(int(l))] if n for l in [int(l)]]
days = []; d = datetime.strptime(A.a, "%Y%m%d")
while d.strftime("%Y%m%d") <= A.date: days.append(d.strftime("%Y%m%d")); d += timedelta(1)
S = collections.defaultdict(list); done = 0
with ThreadPoolExecutor(6) as ex:
    for k, v in ex.map(get, [(h, r) for h in days for r in range(1, 13)]):
        done += bool(v)
        for n, l, c, x, p, f in v: S[n].append((k, l, c, x, p, f))
con = sqlite3.connect(f"file:{ROOT}/data/boatrace.db?mode=ro", uri=True)
q = "select racer_no,racer_name,lane,rno from entries where jcd=? and hd=?" + (" and rno=?" if A.rno else "") + " order by rno,lane"
rows = con.execute(q, (A.jcd, A.date) + ((A.rno,) if A.rno else ())).fetchall(); seen = set(); out = []
for n, m, l, r in rows:
    n = int(n)
    if n in seen: continue
    seen.add(n); x = S.get(n, []); out.append((n, m, l, x, sum(z[3] for z in x) / len(x) if x else None))
if not A.rno: out.sort(key=lambda z: (z[4] is None, z[4]))
print(f"今節の平均ST（結果の出た{done}レース分）")
for n, m, l, x, av in out:
    if x or A.rno: print(f"{l if A.rno else ''} {m}: " + (f"{av:.3f}（{len(x)}走 " + " ".join(f"{z[0][1]}R{z[2]}コース{z[5] or ''}{abs(z[3]):.2f}→{z[4]}着" for z in x) + "）" if x else "まだ走っていない"))
