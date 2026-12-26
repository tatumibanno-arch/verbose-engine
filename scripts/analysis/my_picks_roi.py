"""このチャットが展示後に出した本線・穴目の回収率（全目100円、公式の確定払戻）。運用者の目・買い目は含めない。
  python scripts/analysis/my_picks_roi.py 20261226 12
"""
import csv, re, subprocess, sys
from pathlib import Path
d, j = sys.argv[1:3]; f = Path(__file__).resolve().parents[2] / f"notes/reads/my-picks-{d[:4]}-{d[4:6]}-{d[6:]}.csv"; R = {}
def res(r):
    if r not in R:
        t = subprocess.run(["curl", "-s", "-m", "20", "-A", "Mozilla/5.0", f"https://www.boatrace.jp/owpc/pc/race/raceresult?rno={r}&jcd={j}&hd={d}"], capture_output=True).stdout.decode("utf-8", "replace")
        t = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", t)); m = re.search(r"3連単 (\d) - (\d) - (\d) (?:&yen;|¥)([\d,]+)", t); R[r] = ("-".join(m.groups()[:3]), int(m[4].replace(",", ""))) if m else None
    return R[r]
from concurrent.futures import ThreadPoolExecutor
X = list(csv.DictReader(f.open()))
with ThreadPoolExecutor(4) as ex: list(ex.map(res, sorted({x["rno"] for x in X})))
T = {}
print("| R | 結果 | 払戻 | 区分 | 点数 | 戻り |\n|---|---|---|---|---|---|")
for x in X:
    q = res(x["rno"]); c = x["combos"].split()
    if not q: print(f"| {x['rno']} | 未確定 | - | {x['kind']} | {len(c)} | - |"); continue
    b = q[1] if q[0] in c else 0; print(f"| {x['rno']} | {q[0]} | {q[1]:,} | {x['kind']} | {len(c)} | {b:,} |")
    for k in (x["kind"], "合計"): t = T.setdefault(k, [0, 0, 0, 0]); t[0] += len(c) * 100; t[1] += b; t[2] += b > 0; t[3] += 1
for k in sorted(T, key=lambda z: ["本線", "穴目", "合計"].index(z)): t = T[k]; print(f"{k}: {t[0]:,}円→{t[1]:,}円 回収率 {t[1]/t[0]:.0%} 的中 {t[2]}/{t[3]}")
