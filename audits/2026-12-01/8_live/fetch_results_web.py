"""監査用: DB に無い 2026-12-01 の知らせのレース結果（3連単の組と払戻）を boatrace.jp の結果ページから取る。
scripts/scrape_web.py の fetch（同じ URL・UA・再試行・403 なら curl）をそのまま使う。1件ごとに5秒あける。DB には書かない。
出力: audits/2026-12-01/8_live/web_results.csv（hd,jcd,rno,combo,payout）と HTML の保存（web_html/）。"""
import csv, re, sys, time
from pathlib import Path
import requests
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))
from scrape_web import fetch  # noqa: E402

OUT = Path(__file__).resolve().parent
races = [(a[0], a[1], int(a[2])) for a in (x.split(",") for x in sys.argv[1:])]
(OUT / "web_html").mkdir(exist_ok=True)
s = requests.Session(); rows = []
for hd, jcd, rno in races:
    html = fetch("raceresult", hd, jcd, rno, s) or ""
    (OUT / "web_html" / f"{hd}_{jcd}_{rno}.html").write_text(html, encoding="utf-8")
    combo = pay = ""
    i = html.find("3連単")
    if i >= 0:
        seg = html[i:i + 3000]
        nums = re.findall(r'class="numberSet1_number[^"]*">(\d)<', seg)
        m = re.search(r'is-payout1">\s*&yen;([\d,]+)', seg) or re.search(r'&yen;([\d,]+)', seg)
        combo = "-".join(nums[:3]); pay = m.group(1).replace(",", "") if m else ""
    rows.append({"hd": hd, "jcd": jcd, "rno": rno, "combo": combo, "payout": pay})
    print(rows[-1], flush=True)
    time.sleep(5)
with open(OUT / "web_results.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["hd", "jcd", "rno", "combo", "payout"]); w.writeheader(); w.writerows(rows)
