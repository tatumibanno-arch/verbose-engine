"""note 用の収支表の画像を作る（ban-log.md の「2026年12月」の表から、日ごとに集計）。
    python scripts/note_table.py 2026-12 [--upto 2026-12-01]  → notes/note/img/table-2026-12.png"""
import re, sys, argparse
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
ROOT = Path(__file__).resolve().parent.parent
FONT = "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"
font_manager.fontManager.addfont(FONT); plt.rcParams["font.family"] = font_manager.FontProperties(fname=FONT).get_name()
ap = argparse.ArgumentParser(); ap.add_argument("ym"); ap.add_argument("--upto"); a = ap.parse_args()
y, m = a.ym.split("-")
text = (ROOT / "notes/bets/ban-log.md").read_text()
sec = text.split(f"## {y}年{int(m)}月", 1)[1].split("\n### ", 1)[0]
num = lambda s: int(re.sub(r"[^\d-]", "", s) or 0)
days = {}
for line in sec.splitlines():
    c = [x.strip() for x in line.strip().strip("|").split("|")]
    if len(c) < 8 or not re.match(r"\d{4}-\d{2}-\d{2}", c[0]): continue
    if a.upto and c[0] > a.upto: continue
    d = days.setdefault(c[0], [0, 0, 0, 0]); d[0] += 1; d[1] += num(c[4]); d[2] += num(c[6]); d[3] += 1 if num(c[6]) > 0 else 0
rows, cum_b, cum_p = [], 0, 0
for k in sorted(days):
    n, b, p, h = days[k]; cum_b += b; cum_p += p
    rows.append([k[5:].replace("-", "/"), f"{n}", f"{h}", f"{b:,}", f"{p:,}", f"{p-b:+,}", f"{cum_p-cum_b:+,}"])
rows.append(["合計", f"{sum(v[0] for v in days.values())}", f"{sum(v[3] for v in days.values())}", f"{cum_b:,}", f"{cum_p:,}", f"{cum_p-cum_b:+,}",
             f"回収{cum_p/cum_b*100:.0f}%" if cum_b else "-"])
cols = ["日付", "本数", "的中", "購入", "払戻", "収支", "累計"]
fig, ax = plt.subplots(figsize=(7.5, 0.55 * (len(rows) + 2)), dpi=200); ax.axis("off")
ax.set_title(f"{y}年{int(m)}月の収支（1点1,000円）", fontsize=13, pad=8)
t = ax.table(cellText=rows, colLabels=cols, loc="center", cellLoc="center"); t.auto_set_font_size(False); t.set_fontsize(11); t.scale(1, 1.6)
for (r, c_), cell in t.get_celld().items():
    cell.set_edgecolor("#bbbbbb")
    if r == 0: cell.set_facecolor("#1f4e79"); cell.get_text().set_color("white")
    elif r == len(rows): cell.set_facecolor("#eef3f8"); cell.get_text().set_weight("bold")
    if r > 0 and c_ in (5, 6):
        v = cell.get_text().get_text()
        if v.startswith("+"): cell.get_text().set_color("#c0392b")
        elif v.startswith("-"): cell.get_text().set_color("#1f4e79")
out = ROOT / f"notes/note/img/table-{a.ym}.png"; fig.savefig(out, bbox_inches="tight", facecolor="white"); print(out)
