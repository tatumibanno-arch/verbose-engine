"""note 用: G1 資料（notes/reads/*.md のモーター表）から、モーター上位・下位と前検の画像を作る。
    python scripts/note_g1_motor.py notes/reads/gamagori-takeshima-2026-12.md 蒲郡 西山貴浩 notes/note/img/motor-gamagori-2026-12.png"""
import re, sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
FONT = "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"
font_manager.fontManager.addfont(FONT); plt.rcParams["font.family"] = font_manager.FontProperties(fname=FONT).get_name()
src, venue, fav, out = sys.argv[1:5]
rows = []
for line in Path(src).read_text().split("## 1. モーター", 1)[1].splitlines():
    c = [x.strip() for x in line.strip().strip("|").split("|")]
    if len(c) > 13 and c[0].isdigit():
        rows.append(dict(rank=int(c[0]), m=c[1], who=c[2], r2=c[3], zk=c[13]))
def tbl(ax, data, title):
    ax.axis("off"); ax.set_title(title, fontsize=12, pad=4)
    t = ax.table(cellText=[[r["m"], r["who"], r["r2"] + "%", r["zk"]] for r in data],
                 colLabels=["機", "乗り手", "2連率", "前検"], loc="upper center", cellLoc="center")
    t.auto_set_font_size(False); t.set_fontsize(10); t.scale(1, 1.4)
    for (i, j), cell in t.get_celld().items():
        cell.set_edgecolor("#bbbbbb")
        if i == 0: cell.set_facecolor("#1f4e79"); cell.get_text().set_color("white")
        elif data[i - 1]["who"] == fav: cell.set_facecolor("#fff3c4")
top, bot = rows[:10], rows[-10:][::-1]
zk = sorted(rows, key=lambda r: float(r["zk"]) if re.match(r"\d", r["zk"]) else 99)
fig, axs = plt.subplots(2, 2, figsize=(10, 9.5), dpi=200)
tbl(axs[0, 0], top, "モーター 上位10（総合）"); tbl(axs[0, 1], bot, "モーター 下位10（総合）")
tbl(axs[1, 0], zk[:10], "前検 上位10"); tbl(axs[1, 1], zk[-10:][::-1], "前検 下位10")
fig.suptitle(f"{venue} モーターと前検", fontsize=14)
fig.tight_layout(); fig.savefig(out, bbox_inches="tight", facecolor="white"); print(out)
fav_r = [r for r in rows if r["who"] == fav]
print(fav, fav_r, len(rows))
