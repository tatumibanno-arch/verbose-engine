"""note 用の収支表の画像を作る（ban-log.md の「YYYY年M月」の表から、1レース1行＋日ごとの小計・累計）。
    python scripts/note_table.py 2026-12 [--upto 2026-12-01]  → notes/note/img/table-2026-12.png"""
import re, argparse
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import logging; logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
ROOT = Path(__file__).resolve().parent.parent
FONT = "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"
font_manager.fontManager.addfont(FONT); plt.rcParams["font.family"] = font_manager.FontProperties(fname=FONT).get_name()
ap = argparse.ArgumentParser(); ap.add_argument("ym"); ap.add_argument("--upto"); ap.add_argument("--signals", action="store_true", help="知らせどおり（既定は実際の購入）"); a = ap.parse_args()
# 実際の購入と知らせの差（ban-log の「実購入」メモより。Ban 12/4「note の記事と収支表は実際の購入に合わせる」）: (日付, 場・R) → 実際の購入額（0 は買っていない）
ACTUAL = {("2026-12-04", "福岡12R"): 0, ("2026-12-04", "住之江11R"): 1000, ("2026-12-05", "大村6R"): 1000, ("2026-12-07", "宮島2R"): 0, ("2026-12-10", "宮島1R"): 0, ("2026-12-10", "芦屋5R"): 0, ("2026-12-10", "唐津6R"): 0, ("2026-12-10", "多摩川2R"): 0, ("2026-12-11", "若松3R"): 2000}
y, m = a.ym.split("-")
sec = (ROOT / "notes/bets/ban-log.md").read_text().split(f"## {y}年{int(m)}月", 1)[1].split("\n### ", 1)[0]
num = lambda s: int(re.sub(r"[^\d-]", "", s) or 0)
rows, cum_b, cum_p, n_hit = [], 0, 0, 0
for line in sec.splitlines():
    c = [x.strip() for x in line.strip().strip("|").split("|")]
    if len(c) < 8 or not re.match(r"\d{4}-\d{2}-\d{2}", c[0]): continue
    if a.upto and c[0] > a.upto: continue
    refund = "返還" in c[5]
    b, p = num(c[4]), num(c[6])
    if not a.signals and (c[0], c[1]) in ACTUAL:
        nb = ACTUAL[(c[0], c[1])]
        if nb == 0: continue
        p = p * nb // b if b else p; b = nb
    cum_b += b; cum_p += p; n_hit += p > 0 and not refund
    res = re.sub(r"（.*", "", c[5])
    rows.append([c[0][5:].replace("-", "/"), c[1], c[3], res, "返還" if refund else ("的中" if p > 0 else "×"), f"{b:,}", f"{p:,}", f"{cum_p-cum_b:+,}"])
rows.append(["合計", f"{len(rows)}本", "", "", f"{n_hit}本", f"{cum_b:,}", f"{cum_p:,}", f"{cum_p-cum_b:+,}（回収{cum_p/cum_b*100:.0f}%）" if cum_b else "-"])
cols = ["日付", "場・R", "買い目", "結果", "", "購入", "払戻", "累計収支"]
fig, ax = plt.subplots(figsize=(9, 0.42 * (len(rows) + 3)), dpi=200); ax.axis("off")
ax.set_title(f"{y}年{int(m)}月の収支（1点1,000円）", fontsize=13, pad=6)
t = ax.table(cellText=rows, colLabels=cols, loc="center", cellLoc="center"); t.auto_set_font_size(False); t.set_fontsize(10); t.scale(1, 1.5)
for (r, c_), cell in t.get_celld().items():
    cell.set_edgecolor("#bbbbbb")
    if r == 0: cell.set_facecolor("#1f4e79"); cell.get_text().set_color("white")
    elif r == len(rows): cell.set_facecolor("#eef3f8")
    if r > 0 and c_ == 4 and cell.get_text().get_text() == "的中": cell.get_text().set_color("#c0392b")
    if r > 0 and c_ == 7:
        v = cell.get_text().get_text()
        cell.get_text().set_color("#c0392b" if v.startswith("+") else "#1f4e79" if v.startswith("-") else "black")
t.auto_set_column_width(list(range(len(cols))))
out = ROOT / f"notes/note/img/table-{a.ym}.png"; fig.savefig(out, bbox_inches="tight", facecolor="white"); print(out)
