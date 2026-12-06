"""note 用: オッズ帯ごとの回収率と、出目ごとの回収率トップ10（数字は notes/search/2026-12-06-odds-calib-raw.txt）"""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import logging; logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
FONT = "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"
font_manager.fontManager.addfont(FONT); plt.rcParams["font.family"] = font_manager.FontProperties(fname=FONT).get_name()

bands = ["〜6倍", "6〜10", "10〜20", "20〜50", "50〜100", "100〜200", "200〜500", "500〜1000", "1000倍〜"]
roi = [84.5, 77.8, 76.4, 75.6, 72.8, 69.0, 63.4, 52.9, 38.2]
fig, ax = plt.subplots(figsize=(7, 4.2), dpi=200)
cols = ["#1f4e79"] * 5 + ["#e08a6b", "#d0643f", "#c0392b", "#8e1b10"]
b = ax.bar(bands, roi, color=cols, width=0.65)
for r, v in zip(b, roi): ax.text(r.get_x() + r.get_width()/2, v + 1, f"{v:.0f}%", ha="center", fontsize=10)
ax.axhline(75, color="gray", ls="--", lw=1); ax.text(8.45, 76.5, "控除率で決まる75%", ha="right", fontsize=8.5, color="gray")
ax.set_ylim(0, 100); ax.set_ylabel("全部買ったときの回収率"); ax.set_xlabel("3連単のオッズ")
ax.set_title("3連単、オッズ帯ごとに全部買ったら（2025年3月〜2026年11月、約1,160万通り）", fontsize=9.5)
plt.xticks(fontsize=8.5)
for s in ["top", "right"]: ax.spines[s].set_visible(False)
fig.tight_layout(); fig.savefig("notes/note/img/odds-roi.png", facecolor="white")

combos = ["1-2-3", "1-3-2", "1-5-2", "1-2-6", "2-1-3", "1-5-3", "1-2-5", "3-1-4", "1-4-2", "1-3-4"]
r2 = [79.2, 79.1, 76.7, 75.5, 74.1, 73.9, 73.8, 73.6, 73.3, 72.5]
fig, ax = plt.subplots(figsize=(6, 4.4), dpi=200)
y = list(range(len(combos)))[::-1]
b = ax.barh(y, r2, color=["#c0392b"] + ["#1f4e79"] * 9, height=0.65)
for r, v in zip(b, r2): ax.text(v + 0.5, r.get_y() + r.get_height()/2, f"{v:.1f}%", va="center", fontsize=10)
ax.set_yticks(y); ax.set_yticklabels(combos, fontsize=11)
ax.set_xlim(60, 84); ax.set_xlabel("毎レース100円ずつ買い続けた回収率")
ax.set_title("回収率が高い出目トップ10（2023年12月〜2026年11月、約16.7万レース）", fontsize=9.5)
for s in ["top", "right"]: ax.spines[s].set_visible(False)
fig.tight_layout(); fig.savefig("notes/note/img/combo-top10.png", facecolor="white"); print("ok")
