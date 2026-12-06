"""note 用: ボートとモーターの効き目の比べ（数字は notes/search/2026-12-06-boat-result.md）"""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
FONT = "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"
font_manager.fontManager.addfont(FONT); plt.rcParams["font.family"] = font_manager.FontProperties(fname=FONT).get_name()
fig, ax = plt.subplots(figsize=(6, 4), dpi=200)
labels = ["モーター\n下位2割", "モーター\n上位2割", "ボート\n下位2割", "ボート\n上位2割"]
vals = [31.6, 35.6, 33.4, 33.5]
cols = ["#9fb3c8", "#1f4e79", "#e8b4a0", "#c0392b"]
b = ax.bar(labels, vals, color=cols, width=0.6)
for r, v in zip(b, vals): ax.text(r.get_x() + r.get_width()/2, v + 0.15, f"{v:.1f}%", ha="center", fontsize=11)
ax.set_ylim(28, 37.5); ax.set_ylabel("2着以内に入った割合")
ax.set_title("同じ枠・同じくらいの選手で比べると（2023年12月〜2026年11月、約93万艇）", fontsize=9.5)
ax.text(0.5, 36.6, "差 +4.0", ha="center", fontsize=12, color="#1f4e79")
ax.text(2.5, 36.6, "差 +0.1", ha="center", fontsize=12, color="#c0392b")
for s in ["top", "right"]: ax.spines[s].set_visible(False)
fig.tight_layout(); fig.savefig("notes/note/img/boat-vs-motor.png", facecolor="white"); print("ok")
