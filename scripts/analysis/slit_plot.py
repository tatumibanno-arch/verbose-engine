"""スリット図（notes/search/2026-12-09-slit-plan.md）。slit_build.py の CSV から各レースの想定スリットを描く。
想定ST = 0.4×明日のコースの1年平均 + 0.3×直近90日 + 0.3×今節（F持ちは90日の代わりにF後の平均）。
距離 = (最も遅い艇の想定ST − 自分) × 22.2m/秒（時速80km）、1艇身 = 3m。
"""
import sys, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
fm.fontManager.addfont("/usr/share/fonts/opentype/ipafont-gothic/ipag.ttf"); plt.rcParams["font.family"] = "IPAGothic"
T = pd.read_csv(sys.argv[1]); OUT = sys.argv[2]
COL = {1: ("#ffffff", "#000"), 2: ("#222222", "#fff"), 3: ("#e60012", "#fff"), 4: ("#0068b7", "#fff"), 5: ("#f5d300", "#000"), 6: ("#009944", "#fff")}
def est(x):
    s90 = x.F後ST if (isinstance(x.最終F, str) or not pd.isna(x.最終F)) and str(x.最終F) >= "20261101" else x.ST90
    return 0.4 * x.コースST + 0.3 * s90 + 0.3 * x.今節ST
T["想定"] = T.apply(est, axis=1)
def nobi(x):
    v = np.nanmean([x.今節直線, x.機直線, x.直線順位]); return "◎" if v <= 2.7 else "○" if v <= 3.2 else "△"
T["伸び"] = T.apply(nobi, axis=1)
rep = []
for R, g in T.groupby("R"):
    g = g.sort_values("枠"); slow = g.想定.max()
    g["m"] = (slow - g.想定) * 22.2; g["艇身"] = g.m / 3
    fig, ax = plt.subplots(figsize=(9, 5.2), dpi=150)
    lead = g.艇身.max()
    ax.axvline(lead + 0.35, color="#c00", lw=2, ls="--"); ax.text(lead + 0.38, 0.35, "スリット", color="#c00", fontsize=10)
    for _, x in g.iterrows():
        y = x.枠; fc, tc = COL[int(y)]; xx = x.艇身
        poly = [(xx - 1.0, y - 0.28), (xx + 0.05, y - 0.28), (xx + 0.35, y), (xx + 0.05, y + 0.28), (xx - 1.0, y + 0.28)]
        ax.add_patch(plt.Polygon(poly, fc=fc, ec="#333", lw=1))
        ax.text(xx - 0.45, y, str(int(y)), ha="center", va="center", color=tc, fontsize=13, fontweight="bold")
        ax.text(-1.55, y, f"{x.選手}", ha="right", va="center", fontsize=11)
        ax.text(lead + 1.2, y, f"想定ST {x.想定:.3f}  差 {x.艇身:.2f}艇身  伸び{x.伸び}", va="center", fontsize=9.5)
        rep.append((R, int(y), x.選手, round(x.想定, 3), round(x.艇身, 2), x.伸び, x.のぞき率, x.へこみ率))
    ax.set_xlim(-4.2, lead + 5.6); ax.set_ylim(6.7, 0.2); ax.axis("off")
    ax.set_title(f"蒲郡 準優 {R}R 想定スリット（同じ時速80kmで換算、1艇身=3m）", fontsize=12)
    fig.text(0.01, 0.01, "想定ST＝明日のコースの1年平均・直近90日・今節の重み付き平均（F持ちはF後）。伸びは直線の順位（選手・今節・モーター）の目安。", fontsize=7.5, color="#555")
    fig.savefig(f"{OUT}-{R}R.png", bbox_inches="tight"); plt.close(fig)
for x in rep: print(x)
