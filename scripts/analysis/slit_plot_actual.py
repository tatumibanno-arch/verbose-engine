"""スリット図（実際の回数版）。同じレースの隣同士のスタート差（直近1年・全場）から、内から順に艇の位置を積み上げる。
隣の差 = 外の艇がそのコースで内隣と付けた差の平均 + 内の艇がそのコースで外隣に付けられた差の平均 − 全国のそのコースの平均（各5走分だけ全国に寄せる）。
のぞき見込み = 0.05秒以上前に出た回数（slit_actual.py と同じ）。時速80km・1艇身3m。
"""
import sqlite3, json, numpy as np, pandas as pd, matplotlib, sys
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from pathlib import Path
fm.fontManager.addfont("/usr/share/fonts/opentype/ipafont-gothic/ipag.ttf"); plt.rcParams["font.family"] = "IPAGothic"
ROOT = Path(__file__).resolve().parents[2]; db = sqlite3.connect(ROOT / "data/boatrace.db"); OUT = sys.argv[1]
ADJ = pd.read_csv(sys.argv[2]).set_index("racer_no").adj_sec if len(sys.argv) > 2 else None  # slit_form.py の補正（秒）
r = pd.read_sql("select hd,jcd,rno,data from results where hd between '20251210' and '20261209'", db)
d = r.data.map(json.loads)
for k, c in [("racer_number", "racer"), ("entrance_position", "course"), ("st_timing", "st")]: r[c] = pd.to_numeric(d.map(lambda x: x.get(k)), errors="coerce")
r.loc[(r.st < -0.1) | (r.st > 1), "st"] = np.nan; r = r.drop(columns="data").dropna(subset=["course", "st"])
k = ["hd", "jcd", "rno"]
p = r.merge(r.assign(course=r.course + 1).rename(columns={"st": "st_in", "racer": "r_in"})[k + ["course", "st_in", "r_in"]], on=k + ["course"])
p["diff"] = p.st - p.st_in; p["noz"] = p["diff"] <= -0.05
base = p.groupby("course").agg(md=("diff", "mean"), bn=("noz", "mean"))
def logit(x): x = min(max(x, 1e-3), 1 - 1e-3); return np.log(x / (1 - x))
inv = lambda z: 1 / (1 + np.exp(-z))
ent = pd.read_sql("select rno,lane,racer_name,racer_no from entries where hd='20261210' and cast(jcd as int)=7 and rno between 9 and 11 order by rno,lane", db)
ent["racer_no"] = ent.racer_no.astype(int)
ROWS = []
COL = {1: ("#ffffff", "#000"), 2: ("#222222", "#fff"), 3: ("#e60012", "#fff"), 4: ("#0068b7", "#fff"), 5: ("#f5d300", "#000"), 6: ("#009944", "#fff")}
for R, g in ent.groupby("rno"):
    g = g.sort_values("lane").reset_index(drop=True); pos = [0.0]; noz = [None]
    for i in range(1, 6):
        A, B = g.iloc[i - 1], g.iloc[i]; c = B.lane
        b = p[(p.racer == B.racer_no) & (p.course == c)]; a = p[(p.r_in == A.racer_no) & (p.course == c)]
        dl = 0.0 if ADJ is None else float(ADJ.get(B.racer_no, 0) - ADJ.get(A.racer_no, 0))
        b = b.assign(diff=b["diff"] + dl, noz=(b["diff"] + dl) <= -0.05); a = a.assign(diff=a["diff"] + dl, noz=(a["diff"] + dl) <= -0.05)
        m0 = base.loc[c, "md"]; mb = (b["diff"].sum() + 5 * m0) / (len(b) + 5); ma = (a["diff"].sum() + 5 * m0) / (len(a) + 5)
        diff = mb + ma - m0 - dl  # 秒（+は外が遅れ。補正は b・a 両方に入れたので1回分戻す）
        pos.append(pos[-1] - diff * 22.2 / 3)
        bn = base.loc[c, "bn"]; rb = (b.noz.sum() + 5 * bn) / (len(b) + 5); ra = (a.noz.sum() + 5 * bn) / (len(a) + 5)
        noz.append(inv(logit(rb) + logit(ra) - logit(bn)))
    pos = np.array(pos); pos = pos - pos.min()
    fig, ax = plt.subplots(figsize=(9, 5.4), dpi=150); lead = pos.max()
    ax.axvline(lead + 0.35, color="#c00", lw=2, ls="--"); ax.text(lead + 0.38, 0.35, "スリット", color="#c00", fontsize=10)
    for i, x in g.iterrows():
        y = x.lane; fc, tc = COL[int(y)]; xx = pos[i]
        poly = [(xx - 1.0, y - 0.28), (xx + 0.05, y - 0.28), (xx + 0.35, y), (xx + 0.05, y + 0.28), (xx - 1.0, y + 0.28)]
        ax.add_patch(plt.Polygon(poly, fc=fc, ec="#333", lw=1))
        ax.text(xx - 0.45, y, str(int(y)), ha="center", va="center", color=tc, fontsize=13)
        ax.text(-1.55, y, x.racer_name, ha="right", va="center", fontsize=11)
        lab = f"最後方から {pos[i]:.2f}艇身"
        if noz[i] is not None: lab += f"　内をのぞく見込み {noz[i]:.0%}"
        ax.text(lead + 1.2, y, lab, va="center", fontsize=9.5)
    ax.set_xlim(-4.2, lead + 6.2); ax.set_ylim(6.7, 0.2); ax.axis("off")
    ax.set_title(f"蒲郡 準優 {R}R 想定スリット（隣同士の実際のスタート差＋今節の調子・F持ち）" if ADJ is not None else f"蒲郡 準優 {R}R 想定スリット（隣同士の実際のスタート差から）", fontsize=12)
    fig.text(0.01, 0.01, "直近1年・全場で同じレースの隣の艇と付けた（付けられた）スタート差の平均を内から積み上げ、今節の調子×0.15・直近90日×0.25・F持ち+0.013秒（過去62万走の回帰）で補正。のぞき＝内の艇より0.05秒以上前。時速80km・1艇身3m。", fontsize=7.5, color="#555")
    fig.savefig(f"{OUT}-{R}R.png", bbox_inches="tight"); plt.close(fig)
    for i, x in g.iterrows(): ROWS.append(dict(race=int(R), lane=int(x.lane), racer=x.racer_name, racer_no=int(x.racer_no), pos_boatlen=round(pos[i], 3), pos_m=round(pos[i]*3, 2), nozoki_prob=None if noz[i] is None else round(float(noz[i]), 3)))
    print(R, [f"{n} {q:.2f}" for n, q in zip(g.racer_name, pos)], [None if z is None else round(z, 2) for z in noz])

pd.DataFrame(ROWS).to_csv(f"{OUT}-actual.csv", index=False)
