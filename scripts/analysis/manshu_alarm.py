"""万舟が出やすい条件・アラーム探し（notes/search/2026-12-07-manshu-plan.md）。

    python scripts/analysis/manshu_alarm.py notes/search/2026-12-07-manshu
"""
import sys
from itertools import combinations
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "scripts/analysis")); sys.path.insert(0, str(ROOT / "scripts"))
from fixed_ticket import build as fbuild   # noqa: E402
from grid100k_d import bi   # noqa: E402
from common import VENUES   # noqa: E402

OUT = sys.argv[1] if len(sys.argv) > 1 else "/tmp/manshu"
CH = [("20250601", "20250930"), ("20251001", "20260131"), ("20260201", "20260531"), ("20260601", "20261130")]
w = pd.concat([fbuild(f, t, True) for f, t in CH], ignore_index=True)
w = w[np.all([pd.to_numeric(w[f"nw_{l}"], errors="coerce").notna() for l in range(1, 7)], axis=0)].reset_index(drop=True)
b = bi()
key = pd.DataFrame({"hd": w.hd.astype(str), "jcd": w.jcd.astype(str).str.lstrip("0"), "rno": w.rno.astype(str).str.lstrip("0")})
P = {l: key.assign(lane=str(l)).merge(b, on=["hd", "jcd", "rno", "lane"], how="left") for l in range(1, 7)}
num = lambda c_: pd.to_numeric(w[c_], errors="coerce").values
stk = lambda f_: np.stack([f_(l) for l in range(1, 7)], 1)
rk_hi = lambda M: pd.DataFrame(-M).rank(axis=1, method="min").values
rk_lo = lambda M: pd.DataFrame(M).rank(axis=1, method="min").values

pay = num("p_sanrensho"); man = pay >= 10000
head1 = w.cb_sanrensho.astype(str).str[0].values == "1"
disc = (w.hd.astype(str) < "20260301").values
mon = w.hd.astype(str).str[:6].values
print("レース", len(w), "発見", disc.sum(), "検証", (~disc).sum(), "万舟率 発見 %.3f 検証 %.3f" % (man[disc].mean(), man[~disc].mean()), flush=True)

G = stk(lambda l: w[f"grade_{l}"].values); NW = stk(lambda l: num(f"nw_{l}")); MO = stk(lambda l: num(f"mo_{l}"))
a1share = pd.Series((G == "A1").mean(1)).groupby([w.hd.values, w.jcd.values]).transform("mean").values
vr = pd.Series(man[disc]).groupby(w.jcd.values[disc]).mean().sort_values()
hi_v, lo_v = list(vr.index[-6:]), list(vr.index[:6])
EX = stk(lambda l: num(f"r_ex_{l}")); LAP = stk(lambda l: num(f"r_lap_{l}"))
WT = np.stack([P[l].wt.values.astype(float) for l in range(1, 7)], 1); ST = np.stack([P[l].st.values.astype(float) for l in range(1, 7)], 1)
SC = np.stack([P[l].sc.values.astype(float) for l in range(1, 7)], 1)
ws = P[1].ws.values.astype(float); wv = P[1].wv.values.astype(float)
cw1 = np.where(num("n1_1") >= 5, num("w1_1"), np.nan)
rno = pd.to_numeric(w.rno).values
with np.errstate(invalid="ignore"):
    A = {
        "①A1": G[:, 0] == "A1", "①B級": np.isin(G[:, 0], ["B1", "B2"]), "①勝率4位以下": rk_hi(NW)[:, 0] >= 4,
        "①1コース1着率40%未満": cw1 < .40, "①1コース1着率60%以上": cw1 >= .60, "①モーター5位以下": rk_hi(MO)[:, 0] >= 5,
        "外にA1が2人以上": (G[:, 1:] == "A1").sum(1) >= 2, "外にA1が0人": (G[:, 1:] == "A1").sum(1) == 0,
        "B級4人以上": np.isin(G, ["B1", "B2"]).sum(1) >= 4, "勝率差1.5以下": (NW.max(1) - NW.min(1)) <= 1.5,
        "外に①より勝率上": (NW[:, 1:].max(1) > NW[:, 0]), "1〜4R": rno <= 4, "9〜12R": rno >= 9, "SG・G1": a1share >= .7,
        "万舟多い場": np.isin(w.jcd.values, hi_v), "イン強い場": np.isin(w.jcd.values, lo_v),
        "①展示4位以下": EX[:, 0] >= 4, "①展示1位": EX[:, 0] == 1, "①一周4位以下": LAP[:, 0] >= 4,
        "①スタート展示5位以下": rk_lo(ST)[:, 0] >= 5, "①が1コース以外": (SC[:, 0] != 1) & ~np.isnan(SC[:, 0]),
        "進入変化あり": ((SC != np.arange(1, 7)) & ~np.isnan(SC)).any(1), "④〜⑥が展示1位": (EX[:, 3:] == 1).any(1),
        "④〜⑥が一周1位": (LAP[:, 3:] == 1).any(1), "風5m以上": ws >= 5, "風7m以上": ws >= 7, "波5cm以上": wv >= 5,
        "雨": P[1].wx.eq("雨").values, "①が最重量": rk_hi(WT)[:, 0] == 1, "①チルト+0.5以上": P[1].tilt.values >= .5,
        "①部品交換": P[1].parts.fillna(False).values.astype(bool),
    }
names = list(A); M = np.stack([A[k] for k in names], 1).astype(bool); K = len(names)
print("部品", K, "（計画は33と書いたが、実際に並べたのは", K, "個）", flush=True)
print("場 多い:", [VENUES[j] for j in hi_v], "少ない:", [VENUES[j] for j in lo_v])

combos = [(i,) for i in range(K)] + list(combinations(range(K), 2)) + list(combinations(range(K), 3))
def run(y):
    Md, Mv = M[disc], M[~disc]; yd, yv = y[disc].astype(np.float32), y[~disc].astype(np.float32)
    out = []
    for cset in combos:
        md = Md[:, cset].all(1); mv = Mv[:, cset].all(1)
        out.append((md.sum(), yd[md].sum(), mv.sum(), yv[mv].sum()))
    o = np.array(out, float)
    rd = o[:, 1] / np.maximum(o[:, 0], 1); rv = o[:, 3] / np.maximum(o[:, 2], 1)
    ok = (rd >= .25) & (rv >= .25) & (o[:, 2] >= 200)
    return o, rd, rv, ok
o, rd, rv, ok = run(man)
print("組み合わせ", len(combos), "合格", int(ok.sum()), flush=True)
for s in range(5):
    rng = np.random.default_rng(s); y = man.copy()
    for m in np.unique(mon):
        ix = np.where(mon == m)[0]; y[ix] = y[rng.permutation(ix)]
    print(f"シャッフル{s}: 合格", int(run(y)[3].sum()), flush=True)

nm = lambda c: " & ".join(names[i] for i in c)
def roi(mask):
    return (pay[mask] * ~head1[mask]).sum() / max(mask.sum() * 10000, 1)
rows = []
for i in np.where(ok | ((o[:, 2] >= 200) & (rv >= .22)))[0]:
    mv = M[:, combos[i]].all(1) & ~disc
    rows.append((nm(combos[i]), len(combos[i]), int(o[i, 0]), rd[i], int(o[i, 2]), rv[i], roi(mv), bool(ok[i])))
R = pd.DataFrame(rows, columns=["条件", "個数", "n_発見", "万舟率_発見", "n_検証", "万舟率_検証", "①以外頭100点の回収_検証", "合格"]).sort_values("万舟率_検証", ascending=False)
R.round(3).to_csv(OUT + "-cond.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 100)
print(R.round(3).head(40).to_string(), flush=True)

# 単独部品の万舟率
S = pd.DataFrame([(k, int(A[k][disc].sum()), man[disc & A[k]].mean(), int(A[k][~disc].sum()), man[~disc & A[k]].mean()) for k in names],
                 columns=["部品", "n_発見", "率_発見", "n_検証", "率_検証"])
print(S.round(3).to_string(), flush=True); S.round(3).to_csv(OUT + "-single.csv", index=False)

# ロジスティック回帰 → 検証で10段階
X = np.column_stack([np.ones(len(w)), M.astype(float)])
Xd, yd = X[disc], man[disc].astype(float); bb = np.zeros(X.shape[1])
for _ in range(30):
    mu = 1 / (1 + np.exp(-Xd @ bb)); Wt = mu * (1 - mu)
    H = Xd.T @ (Xd * Wt[:, None]) + 1e-3 * np.eye(len(bb)); bb = bb + np.linalg.solve(H, Xd.T @ (yd - mu))
pv = 1 / (1 + np.exp(-X[~disc] @ bb)); yv = man[~disc]
q = pd.qcut(pv, 10, labels=False)
D = pd.DataFrame({"段階": q + 1, "予測": pv, "万舟": yv, "pay": pay[~disc], "h1": head1[~disc]})
T = D.groupby("段階").agg(レース=("万舟", "size"), 予測の平均=("予測", "mean"), 実際の万舟率=("万舟", "mean"),
                        回収=("pay", lambda s: (s * ~D.loc[s.index, "h1"]).sum() / (len(s) * 10000)))
print(T.round(3).to_string()); T.round(3).to_csv(OUT + "-decile.csv")
top = pv >= np.quantile(pv, .98); print("上位2%: レース", top.sum(), "万舟率 %.3f 回収 %.3f" % (yv[top].mean(), (pay[~disc][top] * ~head1[~disc][top]).sum() / (top.sum() * 10000)))
coef = pd.Series(bb[1:], index=names).sort_values(); print(coef.round(2).to_string()); coef.round(3).to_csv(OUT + "-coef.csv")
