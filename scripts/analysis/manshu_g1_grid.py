"""SG・G1 の万舟条件探し（notes/search/2026-12-07-manshu-g1-plan.md）。

    python scripts/analysis/manshu_g1_grid.py A|B notes/search/2026-12-07-manshu-g1
"""
import sys
from itertools import combinations
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "scripts/analysis")); sys.path.insert(0, str(ROOT / "scripts"))
from fixed_ticket import build as fbuild   # noqa: E402
from common import VENUES   # noqa: E402

PART, OUT = sys.argv[1], sys.argv[2] + "-" + sys.argv[1]
POST = PART == "B"
if POST:
    CH = [("20250601", "20250930"), ("20251001", "20260131"), ("20260201", "20260531"), ("20260601", "20261130")]; SPLIT, NMIN = "20260301", 80
else:
    CH = [(f"{y}{a}", f"{y}{b}") for y in range(2023, 2027) for a, b in [("0101", "0430"), ("0501", "0831"), ("0901", "1231")]]
    CH[-1] = ("20260901", "20261130"); SPLIT, NMIN = "20250101", 100
w = pd.concat([fbuild(f, t, POST) for f, t in CH], ignore_index=True)
w = w[np.all([pd.to_numeric(w[f"nw_{l}"], errors="coerce").notna() for l in range(1, 7)], axis=0)].reset_index(drop=True)
w["hd"] = w.hd.astype(str)
G = np.stack([w[f"grade_{l}"].values for l in range(1, 7)], 1)
w["a1"] = (G == "A1").mean(1)
# 開催の何日目（同じ場の連続した日）。SG・G1 判定前の全レースで作る
d = w.groupby(["jcd", "hd"]).a1.mean().reset_index()
d["dt"] = pd.to_datetime(d.hd); d = d.sort_values(["jcd", "dt"])
d["new"] = d.groupby("jcd").dt.diff().dt.days.ne(1); d["meet"] = d.new.cumsum()
d["first"] = d.new; d["last"] = d.groupby("meet").dt.transform("max").eq(d.dt)
d["sg"] = d.a1 >= .7
w = w.merge(d[["jcd", "hd", "first", "last", "sg"]], on=["jcd", "hd"])
w = w[w.sg].reset_index(drop=True)
if POST:
    from grid100k_d import bi
    b = bi()
    key = pd.DataFrame({"hd": w.hd, "jcd": w.jcd.astype(str).str.lstrip("0"), "rno": w.rno.astype(str).str.lstrip("0")})
    P = {l: key.assign(lane=str(l)).merge(b, on=["hd", "jcd", "rno", "lane"], how="left") for l in range(1, 7)}

num = lambda c_: pd.to_numeric(w[c_], errors="coerce").values
rk_hi = lambda M: pd.DataFrame(-M).rank(axis=1, method="min").values
rk_lo = lambda M: pd.DataFrame(M).rank(axis=1, method="min").values
stk = lambda f_: np.stack([f_(l) for l in range(1, 7)], 1)
pay = num("p_sanrensho"); man = pay >= 10000
head1 = w.cb_sanrensho.astype(str).str[0].values == "1"
disc = (w.hd < SPLIT).values; mon = w.hd.str[:6].values
print(f"{PART}: SG・G1 レース", len(w), "発見", disc.sum(), "検証", (~disc).sum(), "万舟率 発見 %.3f 検証 %.3f" % (man[disc].mean(), man[~disc].mean()), flush=True)
G = np.stack([w[f"grade_{l}"].values for l in range(1, 7)], 1); NW = stk(lambda l: num(f"nw_{l}")); MO = stk(lambda l: num(f"mo_{l}"))
cw1 = np.where(num("n1_1") >= 5, num("w1_1"), np.nan); ct1 = np.where(num("n1_1") >= 5, num("t1_1"), np.nan)
rno = pd.to_numeric(w.rno).values
HI = ["02", "17", "22", "04", "01", "14"]; LO = ["07", "24", "23", "22x", "08", "09"]
HI = [k for k, v in VENUES.items() if v in ["戸田", "宮島", "三国", "平和島", "桐生", "鳴門"]]
LO = [k for k, v in VENUES.items() if v in ["蒲郡", "大村", "唐津", "福岡", "常滑", "津"]]
jc = w.jcd.astype(str).str.zfill(2).values
with np.errstate(invalid="ignore"):
    A = {
        "①A1以外": G[:, 0] != "A1", "①勝率1位": rk_hi(NW)[:, 0] == 1, "①勝率4位以下": rk_hi(NW)[:, 0] >= 4,
        "①1コース1着率50%未満": cw1 < .5, "①1コース1着率70%以上": cw1 >= .7, "①1コース3連対率70%未満": ct1 < .7,
        "①1コースST0.17以上": num("s1_1") >= .17, "④4コースST0.14以下": num("s4_4") <= .14,
        "①モーター1位": rk_hi(MO)[:, 0] == 1, "①モーター5位以下": rk_hi(MO)[:, 0] >= 5,
        "勝率差1.0以下": (NW.max(1) - NW.min(1)) <= 1.0, "A1以外2人以上": (G != "A1").sum(1) >= 2,
        "外に①より勝率上": NW[:, 1:].max(1) > NW[:, 0], "初日": w["first"].values, "最終日": w["last"].values,
        "優勝戦": w["last"].values & (rno == 12), "1〜4R": rno <= 4, "9〜12R": rno >= 9,
        "万舟多い場": np.isin(jc, HI), "イン強い場": np.isin(jc, LO),
    }
    if POST:
        EX = stk(lambda l: num(f"r_ex_{l}")); LAP = stk(lambda l: num(f"r_lap_{l}"))
        WT = np.stack([P[l].wt.values.astype(float) for l in range(1, 7)], 1); ST = np.stack([P[l].st.values.astype(float) for l in range(1, 7)], 1)
        SC = np.stack([P[l].sc.values.astype(float) for l in range(1, 7)], 1); ws = P[1].ws.values.astype(float)
        A.update({"①展示4位以下": EX[:, 0] >= 4, "①展示1位": EX[:, 0] == 1, "①一周4位以下": LAP[:, 0] >= 4,
                  "①スタート展示5位以下": rk_lo(ST)[:, 0] >= 5, "進入変化あり": ((SC != np.arange(1, 7)) & ~np.isnan(SC)).any(1),
                  "④〜⑥が展示1位": (EX[:, 3:] == 1).any(1), "④〜⑥が一周1位": (LAP[:, 3:] == 1).any(1),
                  "風5m以上": ws >= 5, "風7m以上": ws >= 7, "波5cm以上": P[1].wv.values.astype(float) >= 5,
                  "雨": P[1].wx.eq("雨").values, "①が最重量": rk_hi(WT)[:, 0] == 1, "①チルト+0.5以上": P[1].tilt.values >= .5})
names = list(A); M = np.stack([np.asarray(A[k], bool) for k in names], 1); K = len(names)
combos = [(i,) for i in range(K)] + list(combinations(range(K), 2)) + list(combinations(range(K), 3))
print("部品", K, "組み合わせ", len(combos), flush=True)

def run(y):
    Md, Mv = M[disc], M[~disc]; yd, yv = y[disc], y[~disc]
    o = np.array([(m1.sum(), yd[m1].sum(), m2.sum(), yv[m2].sum()) for c in combos
                  for m1, m2 in [(Md[:, c].all(1), Mv[:, c].all(1))]], float)
    rd = o[:, 1] / np.maximum(o[:, 0], 1); rv = o[:, 3] / np.maximum(o[:, 2], 1)
    return o, rd, rv, (rd >= .28) & (rv >= .28) & (o[:, 2] >= NMIN)
o, rd, rv, ok = run(man)
print("本物: 合格", int(ok.sum()), flush=True)
nul = []
for s in range(20):
    rng = np.random.default_rng(s); y = man.copy()
    for m in np.unique(mon):
        ix = np.where(mon == m)[0]; y[ix] = y[rng.permutation(ix)]
    nul.append(int(run(y)[3].sum()))
print("シャッフル20回 合格:", nul, "最小", min(nul), "中央", int(np.median(nul)), "最大", max(nul), flush=True)
roi = lambda m: (pay[m] * ~head1[m]).sum() / max(m.sum() * 10000, 1)
rows = []
for i in np.argsort(-rv):
    if o[i, 2] < NMIN or len(rows) >= 40: continue
    mv = M[:, combos[i]].all(1) & ~disc
    rows.append((" & ".join(names[j] for j in combos[i]), int(o[i, 0]), rd[i], int(o[i, 2]), rv[i], roi(mv), bool(ok[i])))
R = pd.DataFrame(rows, columns=["条件", "n_発見", "万舟率_発見", "n_検証", "万舟率_検証", "①以外頭100点回収_検証", "合格"])
pd.set_option("display.width", 250); print(R.round(3).head(25).to_string(), flush=True); R.round(3).to_csv(OUT + "-cond.csv", index=False)
S = pd.DataFrame([(k, int(A[k][disc].sum()), man[disc & A[k]].mean(), int(A[k][~disc].sum()), man[~disc & A[k]].mean()) for k in names],
                 columns=["部品", "n_発見", "率_発見", "n_検証", "率_検証"])
print(S.round(3).to_string()); S.round(3).to_csv(OUT + "-single.csv", index=False)
X = np.column_stack([np.ones(len(w)), M.astype(float)]); Xd, yd = X[disc], man[disc].astype(float); bb = np.zeros(X.shape[1])
for _ in range(30):
    mu = 1 / (1 + np.exp(-Xd @ bb)); H = Xd.T @ (Xd * (mu * (1 - mu))[:, None]) + 1e-2 * np.eye(len(bb)); bb += np.linalg.solve(H, Xd.T @ (yd - mu))
pv = 1 / (1 + np.exp(-X[~disc] @ bb)); q = pd.qcut(pv, 5, labels=False)
T = pd.DataFrame({"段階": q + 1, "予測": pv, "万舟": man[~disc]}).groupby("段階").agg(レース=("万舟", "size"), 予測=("予測", "mean"), 実際=("万舟", "mean"))
print(T.round(3).to_string()); T.round(3).to_csv(OUT + "-alarm.csv")
