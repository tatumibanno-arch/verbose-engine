"""SG・G1 の万舟条件探し その2（notes/search/2026-12-07-manshu-g1-c-plan.md）。選手データ。

    python scripts/analysis/manshu_g1_c.py C notes/search/2026-12-07-manshu-g1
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
POST = False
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
import duckdb
ex = duckdb.connect().sql(f"""select hd, jcd, rno, lane, json_extract_string(data,'$.race_name') rn, cast(json_extract(data,'$.age') as int) age,
  json_extract_string(data,'$.branch') br, cast(json_extract(data,'$.local_win_rate') as double) lw, cast(json_extract(data,'$.national_win_rate') as double) gw,
  json_extract_string(data,'$.series_results') sr, cast(json_extract(data,'$.weight') as double) wt
  from '{ROOT}/data/parquet/entries_*.parquet' where hd between '20230101' and '20261130'""").df()
ex["hd"] = ex.hd.astype(str); ex["jcd"] = ex.jcd.astype(str).str.zfill(2); ex["rno"] = pd.to_numeric(ex.rno)
def srs(s):
    d = [int(c) for c in str(s or "") if c in "123456"]
    return (np.mean(d) if len(d) >= 3 else np.nan), (sum(x == 1 for x in d) if len(d) >= 3 else np.nan)
t = ex.sr.map(srs); ex["sm"] = t.str[0]; ex["s1"] = t.str[1]
E = ex.pivot_table(index=["hd", "jcd", "rno"], columns="lane", values=["age", "lw", "gw", "sm", "s1", "wt"], aggfunc="first")
E.columns = [f"x{a}_{l}" for a, l in E.columns]; E = E.reset_index()
E2 = ex.pivot_table(index=["hd", "jcd", "rno"], columns="lane", values=["rn", "br"], aggfunc="first"); E2.columns = [f"x{a}_{l}" for a, l in E2.columns]
E = E.merge(E2.reset_index(), on=["hd", "jcd", "rno"])
w["jcd"] = w.jcd.astype(str).str.zfill(2); w["rno"] = pd.to_numeric(w.rno)
n0 = len(w); w = w.merge(E, on=["hd", "jcd", "rno"], how="inner"); print("番組表の追加項目つき", len(w), "/", n0, flush=True)
PREF = {"01": "群馬", "02": "埼玉", "03": "東京", "04": "東京", "05": "東京", "06": "静岡", "07": "愛知", "08": "愛知", "09": "三重", "10": "福井", "11": "滋賀", "12": "大阪",
        "13": "兵庫", "14": "徳島", "15": "香川", "16": "岡山", "17": "広島", "18": "山口", "19": "山口", "20": "福岡", "21": "福岡", "22": "福岡", "23": "佐賀", "24": "長崎"}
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
    rn = np.array([str(x) for x in w.xrn_1.fillna("")], dtype=str)
    home = np.stack([w[f"xbr_{l}"].values == w.jcd.map(PREF).values for l in range(1, 7)], 1)
    LW = stk(lambda l: num(f"xlw_{l}")); SM = stk(lambda l: num(f"xsm_{l}"))
    A = {k: A[k] for k in ["①勝率1位", "①勝率4位以下", "①モーター5位以下", "万舟多い場", "イン強い場"]}
    A.update({"ドリーム戦": np.char.find(rn.astype(str), "ドリーム") >= 0, "準優勝戦": np.char.find(rn.astype(str), "準優") >= 0,
              "優勝戦": (np.char.find(rn.astype(str), "優勝") >= 0) & (np.char.find(rn.astype(str), "準優") < 0),
              "予選": np.char.startswith(rn.astype(str), "予選"),
              "選抜・特選・特賞": np.array([any(k in x for k in ["選抜", "特選", "特賞"]) for x in rn]) & ~np.char.startswith(rn.astype(str), "予選"),
              "一般戦": np.char.find(rn.astype(str), "一般") >= 0,
              "①地元": home[:, 0], "外に地元": home[:, 1:].any(1), "①当地勝率が全国より1.0低い": num("xlw_1") <= num("xgw_1") - 1.0,
              "当地勝率1位が①以外": rk_hi(LW)[:, 0] > 1, "①50歳以上": num("xage_1") >= 50, "①30歳以下": num("xage_1") <= 30,
              "①今節平均3.5以上": num("xsm_1") >= 3.5, "①今節1着なし": num("xs1_1") == 0, "①今節平均がレース4位以下": rk_lo(SM)[:, 0] >= 4,
              "外に今節平均2.0以下": (SM[:, 1:] <= 2.0).any(1), "①55kg以上": num("xwt_1") >= 55})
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
