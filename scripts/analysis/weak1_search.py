"""①が負けやすいのにオッズに出ていない情報探し: 総当たり（notes/search/2026-12-08-weak1-plan.md）"""
import numpy as np, pandas as pd, itertools, sys
SC = "/tmp/claude-0/-home-user-verbose-engine/968008a0-6ecf-5641-a3ff-006912b41722/scratchpad"
F = pd.read_pickle(f"{SC}/weak1.pkl").sort_values(["hd","jcd","rno"]).reset_index(drop=True)
N = len(F); ym = F.hd.str[:6].values
disc, val, last = ym <= "202412", ym >= "202501", ym >= "202512"
tw = F.tw.astype(str).str.split("-").str[0].astype(int).values
w2 = F.w2.fillna("0-0").str.split("-", expand=True).astype(int).values
w3 = F.w3.str.split("-", expand=True).astype(int).values
S = {"S1単勝②〜⑥(5点)": (5, np.where(tw != 1, F.tp.values, 0)),
     "S2 2連単①なし(20点)": (20, np.where((w2 != 1).all(1), F.p2.fillna(0).values, 0)),
     "S3 3連単①なし(60点)": (60, np.where((w3 != 1).all(1), F.p3.values, 0))}
REF = np.where(tw == 1, F.tp.values, 0)  # 単勝①
feats = [c for c in F.columns if c.startswith(("①","他","②","③"))]
X = F[feats].values.astype(float)
def qs(col):
    v = X[disc, col]; v = v[~np.isnan(v)]
    return {f"下位{q}%": ("le", np.quantile(v, q/100)) for q in (10,20,30,40)} | {f"上位{q}%": ("ge", np.quantile(v, 1-q/100)) for q in (10,20,30,40)}
TH = {f: qs(i) for i, f in enumerate(feats)}
def mask(Xp, f, t):
    i = feats.index(f); op, v = TH[f][t]; x = Xp[:, i]
    return (x <= v) if op == "le" else (x >= v)
def months(m, pay, k):
    d = pd.DataFrame({"ym": ym[m], "p": pay[m]}).groupby("ym").p.agg(["sum","count"])
    return int((d["sum"] > d["count"]*k*100).sum()), len(d)
def ev(m, detail=False):
    out = {}
    for sn, (k, pay) in S.items():
        r = []
        for pm in (disc, val, last):
            mm = m & pm; n = mm.sum(); r += [n, pay[mm].sum()/(n*k*100) if n else 0]
        if detail:
            mv = m & val; pv = np.sort(pay[mv])[::-1]; nv = mv.sum()
            r += [pv[3:].sum()/(nv*k*100) if nv else 0, *months(mv, pay, k)]
        out[sn] = r
    return out
def run(Xp, tag):
    rows = []
    for f in feats:
        for t in TH[f]:
            m = mask(Xp, f, t)
            for sn, r in ev(m).items(): rows.append((tag, "1つ", f"{f} {t}", sn, *r))
    one = pd.DataFrame(rows, columns=["tag","kind","cond","bet","nd","rd","nv","rv","nl","rl"])
    # 探す期間で良かった上位10情報（S1の最大で）
    top = one[(one.nd>=200)&(one.bet.str.startswith("S1"))].assign(f=lambda d: d.cond.str.rsplit(" ",n=1).str[0]).sort_values("rd", ascending=False).drop_duplicates("f").head(10)
    best = dict(zip(top.f, top.cond.str.rsplit(" ",n=1).str[1].str[:2]))
    rows2 = []
    for a, b in itertools.combinations(best, 2):
        ta = [t for t in TH[a] if t.startswith(best[a]) and t[2:4] in ("10","20","30")]
        tb = [t for t in TH[b] if t.startswith(best[b]) and t[2:4] in ("10","20","30")]
        for x, y in itertools.product(ta, tb):
            m = mask(Xp, a, x) & mask(Xp, b, y)
            for sn, r in ev(m).items(): rows2.append((tag, "2つ", f"{a} {x} & {b} {y}", sn, *r))
    return pd.concat([one, pd.DataFrame(rows2, columns=one.columns)])
real = run(X, "本物")
rng = np.random.default_rng(7); shuf = pd.concat([run(X[rng.permutation(N)], f"シャッフル{s}") for s in range(3)])
allr = pd.concat([real, shuf]); allr = allr[(allr.nd>=50)&(allr.nv>=50)]
allr["合格"] = (allr.rd>1)&(allr.rv>1)&(allr.rl>1)
print(f"試した条件: 1つ {len(feats)}情報×8しきい値, 2つ組 上位10情報の45組×3×3 → 各3つのものさし")
print("本物の件数", (allr.tag=="本物").sum(), "合格", allr[allr.tag=="本物"].合格.sum())
for s in range(3): t = allr.tag==f"シャッフル{s}"; print(f"シャッフル{s} 件数", t.sum(), "合格", allr[t].合格.sum())
# 基準
base = ev(np.ones(N, bool), True)
print("\n全レース基準:"); [print(" ", k, [round(x,2) if isinstance(x,float) else x for x in v]) for k, v in base.items()]
print("  単勝①", round(REF[disc].sum()/(disc.sum()*100),3), round(REF[val].sum()/(val.sum()*100),3))
R = allr[allr.tag=="本物"]
print("\n■ 1つの情報: 確かめる期間 S1 回収率 上位20（探す期間も1.0近く以上）")
print(R[(R.kind=="1つ")&R.bet.str.startswith("S1")].sort_values("rv",ascending=False).head(20)[["cond","nd","rd","nv","rv","nl","rl"]].round(3).to_string(index=False))
print("\n■ 1つの情報: S2・S3 確かめる期間 上位10")
print(R[(R.kind=="1つ")&~R.bet.str.startswith("S1")].sort_values("rv",ascending=False).head(10)[["cond","bet","nd","rd","nv","rv","nl","rl"]].round(3).to_string(index=False))
print("\n■ 合格（探す・確かめる・直近12 すべて1.0超）")
P = R[R.合格].sort_values("rv", ascending=False)
for _, r in P.head(25).iterrows():
    # 詳細
    parts = r.cond.split(" & "); m = np.ones(N, bool)
    for p in parts: f, t = p.rsplit(" ", 1); m &= mask(X, f, t)
    d = ev(m, True)[r.bet]
    print(f"{r.cond} | {r.bet} | 探す{r.nd}R {r.rd:.2f} 確かめる{r.nv}R {r.rv:.2f}（3抜{d[6]:.2f} 勝{d[7]}/{d[8]}）直近12 {r.nl}R {r.rl:.2f}")
allr.to_pickle(f"{SC}/weak1_res.pkl")
