"""攻める艇×守る艇×スタート差の総当たり（notes/search/2026-12-09-attack-plan.md）"""
import numpy as np, pandas as pd, pickle, sys
SC = "/tmp/claude-0/-home-user-verbose-engine/968008a0-6ecf-5641-a3ff-006912b41722/scratchpad"
pay, A = pickle.load(open(f"{SC}/attack.pkl", "rb")); N = len(pay)
ym = pay.hd.str[:6].values; disc, val, last = ym <= "202412", ym >= "202501", ym >= "202512"
tw = pay.tw.astype(str).str.split("-").str[0].astype(int).values
s2 = pay.w2.fillna("0-0").str.split("-", expand=True).astype(int).values; A2, B2 = s2[:,0], s2[:,1]
s3 = pay.w3.str.split("-", expand=True).astype(int).values; A3, B3, C3 = s3[:,0], s3[:,1], s3[:,2]
tp, p2, p3 = pay.tp.values, pay.p2.fillna(0).values, pay.p3.values
n = A["n"]
with np.errstate(all="ignore"):
    R = lambda x: np.where(n > 0, x / np.maximum(n, 1), 0)
    W = {"まくり": R(A["wm"]), "差し": R(A["ws"]), "まくり差し": R(A["wms"]), "まくり系": R(A["wm"] + A["wms"])}
    Bt = {"まくり": R(A["bm"]), "差し": R(A["bs"]), "まくり差し": R(A["bms"]), "まくり系": R(A["bm"] + A["bms"])}
ast = A["ast"]
def bets(L):
    X = L + 1; h3 = A3 == L; h2 = A2 == L
    return {"単勝L": (1, np.where(tw == L, tp, 0)), "2連単 L-1": (1, np.where(h2 & (B2 == 1), p2, 0)),
            "2連単 L-X": (1, np.where(h2 & (B2 == X), p2, 0)), "2連単 L-全": (5, np.where(h2, p2, 0)),
            "L-1-全": (4, np.where(h3 & (B3 == 1), p3, 0)), "L-X-全": (4, np.where(h3 & (B3 == X), p3, 0)),
            "L-全-全": (20, np.where(h3, p3, 0)), "L-1-X": (1, np.where(h3 & (B3 == 1) & (C3 == X), p3, 0)),
            "L-X-1": (1, np.where(h3 & (B3 == X) & (C3 == 1), p3, 0))}
BETS = {L: bets(L) for L in range(2, 6)}
TA = [.10, .15, .20, .25]; TD = [.10, .15, .20, .25]; TS = [None, 0, -.01, -.02]
def run(perm):
    out = []
    for L in range(2, 6):
        I = L - 1
        nL, nI, n1 = n[:, L], n[:, I], n[:, 1]; dst = ast[:, L] - ast[:, I]
        if perm is not None: nL, nI, n1, dst = nL[perm], nI[perm], n1[perm], dst[perm]
        base = (nL >= 20) & (nI >= 20) & (n1 >= 20)
        for kk in W:
            aL = W[kk][:, L] if perm is None else W[kk][perm, L]
            for dn in (["①"] if L == 2 else ["①", "内隣り"]):
                dv = Bt[kk][:, 1 if dn == "①" else I]
                if perm is not None: dv = dv[perm]
                for ts in TS:
                    ms = base if ts is None else base & (dst <= ts + 1e-9)
                    for ta in TA:
                        ma = ms & (aL >= ta)
                        for td in TD:
                            m = ma & (dv >= td); md, mv, ml = m & disc, m & val, m & last
                            nd, nv, nl = md.sum(), mv.sum(), ml.sum()
                            if nd < 50 or nv < 50: continue
                            for bn, (k, p) in BETS[L].items():
                                rd = p[md].sum()/(nd*k*100); rv = p[mv].sum()/(nv*k*100); rl = p[ml].sum()/(nl*k*100) if nl else 0
                                out.append((L, kk, dn, ts, ta, td, bn, nd, rd, nv, rv, nl, rl))
    return pd.DataFrame(out, columns=["L","k","D","S","tA","tD","bet","nd","rd","nv","rv","nl","rl"])
def top3(row):
    L = row.L; I = L - 1; m = (n[:, L] >= 20) & (n[:, I] >= 20) & (n[:, 1] >= 20) & (W[row.k][:, L] >= row.tA) & (Bt[row.k][:, 1 if row.D == "①" else I] >= row.tD)
    if row.S == row.S and row.S is not None: m &= (ast[:, L] - ast[:, I]) <= row.S + 1e-9
    k, p = BETS[L][row.bet]; mv = m & val; pv = np.sort(p[mv])[::-1]; nv = mv.sum()
    d = pd.DataFrame({"ym": ym[mv], "p": p[mv]}).groupby("ym").p.sum(); cnt = pd.Series(ym[mv]).value_counts().reindex(d.index)
    return pv[3:].sum()/(nv*k*100), int((d.values > cnt.values*k*100).sum()), len(d), int((p[mv] > 0).sum())
real = run(None)
total = sum(4 * (1 if L == 2 else 2) * 4 * 4 * 4 * 9 for L in range(2, 6))
print(f"全 {total}通り（50R以上そろったもの 本物 {len(real)}）")
pas = lambda d: d[(d.rd > 1) & (d.rv > 1) & (d.rl > 1)]
P = pas(real).copy()
P[["v3抜", "勝ち月", "月数", "的中"]] = P.apply(lambda r: pd.Series(top3(r)), axis=1) if len(P) else None
P2 = P[P.v3抜 >= 1.0]
print(f"本物: 3期間とも1.0超 {len(P)}、うち3本抜き1.0以上 {len(P2)}")
rng = np.random.default_rng(5)
for s in range(2):
    sh = run(rng.permutation(N)); print(f"シャッフル{s}: 件数 {len(sh)}、3期間とも1.0超 {len(pas(sh))}")
known = (P2.L == 2) & (P2.k.isin(["まくり", "まくり系"])) & (P2.D == "①")
print(f"\nうち ②まくり系（既知）{known.sum()}、それ以外 {(~known).sum()}")
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 300)
cols = ["L","k","D","S","tA","tD","bet","nd","rd","nv","rv","v3抜","的中","勝ち月","月数","nl","rl"]
print("\n■ 既知以外（確かめる期間の3本抜き順）"); print(P2[~known].sort_values("v3抜", ascending=False)[cols].head(60).round(2).to_string(index=False))
print("\n■ 既知（参考）"); print(P2[known].sort_values("v3抜", ascending=False)[cols].head(10).round(2).to_string(index=False))
P.to_pickle(f"{SC}/attack_pass.pkl")
