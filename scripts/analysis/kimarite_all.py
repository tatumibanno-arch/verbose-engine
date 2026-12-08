"""決まり手の癖を広げた総当たり（notes/search/2026-12-08-kimarite-all-plan.md）"""
import duckdb, numpy as np, sys, pickle, itertools
c = duckdb.connect(); P = "data/parquet"
SC = "/tmp/claude-0/-home-user-verbose-engine/968008a0-6ecf-5641-a3ff-006912b41722/scratchpad"
c.sql(f"""create table r as select hd, jcd, rno, lane,
  try_cast(json_extract_string(data,'$.racer_number') as int) racer,
  try_cast(json_extract_string(data,'$.entrance_position') as int) course, position
  from read_parquet('{P}/results_*.parquet', union_by_name=true) where hd between '20230101' and '20261130'""")
c.sql(f"create table k as select hd, lpad(jcd::varchar,2,'0') jcd, rno::int rno, kimarite from read_parquet('{P}/kimarite_*.parquet') where hd<='20261130'")
TS = {"まくり": "まくり", "差し": "差し", "まくり差し": "まくり差し"}
c.sql("""create table h as select r.racer, r.course, strptime(r.hd,'%Y%m%d')::date d,
  (r.position=1 and k.kimarite='まくり')::int wm, (r.position=1 and k.kimarite='差し')::int ws, (r.position=1 and k.kimarite='まくり差し')::int wms,
  (r.course=1 and k.kimarite='まくり')::int lm, (r.course=1 and k.kimarite='差し')::int ls, (r.course=1 and k.kimarite='まくり差し')::int lms,
  (r.position>=4)::int out4
  from r join k using(hd,jcd,rno) where racer is not null and course between 1 and 6""")
c.sql("create table tgt as select hd,jcd,rno,lane,racer, strptime(hd,'%Y%m%d')::date d from r where hd>='20240101' and lane between 1 and 6")
c.sql("""create table st as select t.hd,t.jcd,t.rno,t.lane, count(h.racer) n,
  coalesce(sum(wm),0) wm, coalesce(sum(ws),0) ws, coalesce(sum(wms),0) wms, coalesce(sum(lm),0) lm, coalesce(sum(ls),0) ls, coalesce(sum(lms),0) lms, coalesce(sum(out4),0) out4
  from tgt t left join h on h.racer=t.racer and h.course=t.lane and h.d < t.d and h.d >= t.d - interval 365 day group by all""")
print("st", file=sys.stderr)
c.sql(f"create table pay as select hd,jcd,rno,ticket_type tt,combination cb,payout from read_parquet('{P}/payouts_*.parquet',union_by_name=true) where hd between '20240101' and '20261130' and ticket_type in ('sanrensho','nirensho','tansho')")
races = c.sql("""select hd,jcd,rno, first(cb) filter (where tt='sanrensho') w3, sum(payout) filter (where tt='sanrensho') p3,
  first(cb) filter (where tt='nirensho') w2, sum(payout) filter (where tt='nirensho') p2 from pay group by all having w3 is not null""").df()
races = races.sort_values(["hd", "jcd", "rno"]).reset_index(drop=True); races["i"] = np.arange(len(races)); N = len(races)
tan = c.sql("select hd,jcd,rno,cb,sum(payout) p from pay where tt='tansho' group by all").df().merge(races[["hd","jcd","rno","i"]], on=["hd","jcd","rno"])
T1 = np.zeros((N, 7)); T1[tan.i.values, tan.cb.astype(int).values] = tan.p.values
sd = c.sql("select * from st").df().merge(races[["hd","jcd","rno","i"]], on=["hd","jcd","rno"])
def arr(col):
    a = np.zeros((N, 7)); a[sd.i.values, sd.lane.values.astype(int)] = sd[col].values; return a
n = arr("n"); W = {"まくり": arr("wm"), "差し": arr("ws"), "まくり差し": arr("wms")}; LO = {"まくり": arr("lm"), "差し": arr("ls"), "まくり差し": arr("lms")}; O4 = arr("out4")
with np.errstate(all="ignore"):
    rate = lambda x: np.where(n > 0, x / np.maximum(n, 1), 0)
    WR = {k: rate(v) for k, v in W.items()}; LR = {k: rate(v)[:, 1] for k, v in LO.items()}; O4R = rate(O4)
sp = races.w3.str.split("-", expand=True); A, B, C = (sp[i].astype(int).values for i in range(3))
s2 = races.w2.fillna("0-0").str.split("-", expand=True); A2, B2 = s2[0].astype(int).values, s2[1].astype(int).values
p3 = races.p3.fillna(0).values; p2 = races.p2.fillna(0).values
ym = races.hd.str[:6].values; disc = ym <= "202412"; val = ym >= "202501"; last = ym >= "202512"
# イン弱い8場（探す期間の1コース1着率）
inwin = races[disc].assign(w=(A[disc] == 1)).groupby("jcd").w.mean().sort_values()
weak = set(inwin.index[:8]); VW = races.jcd.isin(weak).values
print("イン弱い8場", sorted(weak), file=sys.stderr)
def bets(L):
    X, Y, I = L + 1, L + 2, L - 1; isin = lambda v, s: np.isin(v, list(s)); h3 = A == L; h2 = A2 == L; out = {}
    out["単勝L"] = (1, T1[:, L])
    for nm, s in (("1", 1), ("I", I), ("X", X), ("Y", Y)):
        if 1 <= s <= 6 and s != L and not (nm == "I" and s == 1):
            out[f"2連単 L-{nm}"] = (1, np.where(h2 & (B2 == s), p2, 0)); out[f"L-{nm}-全"] = (4, np.where(h3 & (B == s), p3, 0))
    if Y <= 6:
        out["L-XY-全"] = (8, np.where(h3 & isin(B, (X, Y)), p3, 0)); out["L-XY-1"] = (2, np.where(h3 & isin(B, (X, Y)) & (C == 1), p3, 0))
        out["L-Y-1X"] = (2, np.where(h3 & (B == Y) & isin(C, (1, X)), p3, 0)); out["L-X-1Y"] = (2, np.where(h3 & (B == X) & isin(C, (1, Y)), p3, 0))
    if X <= 6 and I >= 2: out["L-1-IX"] = (2, np.where(h3 & (B == 1) & isin(C, (I, X)), p3, 0))
    out["L-全-全"] = (20, np.where(h3, p3, 0)); return out
TA = [0, .05, .075, .10, .125, .15, .175, .20, .25]; TB = [0, .03, .05, .07, .10, .12, .15, .20, .25]; TI = [0, .5, .6]
def run(perm):
    res = []
    for L in range(2, 7):
        Bs = bets(L); I = L - 1
        for T in TS:
            a1, n1, aL, nL, oi = LR[T], n[:, 1], WR[T][:, L], n[:, L], O4R[:, I]; nI = n[:, I]; vw = VW
            if perm is not None: a1, n1, aL, nL, oi, nI, vw = a1[perm], n1[perm], aL[perm], nL[perm], oi[perm], nI[perm], vw[perm]
            for mn in (10, 20):
                base = (n1 >= mn) & (nL >= mn)
                for vn, vm in (("全場", np.ones(N, bool)), ("イン弱8場", vw)):
                    for ti in TI:
                        bm = base & vm & ((oi >= ti) & (nI >= 10) if ti > 0 else True)
                        for t1 in TA:
                            m1 = bm & (a1 >= t1)
                            for t2 in TB:
                                m = m1 & (aL >= t2)
                                md, mv, ml = m & disc, m & val, m & last; nd, nv, nl = md.sum(), mv.sum(), ml.sum()
                                if nd < 50 or nv < 50: continue
                                for bn, (kk, pay) in Bs.items():
                                    rd = pay[md].sum() / (nd * kk * 100); rv = pay[mv].sum() / (nv * kk * 100); rl = pay[ml].sum() / (nl * kk * 100) if nl else 0
                                    res.append((L, T, mn, vn, ti, t1, t2, bn, nd, rd, nv, rv, nl, rl))
    return res
real = run(None); print("real", len(real), file=sys.stderr)
shuf = run(np.random.default_rng(11).permutation(N))
pickle.dump((real, shuf), open(f"{SC}/kall.pkl", "wb"))
tot = sum(len(bets(L)) for L in range(2, 7)) * 3 * 2 * 2 * 3 * 81
print(f"全 約{tot}通り（50R以上そろったもの 本物 {len(real)}／シャッフル {len(shuf)}）")
for nm, rs in (("本物", real), ("シャッフル", shuf)):
    b = [x for x in rs if x[9] > 1 and x[11] > 1]; print(f"{nm}: 探す通過 {sum(x[9] > 1 for x in rs)} / 両方通過 {len(b)} / 直近12も1.0超え {sum(x[12] >= 30 and x[13] > 1 for x in b)}")
from collections import Counter
cr = Counter((x[0], x[1], x[7]) for x in real if x[9] > 1 and x[11] > 1); cs = Counter((x[0], x[1], x[7]) for x in shuf if x[9] > 1 and x[11] > 1)
crl = Counter((x[0], x[1], x[7]) for x in real if x[9] > 1 and x[11] > 1 and x[12] >= 30 and x[13] > 1)
print("\n=== L・決まり手・買い方ごと: 両方通過 本物／シャッフル（直近12も超え）。本物が多い順 ===")
for key, v in sorted(cr.items(), key=lambda kv: -(kv[1] - 3 * cs.get(kv[0], 0))):
    if v - cs.get(key, 0) >= 5: print(f"L={key[0]} {key[1]} {key[2]}: {v}／{cs.get(key, 0)}（{crl.get(key, 0)}）")
