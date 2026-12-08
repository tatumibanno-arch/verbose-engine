"""まくり型を②③④に広げた総当たり（notes/search/2026-12-08-makuri-lanes-plan.md）"""
import duckdb, numpy as np, sys
c = duckdb.connect(); P = "data/parquet"
c.sql(f"""create table r as select hd, jcd, rno, lane,
  try_cast(json_extract_string(data,'$.racer_number') as int) racer,
  try_cast(json_extract_string(data,'$.entrance_position') as int) course, position
  from read_parquet('{P}/results_*.parquet', union_by_name=true) where hd between '20230101' and '20261113'""")
c.sql(f"create table k as select hd,jcd,rno,kimarite from read_parquet('{P}/kimarite_*.parquet')")
c.sql("""create table h as select r.*, strptime(r.hd,'%Y%m%d')::date d,
  (course=1)::int c1, (course=1 and k.kimarite='まくり')::int c1m,
  (course=2)::int c2, (course=2 and position=1 and k.kimarite='まくり')::int m2,
  (course=3)::int c3, (course=3 and position=1 and k.kimarite='まくり')::int m3,
  (course=4)::int c4, (course=4 and position=1 and k.kimarite='まくり')::int m4
  from r join k using(hd,jcd,rno) where racer is not null""")
c.sql("create table tgt as select hd,jcd,rno,lane,racer, strptime(hd,'%Y%m%d')::date d from r where lane between 1 and 4 and hd>='20240101'")
c.sql("""create table st as select t.hd,t.jcd,t.rno,t.lane,
  coalesce(sum(case t.lane when 1 then h.c1 when 2 then h.c2 when 3 then h.c3 else h.c4 end),0) n,
  coalesce(sum(case t.lane when 1 then h.c1m when 2 then h.m2 when 3 then h.m3 else h.m4 end),0) s
  from tgt t left join h on h.racer=t.racer and h.d < t.d and h.d >= t.d - interval 365 day group by all""")
c.sql(f"create table pay as select hd,jcd,rno,ticket_type tt,combination cb,payout from read_parquet('{P}/payouts_*.parquet',union_by_name=true) where hd between '20240101' and '20261113' and ticket_type in ('sanrensho','nirensho','tansho')")
c.sql("create table w3 as select hd,jcd,rno,first(cb) w3,sum(payout) p3 from pay where tt='sanrensho' group by all")
c.sql("create table w2 as select hd,jcd,rno,first(cb) w2,sum(payout) p2 from pay where tt='nirensho' group by all")
c.sql("create table w1 as select hd,jcd,rno,list(cb) w1,list(payout) p1 from pay where tt='tansho' group by all")
df = c.sql("""select w3.*, w2.w2, w2.p2, w1.w1, w1.p1,
  max(case when st.lane=1 then n end) n1, max(case when st.lane=1 then s end) s1,
  max(case when st.lane=2 then n end) n2, max(case when st.lane=2 then s end) s2,
  max(case when st.lane=3 then n end) n3, max(case when st.lane=3 then s end) s3,
  max(case when st.lane=4 then n end) n4, max(case when st.lane=4 then s end) s4
  from w3 join st using(hd,jcd,rno) left join w2 using(hd,jcd,rno) left join w1 using(hd,jcd,rno) group by all""").df()
print("races", len(df), file=sys.stderr)
sp = df.w3.str.split("-", expand=True); A, B, C = sp[0].astype(int).values, sp[1].astype(int).values, sp[2].astype(int).values
p3 = df.p3.fillna(0).values; p2 = df.p2.fillna(0).values
s2 = df.w2.fillna("0-0").str.split("-", expand=True); A2, B2 = s2[0].astype(int).values, s2[1].astype(int).values
def tan(L): return np.array([sum(p for cb, p in zip(w, pp) if cb == str(L)) if isinstance(w, (list, np.ndarray)) else 0 for w, pp in zip(df.w1, df.p1)])
def bets(L):
    X, Y = L + 1, L + 2; isin = lambda v, s: np.isin(v, list(s))
    h3 = A == L; h2 = A2 == L
    return {
     "単勝L": (1, tan(L)),
     "2連単 L-1": (1, np.where(h2 & (B2 == 1), p2, 0)), "2連単 L-X": (1, np.where(h2 & (B2 == X), p2, 0)),
     "2連単 L-Y": (1, np.where(h2 & (B2 == Y), p2, 0)), "2連単 L-XY": (2, np.where(h2 & isin(B2, (X, Y)), p2, 0)),
     "L-1-全": (4, np.where(h3 & (B == 1), p3, 0)), "L-X-全": (4, np.where(h3 & (B == X), p3, 0)),
     "L-Y-全": (4, np.where(h3 & (B == Y), p3, 0)), "L-XY-全": (8, np.where(h3 & isin(B, (X, Y)), p3, 0)),
     "L-X-1": (1, np.where(h3 & (B == X) & (C == 1), p3, 0)), "L-Y-1": (1, np.where(h3 & (B == Y) & (C == 1), p3, 0)),
     "L-XY-1": (2, np.where(h3 & isin(B, (X, Y)) & (C == 1), p3, 0)),
     "L-Y-1X": (2, np.where(h3 & (B == Y) & isin(C, (1, X)), p3, 0)), "L-X-1Y": (2, np.where(h3 & (B == X) & isin(C, (1, Y)), p3, 0)),
     "L-XY-XY": (2, np.where(h3 & isin(B, (X, Y)) & isin(C, (X, Y)), p3, 0)),
     "L-1-XY": (2, np.where(h3 & (B == 1) & isin(C, (X, Y)), p3, 0)),
     "L-全-全": (20, np.where(h3, p3, 0)),
    }
ym = df.hd.str[:6].values; disc = ym <= "202412"; val = ym >= "202501"; last = ym >= "202512"
T1 = [0, .05, .075, .10, .125, .15, .175, .20, .25]; T2 = [0, .03, .05, .07, .10, .12, .15, .20, .25]
n1 = df.n1.fillna(0).values; r1 = np.where(n1 > 0, df.s1.fillna(0).values / np.maximum(n1, 1), 0)
def run(shuffle):
    out = []
    rng = np.random.default_rng(1)
    for L in (2, 3, 4):
        nL = df[f"n{L}"].fillna(0).values; rL = np.where(nL > 0, df[f"s{L}"].fillna(0).values / np.maximum(nL, 1), 0)
        a1, an, aL, aLn = r1, n1, rL, nL
        if shuffle:
            p = rng.permutation(len(df)); a1, an = r1[p], n1[p]; q = rng.permutation(len(df)); aL, aLn = rL[q], nL[q]
        B_ = bets(L)
        for mn in (10, 20):
            base = (an >= mn) & (aLn >= mn)
            for t1 in T1:
                for t2 in T2:
                    m = base & (a1 >= t1) & (aL >= t2)
                    for bn, (k, pay) in B_.items():
                        r = {}
                        for nm, pm in (("d", disc), ("v", val), ("l", last)):
                            mm = m & pm; n = mm.sum(); r[nm] = (n, pay[mm].sum() / (n * k * 100) if n else 0)
                        out.append((L, mn, t1, t2, bn, r))
    return out
real = run(False); shuf = run(True)
def cnt(res):
    d = [x for x in res if x[5]["d"][0] >= 50 and x[5]["d"][1] > 1]
    b = [x for x in d if x[5]["v"][0] >= 50 and x[5]["v"][1] > 1]
    return len(res), len(d), len(b), b
for nm, res in (("本物", real), ("シャッフル", shuf)):
    t, d, b, _ = cnt(res); print(f"{nm}: 全{t} / 探す通過 {d} / 両方通過 {b}")
    for L in (2, 3, 4):
        bL = [x for x in cnt(res)[3] if x[0] == L]; print(f"   L={L}: 両方通過 {len(bL)}")
both = cnt(real)[3]
print("\n=== L・買い方ごとの両方通過の数（本物／シャッフル）と、通過したもののうち直近12か月も1.0超えの数 ===")
sb = cnt(shuf)[3]
for L in (2, 3, 4):
    for bn in bets(L).keys():
        x = [y for y in both if y[0] == L and y[4] == bn]; s = [y for y in sb if y[0] == L and y[4] == bn]
        xl = [y for y in x if y[5]["l"][0] >= 30 and y[5]["l"][1] > 1]
        if x or s: print(f"L={L} {bn}: 本物 {len(x)}／シャッフル {len(s)}（全162中）、直近12も超え {len(xl)}")
print("\n=== 両方通過（確かめるで100R以上）を確かめる回収順に上位50 ===")
for x in sorted([y for y in both if y[5]["v"][0] >= 100], key=lambda y: -y[5]["v"][1])[:50]:
    r = x[5]; print(f"L={x[0]} 出走{x[1]} ①まくられ≥{x[2]} L まくり≥{x[3]} {x[4]} | 探す {r['d'][0]}R {r['d'][1]:.2f} | 確かめる {r['v'][0]}R {r['v'][1]:.2f} | 直近12 {r['l'][0]}R {r['l'][1]:.2f}")
import pickle; pickle.dump(real, open("/tmp/claude-0/-home-user-verbose-engine/968008a0-6ecf-5641-a3ff-006912b41722/scratchpad/lanes_real.pkl", "wb"))
