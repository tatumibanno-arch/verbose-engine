"""①まくられ率×②まくり率 → ②頭の総当たり（notes/search/2026-12-08-makuri-grid-plan.md）"""
import duckdb, numpy as np, itertools, sys
c = duckdb.connect(); P = "data/parquet"
c.sql(f"""create table r as select hd, jcd, rno, lane,
  try_cast(json_extract_string(data,'$.racer_number') as int) racer,
  try_cast(json_extract_string(data,'$.entrance_position') as int) course, position
  from read_parquet('{P}/results_*.parquet', union_by_name=true) where hd between '20230101' and '20261113'""")
c.sql(f"create table k as select hd,jcd,rno,kimarite from read_parquet('{P}/kimarite_*.parquet')")
c.sql("""create table h as select r.*, strptime(r.hd,'%Y%m%d')::date d,
  (course=1)::int c1, (course=1 and k.kimarite='まくり')::int c1m,
  (course=2)::int c2, (course=2 and position=1 and k.kimarite='まくり')::int c2m
  from r join k using(hd,jcd,rno) where racer is not null""")
c.sql("create table tgt as select hd,jcd,rno,lane,racer, strptime(hd,'%Y%m%d')::date d from r where lane in (1,2) and hd>='20240101'")
c.sql("""create table st as select t.hd,t.jcd,t.rno,t.lane, coalesce(sum(h.c1),0) n1, coalesce(sum(h.c1m),0) s1, coalesce(sum(h.c2),0) n2, coalesce(sum(h.c2m),0) s2
  from tgt t left join h on h.racer=t.racer and h.d < t.d and h.d >= t.d - interval 365 day group by all""")
c.sql(f"create table pay as select hd,jcd,rno,ticket_type tt,combination cb,payout from read_parquet('{P}/payouts_*.parquet',union_by_name=true) where hd between '20240101' and '20261113' and ticket_type in ('sanrensho','nirensho','tansho')")
df = c.sql("""select a.hd,a.jcd,a.rno,a.n1,a.s1,b.n2,b.s2,
  (select first(cb) from pay p where p.hd=a.hd and p.jcd=a.jcd and p.rno=a.rno and tt='sanrensho') w3,
  (select sum(payout) from pay p where p.hd=a.hd and p.jcd=a.jcd and p.rno=a.rno and tt='sanrensho') p3,
  (select first(cb) from pay p where p.hd=a.hd and p.jcd=a.jcd and p.rno=a.rno and tt='nirensho') w2,
  (select sum(payout) from pay p where p.hd=a.hd and p.jcd=a.jcd and p.rno=a.rno and tt='nirensho') p2,
  (select sum(payout) from pay p where p.hd=a.hd and p.jcd=a.jcd and p.rno=a.rno and tt='tansho' and cb='2') p1
  from st a join st b on a.hd=b.hd and a.jcd=b.jcd and a.rno=b.rno and a.lane=1 and b.lane=2""").df()
df = df[df.w3.notna()].reset_index(drop=True)
print("races", len(df), file=sys.stderr)
w3 = df.w3.str.split("-", expand=True); a, b, cc = w3[0], w3[1], w3[2]
p3 = df.p3.fillna(0).values; p2 = df.p2.fillna(0).values; p1 = df.p1.fillna(0).values
w2 = df.w2.fillna("")
BETS = {  # 名前: (点数, 払戻)
 "単勝②": (1, p1),
 "2連単 2-3": (1, np.where(w2 == "2-3", p2, 0)),
 "2連単 2-4": (1, np.where(w2 == "2-4", p2, 0)),
 "2連単 2-34": (2, np.where(w2.isin(["2-3", "2-4"]), p2, 0)),
 "2-3-全": (4, np.where((a == "2") & (b == "3"), p3, 0)),
 "2-4-全": (4, np.where((a == "2") & (b == "4"), p3, 0)),
 "2-34-全": (8, np.where((a == "2") & b.isin(["3", "4"]), p3, 0)),
 "2-34-34": (2, np.where((a == "2") & b.isin(["3", "4"]) & cc.isin(["3", "4"]), p3, 0)),
 "2-34-1": (2, np.where((a == "2") & b.isin(["3", "4"]) & (cc == "1"), p3, 0)),
 "2-345-全": (12, np.where((a == "2") & b.isin(["3", "4", "5"]), p3, 0)),
 "2-全-全": (20, np.where(a == "2", p3, 0)),
}
ym = df.hd.str[:6].values
disc = ym <= "202412"; val = ym >= "202501"
jcd = df.jcd.values; rno = df.rno.values
def run(m1r, n1, m2r, n2, tag):
    T1 = [0, .05, .075, .10, .125, .15, .175, .20, .25]; T2 = [0, .03, .05, .07, .10, .12, .15, .20]
    venues = ["全場"] + sorted(set(jcd)); rgs = {"全R": rno > 0, "1-6R": rno <= 6, "7-12R": rno >= 7}
    res = []
    for mn in (10, 20):
        base = (n1 >= mn) & (n2 >= mn)
        for v in venues:
            vm = base & ((jcd == v) if v != "全場" else True)
            for rg, rm in rgs.items():
                sm = vm & rm
                for t1 in T1:
                    s1m = sm & (m1r >= t1)
                    for t2 in T2:
                        m = s1m & (m2r >= t2)
                        md, mv = m & disc, m & val
                        nd, nv = md.sum(), mv.sum()
                        for bn, (k, pay) in BETS.items():
                            rd = pay[md].sum() / (nd * k * 100) if nd else 0
                            rv = pay[mv].sum() / (nv * k * 100) if nv else 0
                            res.append((mn, v, rg, t1, t2, bn, nd, rd, nv, rv))
    return res
m1r = np.where(df.n1 > 0, df.s1 / df.n1.clip(lower=1), 0); m2r = np.where(df.n2 > 0, df.s2 / df.n2.clip(lower=1), 0)
real = run(m1r, df.n1.values, m2r, df.n2.values, "real")
rng = np.random.default_rng(0); perm = rng.permutation(len(df))
shuf = run(m1r[perm], df.n1.values[perm], m2r[perm], df.n2.values[perm], "shuf")
def summary(res, name):
    tot = len(res); d = [x for x in res if x[6] >= 50 and x[7] > 1]; both = [x for x in d if x[8] >= 50 and x[9] > 1]
    print(f"{name}: 全{tot}通り / 探すで通過 {len(d)} / 両方通過 {len(both)}")
    return both
print("=== 本物 ==="); both = summary(real, "本物")
print("=== シャッフル（偶然の目安） ==="); summary(shuf, "シャッフル")
import pickle; pickle.dump((df[["hd","jcd","rno"]], m1r, m2r, both), open("/tmp/claude-0/-home-user-verbose-engine/968008a0-6ecf-5641-a3ff-006912b41722/scratchpad/makuri_both.pkl", "wb"))
both.sort(key=lambda x: -x[9])
print("=== 両方通過（確かめる期間の回収順、上位40） ===")
for x in both[:40]:
    print(f"出走{x[0]}以上 {x[1]} {x[2]} ①まくられ≥{x[3]:.3f} ②まくり≥{x[4]:.2f} {x[5]} | 探す {x[6]}R {x[7]:.2f} | 確かめる {x[8]}R {x[9]:.2f}")
# 全場・全R に限った通過
print("=== 両方通過のうち 全場・全R ===")
for x in [x for x in both if x[1] == "全場" and x[2] == "全R"]:
    print(f"出走{x[0]}以上 ①まくられ≥{x[3]:.3f} ②まくり≥{x[4]:.2f} {x[5]} | 探す {x[6]}R {x[7]:.2f} | 確かめる {x[8]}R {x[9]:.2f}")
# 全場・全R の全体像（買い方ごとの最高）
print("=== 全場・全R、買い方ごとに確かめる期間の最高（探すで50R以上） ===")
for bn in BETS:
    xs = [x for x in real if x[1] == "全場" and x[2] == "全R" and x[5] == bn and x[6] >= 50 and x[8] >= 50]
    x = max(xs, key=lambda x: x[9]); y = max(xs, key=lambda x: x[7])
    print(f"{bn}: 確かめる最高 {x[9]:.2f}（{x[3]:.3f}/{x[4]:.2f}/出走{x[0]}、探す{x[7]:.2f}） ／ 探す最高 {y[7]:.2f} → 確かめる {y[9]:.2f}")
