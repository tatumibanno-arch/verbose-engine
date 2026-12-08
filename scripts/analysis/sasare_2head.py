"""①差され率×②差し率 → ②頭（notes/search/2026-12-08-sasare-plan.md）"""
import duckdb
c = duckdb.connect()
P = "data/parquet"
c.sql(f"""create table r as select hd, jcd, rno, lane,
  try_cast(json_extract_string(data,'$.racer_number') as int) racer,
  try_cast(json_extract_string(data,'$.entrance_position') as int) course,
  position from read_parquet('{P}/results_*.parquet', union_by_name=true) where hd >= '20230101' and hd <= '20261113'""")
c.sql(f"create table k as select hd,jcd,rno,kimarite from read_parquet('{P}/kimarite_*.parquet')")
c.sql("""create table h as select r.*, strptime(r.hd,'%Y%m%d')::date d,
  (course=1 and k.kimarite='差し')::int c1_sasare, (course=1)::int c1,
  (course=2 and position=1 and k.kimarite='差し')::int c2_sashi, (course=2)::int c2
  from r join k using(hd,jcd,rno) where racer is not null""")
# 各レースの①②の選手について、前日までの365日の集計
c.sql("""create table tgt as select hd,jcd,rno,lane,racer, strptime(hd,'%Y%m%d')::date d from r where lane in (1,2) and hd>='20240101'""")
c.sql("""create table st as select t.hd,t.jcd,t.rno,t.lane,
  sum(h.c1) n1, sum(h.c1_sasare) s1, sum(h.c2) n2, sum(h.c2_sashi) s2
  from tgt t left join h on h.racer=t.racer and h.d < t.d and h.d >= t.d - interval 365 day
  group by all""")
c.sql("""create table race as select a.hd,a.jcd,a.rno,
  a.n1 n1, a.s1::double/nullif(a.n1,0) sasare1, b.n2 n2, b.s2::double/nullif(b.n2,0) sashi2
  from st a join st b on a.hd=b.hd and a.jcd=b.jcd and a.rno=b.rno and a.lane=1 and b.lane=2""")
c.sql(f"create table pay as select hd,jcd,rno,ticket_type tt,combination cb,payout from read_parquet('{P}/payouts_*.parquet',union_by_name=true) where hd>='20240101' and hd<='20261113'")
c.sql("create table fin as select distinct hd,jcd,rno from pay where tt='sanrensho'")
BETS = {"単勝②": ("tansho", ["2"]), "2連単 2-1": ("nirensho", ["2-1"]),
        "2連単 2-全": ("nirensho", [f"2-{x}" for x in (1,3,4,5,6)]),
        "3連単 2-1-全": ("sanrensho", [f"2-1-{x}" for x in (3,4,5,6)])}
out = []
def run(where, label):
    for name, (tt, cbs) in BETS.items():
        inlist = ",".join(f"'{x}'" for x in cbs)
        q = f"""with rr as (select f.hd,f.jcd,f.rno from fin f join race using(hd,jcd,rno) where {where}),
        p as (select hd,jcd,rno,sum(payout) pay from pay where tt='{tt}' and cb in ({inlist}) group by all)
        select substr(rr.hd,1,6) ym, count(*) n, sum(coalesce(p.pay,0)) pay, sum((p.pay>0)::int) hit, list(p.pay) pays
        from rr left join p using(hd,jcd,rno) group by 1 order by 1"""
        rows = c.sql(q).fetchall()
        k = len(cbs)
        for per, lo, hi in (("探す 2024", "202401", "202412"), ("確かめる 2025-01〜2026-11", "202501", "202611"), ("直近12か月 2025-12〜2026-11", "202512", "202611")):
            sel = [x for x in rows if lo <= x[0] <= hi]
            n = sum(x[1] for x in sel); pay = sum(x[2] for x in sel); hit = sum(x[3] for x in sel)
            if not n: continue
            roi = pay / (n*k*100)
            mon = [(x[0], x[2]/(x[1]*k*100)) for x in sel]
            win = sum(r > 1 for _, r in mon)
            allp = sorted([v for x in sel for v in (x[4] or []) if v], reverse=True)
            top = lambda m: (pay - sum(allp[:m]))/(n*k*100)
            out.append(f"{label} | {name} | {per}: {n}R 的中{hit} 回収{roi:.3f} 勝ち月{win}/{len(mon)} 最悪月{min(r for _,r in mon):.2f} 上位1抜き{top(1):.3f} 上位3抜き{top(3):.3f}")
            if per.startswith("確かめる"):
                out.append("   月別: " + " ".join(f"{m[2:]}:{r:.2f}" for m, r in mon))
run("n1>=10 and n2>=10 and sasare1>=0.15 and sashi2>=0.15", "条件あり")
run("true", "全レース")
print(c.sql("select count(*), avg((n1>=10 and n2>=10 and sasare1>=0.15 and sashi2>=0.15)::int) from race").fetchall())
print(c.sql("select quantile_cont(sasare1,[0.5,0.9]), quantile_cont(sashi2,[0.5,0.9]) from race where n1>=10 and n2>=10").fetchall())
print("\n".join(out))
