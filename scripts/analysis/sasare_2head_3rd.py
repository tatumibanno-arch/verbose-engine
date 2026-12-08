"""①差され×②差し → 2-1-X の3着を絞る（notes/search/2026-12-08-sasare3-plan.md）"""
import duckdb
c = duckdb.connect(); P = "data/parquet"
c.sql(f"""create table r as select hd, jcd, rno, lane,
  try_cast(json_extract_string(data,'$.racer_number') as int) racer,
  try_cast(json_extract_string(data,'$.entrance_position') as int) course, position
  from read_parquet('{P}/results_*.parquet', union_by_name=true) where hd between '20230101' and '20261113'""")
c.sql(f"create table k as select hd,jcd,rno,kimarite from read_parquet('{P}/kimarite_*.parquet')")
c.sql("""create table h as select r.*, strptime(r.hd,'%Y%m%d')::date d,
  (course=1 and k.kimarite='差し')::int c1_sasare, (course=1)::int c1,
  (course=2 and position=1 and k.kimarite='差し')::int c2_sashi, (course=2)::int c2
  from r join k using(hd,jcd,rno) where racer is not null""")
c.sql("create table tgt as select hd,jcd,rno,lane,racer, strptime(hd,'%Y%m%d')::date d from r where lane in (1,2) and hd>='20240101'")
c.sql("""create table st as select t.hd,t.jcd,t.rno,t.lane, sum(h.c1) n1, sum(h.c1_sasare) s1, sum(h.c2) n2, sum(h.c2_sashi) s2
  from tgt t left join h on h.racer=t.racer and h.d < t.d and h.d >= t.d - interval 365 day group by all""")
c.sql("""create table race as select a.hd,a.jcd,a.rno from st a join st b on a.hd=b.hd and a.jcd=b.jcd and a.rno=b.rno and a.lane=1 and b.lane=2
  where a.n1>=10 and b.n2>=10 and a.s1::double/a.n1>=0.15 and b.s2::double/b.n2>=0.15""")
c.sql(f"""create table e as select hd,jcd::varchar jcd,rno,lane,
  try_cast(json_extract_string(data,'$.national_win_rate') as double) wr,
  try_cast(json_extract_string(data,'$.national_2ren_rate') as double) r2,
  try_cast(json_extract_string(data,'$.motor_2ren_rate') as double) m2
  from read_parquet('{P}/entries_*.parquet', union_by_name=true) where hd between '20240101' and '20261113' and lane between 3 and 6""")
c.sql("""create table rk as select *, row_number() over (partition by hd,jcd,rno order by wr desc nulls last, lane) rw,
  row_number() over (partition by hd,jcd,rno order by r2 desc nulls last, lane) rr2,
  row_number() over (partition by hd,jcd,rno order by m2 desc nulls last, lane) rm from e""")
c.sql(f"create table pay as select hd,jcd,rno,combination cb,payout from read_parquet('{P}/payouts_*.parquet',union_by_name=true) where ticket_type='sanrensho' and hd between '20240101' and '20261113'")
c.sql("create table fin as select distinct f.hd,f.jcd,f.rno from pay f join race using(hd,jcd,rno)")
print("races", c.sql("select count(*) from fin").fetchall(), "entries matched", c.sql("select count(distinct (hd,jcd,rno)) from rk join fin using(hd,jcd,rno)").fetchall())
PICK = {"1 X=③": "lane=3", "2 X=③④": "lane in (3,4)", "3 勝率1位": "rw=1", "4 勝率上位2": "rw<=2",
        "5 2連率1位": "rr2=1", "6 モーター1位": "rm=1", "参考 2-1-全": "true"}
out = []
for name, w in PICK.items():
    q = f"""with b as (select f.hd,f.jcd,f.rno,'2-1-'||rk.lane cb from fin f join rk using(hd,jcd,rno) where {w}),
    pts as (select hd,jcd,rno,count(*) k from b group by all),
    hit as (select b.hd,b.jcd,b.rno,sum(p.payout) pay from b join pay p using(hd,jcd,rno,cb) group by all)
    select substr(pts.hd,1,6) ym, count(*) n, sum(k) pts, sum(coalesce(pay,0)) pay, sum((pay>0)::int) hit, list(pay) pays
    from pts left join hit using(hd,jcd,rno) group by 1 order by 1"""
    rows = c.sql(q).fetchall()
    for per, lo, hi in (("探す 2024", "202401", "202412"), ("確かめる 2025-01〜2026-11", "202501", "202611"), ("直近12か月", "202512", "202611")):
        sel = [x for x in rows if lo <= x[0] <= hi]
        n = sum(x[1] for x in sel); pts = sum(x[2] for x in sel); pay = sum(x[3] for x in sel); hit = sum(x[4] for x in sel)
        mon = [(x[0], x[3]/(x[2]*100)) for x in sel]
        allp = sorted([v for x in sel for v in (x[5] or []) if v], reverse=True)
        top = lambda m: (pay - sum(allp[:m]))/(pts*100)
        out.append(f"{name} | {per}: {n}R {pts}点 的中{hit} 回収{pay/(pts*100):.3f} 勝ち月{sum(r>1 for _,r in mon)}/{len(mon)} 最悪月{min(r for _,r in mon):.2f} 上位1抜き{top(1):.3f} 上位3抜き{top(3):.3f}")
        if per.startswith("確かめる"): out.append("   月別: " + " ".join(f"{m[2:]}:{r:.2f}" for m, r in mon))
print("\n".join(out))
