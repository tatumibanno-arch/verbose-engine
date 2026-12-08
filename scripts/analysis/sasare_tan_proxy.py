"""①差され×②差し → 単勝②、前夜の目安で絞る（notes/search/2026-12-08-sasare6-plan.md）"""
src = open('scripts/analysis/sasare_2head_3rd.py').read().split('PICK = ')[0].replace('print("races"', '_=("races"')
src = src.replace("and lane between 3 and 6", "")
src = src.replace("try_cast(json_extract_string(data,'$.motor_2ren_rate') as double) m2", "try_cast(json_extract_string(data,'$.motor_2ren_rate') as double) m2, json_extract_string(data,'$.grade') g")
exec(src)
c.sql("""create table f2 as select f.hd,f.jcd,f.rno,
  max(case when e.lane=1 then wr end) wr1, max(case when e.lane=2 then wr end) wr2,
  max(case when e.lane=1 then g end) g1, max(case when e.lane=2 then g end) g2,
  max(case when e.lane=2 then rw end) rk2
  from fin f join (select *, row_number() over (partition by hd,jcd,rno order by wr desc nulls last, lane) rw from e) e using(hd,jcd,rno) group by all""")
c.sql("create table od as select hd,jcd,rno,odds from read_parquet('data/parquet/odds_*.parquet',union_by_name=true) where ticket_type='tansho' and combination='2'")
c.sql("create table tp as select hd,jcd,rno,payout from read_parquet('data/parquet/payouts_*.parquet',union_by_name=true) where ticket_type='tansho' and combination='2'")
c.sql("create table b as select f2.*, coalesce(tp.payout,0) pay, od.odds from f2 left join tp using(hd,jcd,rno) left join od using(hd,jcd,rno)")
print("級の例", c.sql("select g1,count(*) from b group by 1").fetchall())
G = "(case {x} when 'A1' then 4 when 'A2' then 3 when 'B1' then 2 when 'B2' then 1 end)"
P = {"全部": "true", "1 ②勝率＜①勝率": "wr2<wr1", "2 ②の級が①より下": f"{G.format(x='g2')}<{G.format(x='g1')}", "3 ②勝率3位以下": "rk2>=3"}
for name, w in P.items():
    rows = c.sql(f"select substr(hd,1,6) ym,count(*),sum(pay),sum((pay>0)::int),list(pay) from b where {w} group by 1 order by 1").fetchall()
    for per, lo, hi in (("探す 2024", "202401", "202412"), ("確かめる 2025-01〜2026-11", "202501", "202611"), ("直近12か月", "202512", "202611")):
        sel = [x for x in rows if lo <= x[0] <= hi]; n = sum(x[1] for x in sel); pay = sum(x[2] for x in sel); hit = sum(x[3] for x in sel)
        mon = [(x[0], x[2]/(x[1]*100)) for x in sel]; allp = sorted([v for x in sel for v in x[4] if v], reverse=True)
        print(f"{name} | {per}: {n}R 的中{hit}({hit/n:.1%}) 回収{pay/(n*100):.3f} 勝ち月{sum(r>1 for _,r in mon)}/{len(mon)} 最悪月{min(r for _,r in mon):.2f} 上位1抜き{(pay-sum(allp[:1]))/(n*100):.3f} 上位3抜き{(pay-sum(allp[:3]))/(n*100):.3f}")
        if per.startswith("確かめる"): print("   月別: " + " ".join(f"{m[2:]}:{r:.2f}" for m, r in mon))
    q = c.sql(f"select count(*), avg((odds>=5)::int), median(odds) from b where {w} and odds is not null and hd>='20251101'").fetchall()[0]
    print(f"   当てる力（2025-11〜）: {q[0]}R 中、締切時5倍以上 {q[1]:.0%}、オッズの中央値 {q[2]}")
