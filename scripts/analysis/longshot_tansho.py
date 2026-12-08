"""単勝76.5倍以上を買い続けたら（notes/search/2026-12-08-longshot-tansho-plan.md）"""
import duckdb
c = duckdb.connect()
c.sql("""create view o as select hd,jcd,rno,combination lane,odds from read_parquet('data/parquet/odds_*.parquet',union_by_name=true)
 where ticket_type='tansho' and hd<='20261130' and odds>0""")
c.sql("""create view p as select hd,jcd,rno,combination lane,payout from read_parquet('data/parquet/payouts_*.parquet',union_by_name=true)
 where ticket_type='tansho'""")
c.sql("""create table b as select o.*, coalesce(p.payout,0) pay, substr(o.hd,1,6) m,
 case when o.odds<2 then '1 <2' when o.odds<5 then '2 2-5' when o.odds<10 then '3 5-10' when o.odds<20 then '4 10-20'
 when o.odds<50 then '5 20-50' when o.odds<76.5 then '6 50-76.5' when o.odds<100 then '7 76.5-100' else '8 100+' end band
 from o join (select distinct hd,jcd,rno from p) r using(hd,jcd,rno) left join p using(hd,jcd,rno,lane)""")
def summ(where, label):
    print(f"\n== {label}")
    print(c.sql(f"select count(*) n, sum((pay>0)::int) hits, round(avg((pay>0)::int)*100,2) hit_pct, round(sum(pay)/(count(*)*100.0),3) roi, round(avg(odds),1) avg_odds from b where {where}"))
summ("odds>=76.5", "本命: 76.5倍以上 全期間")
summ("odds>=76.5 and hd>='20251201'", "本命: 直近12か月 2025-12〜2026-11")
print("\n== 月別（76.5倍以上）")
mm = c.sql("select m, count(*) n, sum((pay>0)::int) hits, round(sum(pay)/(count(*)*100.0),3) roi, sum(pay)-count(*)*100 pl from b where odds>=76.5 group by m order by m").df()
print(mm.to_string(index=False))
last = mm[mm.m >= '202512']
print(f"全期間 勝ち月 {(mm.roi>1).sum()}/{len(mm)} 最悪月 {mm.roi.min()}  直近12か月 勝ち月 {(last.roi>1).sum()}/{len(last)} 最悪月 {last.roi.min()}")
print("\n== オッズ帯別（全期間）")
print(c.sql("select band, count(*) n, round(avg((pay>0)::int)*100,2) hit_pct, round(sum(pay)/(count(*)*100.0),3) roi from b group by band order by band").df().to_string(index=False))
print("\n== オッズ帯別（直近12か月）")
print(c.sql("select band, count(*) n, round(avg((pay>0)::int)*100,2) hit_pct, round(sum(pay)/(count(*)*100.0),3) roi from b where hd>='20251201' group by band order by band").df().to_string(index=False))
print("\n== 76.5倍以上の艇番別（全期間）")
print(c.sql("select lane, count(*) n, sum((pay>0)::int) hits, round(sum(pay)/(count(*)*100.0),3) roi from b where odds>=76.5 group by lane order by lane").df().to_string(index=False))
print("\n== 76.5倍以上 最高配当トップ5")
print(c.sql("select hd,jcd,rno,lane,odds,pay from b where odds>=76.5 and pay>0 order by pay desc limit 5").df().to_string(index=False))
