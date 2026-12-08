"""2連単200倍以上を買い続けたら（notes/search/2026-12-08-longshot-2t-plan.md）"""
import duckdb
c = duckdb.connect()
c.sql("""create view o as select hd,jcd,rno,combination cb,odds from read_parquet('data/parquet/odds_*.parquet',union_by_name=true)
 where ticket_type='nirensho' and hd<='20261130' and odds>0""")
c.sql("""create view p as select hd,jcd,rno,combination cb,payout from read_parquet('data/parquet/payouts_*.parquet',union_by_name=true) where ticket_type='nirensho'""")
c.sql("""create table b as select o.*, coalesce(p.payout,0) pay, substr(o.hd,1,6) m,
 case when odds<5 then '1 <5' when odds<10 then '2 5-10' when odds<20 then '3 10-20' when odds<50 then '4 20-50'
 when odds<100 then '5 50-100' when odds<200 then '6 100-200' when odds<500 then '7 200-500' else '8 500+' end band
 from o join (select distinct hd,jcd,rno from p) r using(hd,jcd,rno) left join p using(hd,jcd,rno,cb)""")
q = lambda s: print(c.sql(s).df().to_string(index=False))
S = "count(*) n, sum((pay>0)::int) hits, round(avg((pay>0)::int)*100,3) hit_pct, round(sum(pay)/(count(*)*100.0),3) roi"
print("== 200倍以上 全期間"); q(f"select {S}, count(distinct hd) n_days from b where odds>=200")
print("== 200倍以上 直近12か月"); q(f"select {S} from b where odds>=200 and hd>='20251201'")
print("== 月別"); mm = c.sql(f"select m, {S}, sum(pay)-count(*)*100 pl from b where odds>=200 group by m order by m").df(); print(mm.to_string(index=False))
l = mm[mm.m >= '202512']; print(f"直近12か月 勝ち月 {(l.roi>1).sum()}/{len(l)} 最悪月 {l.roi.min()}")
pays = [r[0] for r in c.sql("select pay from b where odds>=200 and pay>0 order by pay desc").fetchall()]
n = c.sql("select count(*) from b where odds>=200").fetchall()[0][0]
print("当たり上位:", pays[:5])
for k in (1, 3, 5): print(f"上位{k}本を除く 回収率 {sum(pays[k:])/(n*100):.3f}")
print("== オッズ帯（全期間）"); q(f"select band, {S} from b group by band order by band")
