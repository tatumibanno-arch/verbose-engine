"""単勝100倍以上の内訳（12/8 Ban の追加質問。76.5倍の検証の後から見た帯＝後付け）"""
import duckdb
c = duckdb.connect()
c.sql("""create view o as select hd,jcd,rno,combination lane,odds from read_parquet('data/parquet/odds_*.parquet',union_by_name=true)
 where ticket_type='tansho' and hd<='20261130' and odds>0""")
c.sql("""create view p as select hd,jcd,rno,combination lane,payout from read_parquet('data/parquet/payouts_*.parquet',union_by_name=true) where ticket_type='tansho'""")
c.sql("""create table b as select o.*, coalesce(p.payout,0) pay, substr(o.hd,1,6) m from o
 join (select distinct hd,jcd,rno from p) r using(hd,jcd,rno) left join p using(hd,jcd,rno,lane) where o.odds>=100""")
q = lambda s: print(c.sql(s).df().to_string(index=False))
print("== 全体 / 直近12か月"); q("select count(*) n, sum((pay>0)::int) hits, round(sum(pay)/(count(*)*100.0),3) roi from b")
q("select count(*) n, sum((pay>0)::int) hits, round(sum(pay)/(count(*)*100.0),3) roi from b where hd>='20251201'")
print("== 月別"); mm = c.sql("select m, count(*) n, sum((pay>0)::int) hits, round(sum(pay)/(count(*)*100.0),3) roi, sum(pay)-count(*)*100 pl from b group by m order by m").df(); print(mm.to_string(index=False))
l = mm[mm.m >= '202512']; print(f"直近12か月 勝ち月 {(l.roi>1).sum()}/{len(l)}")
print("== 艇番別"); q("select lane, count(*) n, sum((pay>0)::int) hits, round(sum(pay)/(count(*)*100.0),3) roi from b group by lane order by lane")
print("== 当たり上位を除くと"); 
pays = c.sql("select pay from b where pay>0 order by pay desc").df().pay.tolist(); n = c.sql("select count(*) from b").fetchall()[0][0]
for k in (1,3,5): print(f"上位{k}本を除く 回収率 {sum(pays[k:])/(n*100):.3f}")
