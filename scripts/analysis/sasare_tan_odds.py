"""①差され×②差し → 単勝②のオッズ別（notes/search/2026-12-08-sasare5-plan.md）"""
src = open('scripts/analysis/sasare_2head_3rd.py').read().split('PICK = ')[0].replace('print("races"', '_=("races"')
exec(src)
c.sql("create table od as select hd,jcd,rno,odds from read_parquet('data/parquet/odds_*.parquet',union_by_name=true) where ticket_type='tansho' and combination='2'")
c.sql("create table tp as select hd,jcd,rno,payout from read_parquet('data/parquet/payouts_*.parquet',union_by_name=true) where ticket_type='tansho' and combination='2'")
c.sql("create table b as select f.hd,f.jcd,f.rno,o.odds,coalesce(t.payout,0) pay from fin f join od o using(hd,jcd,rno) left join tp t using(hd,jcd,rno) where f.hd between '20250501' and '20261113' and o.odds>0")
def show(w, name, months=True):
    rows = c.sql(f"select substr(hd,1,6) ym,count(*),sum(pay),sum((pay>0)::int),list(pay) from b where {w} group by 1 order by 1").fetchall()
    for per, lo, hi in (("探す 2025-05〜12", "202505", "202512"), ("確かめる 2026-01〜11", "202601", "202611")):
        sel = [x for x in rows if lo <= x[0] <= hi]; n = sum(x[1] for x in sel); pay = sum(x[2] for x in sel); hit = sum(x[3] for x in sel)
        if not n: continue
        mon = [(x[0], x[2]/(x[1]*100)) for x in sel]; allp = sorted([v for x in sel for v in x[4] if v], reverse=True)
        print(f"{name} | {per}: {n}R 的中{hit}({hit/n:.1%}) 回収{pay/(n*100):.3f} 勝ち月{sum(r>1 for _,r in mon)}/{len(mon)} 最悪月{min(r for _,r in mon):.2f} 上位1抜き{(pay-sum(allp[:1]))/(n*100):.3f} 上位3抜き{(pay-sum(allp[:3]))/(n*100):.3f}")
        if months and per.startswith("確かめる"): print("   月別: " + " ".join(f"{m[2:]}:{r:.2f}" for m, r in mon))
show("true", "全部")
for t in (3, 4, 5): show(f"odds>={t}", f"{t}.0倍以上")
print("--- 参考（帯）")
for lo, hi in ((0,2),(2,3),(3,4),(4,5),(5,7),(7,10),(10,999)): show(f"odds>={lo} and odds<{hi}", f"{lo}〜{hi}倍", False)
