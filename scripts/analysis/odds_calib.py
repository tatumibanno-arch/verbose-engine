"""オッズ帯ごとの的中率・回収率と、出目ごとの回収率（計画: notes/search/2026-12-06-odds-calib-plan.md）"""
import duckdb, sys
c = duckdb.connect()
c.sql("""create table w as
select lpad(cast(jcd as varchar),2,'0') jcd, hd, rno, combination, payout from read_parquet('data/parquet/payouts_202[3-6].parquet')
where ticket_type='sanrensho'""")
c.sql("""create table o as
select hd, lpad(cast(jcd as varchar),2,'0') jcd, rno, combination, odds from read_parquet('data/parquet/odds_202[56].parquet')
where ticket_type='sanrensho' and odds>0""")
out = []
def p(s=''): out.append(s); print(s)
# 1. オッズ帯
c.sql("""create table j as select o.*, coalesce(w.payout,0) pay from o
 join (select distinct hd,jcd,rno from w) r using(hd,jcd,rno)
 left join w using(hd,jcd,rno,combination)""")
bands = [(1,3),(3,6),(6,10),(10,20),(20,50),(50,100),(100,200),(200,500),(500,1000),(1000,100000)]
p('## 1. 3連単 オッズ帯ごと（2025-03〜2026-11、締切時オッズで帯分け、払戻は確定配当）'); p()
p('| オッズ帯 | 組み合わせ数 | オッズから見た確率 | 実際に来た率 | 実際÷オッズ | 回収率 |'); p('|---|---|---|---|---|---|')
for lo, hi in bands:
    n, imp, act, roi = c.sql(f"select count(*), avg(1/odds), avg((pay>0)::int), sum(pay)/(count(*)*100.0) from j where odds>={lo} and odds<{hi}").fetchall()[0]
    p(f'| {lo}〜{hi if hi<100000 else ""}倍 | {n:,} | {imp*100:.2f}% | {act*100:.2f}% | {act/imp:.2f} | {roi:.3f} |')
p()
# 2. 出目
for name, frm in [('3年 2023-12〜2026-11', '20231201'), ('直近1年 2025-12〜2026-11', '20251201')]:
    nr = c.sql(f"select count(distinct hd||jcd||rno) from w where hd>='{frm}' and hd<='20261130'").fetchall()[0][0]
    rows = c.sql(f"""select combination, count(*) n, sum(payout) s from w where hd>='{frm}' and hd<='20261130'
      group by 1 order by s desc""").fetchall()
    p(f'## 2. 出目ごと（{name}、{nr:,}レース。毎レース100円買った場合）'); p()
    p('| 順位 | 出目 | 出た率 | 平均配当 | 回収率 |'); p('|---|---|---|---|---|')
    for i, (cb, n, s) in enumerate(rows[:10], 1):
        p(f'| {i} | {cb} | {n/nr*100:.2f}% | {s/n:,.0f}円 | {s/(nr*100):.3f} |')
    p(f'| … | 最下位 {rows[-1][0]} | {rows[-1][1]/nr*100:.3f}% | {rows[-1][2]/rows[-1][1]:,.0f}円 | {rows[-1][2]/(nr*100):.3f} |')
    p()
open(sys.argv[1], 'w').write('\n'.join(out) + '\n')
