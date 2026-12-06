"""SG・G1（A1 の割合70%以上の日）の全レースで 3連単 1-2-3 を1点。計画: notes/search/2026-12-06-g1-123-plan.md"""
import duckdb, sys
c = duckdb.connect()
c.sql("""create table d as select hd, lpad(cast(jcd as varchar),2,'0') jcd, avg((grade='A1')::int) a1
from read_parquet('data/parquet/entries_20*.parquet') where hd>='20150101' group by 1,2""")
c.sql("""create table p as select hd, lpad(cast(jcd as varchar),2,'0') jcd, rno, combination, payout
from read_parquet('data/parquet/payouts_20*.parquet') where ticket_type='sanrensho' and hd>='20150101'""")
c.sql("create table r as select p.*, d.a1>=0.7 g from p join d using(hd,jcd)")
out = []
def pr(s=''): out.append(s); print(s)
def summ(name, f, t):
    pr(f'## {name}（{f}〜{t}）'); pr()
    pr('| 対象 | レース | 1-2-3 的中 | 的中率 | 平均配当 | 回収率 |'); pr('|---|---|---|---|---|---|')
    for lab, cond in [('SG・G1', 'g'), ('それ以外', 'not g'), ('全部', 'true')]:
        n, h, s = c.sql(f"select count(*), sum((combination='1-2-3')::int), sum(case when combination='1-2-3' then payout else 0 end) from r where hd between '{f}' and '{t}' and {cond}").fetchall()[0]
        pr(f'| {lab} | {n:,} | {h:,} | {h/n*100:.1f}% | {s/h:,.0f}円 | {s/(n*100):.3f} |')
    pr()
    rows = c.sql(f"""select substr(hd,1,6) m, count(*) n, sum((combination='1-2-3')::int) h, sum(case when combination='1-2-3' then payout else 0 end)/(count(*)*100.0) roi
      from r where g and hd between '{f}' and '{t}' group by 1 order by 1""").fetchall()
    w = sum(1 for x in rows if x[3] > 1)
    worst = min(rows, key=lambda x: x[3])
    pr(f'SG・G1 の月ごと: 勝ち月 {w}/{len(rows)}、最悪月 {worst[0]}（{worst[3]:.2f}）')
    pr(); pr('| 月 | レース | 的中 | 回収 |'); pr('|---|---|---|---|')
    for m, n, h, roi in rows: pr(f'| {m} | {n} | {h} | {roi:.2f} |')
    pr()
summ('3年', '20231201', '20261130')
summ('直近1年', '20251201', '20261130')
# 参考: 年ごと
pr('## 参考: 年ごと（SG・G1 の 1-2-3）'); pr(); pr('| 年 | レース | 的中率 | 回収 |'); pr('|---|---|---|---|')
for y, n, h, roi in c.sql("""select substr(hd,1,4), count(*), avg((combination='1-2-3')::int), sum(case when combination='1-2-3' then payout else 0 end)/(count(*)*100.0)
  from r where g group by 1 order by 1""").fetchall():
    pr(f'| {y} | {n:,} | {h*100:.1f}% | {roi:.3f} |')
open(sys.argv[1], 'w').write('\n'.join(out) + '\n')
