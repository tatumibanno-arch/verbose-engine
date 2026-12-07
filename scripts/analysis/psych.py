"""心理学×ボートレースのネタ集め（notes/search/2026-12-07-psych-plan.md）"""
import duckdb, pandas as pd, numpy as np, json, sqlite3
con = duckdb.connect(); con.execute("create schema s")
for t in ["odds", "payouts", "results", "entries"]:
    con.execute(f"create view s.{t} as select * from read_parquet('data/parquet/{t}_*.parquet', union_by_name=true)")
q = lambda x: con.execute(x).df()
# ---- オッズ×結果（2025-03〜2026-11）
con.execute("""create temp table oc as
 select o.hd,o.jcd,o.rno,o.combination c,o.odds,
   coalesce(p.payout,0) pay
 from s.odds o left join (select hd,jcd,rno,combination,payout from s.payouts where ticket_type='sanrensho') p
   using(hd,jcd,rno,combination)
 where o.ticket_type='sanrensho' and o.odds>0 and o.hd between '20250301' and '20261130'
   and exists (select 1 from s.payouts z where z.ticket_type='sanrensho' and z.hd=o.hd and z.jcd=o.jcd and z.rno=o.rno)""")
print("目の数", q("select count(*) n from oc").n[0])
print("\n== ④ レース番号ごと（回収率％）")
print(q("""select rno, round(100*sum(pay)/(100.0*count(*)),1) 全部の目,
  round(100*sum(pay) filter (where odds>=100)/(100.0*count(*) filter (where odds>=100)),1) 百倍以上,
  round(100*sum(pay) filter (where odds<20)/(100.0*count(*) filter (where odds<20)),1) 二十倍未満
  from oc group by rno order by rno""").to_string(index=False))
print("\n== ⑤ 並び目 vs 同じオッズ帯のほか（回収率％、目の数）")
nar = "('1-2-3','2-3-4','3-4-5','4-5-6','3-2-1','4-3-2','5-4-3','6-5-4')"
print(q(f"""select case when odds<10 then 'a〜10' when odds<30 then 'b10〜30' when odds<100 then 'c30〜100' when odds<300 then 'd100〜300' else 'e300〜' end 帯,
  round(100*sum(pay) filter (where c in {nar})/(100.0*count(*) filter (where c in {nar})),1) 並び目,
  count(*) filter (where c in {nar}) n並び,
  round(100*sum(pay) filter (where c not in {nar})/(100.0*count(*) filter (where c not in {nar})),1) ほか
  from oc group by 1 order by 1""").to_string(index=False))
print(q(f"""select c, round(100*sum(pay)/(100.0*count(*)),1) 回収, round(median(odds),1) オッズ中央 from oc where c in {nar} group by c order by c""").to_string(index=False))
print("\n== ⑦ 週末・給料日（100倍以上の目の回収率％、万舟率％）")
con.execute("create temp table r3 as select hd,jcd,rno,max(payout) p from s.payouts where ticket_type='sanrensho' and hd between '20231201' and '20261130' group by 1,2,3")
for lab, expr in [("土日", "dayofweek(strptime(hd,'%Y%m%d')) in (0,6)"), ("24〜26日", "cast(substr(hd,7,2) as int) between 24 and 26")]:
    a = q(f"select ({expr}) g, round(100*sum(pay) filter (where odds>=100)/(100.0*count(*) filter (where odds>=100)),1) 百倍以上 from oc group by 1 order by 1")
    b = q(f"select ({expr}) g, round(100*avg(case when p>=10000 then 1 else 0 end),1) 万舟率, count(*) n from r3 group by 1 order by 1")
    print(lab); print(a.merge(b, on="g").to_string(index=False))
# ---- ② 1号艇の連敗の後（2023-12〜）
d = q("""select r.hd,r.jcd,r.rno, min(r.lane) filter (where r.position=1) win,
   max(t.payout) filter (where t.combination='1') tan1
  from s.results r left join s.payouts t on t.hd=r.hd and t.jcd=r.jcd and t.rno=r.rno and t.ticket_type='tansho'
  where r.hd between '20231201' and '20261130' group by 1,2,3""").sort_values(["hd","jcd","rno"])
d["tan1"] = d.tan1.fillna(0); d["inw"] = (d.win == 1).fillna(False).astype(bool)
def streak(g):
    s, out = 0, []
    for w in g.inw: out.append(s); s = 0 if w else s+1
    return pd.Series(out, index=g.index)
d["k"] = d.groupby(["hd","jcd"], group_keys=False).apply(streak).clip(upper=4)
print("\n== ② その日その場で1号艇が直前 k レース続けて負けた後")
print(d.groupby("k").agg(n=("inw","size"), イン1着=("inw", lambda x: round(100*x.mean(),1)), 単勝1回収=("tan1", lambda x: round(x.mean(),1))).to_string())
# ---- ③ ホットハンド
e = q("""select e.hd,e.jcd,e.rno,e.lane, json_extract_string(e.data,'$.series_results') sr,
   max(r.position) filter (where true) pos, max(t.payout) tan
  from s.entries e left join s.results r using(hd,jcd,rno,lane)
  left join s.payouts t on t.hd=e.hd and t.jcd=e.jcd and t.rno=e.rno and t.ticket_type='tansho' and t.combination=cast(e.lane as varchar)
  where e.hd between '20231201' and '20261130' group by 1,2,3,4,5""")
e["tan"] = e.tan.fillna(0); e = e[e.pos.notna()]
dig = e.sr.fillna("").str.replace(r"[^1-6]", "", regex=True)
e["hot"] = np.select([dig.str.endswith("111"), dig.str.endswith("11"), dig.str.len() >= 2], ["3連勝中", "2連勝中", "それ以外"], "記録なし")
e["w"] = (e.pos == 1).astype(bool)
print("\n== ③ 今節の直前の連勝（コース別の 1着率％ / 単勝回収率％）")
t = e[e.hot != "記録なし"].groupby(["lane","hot"]).agg(n=("w","size"), 一着=("w", lambda x: round(100*x.mean(),1)), 単勝回収=("tan", lambda x: round(x.mean(),1))).unstack("hot")
print(t.to_string())
print(e[e.hot != "記録なし"].groupby("hot").agg(n=("w","size"), 一着=("w", lambda x: round(100*x.mean(),1)), 単勝回収=("tan", lambda x: round(x.mean(),1))).to_string())
