"""攻める艇×守る艇×スタート差（notes/search/2026-12-09-attack-plan.md）: 前日までの365日のコース別成績を作る"""
import duckdb, numpy as np, pandas as pd, pickle
SC = "/tmp/claude-0/-home-user-verbose-engine/968008a0-6ecf-5641-a3ff-006912b41722/scratchpad"
c = duckdb.connect(); P = "data/parquet"
c.sql(f"""create table r as select hd, lpad(jcd::varchar,2,'0') jcd, rno::int rno, lane::int lane, strptime(hd,'%Y%m%d')::date d,
  try_cast(json_extract_string(data,'$.racer_number') as int) racer, try_cast(json_extract_string(data,'$.entrance_position') as int) course,
  try_cast(json_extract_string(data,'$.st_timing') as double) st, position
  from read_parquet('{P}/results_*.parquet', union_by_name=true) where hd between '20230101' and '20261130'""")
c.sql(f"create table k as select hd, lpad(jcd::varchar,2,'0') jcd, rno::int rno, any_value(kimarite) kimarite from read_parquet('{P}/kimarite_*.parquet') where hd<='20261130' group by all")
c.sql("create table wc as select hd,jcd,rno, min(course) wcourse from r where position=1 group by all")
c.sql("""create table h as select r.racer, r.course, r.d,
  (r.position=1 and k.kimarite='まくり')::int wm, (r.position=1 and k.kimarite='差し')::int ws, (r.position=1 and k.kimarite='まくり差し')::int wms,
  (w.wcourse>r.course and k.kimarite='まくり')::int bm, (w.wcourse>r.course and k.kimarite='差し')::int bs, (w.wcourse>r.course and k.kimarite='まくり差し')::int bms,
  case when r.st between -0.1 and 1 then r.st end st
  from r join k using(hd,jcd,rno) join wc w using(hd,jcd,rno) where r.racer is not null and r.course between 1 and 6""")
c.sql("create table tg as select hd,jcd,rno,lane,racer,d from r where hd>='20240101' and lane between 1 and 6 and racer is not null")
st = c.sql("""select t.hd,t.jcd,t.rno,t.lane, count(h.racer) n, coalesce(sum(wm),0) wm, coalesce(sum(ws),0) ws, coalesce(sum(wms),0) wms,
  coalesce(sum(bm),0) bm, coalesce(sum(bs),0) bs, coalesce(sum(bms),0) bms, avg(h.st) ast
  from tg t left join h on h.racer=t.racer and h.course=t.lane and h.d < t.d and h.d >= t.d - interval 365 day group by all""").df()
pay = c.sql(f"""select hd, lpad(jcd::varchar,2,'0') jcd, rno::int rno,
  first(combination) filter (where ticket_type='tansho') tw, sum(payout) filter (where ticket_type='tansho') tp,
  first(combination) filter (where ticket_type='nirensho') w2, sum(payout) filter (where ticket_type='nirensho') p2,
  first(combination) filter (where ticket_type='sanrensho') w3, sum(payout) filter (where ticket_type='sanrensho') p3
  from read_parquet('{P}/payouts_*.parquet',union_by_name=true) where hd between '20240101' and '20261130' group by all having w3 is not null and tw is not null""").df()
pay = pay.sort_values(["hd","jcd","rno"]).reset_index(drop=True); pay["i"] = np.arange(len(pay)); N = len(pay)
st = st.merge(pay[["hd","jcd","rno","i"]], on=["hd","jcd","rno"])
A = {}
for col in ["n","wm","ws","wms","bm","bs","bms","ast"]:
    a = np.full((N, 7), np.nan if col=="ast" else 0.0); a[st.i.values, st.lane.values] = st[col].values; A[col] = a
pickle.dump((pay, A), open(f"{SC}/attack.pkl", "wb")); print(N, "races")
