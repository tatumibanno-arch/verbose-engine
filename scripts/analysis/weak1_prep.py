"""①が負けやすいのにオッズに出ていない情報探し: 特徴量づくり（notes/search/2026-12-08-weak1-plan.md）"""
import duckdb, numpy as np, pandas as pd, json
SC = "/tmp/claude-0/-home-user-verbose-engine/968008a0-6ecf-5641-a3ff-006912b41722/scratchpad"
c = duckdb.connect(); P = "data/parquet"
# 払戻
pay = c.sql(f"""select hd, lpad(jcd::varchar,2,'0') jcd, rno::int rno,
  first(combination) filter (where ticket_type='tansho') tw, sum(payout) filter (where ticket_type='tansho') tp,
  first(combination) filter (where ticket_type='nirensho') w2, sum(payout) filter (where ticket_type='nirensho') p2,
  first(combination) filter (where ticket_type='sanrensho') w3, sum(payout) filter (where ticket_type='sanrensho') p3
  from read_parquet('{P}/payouts_*.parquet',union_by_name=true) where hd between '20240101' and '20261130' group by all having w3 is not null and tw is not null""").df()
# 番組表
e = c.sql(f"""select hd, lpad(jcd::varchar,2,'0') jcd, rno::int rno, lane::int lane, racer_no::int racer, grade,
  try_cast(json_extract_string(data,'$.national_win_rate') as double) nwr, try_cast(json_extract_string(data,'$.local_win_rate') as double) lwr,
  try_cast(json_extract_string(data,'$.motor_2ren_rate') as double) mot, try_cast(json_extract_string(data,'$.boat_2ren_rate') as double) boat,
  try_cast(json_extract_string(data,'$.age') as double) age, try_cast(json_extract_string(data,'$.weight') as double) wt,
  json_extract_string(data,'$.series_results') ser, json_extract_string(data,'$.race_name') rn
  from read_parquet('{P}/entries_*.parquet',union_by_name=true) where hd between '20240101' and '20261130'""").df()
e = e.drop_duplicates(["hd","jcd","rno","lane"])
G = {"A1":4,"A2":3,"B1":2,"B2":1}; e["g"] = e.grade.map(G)
def seravg(s):
    d = [int(ch) for ch in (s or "") if ch.isdigit()]
    return np.mean(d) if d else np.nan
e["ser"] = e.ser.map(seravg)
w = e.pivot_table(index=["hd","jcd","rno"], columns="lane", values=["nwr","g","mot","racer"], aggfunc="first")
one = e[e.lane==1].set_index(["hd","jcd","rno"])
F = pd.DataFrame(index=one.index)
F["①級"] = one.g; F["①全国勝率"] = one.nwr; F["①当地勝率"] = one.lwr; F["①当地−全国"] = one.lwr - one.nwr
F["①モーター"] = one.mot; F["①ボート"] = one.boat; F["①年齢"] = one.age; F["①体重"] = one.wt; F["①節間平均着"] = one.ser
oth = w["nwr"][[2,3,4,5,6]]
F["他の最大勝率−①"] = oth.max(axis=1).reindex(F.index) - F["①全国勝率"]
F["①の勝率順位"] = w["nwr"].rank(axis=1, ascending=False)[1].reindex(F.index)
F["②〜⑥A級数"] = (w["g"][[2,3,4,5,6]] >= 3).sum(axis=1).reindex(F.index)
F["②勝率"] = w["nwr"][2].reindex(F.index); F["③勝率"] = w["nwr"][3].reindex(F.index)
F["他の最大モーター−①"] = w["mot"][[2,3,4,5,6]].max(axis=1).reindex(F.index) - F["①モーター"]
F = F.reset_index(); F = F.merge(e[e.lane==1][["hd","jcd","rno","racer"]], on=["hd","jcd","rno"])
F["d"] = pd.to_datetime(F.hd); F["racer"] = F.racer.astype("int64")
# 期別成績（算出期間の最終日+15日より後のレースだけ）
rs = c.sql(f"select hd, racer_no::int racer, data from read_parquet('{P}/racer_stats_*.parquet',union_by_name=true) where hd>='20230101'").df()
def g(dd, k):
    v = dd.get(k); 
    try: return float(v)
    except: return np.nan
rows = []
for hd, rc, dt in rs.itertuples(index=False):
    dd = json.loads(dt)
    fs = sum(g(dd, f"c{i}_F") or 0 for i in range(1,7) if not np.isnan(g(dd, f"c{i}_F")))
    rows.append((pd.Timestamp(hd) + pd.Timedelta(days=15), rc, g(dd,"c1_win_rate"), g(dd,"c1_top2_rate"), g(dd,"c1_avg_st"), g(dd,"c1_avg_start_rank"),
                 g(dd,"c1_starts"), fs, g(dd,"ability") - g(dd,"ability_prev"), 1.0 if str(dd.get("sex"))=="2" else 0.0))
rs = pd.DataFrame(rows, columns=["avail","racer","①期1コース1着率","①期1コース2連率","①期1コース平均ST","①期1コーススタート順","①期1コース出走数","①期F数","①能力差(前期比)","①女子"]).sort_values("avail"); rs["racer"] = rs.racer.astype("int64"); rs["avail"] = rs.avail.astype(F.d.dtype)
F = F.sort_values("d")
F = pd.merge_asof(F, rs, left_on="d", right_on="avail", by="racer", direction="backward").drop(columns="avail")
# 過去の着順（前日まで365日）
c.sql(f"""create table r as select hd, lpad(jcd::varchar,2,'0') jcd, rno::int rno, strptime(hd,'%Y%m%d')::date d,
  try_cast(json_extract_string(data,'$.racer_number') as int) racer, try_cast(json_extract_string(data,'$.entrance_position') as int) course, position
  from read_parquet('{P}/results_*.parquet',union_by_name=true) where hd between '20230101' and '20261130'""")
c.sql(f"create table k as select hd, lpad(jcd::varchar,2,'0') jcd, rno::int rno, kimarite from read_parquet('{P}/kimarite_*.parquet') where hd<='20261130'")
c.register("tg", F[["hd","jcd","rno","racer"]].assign(d=F.d.dt.date))
h = c.sql("""select t.hd,t.jcd,t.rno,
  count(*) filter (where r.course=1) n1,
  avg((r.position=1)::int) filter (where r.course=1) "①1コース1着率(365日)",
  avg((r.position>=4)::int) filter (where r.course=1) "①1コース4着以下率(365日)",
  avg(case when r.course=1 and r.position>1 and k.kimarite in ('まくり','差し','まくり差し') then 1.0 when r.course=1 then 0.0 end) "①1コースまくられ差され率"
  from tg t join r on r.racer=t.racer and r.d < t.d and r.d >= t.d - interval 365 day
  left join k on k.hd=r.hd and k.jcd=r.jcd and k.rno=r.rno group by all""").df()
l10 = c.sql("""with x as (select t.hd,t.jcd,t.rno,r.position, row_number() over (partition by t.hd,t.jcd,t.rno order by r.d desc, r.rno desc) rk
  from tg t join r on r.racer=t.racer and r.d < t.d and r.d >= t.d - interval 60 day where r.position between 1 and 6)
  select hd,jcd,rno, avg(position) "①直近10走平均着" from x where rk<=10 group by all""").df()
F = F.merge(h, on=["hd","jcd","rno"], how="left").merge(l10, on=["hd","jcd","rno"], how="left")
F.loc[F.n1 < 10, ["①1コース1着率(365日)","①1コース4着以下率(365日)","①1コースまくられ差され率"]] = np.nan
F["①1コース出走数(365日)"] = F.n1
F = F.drop(columns=["n1","racer","d"]).merge(pay, on=["hd","jcd","rno"])
F.to_pickle(f"{SC}/weak1.pkl"); print(F.shape); print(F.describe().T.to_string())
