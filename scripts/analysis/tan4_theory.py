"""単勝の知らせ（ex141k-1）の理屈チェック: 該当レースで ④がどう勝ったか・③がどうなったか（記述のみ）"""
import sys, duckdb, pandas as pd
sys.path.insert(0, "scripts/analysis"); import ex141k_rules as ex
x = ex.picks("20250601", "20261130"); x = x[x.cand == "ex141k-1-v1"].copy()
x["jcd"] = x.jcd.astype(str).str.zfill(2)
c = duckdb.connect()
k = c.sql("select hd, lpad(jcd::varchar,2,'0') jcd, rno::int rno, kimarite from read_parquet('data/parquet/kimarite_*.parquet') where hd between '20250601' and '20261130'").df()
x = x.merge(k, on=["hd","jcd","rno"], how="left")
sp = x.cb.str.split("-", expand=True); x["w1"] = sp[0].astype(int); x["w2"] = sp[1].astype(int); x["w3"] = sp[2].astype(int)
x["③着"] = x.apply(lambda r: 1 if r.w1==3 else 2 if r.w2==3 else 3 if r.w3==3 else 9, axis=1)
x["①着"] = x.apply(lambda r: 1 if r.w1==1 else 2 if r.w2==1 else 3 if r.w3==1 else 9, axis=1)
print(f"該当 {len(x)}R  回収 {x.pay.sum()/(len(x)*100):.2f}")
print("\n1着の艇:"); print((x.w1.value_counts(normalize=True).sort_index()*100).round(1).to_string())
print("\n④1着のときの決まり手:"); print(x[x.w1==4].kimarite.value_counts().to_string())
print("\n④1着のとき 2着の艇:"); print(x[x.w1==4].w2.value_counts().to_string())
print("\n④1着のとき ①の着（9=4着以下）:"); print(x[x.w1==4]["①着"].value_counts().sort_index().to_string())
print("\n全レースの決まり手（該当レース）:"); print(x.kimarite.value_counts().to_string())
# 比べる: 全レースで④1着のとき
a = c.sql("""select k.kimarite, count(*) n from read_parquet('data/parquet/payouts_*.parquet',union_by_name=true) p
 join (select hd, lpad(jcd::varchar,2,'0') jcd, rno::int rno, kimarite from read_parquet('data/parquet/kimarite_*.parquet')) k
 on p.hd=k.hd and lpad(p.jcd::varchar,2,'0')=k.jcd and p.rno::int=k.rno
 where p.ticket_type='sanrensho' and p.hd between '20250601' and '20261130' and split_part(p.combination,'-',1)='4' group by 1 order by 2 desc""").df()
print("\n参考: 全レースで④1着のときの決まり手:"); print(a.to_string(index=False))
