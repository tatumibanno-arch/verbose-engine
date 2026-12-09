"""万舟・1号艇が飛ぶ条件の記述統計（notes/search/2026-12-09-arare-plan.md）。回収率は見ない。"""
import duckdb, pandas as pd, sys
sys.path.insert(0, "scripts"); import common
P = "data/parquet"; c = duckdb.connect()
c.sql(f"""create table e as select hd, lpad(jcd::varchar,2,'0') jcd, rno::int rno, lane::int lane, grade, close_time, race_name,
  try_cast(json_extract_string(data,'$.age') as int) age, try_cast(json_extract_string(data,'$.weight') as double) wt,
  try_cast(json_extract_string(data,'$.national_win_rate') as double) nw
  from read_parquet('{P}/entries_*.parquet', union_by_name=true) where hd between '20240101' and '20261130'""")
c.sql(f"""create table p as select hd, lpad(jcd::varchar,2,'0') jcd, rno::int rno, any_value(combination) w3, sum(payout) p3
  from read_parquet('{P}/payouts_*.parquet', union_by_name=true) where ticket_type='sanrensho' and hd between '20240101' and '20261130' group by all""")
c.sql(f"""create table b as select hd, lpad(jcd::varchar,2,'0') jcd, rno::int rno,
  any_value(try_cast(json_extract_string(data,'$.wind_speed') as double)) ws, any_value(try_cast(json_extract_string(data,'$.wave_height') as double)) wv,
  any_value(json_extract_string(data,'$.weather')) wx from read_parquet('{P}/beforeinfo_*.parquet', union_by_name=true) group by all""")
c.sql("create table o as select hd,jcd,rno, sum((grade='A1')::int) a1o, max(nw) nwo from e where lane>1 group by all")
df = c.sql("""select p.*, e1.grade g1, e1.age a1, e1.wt wt1, e1.nw n1, e1.close_time ct, e1.race_name rn, o.a1o, o.nwo, b.ws, b.wv, b.wx
  from p join e e1 on e1.hd=p.hd and e1.jcd=p.jcd and e1.rno=p.rno and e1.lane=1
  left join o on o.hd=p.hd and o.jcd=p.jcd and o.rno=p.rno left join b on b.hd=p.hd and b.jcd=p.jcd and b.rno=p.rno""").df()
f = df.w3.str.split("-", expand=True)
df["man"] = df.p3 >= 10000; df["w1"] = f[0] == "1"; df["out1"] = ~(f[0] == "1") & ~(f[1] == "1") & ~(f[2] == "1")
print(f"全 {len(df):,}R 万舟 {df.man.mean():.1%} ①1着 {df.w1.mean():.1%} ①3着外 {df.out1.mean():.1%}\n")
def show(name, key, min_n=500, order=None):
    g = df.groupby(key).agg(n=("man", "size"), 万舟=("man", "mean"), 一着=("w1", "mean"), 圏外=("out1", "mean"))
    g = g[g.n >= min_n]
    if order == "man": g = g.sort_values("万舟", ascending=False)
    print(f"== {name}"); print((g.assign(万舟=g.万舟*100, 一着=g.一着*100, 圏外=g.圏外*100)).round(1).to_string()); print()
df["場"] = df.jcd.map(common.VENUES); show("場", "場", order="man")
show("レース番号", "rno")
df["時"] = pd.to_numeric(df.ct.str[:2], errors="coerce"); show("締切の時", "時")
df["月"] = df.hd.str[4:6]; show("月", "月")
def rk(s):
    s = str(s)
    for k in ["準優", "優勝戦", "ドリーム", "選抜", "特選", "予選", "一般"]:
        if k in s: return k
    return "その他"
df["レース名"] = df.rn.map(rk); show("レース名", "レース名", min_n=200)
show("①の級", "g1")
df["①年齢"] = pd.cut(df.a1, [0, 25, 30, 40, 50, 99], labels=["〜25", "26-30", "31-40", "41-50", "51〜"]); show("①の年齢", "①年齢")
df["①体重"] = pd.cut(df.wt1, [0, 50, 52, 54, 56, 99], labels=["〜50", "50-52", "52-54", "54-56", "56〜"]); show("①の体重", "①体重")
df["①勝率"] = pd.cut(df.n1, [0, 4, 5, 6, 7, 8, 99], labels=["〜4", "4-5", "5-6", "6-7", "7-8", "8〜"]); show("①の全国勝率", "①勝率")
show("②〜⑥のA1の数", "a1o")
df["差"] = pd.cut(df.n1 - df.nwo, [-99, -2, -1, 0, 1, 2, 99], labels=["外が2以上上", "外が1-2上", "外が0-1上", "①が0-1上", "①が1-2上", "①が2以上上"]); show("①の勝率−外の最強の勝率", "差")
df["風"] = pd.cut(df.ws, [-1, 1, 3, 5, 7, 99], labels=["0-1m", "2-3m", "4-5m", "6-7m", "8m〜"]); show("風速（2025-04〜）", "風", min_n=200)
df["波"] = pd.cut(df.wv, [-1, 1, 3, 5, 9, 99], labels=["0-1cm", "2-3cm", "4-5cm", "6-9cm", "10cm〜"]); show("波高（2025-04〜）", "波", min_n=200)
show("天気（2025-04〜）", "wx", min_n=200)
