"""今日の「展開がつく番組」を探す（2026-12-30）。判断材料のみ。前夜〜当日朝に分かる情報＋今の3連単オッズ。

    python scripts/analysis/ana_tenkai_today.py [何分後から=20] [何分後まで=300] [オッズを見る上位数=14]

点数の付け方（大きいほど展開がつく）:
  ①が弱い: 1コース逃げ率が低い・まくられ率が高い・B級
  攻め役 k(3〜5): その枠からのまくり＋まくり差し勝ち率が高い、モーターがレース内上位、今節STが内隣より速い
  外の恵まれ役 k+1: まくり差し勝ち率・モーター
  進入を動かす常習の選手がいる
その上で、今のオッズで攻め役の頭が売れすぎていない（20%以下）ものを残す。
"""
import subprocess, re, sys, glob, datetime as dt
import numpy as np, pandas as pd, duckdb
sys.path.insert(0, "scripts")
from ingest import parse_schedule_text
from common import VENUES
import scrape_web as sw
JST = dt.timezone(dt.timedelta(hours=9)); now = dt.datetime.now(JST); hd = now.strftime("%Y%m%d")
a0, a1, TOP = (int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])) if len(sys.argv) > 3 else (20, 300, 14)
t = subprocess.run(["7z", "x", "-so", f"data/lzh_cache/B/b{hd[2:]}.lzh"], capture_output=True).stdout.decode("cp932", "replace")
e = pd.DataFrame(parse_schedule_text(t)); e["racer_no"] = e.racer_no.astype(int)
rows = []
for f in sorted(glob.glob("data/lzh_cache/K/k*.lzh")):
    d = "20" + f[-10:-4]
    if not ((now - dt.timedelta(days=7)).strftime("%Y%m%d") <= d < hd): continue
    k = subprocess.run(["7z", "x", "-so", f], capture_output=True).stdout.decode("cp932", "replace"); jcd = None
    for line in k.splitlines():
        m = re.match(r"^(\d{2})KBGN", line)
        if m: jcd = m.group(1); continue
        m = re.match(r"^\s{2}(\S{2})\s+([1-6])\s(\d{4})\s.*?(\d\.\d\d)\s+([1-6])\s+(\S+)", line)
        if m and jcd:
            st = m.group(6); rows.append((jcd, int(m.group(3)), np.nan if st[0] in "FL" else float(st)))
meet = pd.DataFrame(rows, columns=["jcd", "racer_no", "st"]).groupby(["jcd", "racer_no"]).st.agg(ms="mean", mn="size").reset_index()
e = e.merge(meet, on=["jcd", "racer_no"], how="left")
c = duckdb.connect(); P = "data/parquet"
h = c.sql(f"""select cast(json_extract(r.data,'$.racer_number') as int) racer_no, cast(json_extract(r.data,'$.entrance_position') as int) lane, count(*) n,
  avg(case when r.position=1 and k.kimarite='逃げ' then 1.0 else 0 end) ng, avg(case when coalesce(r.position,9)<>1 and k.kimarite in ('まくり','まくり差し') then 1.0 else 0 end) lmk,
  avg(case when r.position=1 and k.kimarite='まくり' then 1.0 else 0 end) mk, avg(case when r.position=1 and k.kimarite='まくり差し' then 1.0 else 0 end) mz
  from '{P}/results_*.parquet' r join '{P}/kimarite_*.parquet' k on k.hd=r.hd and k.jcd=cast(r.jcd as int) and k.rno=r.rno
  where r.hd>=strftime(strptime('{hd}','%Y%m%d') - interval 365 day,'%Y%m%d') group by 1,2 having count(*)>=8""").df()
e = e.merge(h, on=["racer_no", "lane"], how="left")
mv = set(c.sql(f"""select cast(json_extract(data,'$.racer_number') as int) r from '{P}/results_*.parquet' where hd>=strftime(strptime('{hd}','%Y%m%d') - interval 365 day,'%Y%m%d')
 and lane>=4 and json_extract(data,'$.entrance_position') is not null group by 1 having count(*)>=15 and avg(case when cast(json_extract(data,'$.entrance_position') as int)<=lane-2 then 1.0 else 0 end)>=0.8""").df().r)
e["mrank"] = e.groupby(["jcd", "rno"]).motor_2ren_rate.rank(ascending=False, method="min")
lo = (now + dt.timedelta(minutes=a0)).strftime("%H:%M"); hi = (now + dt.timedelta(minutes=a1)).strftime("%H:%M")
cand = []
for (jcd, rno), g in e.groupby(["jcd", "rno"]):
    ct = g.close_time.iloc[0]
    if not (lo <= ct <= hi) or len(g) < 6: continue
    g = g.set_index("lane"); one = g.loc[1]
    weak = (0.52 - np.nan_to_num(one.ng, nan=.52)) * 3 + (np.nan_to_num(one.lmk, nan=.16) - .16) * 3 + (one.grade in ("B1", "B2")) * .3
    best = None
    for k in (3, 4, 5):
        r, inn = g.loc[k], g.loc[k - 1]
        att = (np.nan_to_num(r.mk) + np.nan_to_num(r.mz)) * 4 + (r.mrank <= 2) * .25 + (np.nan_to_num(inn.ms - r.ms) >= .03) * .3 + (r.grade == "A1") * .15
        nxt = g.loc[k + 1]; ben = np.nan_to_num(nxt.mz) * 3 + (nxt.mrank <= 2) * .15
        s = att + ben * .5
        if best is None or s > best[0]: best = (s, k, att, ben)
    mvr = [int(l) for l in g.index if l >= 3 and g.loc[l].racer_no in mv]
    score = weak + best[0] + (0.4 if mvr else 0)
    cand.append((score, ct, jcd, rno, best[1], weak, best[2], best[3], mvr, g))
cand.sort(key=lambda x: -x[0])
print(f"{now:%H:%M} 対象 {lo}〜{hi} の {len(cand)} レース。展開の点数上位 {TOP} のオッズを確認")
for score, ct, jcd, rno, k, weak, att, ben, mvr, g in cand[:TOP]:
    hh = subprocess.run(["curl", "-sS", "-f", "-m", "60", f"{sw.BASE}odds3t?jcd={jcd}&hd={hd}&rno={rno}"], capture_output=True).stdout.decode("utf-8", "replace")
    q = {cb.replace("-", ""): 1 / o for _, cb, o, _ in sw.parse_odds3t(hh) if o}
    one, r, nx = g.loc[1], g.loc[k], g.loc[k + 1]
    head = f"{ct} {VENUES[jcd]}{rno}R 点数{score:.2f} | ①{one.racer_name}({one.grade}) 逃げ{np.nan_to_num(one.ng):.0%} まくられ{np.nan_to_num(one.lmk):.0%} | 攻め役{k} {r.racer_name}({r.grade}) まくり{np.nan_to_num(r.mk):.0%} まくり差し{np.nan_to_num(r.mz):.0%} モーター{r.motor_2ren_rate:.0f}% 今節ST{r.ms:.2f}(内隣{g.loc[k-1].ms:.2f}) | 外{k+1} {nx.racer_name}({nx.grade}) まくり差し{np.nan_to_num(nx.mz):.0%} モーター{nx.motor_2ren_rate:.0f}%" + (f" | 前付け常習: {mvr}号艇" if mvr else "")
    if len(q) < 100: print(head, "| オッズ未発売"); continue
    S = sum(q.values()); sh = lambda i: sum(v for cc, v in q.items() if cc[0] == str(i)) / S
    pats = [f"{k}{k+1}", f"{k+1}{k}"]
    hi_ = sorted([(1 / v, cc) for cc, v in q.items() if cc[:2] in pats and 1 / v >= 100])[:5]
    print(head, f"| 頭シェア ①{sh(1):.0%} {k}:{sh(k):.0%} {k+1}:{sh(k+1):.0%} | 万舟の候補 " + " ".join(f"{cc[0]}-{cc[1]}-{cc[2]}:{o:.0f}" for o, cc in hi_))
