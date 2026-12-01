"""追加の BOATCAST 取り直し（1件ずつ、間隔1.5秒）。対象:
 (a) DB で速すぎる外れ値のあるレース全部、(b) 遅すぎる外れ値から無作為15レース、(c) 同じ日・場で6艇の lap が同一の2組、
 (d) DB に oriten が無いレース（江戸川以外）から無作為: 津 2025-09 以前10、2024-03-01〜10 の5、その他25。seed=7。
生テキストも保存（見出し行の確認用）。出力: oriten_extra.jsonl"""
import json, random, sqlite3, subprocess, sys, time
from pathlib import Path
import pandas as pd
sys.path.insert(0, "/home/user/verbose-engine/scripts")
import scrape_oriten
OUT = Path(__file__).resolve().parent
rng = random.Random(7)
o = pd.read_csv(OUT / "db_oriten_outliers.csv", dtype={"hd": str, "jcd": str})
fast = o[o.side == "fast"][["hd", "jcd", "rno"]].drop_duplicates().values.tolist()
slow = o[o.side == "slow"][["hd", "jcd", "rno"]].drop_duplicates().values.tolist(); slow = rng.sample(slow, 15)
dup = pd.read_csv(OUT / "db_oriten_dup_lap.csv", dtype={"hd": str, "jcd": str})[["hd", "jcd", "rno"]].values.tolist()
con = sqlite3.connect("file:/home/user/verbose-engine/data/boatrace.db?mode=ro", uri=True)
e = pd.read_sql_query("select distinct hd,jcd,rno from results where hd between '20240301' and '20261130' and jcd<>'03'", con)
oo = pd.read_sql_query("select distinct hd,jcd,rno from oriten where hd between '20240301' and '20261130'", con).assign(x=1)
mi = e.merge(oo, how="left"); mi = mi[mi.x.isna()]
tsu = mi[(mi.jcd == "09") & (mi.hd < "20251001")].values.tolist(); early = mi[mi.hd < "20240311"].values.tolist()
rest = mi[~((mi.jcd == "09") & (mi.hd < "20251001")) & (mi.hd >= "20240311")].values.tolist()
miss = [x[:3] for x in rng.sample(tsu, 10) + rng.sample(early, 5) + rng.sample(rest, 25)]
targets = [("fast_outlier", *x) for x in fast] + [("slow_outlier", *x) for x in slow] + [("dup_lap", *x) for x in dup] + [("db_missing", *x) for x in miss]
jf = OUT / "oriten_extra.jsonl"; done = set()
if jf.exists(): done = {(d["why"], d["hd"], d["jcd"], d["rno"]) for d in map(json.loads, jf.read_text().splitlines())}
with jf.open("a") as f:
    for why, hd, jcd, rno in targets:
        rno = int(rno)
        if (why, hd, jcd, rno) in done: continue
        url = scrape_oriten.URL.format(j=jcd, d=hd, r=rno)
        raw = subprocess.run(["curl", "-sS", "-m", "25", "-A", "Mozilla/5.0", url], capture_output=True, timeout=40).stdout.decode("utf-8", "replace")
        _, rows = scrape_oriten.fetch((hd, jcd, rno)); time.sleep(1.5)
        f.write(json.dumps({"why": why, "hd": hd, "jcd": jcd, "rno": rno, "raw": raw[:2000], "rows": rows}, ensure_ascii=False) + "\n"); f.flush()
        print(why, hd, jcd, rno, "ok" if rows else rows, flush=True)
        time.sleep(1.5)
