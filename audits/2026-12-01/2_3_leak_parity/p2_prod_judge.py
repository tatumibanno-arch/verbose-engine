"""監査用: 本番の関数（lap_one.judge、score_one.judge / judge4 / load_static、ml3t.judge）に DB の生データを
レースごとにそのまま入れて、判定（該当・買い目・待ち）を出す。本番のコードは import して呼ぶだけ（変更しない）。
  python p2_prod_judge.py OUT.parquet 20250601 20250630 [--no-ml]
入力: oriten（BOATCAST）、beforeinfo（公式展示・スタ展ST）、entries＋racer_stats（load_static 経由）。
load_static は score_one.DB を p1 の写し（同じ中身＋索引）に差し替えて呼ぶ。"""
import sys, sqlite3, math, time
from pathlib import Path
ROOT = Path("/home/user/verbose-engine")
sys.path.insert(0, str(ROOT / "scripts"))
import lap_one, score_one, ml3t  # noqa: E402
import pandas as pd  # noqa: E402
SP = Path("/tmp/claude-0/-home-user-verbose-engine/968008a0-6ecf-5641-a3ff-006912b41722/scratchpad/audit23")
import os
score_one.DB = Path(os.environ.get("STATIC_DB", str(SP / "static.db")))  # 期別成績の使い始めを変える検証では別の写しを渡す
out, a, b = sys.argv[1], sys.argv[2], sys.argv[3]
use_ml = "--no-ml" not in sys.argv
c = sqlite3.connect("file:/home/user/verbose-engine/data/boatrace.db?mode=ro", uri=True)
o = pd.read_sql("select hd,jcd,rno,lane,lap,mawari,chokusen from oriten where hd between ? and ?", c, params=(a, b))
bi = pd.read_sql("select hd,jcd,rno,lane,exhibition_time,start_st from beforeinfo where hd between ? and ?", c, params=(a, b))
nn = lambda v: None if v is None or (isinstance(v, float) and math.isnan(v)) else v
og = {k: [{kk: nn(vv) for kk, vv in r.items()} for r in g.to_dict("records")] for k, g in o.groupby(["hd", "jcd", "rno"])}
bg = {k: [{kk: nn(vv) for kk, vv in r.items()} for r in g.to_dict("records")] for k, g in bi.groupby(["hd", "jcd", "rno"])}
rows = []; t0 = time.time(); static_day = {}
for (hd, jcd, rno), orows in sorted(og.items()):
    if hd not in static_day:
        static_day = {hd: score_one.load_static(hd)}
    st = static_day[hd].get((jcd, int(rno)), {})
    brows = bg.get((hd, jcd, rno), [])
    r1 = lap_one.judge(orows, brows); r2 = score_one.judge(orows, brows, st); r3 = score_one.judge4(orows, brows, st)
    # ml: 下限 0 で一番の並びと確率を出し、0.16 付近（丸めで境目が分からない）だけ本番の下限 0.16 でもう一度呼ぶ
    r4a = ml3t.judge(orows, brows, st, 0.0) if use_ml else None
    r4 = None
    if r4a and not r4a.get("wait"):
        if r4a["prob"] >= 0.162: r4 = r4a
        elif r4a["prob"] >= 0.158: r4 = ml3t.judge(orows, brows, st, 0.16)
    elif r4a: r4 = r4a
    f = lambda r: "wait" if (r and r.get("wait")) else (r["combo"] if r else "")
    # live_alert.lap_check の待ちの扱い: lap か score が wait なら全部待ち
    live_wait = bool((r1 and r1.get("wait")) or (r2 and r2.get("wait")))
    rows.append(dict(hd=hd, jcd=jcd, rno=int(rno), lap=f(r1), score=f(r2), score4=f(r3), ml=f(r4),
                     ml_best=(r4a or {}).get("combo", "") if r4a and not r4a.get("wait") else "",
                     ml_prob=(r4a or {}).get("prob") if r4a and not r4a.get("wait") else None,
                     score_gap=(r2 or {}).get("gap") if r2 and not r2.get("wait") else None,
                     g34=(r1 or {}).get("g34") if r1 and not r1.get("wait") else None,
                     live_wait=live_wait, n_lap=sum(r["lap"] is not None for r in orows),
                     n_et=sum(r.get("exhibition_time") is not None for r in brows), n_static=len(st)))
pd.DataFrame(rows).to_parquet(out)
print(out, len(rows), round(time.time() - t0), "s")
