"""監査用: その4（ml3t）の特徴量が、本番の判定（ml3t.judge が live で作る行）と学習（ml3t.training_frame、本番モデルの学習に使った表）
と検証（scripts/analysis/ml_trifecta_pick.py）で同じになるかを比べる。
本番側: ml3t.build を包んで、judge の中で作られた表をそのまま取り出す（予測の前で止める）。入力は DB の生データ＋score_one.load_static。
  python p8_ml_features.py 202611     # 月ごと。出力 scratchpad/audit23/mlf/serve_YYYYMM.parquet"""
import sys, sqlite3, math, os
from pathlib import Path
sys.path.insert(0, "/home/user/verbose-engine/scripts")
import pandas as pd, score_one, ml3t  # noqa: E402
SP = Path("/tmp/claude-0/-home-user-verbose-engine/968008a0-6ecf-5641-a3ff-006912b41722/scratchpad/audit23")
score_one.DB = SP / "static.db"
ym = sys.argv[1]
c = sqlite3.connect("file:/home/user/verbose-engine/data/boatrace.db?mode=ro", uri=True)
o = pd.read_sql("select hd,jcd,rno,lane,lap,mawari,chokusen from oriten where hd between ? and ?", c, params=(ym + "01", ym + "31"))
bi = pd.read_sql("select hd,jcd,rno,lane,exhibition_time,start_st from beforeinfo where hd between ? and ?", c, params=(ym + "01", ym + "31"))
nn = lambda v: None if v is None or (isinstance(v, float) and math.isnan(v)) else v
og = {k: [{kk: nn(vv) for kk, vv in r.items()} for r in g.to_dict("records")] for k, g in o.groupby(["hd", "jcd", "rno"])}
bg = {k: [{kk: nn(vv) for kk, vv in r.items()} for r in g.to_dict("records")] for k, g in bi.groupby(["hd", "jcd", "rno"])}
_orig = ml3t.build
class Stop(Exception):
    pass
cap = {}
def wrap(df, key=("hd", "jcd", "rno")):
    cap["df"] = _orig(df, key); raise Stop
ml3t.build = wrap
out = []; sday = {}
for (hd, jcd, rno), orows in sorted(og.items()):
    if hd not in sday:
        sday = {hd: score_one.load_static(hd)}
    st = sday[hd].get((jcd, int(rno)), {})
    try:
        r = ml3t.judge(orows, bg.get((hd, jcd, rno), []), st, 0.16)
    except Stop:
        d = cap["df"].copy(); d["hd"] = hd; d["jcd"] = jcd; d["rno"] = int(rno); out.append(d)
(SP / "mlf").mkdir(exist_ok=True)
pd.concat(out).to_parquet(SP / "mlf" / f"serve_{ym}.parquet")
print(ym, len(out))
