"""監査用: 2026-11-24〜11-30 の「バックテスト側の知らせ」と「本番の判定記録」を突き合わせる。
A) three_signals.py の S（bt_signals.py が書いた bt_signals_1124_1130.csv）。ob_ent が 11-23 までなので、
   11/24 以降は全国勝率・モーター2連率・枠の2連率が全部欠け（順位の合計で0扱い）→ 知らせ2・3 は本番と別物になる。
B) 切り分け用: 本番の判定関数そのもの（lap_one.judge / score_one.judge / judge4、load_static）に、
   DB の確定データ（oriten・beforeinfo）を入れて判定し直したもの。材料（勝率など）は本番と同じ出どころ（DB の entries・racer_stats）。
   本番コードは import して呼ぶだけで変更しない。DB は mode=ro で開くように sqlite3.connect を差し替える。
出力: bt_vs_live_1124_1130.csv（レース×知らせごとに A・B・本番の有無と買い目、食い違いの理由）"""
import sqlite3, sys
from pathlib import Path
import pandas as pd
import numpy as np
ROOT = Path(__file__).resolve().parents[3]; OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "scripts"))
import lap_one, score_one  # noqa: E402
from common import VENUES  # noqa: E402
_real = sqlite3.connect
ro = lambda *a, **k: _real(f"file:{ROOT / 'data/boatrace.db'}?mode=ro", uri=True)
score_one.sqlite3 = type("S", (), {"connect": staticmethod(ro)})
con = ro()
key = ["hd", "jcd", "rno"]
days = [f"202611{d}" for d in range(24, 31)]

# 本番
import glob
L = pd.concat([pd.read_csv(f, dtype=str) for f in sorted(glob.glob(str(ROOT / "data/live/log/2026112*_lapone.csv"))) + [str(ROOT / "data/live/log/20261130_s0_lapone.csv")]])
L = L[L.hd.isin(days)]
rmap = {"該当": "lap", "該当（score）": "score", "該当（score4）": "score4"}
live = L[L.result.isin(rmap)].assign(sig=lambda d: d.result.map(rmap))[key + ["sig", "combo"]].rename(columns={"combo": "live"})
nj = L[L.result == "材料が出そろわず"][key].drop_duplicates().assign(not_judged=True)
judged = L[L.result != "材料が出そろわず"][key].drop_duplicates().assign(judged=True)

# A: three_signals の S
A = pd.read_csv(OUT / "bt_signals_1124_1130.csv", dtype=str)
A["sig"] = A.sig.map({"知らせ1": "lap", "知らせ2": "score", "知らせ3": "score4"})
A = A[key + ["sig", "cb"]].rename(columns={"cb": "bt_A"})

# B: 本番の判定関数 × DB の確定データ
o = pd.read_sql(f"select hd,jcd,rno,lane,lap,mawari,chokusen from oriten where hd between '{days[0]}' and '{days[-1]}'", con)
b = pd.read_sql(f"select hd,jcd,rno,lane,exhibition_time from beforeinfo where hd between '{days[0]}' and '{days[-1]}'", con)
for d in (o, b):
    d["rno"] = d.rno.astype(str)
rows = []
ob = dict(tuple(b.groupby(key)))
for hd in days:
    st = score_one.load_static(hd)
    for k, g in o[o.hd == hd].groupby(key):
        orr = g.to_dict("records"); brr = ob.get(k, pd.DataFrame()).to_dict("records") if k in ob else []
        sta = st.get((k[1], int(k[2])), {})
        for sig, f in (("lap", lambda: lap_one.judge(orr, brr)), ("score", lambda: score_one.judge(orr, brr, sta)), ("score4", lambda: score_one.judge4(orr, brr, sta))):
            r = f()
            if r and not r.get("wait"):
                rows.append(dict(hd=k[0], jcd=k[1], rno=k[2], sig=sig, bt_B=r["combo"]))
            elif r and r.get("wait"):
                rows.append(dict(hd=k[0], jcd=k[1], rno=k[2], sig=sig, bt_B="(材料不足)"))
B = pd.DataFrame(rows)
Bw = B[B.bt_B == "(材料不足)"]; B = B[B.bt_B != "(材料不足)"]
static_cover = {hd: len(score_one.load_static(hd)) for hd in days}

M = live.merge(A, on=key + ["sig"], how="outer").merge(B, on=key + ["sig"], how="outer")
M = M.merge(nj, on=key, how="left").merge(judged, on=key, how="left")
M["not_judged"] = M.not_judged.fillna(False); M["judged"] = M.judged.fillna(False)
M["in_oriten_db"] = [((o.hd == h) & (o.jcd == j) & (o.rno == r)).any() for h, j, r in zip(M.hd, M.jcd, M.rno)]
def reason(r):
    lv, a, bb = r.live, r.bt_A, r.bt_B
    has = lambda x: isinstance(x, str) and x != ""
    if has(lv) and has(a) and lv == a:
        return "一致（本番=A）"
    out = []
    if r.sig in ("score", "score4") and has(a) != has(lv):
        out.append("A は 11/24 以降の勝率・モーター・枠2連率が欠け（ob_ent 11/23 まで）")
    if has(lv) and not has(a) and r.sig == "lap":
        out.append("本番だけ")
    if has(a) and not has(lv):
        out.append("本番で判定できず（材料が出そろわず）" if r.not_judged else ("本番に判定記録なし" if not r.judged else "本番は非該当"))
    if has(lv) and has(bb) and lv == bb:
        out.append("B（本番関数×確定データ）は本番と一致")
    elif has(lv) and not has(bb):
        out.append("B では非該当（確定データとの差 or 丸め）")
    elif has(bb) and not has(lv):
        out.append("B では該当")
    elif has(lv) and has(bb) and lv != bb:
        out.append("B と買い目が違う")
    if has(lv) and has(a) and lv != a:
        out.append("A と買い目が違う")
    return " / ".join(out)
M["reason"] = M.apply(reason, axis=1)
M["venue"] = M.jcd.map(VENUES)
M = M.sort_values(key + ["sig"])
M.to_csv(OUT / "bt_vs_live_1124_1130.csv", index=False)
pd.set_option("display.width", 250)
print("load_static のレース数（日別）", static_cover)
print("B で材料不足（wait）", Bw.groupby("sig").size().to_dict())
print(M[["hd", "venue", "rno", "sig", "live", "bt_A", "bt_B", "not_judged", "reason"]].to_string(index=False))
for sig in ("lap", "score", "score4"):
    m = M[M.sig == sig]; h = lambda c: m[c].notna() & (m[c] != "")
    print(f"{sig}: 本番 {int(h('live').sum())} / A {int(h('bt_A').sum())} / B {int(h('bt_B').sum())} | 本番∧A 一致 {int((m.live == m.bt_A).sum())} | 本番∧B 一致 {int((m.live == m.bt_B).sum())}"
          f" | A にあって本番に無い {int((h('bt_A') & ~h('live')).sum())}（うち材料が出そろわず {int((h('bt_A') & ~h('live') & m.not_judged).sum())}）"
          f" | B にあって本番に無い {int((h('bt_B') & ~h('live')).sum())}（うち材料が出そろわず {int((h('bt_B') & ~h('live') & m.not_judged).sum())}）")
# 本番で判定できなかったレースのうち、DB のオリ展があるもの
nn = nj.merge(o[key].drop_duplicates().assign(db=True), on=key, how="left")
print("材料が出そろわず", len(nn), "レース（11/24〜30）のうち DB にオリ展あり", int(nn.db.fillna(False).sum()), " 場別", nn.jcd.map(VENUES).value_counts().to_dict())
