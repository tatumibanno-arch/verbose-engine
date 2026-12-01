"""監査 8: 3連単1点の知らせ（LINE）の実運用の照合。本番コード・DB は変更しない（DB は mode=ro で開く）。
入力:
  data/live/log/*_lapone.csv（12/01 は data/live/log_work/20261201_s0_lapone.csv と一致を確認）
  data/live/log_work/*_oriten.csv（判定時点のオリ展の一周タイム。丸めの確認に使う）
  data/live/runner.log（LINE の文面）
  data/boatrace.db（payouts 3連単・results、11/30 まで）
  audits/2026-12-01/8_live/web_results.csv（12/01 の結果。fetch_results_web.py で boatrace.jp から取得）
  audits/2026-12-01/8_live/bt_signals_1124_1130.csv（bt_signals.py: three_signals.py の S）
  notes/bets/ban-log.md
出力: このフォルダの CSV 群（標準出力に要約）。
実行: cd /home/user/verbose-engine && python3 audits/2026-12-01/8_live/audit_live.py"""
import glob, re, sqlite3, sys
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "scripts"))
from common import VENUES  # noqa: E402
NAME2J = {v: k for k, v in VENUES.items()}
RULE_OF = {"該当": "lap", "該当（score）": "score", "該当（score4）": "score4", "該当（ml）": "ml"}
P = lambda *a: print(*a, flush=True)

# ---------------------------------------------------------------- 1. 判定記録
fs = sorted(glob.glob(str(ROOT / "data/live/log/*_lapone.csv")))
L0 = pd.concat([pd.read_csv(f, dtype=str) for f in fs], ignore_index=True)
w = pd.read_csv(ROOT / "data/live/log_work/20261201_s0_lapone.csv", dtype=str)
a = L0[L0.hd == "20261201"].reset_index(drop=True).fillna("")
P("lapone ファイル", [Path(f).name for f in fs])
P("12/01: log の行", len(a), " log_work の行", len(w), " log が log_work の先頭と一致", a.equals(w.head(len(a)).fillna("")), " log_work だけの行", w.iloc[len(a):][["jcd", "rno", "checked_at", "result"]].values.tolist())
L = pd.concat([L0[L0.hd != "20261201"], w], ignore_index=True)   # 12/01 は書き込み中の log_work（多い方）を使う
P("lapone より前（11/03〜11/23）のファイル", sorted(glob.glob(str(ROOT / "data/live/log/2026110*_lapone.csv")) + glob.glob(str(ROOT / "data/live/log/2026111*_lapone.csv"))))
L["rule"] = L.result.map(lambda r: next((v for k, v in RULE_OF.items() if r.startswith(k) and r.replace("（記録のみ）", "") == k), None))
L["rec_only"] = L.result.str.contains("記録のみ|記録だけ")
hit = L[L.result.str.startswith("該当")].copy()
P("該当の行", len(hit), " sent=1", int((L.sent == "1").sum()), " 記録のみ表示の該当", int(hit.rec_only.sum()))
P("result の種類", L.result.value_counts().to_dict())

# 判定の重複（同じレース・同じ知らせで2行以上）
dup_rows = L.groupby(["hd", "jcd", "rno", "result"]).size()
dup_rows = dup_rows[dup_rows > 1]
P("同じレース×同じ result の重複行", len(dup_rows))
# レースごとの判定回数（材料が出そろわず + 判定の両方があるか）
per_race = L.groupby(["hd", "jcd", "rno"]).result.apply(lambda s: "|".join(sorted(set(s))))
both = per_race[per_race.str.contains("材料が出そろわず") & per_race.str.contains("該当")]
P("材料が出そろわず と判定が両方あるレース", len(both))

# ---------------------------------------------------------------- 2. 時刻
def secs(hms):
    h, m, *s = [int(x) for x in hms.split(":")]
    return h * 3600 + m * 60 + (s[0] if s else 0)
L["lead_sec"] = L.close.map(secs) - L.checked_at.map(secs)
sent = L[L.sent == "1"].copy()
T = sent[["hd", "jcd", "rno", "rule", "combo", "close", "checked_at", "lead_sec"]].copy()
T["venue"] = T.jcd.map(VENUES); T["lead_min"] = (T.lead_sec / 60).round(2)
T["after_close"] = T.lead_sec <= 0; T["under_2min"] = (T.lead_sec > 0) & (T.lead_sec < 120); T["under_5min"] = T.lead_sec < 300
T.to_csv(OUT / "timing_sent.csv", index=False)
P("\n== 時刻（sent=1 の", len(T), "通）")
P("締切までの分: 最小", T.lead_min.min(), " 中央", T.lead_min.median(), " 最大", T.lead_min.max())
P("締切後", int(T.after_close.sum()), " 2分未満", int(T.under_2min.sum()), " 5分未満", int(T.under_5min.sum()))
P(T[T.under_5min][["hd", "venue", "rno", "rule", "close", "checked_at", "lead_min"]].to_string(index=False))
allj = L[L.result != "材料が出そろわず"]
P("全判定行（材料が出そろわず以外）: 締切後", int((allj.lead_sec <= 0).sum()), " 2分未満", int(((allj.lead_sec > 0) & (allj.lead_sec < 120)).sum()), " 締切12分より前", int((allj.lead_sec > 12 * 60).sum()))
nz = L[L.result == "材料が出そろわず"]
P("材料が出そろわず", nz.groupby(["hd", "jcd", "rno"]).ngroups, "レース（日別）", nz.groupby("hd").size().to_dict())
P("  場別", nz.jcd.map(VENUES).value_counts().to_dict())
nz.assign(venue=nz.jcd.map(VENUES))[["hd", "jcd", "venue", "rno", "close", "checked_at"]].to_csv(OUT / "not_judged.csv", index=False)

# ---------------------------------------------------------------- 3. runner.log の LINE 文面
lines = (ROOT / "data/live/runner.log").read_text(encoding="utf-8").splitlines()
day = None; msgs = []; warns = []
hdr = re.compile(r"^(\d{8}) slot")
mre = re.compile(r"^\[(lap|score|score4|ml)(・記録のみ)?\] (\S+?)(\d+)R（(\d\d:\d\d)締切）")
rec_re = re.compile(r"^\[(lap|score|score4|ml)・記録のみ\] (\S+?)(\d+)R (\S+)")
for i, ln in enumerate(lines):
    m = hdr.match(ln)
    if m:
        day = m.group(1); continue
    m = rec_re.match(ln)
    if m:
        msgs.append(dict(hd=day, line=i + 1, rule=m.group(1), jcd=NAME2J[m.group(2)], rno=m.group(3), close="", combo=m.group(4), quiet=True, kuchi="", warn=False)); continue
    m = mre.match(ln)
    if m:
        combo = re.search(r"3連単 (\d-\d-\d)", lines[i + 1]).group(1)
        k = re.search(r"知らせ(\d)つが同じ買い目 → (\d)口", lines[i + 2])
        warn = any(lines[j].startswith("WARN LINE") for j in range(i + 1, min(i + 6, len(lines))) if not lines[j].startswith("["))
        msgs.append(dict(hd=day, line=i + 1, rule=m.group(1), jcd=NAME2J[m.group(3)], rno=m.group(4), close=m.group(5), combo=combo, quiet=False, kuchi=k.group(2) if k else "", warn=warn))
    if ln.startswith("WARN LINE"):
        warns.append((day, i + 1, ln))
M = pd.DataFrame(msgs)
M.to_csv(OUT / "runner_messages.csv", index=False)
P("\n== runner.log: 文面", len(M), " うち記録のみ", int(M.quiet.sum()), " WARN LINE", warns)

# 突き合わせ: runner.log の文面（記録のみ以外） vs lapone の行
H = hit.copy(); H["key"] = H.hd + "|" + H.jcd + "|" + H.rno + "|" + H.rule
M["key"] = M.hd + "|" + M.jcd + "|" + M.rno + "|" + M.rule
mm = M[~M.quiet].merge(H[["key", "combo", "close", "sent", "checked_at"]], on="key", how="outer", suffixes=("_log", "_csv"), indicator=True)
mm["combo_ok"] = mm.combo_log == mm.combo_csv; mm["close_ok"] = mm.close_log == mm.close_csv
mm.to_csv(OUT / "message_vs_record.csv", index=False)
P("文面⇔記録: 文面だけ", int((mm._merge == "left_only").sum()), " 記録の該当だけ（文面なし）", int((mm._merge == "right_only").sum()), " 両方", int((mm._merge == "both").sum()))
b = mm[mm._merge == "both"]
P("  両方あるもの: 買い目不一致", int((~b.combo_ok).sum()), " 締切不一致", int((~b.close_ok).sum()), " 文面ありで sent=0", b[b.sent == "0"][["key", "warn"]].values.tolist())
P("  記録だけ（文面なし）の中身", mm[mm._merge == "right_only"][["key", "combo_csv", "sent"]].values.tolist())

# 重複通知
d1 = sent.groupby(["hd", "jcd", "rno", "combo"]).size(); d1 = d1[d1 > 1]
d2 = M[~M.quiet].groupby(["hd", "jcd", "rno", "combo"]).size(); d2 = d2[d2 > 1]
P("重複通知（sent=1 で同じレース・同じ買い目が2以上）", d1.to_dict(), " runner.log で同じ", d2.to_dict())
# 同じレースに別の買い目で2通
d3 = sent.groupby(["hd", "jcd", "rno"]).combo.nunique(); P("同じレースに別の買い目で2通以上", d3[d3 > 1].to_dict())
# 日をまたいで同じ場・R・締切・買い目（11/27 と 11/28 の尼崎2R の確認）
cross = sent.groupby(["jcd", "rno", "close", "combo"]).hd.apply(list); P("別の日に同じ場R・締切・買い目", cross[cross.map(len) > 1].to_dict())

# 通知漏れ（該当なのに sent=0）
miss = hit[hit.sent == "0"].copy()
def why(r):
    same = hit[(hit.hd == r.hd) & (hit.jcd == r.jcd) & (hit.rno == r.rno) & (hit.combo == r.combo) & (hit.sent == "1") & (hit.index != r.name)]
    if r.rec_only:
        return "記録のみ（score4・記録だけ / 5場）"
    if len(same):
        return "同じ買い目で1通にまとめた（先に " + ",".join(same.rule) + " で送信）"
    w_ = M[(M.hd == r.hd) & (M.jcd == r.jcd) & (M.rno == r.rno) & (M.rule == r.rule) & M.warn]
    if len(w_):
        return "送信エラー（runner.log WARN LINE）"
    return "理由不明"
miss["reason"] = miss.apply(why, axis=1)
P("\n== 該当なのに sent=0")
P(miss[["hd", "jcd", "rno", "rule", "combo", "reason"]].to_string(index=False))
miss.to_csv(OUT / "unsent_hits.csv", index=False)

# ---------------------------------------------------------------- 4. 一周差の丸め（判定時点のオリ展で確認）
P("\n== lap の 3位と4位の差（判定時点のオリ展ログから、丸めずに）")
O = pd.concat([pd.read_csv(f, dtype={"hd": str, "jcd": str, "rno": str}) for f in sorted(glob.glob(str(ROOT / "data/live/log_work/*_oriten.csv")))], ignore_index=True)
lh = hit[hit.rule == "lap"]
rows = []
for r in lh.itertuples():
    o = O[(O.hd == r.hd) & (O.jcd == r.jcd) & (O.rno == r.rno)].dropna(subset=["lap"])
    o = o[o.groupby("checked_at").lap.transform("count") >= 4]   # オリ展ログは判定より後（オッズ取得時）の写し。一番早い写しを使う
    if not len(o):
        rows.append(dict(hd=r.hd, jcd=r.jcd, rno=r.rno, g34_log=r.g34, raw="", note="オリ展ログ無し")); continue
    o = o[o.checked_at == o.checked_at.min()] if len(o) else o
    if not len(o):
        rows.append(dict(hd=r.hd, jcd=r.jcd, rno=r.rno, g34_log=r.g34, raw="", note="オリ展ログ無し")); continue
    s = o.sort_values(["lap", "lane"]); laps = s.lap.astype(float).tolist(); lanes = s.lane.tolist()
    raw = laps[3] - laps[2] if len(laps) >= 4 else np.nan
    rows.append(dict(hd=r.hd, jcd=r.jcd, rno=r.rno, g34_log=r.g34, lanes="".join(str(int(float(x))) for x in lanes), raw=repr(raw), passes_unrounded=bool(raw >= 0.4), passes_rounded=bool(round(raw, 2) >= 0.4), snap=o.checked_at.iloc[0], judged_at=r.checked_at, n_snaps=O[(O.hd == r.hd) & (O.jcd == r.jcd) & (O.rno == r.rno)].checked_at.nunique()))
G = pd.DataFrame(rows); G.to_csv(OUT / "lap_gap_unrounded.csv", index=False); P(G.to_string(index=False))

# ---------------------------------------------------------------- 5. 結果と回収
con = sqlite3.connect(f"file:{ROOT / 'data/boatrace.db'}?mode=ro", uri=True)
pay = pd.read_sql("select hd,jcd,rno,combination res,payout from payouts where ticket_type='sanrensho' and hd between '20261124' and '20261130'", con)
pay["rno"] = pay.rno.astype(str)
npay = pay.groupby(["hd", "jcd", "rno"]).size(); P("\n3連単の払戻が2行以上のレース（同着など）", npay[npay > 1].to_dict())
res = pd.read_sql("select hd,jcd,rno,lane,position from results where hd between '20261124' and '20261130'", con)
res["rno"] = res.rno.astype(str)
web = pd.read_csv(OUT / "web_results.csv", dtype=str).rename(columns={"combo": "res"})
web["payout"] = web.payout.astype(float)
allpay = pd.concat([pay, web[web.hd == "20261201"][["hd", "jcd", "rno", "res", "payout"]]])
# results（着順）から作った1-2-3着と payouts の組の一致（知らせのレースだけ）
def order(hd, jcd, rno):
    x = res[(res.hd == hd) & (res.jcd == jcd) & (res.rno == rno)].copy()
    x["p"] = pd.to_numeric(x.position, errors="coerce"); x = x.dropna(subset=["p"]).sort_values("p")
    return "-".join(str(int(v)) for v in x.lane.head(3)) if len(x) >= 3 else ""
N = sent[["hd", "jcd", "rno", "rule", "combo", "close", "checked_at"]].copy()
N = N.merge(allpay, on=["hd", "jcd", "rno"], how="left")
N["order_results"] = [order(*k) if k[0] <= "20261130" else "" for k in zip(N.hd, N.jcd, N.rno)]
N["src"] = np.where(N.hd <= "20261130", "DB", "boatrace.jp")
N["hit"] = N.res == N.combo; N["ret"] = np.where(N.hit, N.payout, 0.0)
N["kuchi"] = 1   # 11/24〜12/01 に v20（重なり＝知らせの数）以後の重なりは無い（12/01 浜名湖11R は v20 前で1口）
N["stake"] = 100 * N.kuchi; N["ret"] = N.ret * N.kuchi
N["venue"] = N.jcd.map(VENUES)
# 同じ通知に含まれた知らせ（まとめられた分）
N["merged_rules"] = [",".join(hit[(hit.hd == a) & (hit.jcd == j) & (hit.rno == r) & (hit.combo == c)].rule) for a, j, r, c in zip(N.hd, N.jcd, N.rno, N.combo)]
N.to_csv(OUT / "sent_with_results.csv", index=False)
P("\n== 通知ベース（1通=1口100円）")
P(N[["hd", "venue", "rno", "rule", "merged_rules", "combo", "res", "order_results", "payout", "ret", "src"]].to_string(index=False))
bad = N[(N.src == "DB") & (N.order_results != N.res)]; P("results の着順と payouts の組の不一致", len(bad), bad[["hd", "jcd", "rno", "res", "order_results"]].values.tolist())
tot = lambda s: pd.Series({"通": len(s), "購入": s.stake.sum(), "払戻": s.ret.sum(), "的中": int(s.hit.sum()), "回収率": round(s.ret.sum() / s.stake.sum(), 3)})
byday = N.groupby("hd").apply(tot); P(byday.to_string()); P("合計", tot(N).to_dict())
byday.to_csv(OUT / "roi_by_day.csv")
# 知らせごと（知らせ単位。まとめられた分も各知らせに1口ずつ数える＝知らせごとの成績）
Hs = hit[~hit.rec_only].merge(allpay, on=["hd", "jcd", "rno"], how="left")
Hs["hit"] = Hs.res == Hs.combo; Hs["ret"] = np.where(Hs.hit, Hs.payout, 0.0); Hs["stake"] = 100
bysig = Hs.groupby("rule").apply(tot); P("\n知らせごと（知らせ単位、まとめられた分も含む）\n" + bysig.to_string())
bysig.to_csv(OUT / "roi_by_signal.csv")
bysig_n = N.groupby("rule").apply(tot); P("\n知らせごと（通知単位、通知を出した知らせに付ける）\n" + bysig_n.to_string())
P("知らせ単位で結果が取れなかった行", Hs[Hs.res.isna()][["hd", "jcd", "rno", "rule"]].values.tolist())
# 12/01 を除いた 11/24〜11/30、11/26〜（1000円の表）
for lab, s in [("11/24〜11/30", N[N.hd <= "20261130"]), ("11/25〜11/30", N[(N.hd >= "20261125") & (N.hd <= "20261130")]), ("11/26〜11/30", N[(N.hd >= "20261126") & (N.hd <= "20261130")]), ("12/01", N[N.hd == "20261201"])]:
    P(lab, tot(s).to_dict())

# ---------------------------------------------------------------- 6. ban-log との照合
txt = (ROOT / "notes/bets/ban-log.md").read_text(encoding="utf-8")
brow = []
for ln in txt.splitlines():
    m = re.match(r"\| (2026-11-2[5-9]|2026-11-30|2026-12-\d\d) \| (\S+?)(\d+)R \| (lap|score4|score|ml) \| (\d-\d-\d) \| ([\d,]+) \| (\d-\d-\d)（([\d,]+)円） \| ([\d,]+) \| ([\d,]+) \|", ln)
    if m:
        brow.append(dict(hd=m.group(1).replace("-", ""), jcd=NAME2J[m.group(2)], rno=m.group(3), rule=m.group(4), combo=m.group(5), buy=int(m.group(6).replace(",", "")),
                         res_b=m.group(7), pay_res_b=int(m.group(8).replace(",", "")), ret_b=int(m.group(9).replace(",", "")), bal_b=int(m.group(10).replace(",", ""))))
    m = re.match(r"\| 2026-11-25 \| 宮島 \| 5 \| 知らせ3\(score4\) \| (\d-\d-\d) \| (\d+) \| (\d-\d-\d) 的中 \| ([\d,]+) \|", ln)
    if m:
        brow.append(dict(hd="20261125", jcd="17", rno="5", rule="score4", combo=m.group(1), buy=int(m.group(2)), res_b=m.group(3), pay_res_b=int(m.group(4).replace(",", "")) // 10, ret_b=int(m.group(4).replace(",", "")), bal_b=np.nan))
B = pd.DataFrame(brow)
P("\n== ban-log の行", len(B))
C = N[N.hd >= "20261125"].merge(B, on=["hd", "jcd", "rno", "combo"], how="outer", indicator=True, suffixes=("", "_b"))
C["res_ok"] = C.res == C.res_b; C["pay_ok"] = (C.payout == C.pay_res_b)
C["ret_ok"] = np.where(C.hit == True, C.ret * 10 == C.ret_b, C.ret_b == 0)
C.to_csv(OUT / "banlog_vs_sent.csv", index=False)
P("通知だけ（ban-log に無い）", C[C._merge == "left_only"][["hd", "jcd", "rno", "rule", "combo", "res", "payout"]].values.tolist())
P("ban-log だけ（通知 sent=1 に無い）", C[C._merge == "right_only"][["hd", "jcd", "rno", "rule_b", "combo", "res_b"]].values.tolist())
bb = C[C._merge == "both"]
P("両方: 結果の組の不一致", bb[~bb.res_ok][["hd", "jcd", "rno", "res", "res_b"]].values.tolist(), " 3連単払戻の不一致", bb[~bb.pay_ok][["hd", "jcd", "rno", "payout", "pay_res_b"]].values.tolist(),
  " 払戻欄（1000円換算）の不一致", bb[~bb.ret_ok][["hd", "jcd", "rno", "ret", "ret_b"]].values.tolist(), " 知らせの種類の不一致", bb[bb.rule != bb.rule_b][["hd", "jcd", "rno", "rule", "rule_b"]].values.tolist())
# 残高の連鎖（11/26〜、元手 290,300）
Bt = B[B.hd >= "20261126"].reset_index(drop=True); bal = 290300; brk = []
for r in Bt.itertuples():
    bal = bal - r.buy + r.ret_b
    if bal != r.bal_b:
        brk.append((r.hd, r.jcd, r.rno, bal, r.bal_b))
P("ban-log 残高の計算の食い違い", brk, " 最終残高（再計算）", bal)
# 通知どおり全部1000円で買っていたら（11/26〜11/30）
S5 = N[(N.hd >= "20261126") & (N.hd <= "20261130")]
P("通知どおり（sent=1 全部）1000円なら 11/26〜11/30: 通", len(S5), " 購入", len(S5) * 1000, " 払戻", int(S5.ret.sum() * 10), " 収支", int(S5.ret.sum() * 10 - len(S5) * 1000), " 残高", int(290300 + S5.ret.sum() * 10 - len(S5) * 1000))
