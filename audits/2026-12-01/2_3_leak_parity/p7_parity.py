"""監査用: 本番の関数（p2: lap_one.judge, score_one.judge/judge4＋load_static。live_alert.lap_check の「待ち」も再現）と
バックテスト（p3: three_signals.py の S1/S2/S3）を、2025-06〜2026-11 のオリ展のある全レースで突き合わせる。
不一致は全件、原因を分ける（本番の関数に入力だけ入れ替えて呼び直し、どの入れ替えで一致するかで判定）。
払戻の扱い（返還・同着・不成立）も数え、修正前後の回収率を出す。
出力: parity_summary.csv, parity_mismatch_all.csv, parity_roi.csv, payout_handling.csv"""
import sys, sqlite3, math, glob, numpy as np, pandas as pd
sys.path.insert(0, "/home/user/verbose-engine/scripts")
import lap_one, score_one  # noqa: E402
OUT = "/home/user/verbose-engine/audits/2026-12-01/2_3_leak_parity/"
SP = "/tmp/claude-0/-home-user-verbose-engine/968008a0-6ecf-5641-a3ff-006912b41722/scratchpad/"
A = SP + "audit23/"
K = ["hd", "jcd", "rno"]
BAD = ["01", "02", "04", "07", "21"]
P = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(A + "prod/*.parquet"))])
BT = pd.read_parquet(A + "bt_sig.parquet"); BT["rno"] = BT.rno.astype(int)
BT["sig"] = BT.sig.map({"知らせ1": "lap", "知らせ2": "score", "知らせ3": "score4"})
c = sqlite3.connect("file:/home/user/verbose-engine/data/boatrace.db?mode=ro", uri=True)
E = pd.read_parquet(SP + "n2/ob_ent.parquet")
nn = lambda v: None if v is None or (isinstance(v, float) and math.isnan(v)) else v

def race_inputs(hd, jcd, rno):
    o = [{k: nn(v) for k, v in r.items()} for r in pd.read_sql("select lane,lap,mawari,chokusen from oriten where hd=? and jcd=? and rno=?", c, params=(hd, jcd, rno)).to_dict("records")]
    b = [{k: nn(v) for k, v in r.items()} for r in pd.read_sql("select lane,exhibition_time,start_st from beforeinfo where hd=? and jcd=? and rno=?", c, params=(hd, jcd, rno)).to_dict("records")]
    return o, b

_st = {}
def prod_static(hd, jcd, rno):
    if hd not in _st:
        score_one.DB = A + "static.db"; _st.clear(); _st[hd] = score_one.load_static(hd)
    return _st[hd].get((jcd, int(rno)), {})

def bt_static(hd, jcd, rno, lanes):
    e = E[(E.hd == hd) & (E.jcd == jcd) & (E.rno == rno)]
    out = {}
    for x in e.itertuples():
        if lanes is None or x.lane in lanes:
            c2 = 0 if pd.isna(x.c2) else x.c2; cn = 0 if pd.isna(x.cn) else x.cn   # one_pick.py 13行目と同じ fillna(0)
            out[int(x.lane)] = (nn(x.nw), nn(x.mo), (c2 + 2) / (cn + 5))
    if lanes is not None:   # バックテストは oriten にある艇だけ。ob_ent に無い艇も c2r=0.4（fillna）になる
        for l in lanes:
            out.setdefault(int(l), (None, None, 0.4))
    return out

rows = []
for sig in ("lap", "score", "score4"):
    bt = BT[BT.sig == sig][K + ["cb"]].rename(columns={"cb": "bt"})
    m = P[K + [sig, "live_wait", "n_lap", "n_et", "n_static"]].rename(columns={sig: "prod_raw"}).merge(bt, on=K, how="outer", indicator=True)
    m["bt"] = m.bt.fillna("")
    m["prod"] = np.where(m.live_wait.fillna(False).astype(bool), "wait", m.prod_raw.fillna("").replace("wait", "wait"))
    # live では lap/score が wait なら判定しない（材料が出そろわず）。lap_one 単独の wait（②③の展示が無い）も同じ
    m["prod"] = np.where(m.prod_raw == "wait", "wait", m["prod"])
    m["sig"] = sig
    rows.append(m)
M = pd.concat(rows)
M["一致"] = (M["prod"] == M.bt) | ((M["prod"] == "wait") & (M.bt == ""))
M["区分"] = np.select([(M["prod"] == M.bt) & (M.bt != ""), (M["prod"] == M.bt), (M["prod"] == "wait") & (M.bt == ""),
                      (M["prod"] == "wait") & (M.bt != ""), (M["prod"] != "") & (M.bt == ""), (M["prod"] == "") & (M.bt != "")],
                     ["一致（同じ買い目）", "一致（両方なし）", "一致（本番は判定せず・BTなし）", "不一致: 本番は判定せず・BTは買う", "不一致: 本番だけ買う", "不一致: BTだけ買う"],
                     "不一致: 買い目が違う")

# 原因の分類（不一致の全件）: 本番の関数に入力を入れ替えて呼び直す
def classify(r):
    hd, jcd, rno, sig = r.hd, r.jcd, int(r.rno), r.sig
    if r["prod"] == "wait":
        if r.n_lap < 5: return "本番: 一周タイムが5艇未満で判定しない（BT は X の lap≥5 で同じはず→要確認）"
        if r.n_et < 5: return "本番: 公式展示タイムが5艇未満で判定しない（BT は条件なし）"
        return "本番: ②③の展示タイムが無く lap_one が待ち（BT は NaN 比較で 1-3-2）"
    o, b = race_inputs(hd, jcd, rno)
    f = {"lap": lambda o, b, s: lap_one.judge(o, b), "score": score_one.judge, "score4": score_one.judge4}[sig]
    g = lambda res: "" if not res or res.get("wait") else res["combo"]
    lanes = {x["lane"] for x in o}
    s1 = bt_static(hd, jcd, rno, None)                       # 値だけ BT（ob_ent）に、艇の集合は本番のまま
    s2 = bt_static(hd, jcd, rno, lanes)                      # 値も艇の集合も BT に
    b2 = [x for x in b if x["lane"] in lanes]
    if g(f(o, b, s1)) == r.bt:
        ps = prod_static(hd, jcd, rno)
        if hd > "20261123": return "期別・番組表の値の違い: ob_ent.parquet が 2026-11-23 までで、それ以降は勝率・モーター・c2r が欠け（BT）"
        if any(v[2] is None for v in ps.values()) or len(ps) < len(s1): return "期別の値の違い: c2r が無い艇（新人など）を本番は順位なし=0、BT は 0.4 で順位を付ける"
        return "期別・番組表の値の違い（その他）"
    if g(f(o, b2, s2)) == r.bt:
        return "順位を付ける艇の集合の違い: 本番は番組表・展示の全艇で順位、BT はオリ展のある艇だけ（欠場・オリ展欠け）"
    return "未分類"

mis = M[~M["一致"]].copy()
mis["原因"] = [classify(r) for _, r in mis.iterrows()]
mis.drop(columns=["_merge"]).to_csv(OUT + "parity_mismatch_all.csv", index=False)
summ = M.groupby(["sig", "区分"]).size().unstack(fill_value=0)
summ["レース"] = summ.sum(1); summ["一致率"] = (M.groupby("sig")["一致"].mean()).round(5)
summ["BTの買う数"] = M[M.bt != ""].groupby("sig").size(); summ["本番の買う数"] = M[~M["prod"].isin(["", "wait"])].groupby("sig").size()
summ["買う側の一致率"] = (M[(M.bt != "") | ~M["prod"].isin(["", "wait"])].groupby("sig")["一致"].mean()).round(4)
summ.to_csv(OUT + "parity_summary.csv"); print(summ.T.to_string())
print(mis.groupby(["sig", "原因"]).size().to_string())

# ---- 払戻の扱い ----
p = pd.read_sql("select hd,jcd,rno,combination res,payout from payouts where ticket_type='sanrensho' and hd between '20250601' and '20261130'", c)
p["rno"] = p.rno.astype(int)
dup = p.groupby(K).size()
rc = pd.read_parquet(SP + "n2/result_codes.parquet")[K + ["lane", "code"]]
REF = {"F", "L0", "L1", "K0", "K1"}   # 返還の対象（フライング・出遅れ・欠場）。一般的な規程による（このリポジトリのデータで確かめたものではない）
ref = rc[rc.code.isin(REF)].groupby(K).lane.apply(lambda s: set(map(int, s))).rename("ref_lanes").reset_index()
res_null = pd.read_sql("select hd,jcd,rno,lane from results where hd between '20261124' and '20261130' and position is null", c)
races_res = pd.read_sql("select distinct hd,jcd,rno from results where hd between '20250601' and '20261130'", c)
def pay_table(picks, col):
    x = picks.merge(p.drop_duplicates(K)[K + ["res", "payout"]], on=K, how="left").merge(ref, on=K, how="left")
    x = x.merge(races_res.assign(has_res=1), on=K, how="left")
    x["in_ref"] = [isinstance(s, set) and any(int(ch) in s for ch in cb.split("-")) for s, cb in zip(x.ref_lanes, x[col])]
    x["hit"] = x.res == x[col]
    x["bt_pay"] = np.where(x.hit, x.payout, 0)              # バックテストの数え方（返還0、払戻の無いレースは inner merge で落ちる）
    x["fix_pay"] = np.where(x.hit, x.payout, np.where(x.in_ref | x.res.isna(), 100, 0))   # 返還・不成立は100円戻る
    x["kind"] = np.select([x.res.isna() & x.has_res.isna(), x.res.isna(), x.in_ref], ["結果なし（中止・不成立）", "3連単の払戻なし", "返還艇を含む"], "")
    return x
roi_rows = []; ph = []
for sig in ("lap", "score", "score4"):
    bt = BT[BT.sig == sig][K + ["cb"]]
    pr = M[(M.sig == sig) & ~M["prod"].isin(["", "wait"])][K + ["prod"]].rename(columns={"prod": "cb"})
    for lab, picks in (("BT", bt), ("本番の関数", pr)):
        x = pay_table(picks, "cb")
        for scope, y in (("全場", x), ("5場除く", x[~x.jcd.isin(BAD)])):
            yb = y[y.res.notna()]   # BT と同じ（払戻の無いレースを落とす、返還0）
            mo = yb.groupby(yb.hd.str[:6]).apply(lambda s: s.bt_pay.sum() / (100 * len(s)))
            mo2 = y.groupby(y.hd.str[:6]).apply(lambda s: s.fix_pay.sum() / (100 * len(s)))
            roi_rows.append(dict(知らせ=sig, 判定=lab, 範囲=scope, 本数_BT式=len(yb), 回収_BT式=round(yb.bt_pay.sum() / (100 * len(yb)), 4), 勝ち月_BT式=f"{(mo > 1).sum()}/{len(mo)}",
                                 本数_返還込み=len(y), 回収_返還込み=round(y.fix_pay.sum() / (100 * len(y)), 4), 勝ち月_返還込み=f"{(mo2 > 1).sum()}/{len(mo2)}",
                                 返還艇を含む=int((y.kind == "返還艇を含む").sum()), 払戻なし=int(y.kind.isin(["3連単の払戻なし", "結果なし（中止・不成立）"]).sum())))
        ph.append(x.assign(知らせ=sig, 判定=lab))
R = pd.DataFrame(roi_rows); R.to_csv(OUT + "parity_roi.csv", index=False); print(R.to_string())
PH = pd.concat(ph); PH[PH.kind != ""].drop(columns=["ref_lanes"]).to_csv(OUT + "payout_handling.csv", index=False)
print("3連単の払戻が2行以上（同着）のレース", int((dup > 1).sum()), " 11/24〜11/30 で着順が空の艇（コード不明）", len(res_null))
