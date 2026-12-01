"""originals.jsonl（今取り直した原本）と DB を照合する。読み取りだけ。
出力: compare_{oriten,beforeinfo,raceresult,payout,racelist}.csv（1行=1艇または1組番、列 status）と compare_summary.csv"""
import json, sqlite3
from pathlib import Path
import pandas as pd, numpy as np
OUT = Path(__file__).resolve().parent
con = sqlite3.connect("file:/home/user/verbose-engine/data/boatrace.db?mode=ro", uri=True)
L = list({(d["hd"], d["jcd"], d["rno"], d["src"]): d for d in map(json.loads, open(OUT / "originals.jsonl"))}.values())  # 同じキーは最後の取得を使う
def q(sql, a): return con.execute(sql, a).fetchall()
def eq(a, b, tol=1e-6):
    if a is None and b is None: return "both_null"
    if a is None: return "src_null_db_has"
    if b is None: return "src_has_db_null"
    return "match" if abs(float(a) - float(b)) <= tol else "MISMATCH"
O, BI, RR, PY, RL, ST = [], [], [], [], [], []
for d in L:
    hd, jcd, rno, src = d["hd"], d["jcd"], d["rno"], d["src"]; k = (hd, jcd, rno)
    ST.append({"hd": hd, "jcd": jcd, "rno": rno, "src": src, "fetch_status": d["status"]})
    if d["status"] == "error": continue
    if src == "oriten":
        db = {r[0]: r[1:] for r in q("select lane,lap,mawari,chokusen,lap_kind from oriten where hd=? and jcd=? and rno=?", k)}
        srows = {r["lane"]: r for r in (d["rows"] or [])}
        for lane in range(1, 7):
            s = srows.get(lane); b = db.get(lane)
            if s is None and b is None: continue
            rec = {"hd": hd, "jcd": jcd, "rno": rno, "lane": lane, "src_has_race": bool(srows), "db_has_race": bool(db)}
            for i, c in enumerate(["lap", "mawari", "chokusen"]):
                sv = s[c] if s else None; bv = b[i] if b else None
                rec[c + "_src"], rec[c + "_db"], rec[c + "_st"] = sv, bv, eq(sv, bv)
            rec["kind_src"] = s["lap_kind"] if s else None; rec["kind_db"] = b[3] if b else None
            O.append(rec)
    elif src == "beforeinfo":
        db = {r[0]: r[1:] for r in q("select lane,exhibition_time,start_st,start_course from beforeinfo where hd=? and jcd=? and rno=?", k)}
        rs = {r[0]: r[1:] for r in q("select lane,json_extract(data,'$.exhibition_time'),json_extract(data,'$.racer_number') from results where hd=? and jcd=? and rno=?", k)}
        en = {r[0]: r[1] for r in q("select lane,racer_no from entries where hd=? and jcd=? and rno=?", k)}
        for s in d["rows"] or []:
            lane = s["lane"]; b = db.get(lane); r = rs.get(lane)
            BI.append({"hd": hd, "jcd": jcd, "rno": rno, "lane": lane, "racer_src": s["racer_no"], "racer_entries": en.get(lane),
                       "racer_st": "match" if str(s["racer_no"]) == str(en.get(lane)) else "MISMATCH",
                       "et_src": s["exhibition_time"], "et_bi_db": b[0] if b else None, "et_bi_st": eq(s["exhibition_time"], b[0] if b else None) if b else "db_no_row",
                       "et_res_db": r[0] if r else None, "et_res_st": eq(s["exhibition_time"], r[0] if r else None) if r else "db_no_row",
                       "st_src": s["start_st"], "st_db": b[1] if b else None, "st_st": eq(s["start_st"], b[1] if b else None) if b else "db_no_row",
                       "course_src": s["start_course"], "course_db": b[2] if b else None})
    elif src == "raceresult":
        rows = d["rows"] or {}
        db = {r[0]: r[1:] for r in q("select lane,position,json_extract(data,'$.racer_number') from results where hd=? and jcd=? and rno=?", k)}
        for s in rows.get("order", []):
            lane = s["lane"]; b = db.get(lane)
            pos_src = int(s["pos"]) if s["pos"].isdigit() else None
            RR.append({"hd": hd, "jcd": jcd, "rno": rno, "lane": lane, "pos_src_raw": s["pos"], "pos_src": pos_src, "pos_db": b[0] if b else None,
                       "pos_st": ("db_no_row" if b is None else eq(pos_src, b[0])), "racer_src": s["racer_no"], "racer_db": b[1] if b else None,
                       "racer_st": "db_no_row" if b is None else ("match" if str(s["racer_no"]) == str(b[1]) else "MISMATCH")})
        dbp = {r[0]: r[1] for r in q("select combination,payout from payouts where hd=? and jcd=? and rno=? and ticket_type='sanrensho'", k)}
        srcp = {x["combination"]: x["payout"] for x in rows.get("sanrentan", [])}
        for c in sorted(set(dbp) | set(srcp)):
            PY.append({"hd": hd, "jcd": jcd, "rno": rno, "combination": c, "payout_src": srcp.get(c), "payout_db": dbp.get(c),
                       "status": "match" if srcp.get(c) == dbp.get(c) else ("MISSING_IN_DB" if c not in dbp else ("NOT_IN_SRC" if c not in srcp else "MISMATCH"))})
        if not dbp and not srcp:
            PY.append({"hd": hd, "jcd": jcd, "rno": rno, "combination": None, "payout_src": None, "payout_db": None, "status": "both_none"})
    elif src == "racelist":
        db = {r[0]: r[1:] for r in q("select lane,racer_no,grade,motor_no,json_extract(data,'$.national_win_rate'),json_extract(data,'$.motor_2ren_rate'),json_extract(data,'$.national_2ren_rate') from entries where hd=? and jcd=? and rno=?", k)}
        for s in d["rows"] or []:
            lane = s["lane"]; b = db.get(lane)
            f = lambda x: float(x) if x not in (None, "", "-") else None
            RL.append({"hd": hd, "jcd": jcd, "rno": rno, "lane": lane, "racer_src": s["racer_no"], "racer_db": b[0] if b else None,
                       "racer_st": "db_no_row" if b is None else ("match" if str(s["racer_no"]) == str(b[0]) else "MISMATCH"),
                       "grade_src": s["grade"], "grade_db": b[1] if b else None, "grade_st": "db_no_row" if b is None else ("match" if s["grade"] == b[1] else "MISMATCH"),
                       "motor_src": s["motor_no"], "motor_db": b[2] if b else None, "motor_st": "db_no_row" if b is None else eq(f(s["motor_no"]), b[2]),
                       "nwr_src": f(s["national_win_rate"]), "nwr_db": b[3] if b else None, "nwr_st": "db_no_row" if b is None else eq(f(s["national_win_rate"]), b[3], 0.005),
                       "n2r_src": f(s["national_2ren_rate"]), "n2r_db": b[5] if b else None, "n2r_st": "db_no_row" if b is None else eq(f(s["national_2ren_rate"]), b[5], 0.005),
                       "m2r_src": f(s["motor_2ren_rate"]), "m2r_db": b[4] if b else None, "m2r_st": "db_no_row" if b is None else eq(f(s["motor_2ren_rate"]), b[4], 0.005)})
S = []
def summ(name, df, cols):
    df.to_csv(OUT / f"compare_{name}.csv", index=False)
    for c in cols:
        for v, n in df[c].value_counts().items(): S.append({"source": name, "field": c, "status": v, "count": int(n), "races": int(df[df[c] == v].groupby(["hd", "jcd", "rno"]).ngroups)})
summ("oriten", pd.DataFrame(O), ["lap_st", "mawari_st", "chokusen_st"])
summ("beforeinfo", pd.DataFrame(BI), ["racer_st", "et_bi_st", "et_res_st", "st_st"])
summ("raceresult", pd.DataFrame(RR), ["pos_st", "racer_st"])
summ("payout", pd.DataFrame(PY), ["status"])
summ("racelist", pd.DataFrame(RL), ["racer_st", "grade_st", "motor_st", "nwr_st", "n2r_st", "m2r_st"])
st = pd.DataFrame(ST); st.to_csv(OUT / "compare_fetch_status.csv", index=False)
for v, n in st.groupby(["src", "fetch_status"]).size().items(): S.append({"source": "fetch", "field": v[0], "status": v[1], "count": int(n), "races": int(n)})
pd.DataFrame(S).to_csv(OUT / "compare_summary.csv", index=False); print(pd.DataFrame(S).to_string())
