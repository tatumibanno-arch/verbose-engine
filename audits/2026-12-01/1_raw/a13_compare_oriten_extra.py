"""oriten_extra.jsonl（外れ値・重複・DB欠けのレースを BOATCAST から取り直したもの）と DB の照合。
出力: compare_oriten_extra.csv（1行=1艇）, compare_oriten_extra_summary.csv（理由×結果）, oriten_heads_seen.csv（見出し行の種類）"""
import json, sqlite3
from pathlib import Path
from collections import Counter
import pandas as pd
OUT = Path(__file__).resolve().parent
con = sqlite3.connect("file:/home/user/verbose-engine/data/boatrace.db?mode=ro", uri=True)
R, heads = [], Counter()
for d in map(json.loads, open(OUT / "oriten_extra.jsonl")):
    raw = d["raw"].replace("\r", "").split("\n")
    if d["raw"].startswith("data=") and len(raw) > 2: heads[(d["jcd"], raw[2])] += 1
    db = {r[0]: r[1:] for r in con.execute("select lane,lap,mawari,chokusen from oriten where hd=? and jcd=? and rno=?", (d["hd"], d["jcd"], d["rno"]))}
    src = {r["lane"]: r for r in (d["rows"] or [])}
    if not src and not db:
        R.append({"why": d["why"], "hd": d["hd"], "jcd": d["jcd"], "rno": d["rno"], "lane": None, "status": "both_none", "raw_head": d["raw"][:30].replace("\n", "|")}); continue
    for lane in sorted(set(src) | set(db)):
        s, b = src.get(lane), db.get(lane)
        rec = {"why": d["why"], "hd": d["hd"], "jcd": d["jcd"], "rno": d["rno"], "lane": lane}
        st = []
        for i, c in enumerate(["lap", "mawari", "chokusen"]):
            sv = s[c] if s else None; bv = b[i] if b else None
            rec[c + "_src"], rec[c + "_db"] = sv, bv
            st.append("match" if (sv is None and bv is None) or (sv is not None and bv is not None and abs(sv - bv) < 1e-6) else ("src_only" if bv is None else ("db_only" if sv is None else "MISMATCH")))
        rec["status"] = "match" if all(x == "match" for x in st) else "/".join(st)
        R.append(rec)
df = pd.DataFrame(R); df.to_csv(OUT / "compare_oriten_extra.csv", index=False)
s = df.groupby(["why", "status"]).apply(lambda g: pd.Series({"rows": len(g), "races": g.groupby(["hd", "jcd", "rno"]).ngroups})).reset_index()
s.to_csv(OUT / "compare_oriten_extra_summary.csv", index=False); print(s.to_string())
pd.DataFrame([{"jcd": j, "head": h, "n": n} for (j, h), n in heads.items()]).sort_values("jcd").to_csv(OUT / "oriten_heads_seen.csv", index=False)
print(pd.read_csv(OUT / "oriten_heads_seen.csv", dtype={"jcd": str}).head(3).to_string())
