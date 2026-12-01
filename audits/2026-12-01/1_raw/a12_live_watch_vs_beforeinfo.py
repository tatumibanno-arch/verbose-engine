"""締切前アラートの本文（data/live/log/*_watch.csv の text）に書かれた展示タイム「展6.76」とスタ展ST「スタ展F.07」を
艇ごとに取り出し、DB の beforeinfo（夜に取り直した値）と照合する。締切後の訂正が混ざっていないかの確認。
出力: live_watch_vs_beforeinfo.csv（全行）, live_watch_vs_beforeinfo_summary.csv"""
import glob, re, sqlite3
from pathlib import Path
import pandas as pd
OUT = Path(__file__).resolve().parent
CIR = "①②③④⑤⑥"
rows = []
for f in sorted(glob.glob("/home/user/verbose-engine/data/live/log/*_watch.csv")):
    hd = Path(f).name[:8]
    w = pd.read_csv(f, dtype=str)
    for _, r in w.iterrows():
        sent_at = r.get("sent_at")
        for part in str(r.text).split(" | "):
            if not part or part[0] not in CIR: continue
            lane = CIR.index(part[0]) + 1
            et = re.search(r"展(\d\.\d\d?)\(", part); st = re.search(r"スタ展(F?L?)(\d?\.\d\d)", part)
            if not et and not st: continue
            stv = None
            if st: stv = float(st.group(2)) * (-1 if st.group(1) == "F" else 1)
            rows.append({"hd": hd, "jcd": str(r.jcd).zfill(2), "rno": int(r.rno), "lane": lane, "sent_at": sent_at, "file": Path(f).name,
                         "et_live": float(et.group(1)) if et else None, "st_live": stv, "st_live_raw": (st.group(1) + st.group(2)) if st else None})
lv = pd.DataFrame(rows)
con = sqlite3.connect("file:/home/user/verbose-engine/data/boatrace.db?mode=ro", uri=True)
db = pd.read_sql_query(f"select hd,jcd,rno,lane,exhibition_time et_db,start_st st_db from beforeinfo where hd between '{lv.hd.min()}' and '{lv.hd.max()}'", con)
m = lv.merge(db, on=["hd", "jcd", "rno", "lane"], how="left")
m["et_status"] = [("db_no_row" if pd.isna(b) else ("live_null" if pd.isna(a) else ("match" if abs(a - b) < 1e-6 else "MISMATCH"))) for a, b in zip(m.et_live, m.et_db)]
m["st_status"] = [("db_no_row" if pd.isna(b) else ("live_null" if pd.isna(a) else ("match" if abs(a - b) < 1e-6 else "MISMATCH"))) for a, b in zip(m.st_live, m.st_db)]
m.to_csv(OUT / "live_watch_vs_beforeinfo.csv", index=False)
s = pd.concat([m.et_status.value_counts().rename("et"), m.st_status.value_counts().rename("st")], axis=1).fillna(0).astype(int)
s.to_csv(OUT / "live_watch_vs_beforeinfo_summary.csv"); print(s); print("rows", len(m), "races", m.groupby(["hd", "jcd", "rno"]).ngroups, "days", m.hd.nunique())
print(m[(m.et_status == "MISMATCH") | (m.st_status == "MISMATCH")].head(20).to_string())
