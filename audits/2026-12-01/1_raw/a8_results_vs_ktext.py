"""results（DB）を、競走成績 K ファイルの元テキスト（data/lzh_cache の取得済みキャッシュ）と全件照合する。
元テキストの読み取りは scripts/parse_result_codes.py の parse_text（固定幅の別実装）を使う。
照合: 行の有無、着順（pos_raw が数字の艇）、選手番号。
出力: results_vs_ktext_summary.csv, results_vs_ktext_mismatch.csv"""
import sys, pickle, re, sqlite3
from datetime import date, timedelta
from pathlib import Path
import pandas as pd
sys.path.insert(0, "/home/user/verbose-engine/scripts")
import parse_result_codes as P
OUT = Path(__file__).resolve().parent
CACHE = Path("/home/user/verbose-engine/data/lzh_cache")
rows, missing_days, odd = [], [], []
d = date(2024, 3, 1)
while d <= date(2026, 11, 30):
    hd = d.strftime("%Y%m%d"); f = CACHE / f"{d:%Y}" / f"{d:%m}" / f"lzh_performance_{hd}.cache"
    if not f.exists(): missing_days.append(hd)
    else:
        files = pickle.load(open(f, "rb")).get("data") or {}
        for text in files.values():
            for m in P.K_BLOCK.finditer(text):
                rr = P.parse_text(hd, m.group(1), m.group(2), odd)
                rows += rr
    d += timedelta(days=1)
k = pd.DataFrame(rows)
con = sqlite3.connect("file:/home/user/verbose-engine/data/boatrace.db?mode=ro", uri=True)
r = pd.read_sql_query("select hd,jcd,rno,lane,position, json_extract(data,'$.racer_number') racer from results where hd between '20240301' and '20261130'", con)
m = k.merge(r, on=["hd", "jcd", "rno", "lane"], how="outer", indicator=True)
S = {"ktext_rows": len(k), "db_rows": len(r), "cache_missing_days": len(missing_days), "ktext_only": int((m._merge == "left_only").sum()), "db_only": int((m._merge == "right_only").sum())}
b = m[m._merge == "both"]
S["racer_mismatch"] = int((b.racer_no != b.racer).sum())
num = b.pos_raw.str.isdigit() & (b.pos_raw != "00")
S["pos_numeric_rows"] = int(num.sum())
S["pos_mismatch_numeric"] = int((num & (b.pos_raw.where(num, "0").astype(int) != b.position.fillna(-1))).sum())
S["pos_nonnumeric_but_db_has_position"] = int((~num & b.position.notna()).sum())
ko = m[m._merge == "left_only"]
S.update({f"ktext_only_code_{c or 'normal'}": int(n) for c, n in ko.code.value_counts().items()})
pd.DataFrame([S]).T.to_csv(OUT / "results_vs_ktext_summary.csv", header=["value"]); print(pd.DataFrame([S]).T)
pd.concat([ko.head(500), b[(num & (b.pos_raw.where(num, "0").astype(int) != b.position.fillna(-1))) | (b.racer_no != b.racer)]]).to_csv(OUT / "results_vs_ktext_mismatch.csv", index=False)
print("missing days", missing_days[:20])
