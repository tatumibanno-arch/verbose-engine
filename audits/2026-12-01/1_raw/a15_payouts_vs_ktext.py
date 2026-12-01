"""payouts の3連単・単勝・複勝を、K ファイル元テキスト（data/lzh_cache）の各レースの払戻欄と全件照合する（独自の読み取り）。
同着で2行目に続く組番（行頭が空白で「1-4-2  3850」の形）も拾う。
出力: payouts_vs_ktext_summary.csv, payouts_vs_ktext_missing.csv（元テキストにあって DB に無い組番）"""
import pickle, re, sqlite3
from datetime import date, timedelta
from pathlib import Path
import pandas as pd
OUT = Path(__file__).resolve().parent
CACHE = Path("/home/user/verbose-engine/data/lzh_cache")
KB = re.compile(r"^(\d{2})KBGN\s*$(.*?)^\d{2}KEND", flags=re.M | re.S)
RH = re.compile(r"^\s*(\d{1,2})R\s+\S")
rows = []
d = date(2024, 3, 1)
while d <= date(2026, 11, 30):
    hd = d.strftime("%Y%m%d"); f = CACHE / f"{d:%Y}" / f"{d:%m}" / f"lzh_performance_{hd}.cache"
    for text in (pickle.load(open(f, "rb")).get("data") or {}).values():
        for m in KB.finditer(text):
            jcd = m.group(1); rno = None; sec = None; seen_head = False
            for line in m.group(2).split("\n"):
                h = RH.match(line)
                if h and "H" in line and "m" in line:  # レース見出し（距離 H1800m を含む）
                    rno = int(h.group(1)); sec = None; continue
                if rno is None: continue
                s = line.strip()
                if not s: sec = None; continue
                if s.startswith("単勝"):
                    sec = "tansho"; body = s[2:]
                    for a, b in re.findall(r"(\d)\s+(\d+)", body): rows.append((hd, jcd, rno, "tansho", a, int(b)))
                    continue
                if s.startswith("複勝"):
                    sec = "fukusho"
                    for a, b in re.findall(r"(\d)\s+(\d+)", s[2:]): rows.append((hd, jcd, rno, "fukusho", a, int(b)))
                    continue
                if s.startswith("３連単"): sec = "sanrensho"; s = s[3:].strip()
                elif re.match(r"^[２３拡]", s): sec = "other"; continue
                if sec == "sanrensho":
                    mm = re.match(r"^(\d-\d-\d)\s+(\d+)", s)
                    if mm: rows.append((hd, jcd, rno, "sanrensho", mm.group(1), int(mm.group(2))))
    d += timedelta(days=1)
k = pd.DataFrame(rows, columns=["hd", "jcd", "rno", "ticket_type", "combination", "payout_k"]).drop_duplicates()
con = sqlite3.connect("file:/home/user/verbose-engine/data/boatrace.db?mode=ro", uri=True)
p = pd.read_sql_query("select hd,jcd,rno,ticket_type,combination,payout from payouts where hd between '20240301' and '20261130' and ticket_type in ('sanrensho','tansho','fukusho')", con)
m = k.merge(p, how="outer", on=["hd", "jcd", "rno", "ticket_type", "combination"], indicator=True)
S = m.groupby(["ticket_type", "_merge"]).size().unstack(fill_value=0)
b = m[m._merge == "both"]; S["payout_mismatch"] = b.groupby("ticket_type").apply(lambda g: int((g.payout_k != g.payout).sum()))
S.to_csv(OUT / "payouts_vs_ktext_summary.csv"); print(S)
miss = m[m._merge != "both"]; miss.to_csv(OUT / "payouts_vs_ktext_missing.csv", index=False)
t3 = miss[(miss.ticket_type == "sanrensho") & (miss._merge == "left_only")]
print("sanrensho missing in DB:", len(t3), "races", t3.groupby(["hd", "jcd", "rno"]).ngroups, " 1号艇1着の組番:", int(t3.combination.str.startswith("1-").sum()))
print(t3.head(10).to_string())
