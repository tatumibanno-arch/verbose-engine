"""監査用: 展示タイムの3つの出どころを比べる。
 1) beforeinfo.exhibition_time（boatrace.jp 直前情報。DB の分はレース後にまとめて取ったもの）
 2) results.data.exhibition_time（競走成績 K ファイル）
 3) 締切前に live_alert が実際に見た値（data/live/log*/*_watch.csv の「展示: ①6.7 …」、締切の約12分前に送った文）
出力: ex_compare_summary.csv, ex_compare_live.csv"""
import sqlite3, json, re, glob, pandas as pd, numpy as np
OUT = "/home/user/verbose-engine/audits/2026-12-01/2_3_leak_parity/"
c = sqlite3.connect("file:/home/user/verbose-engine/data/boatrace.db?mode=ro", uri=True)
key = ["hd", "jcd", "rno", "lane"]
b = pd.read_sql("select hd,jcd,rno,lane,exhibition_time eb from beforeinfo where hd between '20250601' and '20261130'", c)
r = pd.read_sql("select hd,jcd,rno,lane,json_extract(data,'$.exhibition_time') er from results where hd between '20250601' and '20261130'", c)
r["er"] = pd.to_numeric(r.er, errors="coerce")
o = pd.read_sql("select distinct hd,jcd,rno from oriten where hd between '20250601' and '20261130'", c)
m = b.merge(r, on=key, how="outer").merge(o.assign(ori=1), on=["hd", "jcd", "rno"], how="left")
m = m[m.ori == 1]
both = m.dropna(subset=["eb", "er"])
d = (both.eb - both.er).abs()
races_diff = both[d > 1e-9][["hd", "jcd", "rno"]].drop_duplicates()
summ = {
    "艇数（オリ展のあるレース）": len(m),
    "両方あり": len(both),
    "値が違う艇": int((d > 1e-9).sum()),
    "値が違うレース": len(races_diff),
    "beforeinfoだけ無い艇": int((m.eb.isna() & m.er.notna()).sum()),
    "resultsだけ無い艇": int((m.er.isna() & m.eb.notna()).sum()),
    "両方無い艇": int((m.er.isna() & m.eb.isna()).sum()),
    "beforeinfo がそもそも無いレース": int(m.groupby(["hd", "jcd", "rno"]).eb.count().eq(0).sum()),
}
print(summ)
pd.Series(summ).to_csv(OUT + "ex_compare_summary.csv", header=["値"])
both[d > 1e-9].to_csv(OUT + "ex_compare_diff_rows.csv", index=False)
# 締切前に見た値（watch の文）
rows = []
for f in sorted(glob.glob("/home/user/verbose-engine/data/live/log*/*_watch.csv")):
    hd = f.split("/")[-1][:8]
    try:
        w = pd.read_csv(f, dtype=str)
    except Exception:
        continue
    for x in w.itertuples():
        mm = re.search(r"展示: (.*?) \|", str(x.text))
        if not mm:
            continue
        for lane, v in re.findall(r"([①②③④⑤⑥])([0-9.]+)\(", mm.group(1)):
            rows.append(dict(hd=hd, jcd=str(x.jcd).zfill(2), rno=int(x.rno), lane="①②③④⑤⑥".index(lane) + 1, live=float(v), sent_at=x.sent_at, file=f.split("/")[-2]))
L = pd.DataFrame(rows).drop_duplicates(key)
L = L.merge(b, on=key, how="left").merge(r, on=key, how="left")
L["live_eq_before"] = (L.live - L.eb).abs() < 1e-9
L["live_eq_results"] = (L.live - L.er).abs() < 1e-9
L.to_csv(OUT + "ex_compare_live.csv", index=False)
print("締切前の値", len(L), "艇", L[["hd", "jcd", "rno"]].drop_duplicates().shape[0], "レース",
      " beforeinfo と一致", int(L.live_eq_before.sum()), " beforeinfo 無し", int(L.eb.isna().sum()),
      " results と一致", int(L.live_eq_results.sum()), " results 無し", int(L.er.isna().sum()))
print(L[~L.live_eq_before & L.eb.notna()].head(20).to_string())
