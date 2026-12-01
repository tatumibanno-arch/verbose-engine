"""保存した beforeinfo の生 HTML（scratchpad/raw）を、本番パーサとは別の方法で読み、本番パーサの結果と比べる。
別の方法: 'table1_boatImage1Number' で HTML を区切り、各片の最初の数字=艇番、'table1_boatImage1Time' の中身=ST。
展示タイムは各 tbody の5番目の td を読む代わりに、tbody 内のテキストから「6.xx/7.xx」の最初の値を取る。
出力: beforeinfo_independent_check.csv"""
import re, sys, glob, os
from pathlib import Path
import pandas as pd
sys.path.insert(0, "/home/user/verbose-engine/scripts")
import scrape_web
RAW = os.environ.get("RAWDIR", "/tmp/claude-0/-home-user-verbose-engine/968008a0-6ecf-5641-a3ff-006912b41722/scratchpad/raw")
R = []
for f in sorted(glob.glob(RAW + "/beforeinfo_*.html")):
    h = open(f).read(); prod = {r["lane"]: r for r in scrape_web.parse_beforeinfo(h)}
    st = {}
    for course, piece in enumerate(h.split("table1_boatImage1Number")[1:], 1):
        lane = re.search(r">\s*(\d)\s*<", piece); t = re.search(r"table1_boatImage1Time[^>]*>\s*([^<\s]*)", piece)
        if lane: st[int(lane.group(1))] = (course, t.group(1) if t else "")
    tab = re.search(r'<table class="is-w748">(.*?)</table>', h, flags=re.S).group(1)
    for body in re.findall(r"<tbody[^>]*>(.*?)</tbody>", tab, flags=re.S):
        txt = re.sub(r"<[^>]+>", " ", body); lane = re.search(r"^\s*(\d)\s", txt)
        et = re.search(r"\s([67]\.\d\d)\s", txt)
        if not lane: continue
        l = int(lane.group(1)); p = prod.get(l, {})
        raw = st.get(l, (None, ""))[1]; v = None
        if raw: v = -float(raw[1:]) if raw.startswith("F") else (float(raw) if re.match(r"^\.?\d", raw) else None)
        R.append({"file": Path(f).name, "lane": l, "et_indep": float(et.group(1)) if et else None, "et_prod": p.get("exhibition_time"),
                  "st_indep": v, "st_prod": p.get("start_st"), "course_indep": st.get(l, (None,))[0], "course_prod": p.get("start_course")})
d = pd.DataFrame(R)
d["et_ok"] = (d.et_indep.fillna(-1) - d.et_prod.fillna(-1)).abs() < 1e-9
d["st_ok"] = (d.st_indep.fillna(-9) - d.st_prod.fillna(-9)).abs() < 1e-9
d["course_ok"] = d.course_indep.fillna(-1) == d.course_prod.fillna(-1)
d.to_csv(Path(__file__).resolve().parent / "beforeinfo_independent_check.csv", index=False)
print(len(d), "rows", d.file.nunique(), "pages; et_ok", d.et_ok.sum(), "st_ok", d.st_ok.sum(), "course_ok", d.course_ok.sum())
print(d[~(d.et_ok & d.st_ok & d.course_ok)].head(10).to_string())
