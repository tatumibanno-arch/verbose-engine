"""展示・一周・まわり足から枠の有利（内ほど速く出る）を引いた順位を出す。
枠の差: 展示タイム＝その場の過去のレース（2024年〜、DB）、一周・まわり足＝今節のオリジナル展示（対象レースより前）。強い選手が内に入る分も混ざるので目安。
使い方: exh_adj.py --date YYYYMMDD --jcd 12 --rno R --from 節初日"""
import argparse, collections, sqlite3, statistics as st, sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "scripts"))
import scrape_oriten as so
import scrape_web as w


def lane_mean(races):
    d = collections.defaultdict(list); top = collections.Counter(); n = 0
    for v in races:
        if len(v) < 6: continue
        m = st.mean(v.values()); b = min(v.values()); n += 1
        for l, t in v.items(): d[l].append(t - m); top[l] += t == b
    return {l: st.mean(x) for l, x in d.items()}, n, (top[1] / n if n else 0)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--date", required=True); ap.add_argument("--jcd", default="12"); ap.add_argument("--rno", type=int, required=True); ap.add_argument("--from", dest="frm", required=True); a = ap.parse_args()
    c = sqlite3.connect(f"file:{ROOT/'data/boatrace.db'}?mode=ro", uri=True)
    R = collections.defaultdict(dict)
    for h, r, l, t in c.execute("select hd,rno,lane,exhibition_time from beforeinfo where jcd=? and hd between '20240101' and ? and exhibition_time>0", (a.jcd, a.date)):
        if (h, r) < (a.date, a.rno): R[h, r][l] = t
    keys = []; d = datetime.strptime(a.frm, "%Y%m%d")
    while d.strftime("%Y%m%d") <= a.date:
        h = d.strftime("%Y%m%d"); keys += [(h, a.jcd, r) for r in range(1, 13) if h < a.date or r <= a.rno]; d += timedelta(1)
    with ThreadPoolExecutor(8) as ex: G = dict(ex.map(so.fetch, keys))
    now = {x["lane"]: x for x in G.pop((a.date, a.jcd, a.rno), None) or []}
    h = w._curl(f"https://www.boatrace.jp/owpc/pc/race/beforeinfo?rno={a.rno}&jcd={a.jcd}&hd={a.date}")
    ex_now = {x["lane"]: x["exhibition_time"] for x in (w.parse_beforeinfo(h) if h else []) if x["exhibition_time"]}
    names = dict(c.execute("select lane,racer_name from entries where hd=? and jcd=? and rno=?", (a.date, a.jcd, a.rno)))
    print(f"枠の有利を引いた順位 {a.rno}R（かっこは補正後の秒。内ほど速く出るのを引いた目安）")
    for nm, hist, cur in (("展示", R.values(), ex_now), *((n, [{x["lane"]: x[k] for x in v if x.get(k)} for v in G.values() if v], {l: x[k] for l, x in now.items() if x.get(k)}) for n, k in (("一周", "lap"), ("まわり足", "mawari")))):
        off, n, t1 = lane_mean(hist)
        if not cur or not off: print(f"  {nm}: まだ"); continue
        z = sorted((t - off.get(l, 0), l) for l, t in cur.items())
        print(f"  {nm}: " + " ＞ ".join(f"{l}{names.get(l,'')[:2]}({t:.2f})" for t, l in z) + f"｜{n}Rで①が1位 {t1:.0%}")


main()
