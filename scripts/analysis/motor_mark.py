"""節間の足（オリ展・展示の他艇比）と動画評価から、そのレースのモーター気配を ◎○−△× で出す。採点には入れない参考印。
足 = 同じレースの中央値との差を 展示.04・一周.35・まわり足.15 で割った合計の平均（対象レースより前だけ使う）。枠の有利は補正していない。
使い方: motor_mark.py --date YYYYMMDD --jcd 12 --rno R --from 節初日"""
import argparse, collections, json, sqlite3, statistics as st, sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "scripts"))
import scrape_oriten as so
UNIT = {"ex": .04, "lap": .35, "maw": .15}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--date", required=True); ap.add_argument("--jcd", default="12"); ap.add_argument("--rno", type=int, nargs="*"); ap.add_argument("--from", dest="frm", required=True); a = ap.parse_args()
    c = sqlite3.connect(f"file:{ROOT/'data/boatrace.db'}?mode=ro", uri=True)
    days = []; d = datetime.strptime(a.frm, "%Y%m%d")
    while d.strftime("%Y%m%d") <= a.date: days.append(d.strftime("%Y%m%d")); d += timedelta(1)
    vf = ROOT / "config" / f"motor_video_{a.jcd}.json"; vid = json.loads(vf.read_text()) if vf.exists() else {}
    top = max(a.rno or [12])
    keys = [(h, a.jcd, r) for h in days for r in range(1, 13) if h < a.date or r < top]
    foot = collections.defaultdict(list)
    with ThreadPoolExecutor(8) as ex: got = dict(ex.map(so.fetch, keys))
    for (h, j, r), rows in got.items():
        ent = dict(c.execute("select lane,motor_no from entries where hd=? and jcd=? and rno=?", (h, j, r)))
        X = dict(c.execute("select lane,exhibition_time from beforeinfo where hd=? and jcd=? and rno=?", (h, j, r)))
        P = dict(c.execute("select lane,position from results where hd=? and jcd=? and rno=?", (h, j, r)))
        O = {x["lane"]: x for x in rows or []}
        V = {"ex": X, "lap": {l: O.get(l, {}).get("lap") for l in ent}, "maw": {l: O.get(l, {}).get("mawari") for l in ent}}
        s = collections.defaultdict(list); rk = collections.defaultdict(dict)
        for k, v in V.items():
            ok = [x for x in v.values() if x]
            if len(ok) < 4: continue
            m = st.median(ok)
            for l, x in v.items():
                if x: s[l].append(max(-3, min(3, (m - x) / UNIT[k]))); rk[l][k] = 1 + sum(y < x for y in ok)
        for l, m in ent.items():
            if len(s[l]) >= 2: foot[m].append((h, r, l, 3 * st.mean(s[l]), "/".join(str(rk[l].get(k, "-")) for k in UNIT), P.get(l)))
    for r in a.rno or range(1, 13):
        print(f"モーター気配 {r}R（足は節間の他艇比、順位は展示/一周/まわり足。節間の数走だけが元。買い目の判断には使わない）")
        for l, n, m in c.execute("select lane,racer_name,motor_no from entries where hd=? and jcd=? and rno=? order by lane", (a.date, a.jcd, r)):
            L = [x for x in foot[m] if (x[0], x[1]) < (a.date, r)]; f = st.mean([x[3] for x in L]) if L else 0; v = vid.get(str(m), 0)
            t = f + 1.5 * v; mk = "◎" if t >= 3 else "○" if t >= 1.2 else "×" if t <= -3 else "△" if t <= -1.2 else "−"
            print(f"  {l} {n} {m}号機 足{f:+.1f} 動画{ {1:'良',-1:'悪'}.get(v,'—') } " + " ".join(f"[{x[0][6:]}日{x[1]}R{x[2]}号 {x[4]}→{x[5] if x[5] else '-'}着]" for x in L))


main()
