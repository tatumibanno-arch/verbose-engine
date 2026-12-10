"""知らせごとの過去の的中率を、本番の判定コードそのままで過去のデータに当てて数える（2026-12-11、Ban「計算し直して」）。
条件は変えない・探さない（数えるだけ）。材料: DB の oriten・beforeinfo・entries・racer_stats・決まり手。払戻は確定（締切前のオッズとは違う）。
    python scripts/analysis/signal_hit_replay.py 20250601 20261130 > notes/search/2026-12-11-signal-hit-replay.txt"""
import sys, sqlite3, json, math, collections
from datetime import datetime, timedelta
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "scripts/analysis"))
import lap_one, score_one, p6_one, t4_one, makuri_paper
from signal_names import NAMES
REC = {"01", "02", "04", "07", "21"}  # 桐生・戸田・平和島・蒲郡・芦屋（イン逃げA・B・C は買わない5場）
d0, d1 = sys.argv[1], sys.argv[2]
db = sqlite3.connect(ROOT / "data/boatrace.db")
HITS = []; jcd_cur = [""]
st = collections.defaultdict(lambda: [0, 0, 0, 0])   # (名前, 月) → レース, 的中, 購入, 払戻（1レース1,000円）
def pay(hd, jcd, rno, tt):
    return {c: p for c, p in db.execute("select combination,payout from payouts where hd=? and jcd=? and rno=? and ticket_type=?", (hd, jcd, rno, tt))}
def add(k, hd, combos, win, per):
    p = sum(win.get(c, 0) * per / 100 for c in combos)
    s = st[(k, hd[:6])]; s[0] += 1; s[1] += p > 0; s[2] += 1000; s[3] += p
    if p > 0: HITS.append((k, hd, jcd_cur[0], p))
d = datetime.strptime(d0, "%Y%m%d")
while d.strftime("%Y%m%d") <= d1:
    hd = d.strftime("%Y%m%d"); d += timedelta(days=1)
    races = db.execute("select distinct jcd,rno from oriten where hd=?", (hd,)).fetchall()
    if races:
        static = score_one.load_static(hd)
        for jcd, rno in races:
            o = [dict(lane=l, lap=a, mawari=m, chokusen=c) for l, a, m, c in db.execute("select lane,lap,mawari,chokusen from oriten where hd=? and jcd=? and rno=?", (hd, jcd, rno))]
            b = [dict(lane=l, exhibition_time=e) for l, e in db.execute("select lane,exhibition_time from beforeinfo where hd=? and jcd=? and rno=?", (hd, jcd, rno))]
            w3 = pay(hd, jcd, rno, "sanrensho")
            if not w3: continue
            sc = static.get((jcd, int(rno)), {}); jcd_cur[0] = f"{jcd}-{rno}"
            res = {}
            if jcd not in REC:
                res["lap"] = lap_one.judge(o, b); res["score"] = score_one.judge(o, b, sc); res["score4"] = score_one.judge4(o, b, sc)
            try: res.update(p6_one.judge(o, b, sc) or {})
            except Exception: pass
            for k, r in res.items():
                if r and not r.get("wait") and r.get("combo"):
                    cs = [x.strip() for x in r["combo"].split(",")]
                    add(k, hd, cs, w3, 1000 / len(cs))
            r = t4_one.judge(o, hd, jcd, int(rno))
            if r: add("tan4", hd, ["4"], pay(hd, jcd, rno, "tansho"), 1000)
    try: mk = makuri_paper.pick(hd)
    except Exception: mk = None
    if mk is not None and len(mk):
        for _, x in mk.iterrows():
            jcd_cur[0] = f"{x.jcd}-{x.rno}"; w3 = pay(hd, x.jcd, int(x.rno), "sanrensho")
            if w3: add("mak24", hd, ["2-4-1", "2-4-3"], w3, 500)
    print(hd, file=sys.stderr, flush=True)
order = ["lap", "score", "score4", "p6a", "p6b", "p6c", "tan4", "mak24"]
print(f"期間 {d0}〜{d1}。1レース1,000円（2点は1点500円）。確定払戻。イン逃げA・B・C は5場を除く。\n")
print("| 知らせ | レース | 的中 | 的中率 | 回収 | 月平均レース | 月平均的中 | 的中0の月 |\n|---|---|---|---|---|---|---|---|")
for k in order:
    ms = sorted(m for (kk, m) in st if kk == k)
    if not ms: print(f"| {NAMES.get(k,k)} | 0 | | | | | | |"); continue
    n = sum(st[(k, m)][0] for m in ms); h = sum(st[(k, m)][1] for m in ms); b = sum(st[(k, m)][2] for m in ms); p = sum(st[(k, m)][3] for m in ms)
    nm = len(ms)
    zero = sum(1 for m in ms if st[(k, m)][1] == 0)
    print(f"| {NAMES.get(k,k)} | {n} | {h} | {h/n*100:.1f}% | {p/b:.2f} | {n/nm:.1f} | {h/nm:.1f} | {zero}/{nm} |")
print("\n月ごと（レース/的中）")
for k in order:
    ms = sorted(m for (kk, m) in st if kk == k)
    print(NAMES.get(k, k), " ".join(f"{m[2:]}:{st[(k,m)][0]}/{st[(k,m)][1]}" for m in ms))
import json as _j
(Path(sys.argv[3]).write_text(_j.dumps({f"{k}|{m}": v for (k, m), v in st.items()})) if len(sys.argv) > 3 else None)
(Path(sys.argv[3]).with_suffix(".hits.json").write_text(_j.dumps(HITS)) if len(sys.argv) > 3 else None)
