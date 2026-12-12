"""今日のレースから「攻め役が強いのに売れていない」形を探す（2026-12-12）。判断材料のみ。

    python scripts/analysis/ana_attacker_today.py [何分後から] [何分後まで]

攻め役 k（2〜5号艇）: モーター2連率がレース内2位以内、今節の展示タイム順位の平均が2.5位以内（＝伸びが良い）、今節平均STが内隣より0.03以上速い。
今の3連単オッズで k の頭シェアと k+1 の頭シェアを見る（確定前なので締切までに動く）。
"""
import subprocess, re, sys, glob, datetime as dt
import numpy as np, pandas as pd
sys.path.insert(0, "scripts")
from ingest import parse_schedule_text
from common import VENUES
import scrape_web as sw
JST = dt.timezone(dt.timedelta(hours=9)); now = dt.datetime.now(JST); hd = now.strftime("%Y%m%d")
a0, a1 = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) > 2 else (15, 180)
t = subprocess.run(["7z", "x", "-so", f"data/lzh_cache/B/b{hd[2:]}.lzh"], capture_output=True).stdout.decode("cp932", "replace")
e = pd.DataFrame(parse_schedule_text(t)); e["racer_no"] = e.racer_no.astype(int)
# 今節（過去7日・同じ場）の ST と展示タイム順位
rows = []
for f in sorted(glob.glob("data/lzh_cache/K/k*.lzh")):
    d = "20" + f[-10:-4]
    if not ((now - dt.timedelta(days=7)).strftime("%Y%m%d") <= d < hd): continue
    k = subprocess.run(["7z", "x", "-so", f], capture_output=True).stdout.decode("cp932", "replace"); jcd = rno = None; buf = []
    for line in k.splitlines():
        m = re.match(r"^(\d{2})KBGN", line)
        if m: jcd = m.group(1); continue
        m = re.match(r"^\s*(\d{1,2})R\s", line)
        if m: rno = int(m.group(1))
        m = re.match(r"^\s{2}(\S{2})\s+([1-6])\s(\d{4})\s.*?(\d\.\d\d)\s+([1-6])\s+(\S+)", line)
        if m and jcd:
            st = m.group(6); stv = np.nan if st[0] in "FL" else float(st)
            rows.append((d, jcd, rno, int(m.group(3)), float(m.group(4)), stv))
k = pd.DataFrame(rows, columns=["d", "jcd", "rno", "racer_no", "et", "st"])
k["erank"] = k.groupby(["d", "jcd", "rno"]).et.rank(method="min")
meet = k.groupby(["jcd", "racer_no"]).agg(n=("st", "size"), ms=("st", "mean"), er=("erank", "mean")).reset_index()
e = e.merge(meet, on=["jcd", "racer_no"], how="left")
e["mrank"] = e.groupby(["jcd", "rno"]).motor_2ren_rate.rank(ascending=False, method="min")
lo = (now + dt.timedelta(minutes=a0)).strftime("%H:%M"); hi = (now + dt.timedelta(minutes=a1)).strftime("%H:%M")
cand = []
for (jcd, rno), g in e.groupby(["jcd", "rno"]):
    ct = g.close_time.iloc[0]
    if not (lo <= ct <= hi): continue
    g = g.set_index("lane")
    for kk in (2, 3, 4, 5):
        if kk not in g.index or kk - 1 not in g.index: continue
        r, inner = g.loc[kk], g.loc[kk - 1]
        if r.n >= 2 and r.mrank <= 2 and r.er <= 2.5 and (inner.ms - r.ms) >= .03:
            cand.append((ct, jcd, rno, kk, r.racer_name, r.grade, r.motor_2ren_rate, r.er, r.ms, inner.ms))
print(f"{now:%H:%M} 対象 {lo}〜{hi}。攻め役の条件に合う艇: {len(cand)}")
out = []
for ct, jcd, rno, kk, nm, gr, mo, er, ms, ims in sorted(cand):
    h = subprocess.run(["curl", "-sS", "-f", "-m", "60", f"{sw.BASE}odds3t?jcd={jcd}&hd={hd}&rno={rno}"], capture_output=True).stdout.decode("utf-8", "replace")
    q = {cb.replace("-", ""): 1 / o for _, cb, o, _ in sw.parse_odds3t(h) if o}
    if len(q) < 100: print(f"  {ct} {VENUES[jcd]}{rno}R {kk}号艇: オッズ未発売"); continue
    S = sum(q.values()); sh = lambda i: sum(v for c, v in q.items() if c[0] == str(i)) / S
    p1 = sh(1); pk = sh(kk); pn = sh(kk + 1) if kk < 6 else 0
    co_k = 1 / sum(v for c, v in q.items() if c[0] == str(kk)); co_n = 1 / sum(v for c, v in q.items() if c[0] == str(kk + 1))
    out.append((ct, f"{VENUES[jcd]}{rno}R", jcd, rno, kk, nm, gr, mo, er, ms, ims, p1, pk, pn, co_k, co_n))
    print(f"  {ct} {VENUES[jcd]}{rno}R {kk}号艇 {nm}({gr}) モーター{mo:.0f}% 今節展示順位平均{er:.1f} 今節ST{ms:.2f}(内隣{ims:.2f}) | 頭シェア ①{p1:.0%} {kk}号艇{pk:.0%} {kk+1}号艇{pn:.0%} | {kk}頭20点の合成{co_k:.1f}倍 {kk+1}頭{co_n:.1f}倍")
pd.DataFrame(out, columns=["締切", "レース", "jcd", "rno", "攻め役", "選手", "級", "モーター", "展示順位平均", "今節ST", "内隣ST", "①頭", "攻め役頭", "外隣頭", "攻め役頭合成", "外隣頭合成"]).to_csv(sys.argv[3] if len(sys.argv) > 3 else "/dev/null", index=False)
