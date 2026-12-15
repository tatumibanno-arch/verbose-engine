"""知らせの判定の再計算チェック（notes/search/2026-12-15-signal-recheck-plan.md）。
本番のコード（lap_one / score_one / p6_one / t4_one）は import しない。条件は docstring と notes/decisions.md から書き直した。
    python scripts/analysis/signal_recheck.py 20261201 20261215
"""
import csv, glob, json, math, re, sqlite3, sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LOG = ROOT / "data/live/log"
con = sqlite3.connect(ROOT / "data/boatrace.db")
REC_ONLY = {"01", "02", "04", "07", "21"}
L = range(1, 7)


def ok(v):
    return v is not None and v != "" and not (isinstance(v, float) and math.isnan(v))


def f(v):
    try:
        x = float(v)
        return None if math.isnan(x) else x
    except (TypeError, ValueError):
        return None


def avg_rank(d, high=False):
    it = sorted([(k, v) for k, v in d.items() if ok(v)], key=lambda kv: -kv[1] if high else kv[1])
    out, i = {}, 0
    while i < len(it):
        j = i
        while j + 1 < len(it) and it[j + 1][1] == it[i][1]:
            j += 1
        for t in range(i, j + 1):
            out[it[t][0]] = (i + j) / 2 + 1
        i = j + 1
    return out


def comp_rank(d, high=False):
    s = {k: (-d[k] if high else d[k]) for k in L}
    return {k: 1 + sum(s[j] < s[k] for j in L) for k in L}


def top2(d, head, high=False):
    c = sorted([k for k in L if k != head], key=lambda k: ((-d[k] if high else d[k]), k))
    return c[:2]


def full(d):
    return all(ok(d.get(k)) for k in L)


def stats_row(racer_no, hd):
    r = con.execute("select data from racer_stats where racer_no=? and hd<? order by hd desc limit 1", (str(racer_no), hd)).fetchone()
    return json.loads(r[0]) if r else None


def static(hd):
    out = defaultdict(dict)
    for jcd, rno, lane, rn, data in con.execute("select jcd,rno,lane,racer_no,data from entries where hd=?", (hd,)):
        d = json.loads(data); s = stats_row(rn, hd); k = int(lane)
        c2r = cw = None
        if s:
            n = s.get(f"c{k}_starts") or 0
            c2r = ((s.get(f"c{k}_pos1") or 0) + (s.get(f"c{k}_pos2") or 0) + 2) / (n + 5)
            if n >= 5:
                cw = (s.get(f"c{k}_pos1") or 0) / n
        out[(jcd, int(rno))][k] = dict(nw=f(d.get("national_win_rate")), mo=f(d.get("motor_2ren_rate")), c2r=c2r, cw=cw)
    return out


def oriten_snap(hd):
    """記録したオリジナル展示（その日の最後の取得）。{(jcd,rno): {lane: (lap,maw,cho)}}"""
    out = {}
    p = LOG / f"{hd}_s0_oriten.csv"
    if p.exists():
        rows = defaultdict(list)
        for r in csv.DictReader(open(p)):
            rows[(r["jcd"], int(r["rno"]))].append(r)
        for key, rs in rows.items():
            last = max(r["checked_at"] for r in rs)
            out[key] = {int(r["lane"]): (f(r["lap"]), f(r["mawari"]), f(r["chokusen"])) for r in rs if r["checked_at"] == last and r["lane"]}
    for jcd, rno, lane, lap, maw, cho in con.execute("select jcd,rno,lane,lap,mawari,chokusen from oriten where hd=?", (hd,)):
        out.setdefault((jcd, int(rno)), {}).setdefault(int(lane), (lap, maw, cho))
    return out


def judge_all(ori, et, st):
    lap = {k: v[0] for k, v in ori.items()}; maw = {k: v[1] for k, v in ori.items()}; cho = {k: v[2] for k, v in ori.items()}
    res = {}
    # イン逃げA（lap）
    laps = {k: v for k, v in lap.items() if ok(v)}
    if len(laps) >= 4:
        o = sorted(laps, key=lambda k: (laps[k], k))
        hit = o[0] == 1 and set(o[1:3]) == {2, 3} and laps[o[3]] - laps[o[2]] >= 0.4
        if hit and ok(et.get(2)) and ok(et.get(3)):
            res["lap"] = "1-2-3" if et[2] <= et[3] else "1-3-2"
        elif not hit:
            res["lap"] = None
    nw = {k: (st.get(k) or {}).get("nw") for k in L}; mo = {k: (st.get(k) or {}).get("mo") for k in L}
    c2 = {k: (st.get(k) or {}).get("c2r") for k in L}; cw = {k: (st.get(k) or {}).get("cw") for k in L}
    enough = sum(ok(v) for v in lap.values()) >= 5 and sum(ok(v) for v in et.values()) >= 5

    def pick(sc, gap):
        o = sorted(sc, key=lambda k: (sc[k], k))
        if len(o) < 4 or o[0] != 1 or sc[o[3]] - sc[o[2]] < gap:
            return None
        a, b = o[1], o[2]
        return f"1-{a}-{b}" if (ok(et.get(a)) and ok(et.get(b)) and et[a] <= et[b]) else f"1-{b}-{a}"
    if enough:
        rl, rm, rc, re_ = avg_rank(lap), avg_rank(maw), avg_rank(cho), avg_rank(et)
        rn, rmo, rc2 = avg_rank(nw, True), avg_rank(mo, True), avg_rank(c2, True)
        sc = {k: rl.get(k, 0) + rm.get(k, 3.5) + rc.get(k, 3.5) + re_.get(k, 0) + rn.get(k, 0) + rmo.get(k, 0) + rc2.get(k, 0) for k in L if k in lap}
        res["score"] = pick(sc, 10)
        sc4 = {k: rl.get(k, 0) + rc.get(k, 3.5) + re_.get(k, 0) + rmo.get(k, 0) for k in L if k in lap}
        res["score4"] = pick(sc4, 5.5)
    # 頭もの p6a/b/c（6艇そろったときだけ）
    res["p6a"] = res["p6b"] = res["p6c"] = None
    if full(lap) and full(maw) and full(cho) and full(mo):
        r_m, r_mo, r_c = comp_rank(maw), comp_rank(mo, True), comp_rank(cho)
        if r_m[2] == 1 and r_mo[2] <= 2 and r_c[1] >= 3 and r_mo[1] >= 3:
            t = top2(lap, 2)
            if sorted(t) == sorted(top2(maw, 2)):
                res["p6a"] = f"2-{t[0]}-{t[1]}"
    if full(lap) and full(maw) and full(cho) and full(et) and full(nw):
        r_c, r_e, r_w = comp_rank(cho), comp_rank(et), comp_rank(nw, True)
        if r_c[4] <= 2 and r_e[4] == 1 and r_w[4] == 1:
            t = top2(lap, 4)
            if sorted(t) == sorted(top2(maw, 4)):
                res["p6b"] = f"4-{t[0]}-{t[1]},4-{t[1]}-{t[0]}"
    if full(lap) and full(maw) and full(et) and full(nw):
        r_l, r_m, r_e = comp_rank(lap), comp_rank(maw), comp_rank(et)
        if r_l[3] == 1 and r_m[3] == 1 and r_e[3] <= 2 and r_e[1] >= 3:
            t = top2(nw, 3, True)
            res["p6c"] = f"3-{t[0]}-{t[1]}"
    # 単勝 tan4
    ch = {k: v for k, v in cho.items() if ok(v) and v > 0}
    t4 = None
    if 3 in ch and len(ch) >= 2 and all(v >= ch[3] for v in ch.values()) and cw.get(3) is not None \
            and all(v is None or v <= cw[3] for v in cw.values()):
        t4 = "4"
    res["tan4"] = t4
    return res


def read_log(hd):
    p = LOG / f"{hd}_s0_lapone.csv"
    out = {}
    if not p.exists():
        return out
    for r in csv.DictReader(open(p)):
        m = re.match(r"(該当|非該当|材料が出そろわず)(?:（(?!記録のみ)(\w+)）)?", r["result"])
        if not m:
            continue
        rule = m.group(2) or "lap"
        if m.group(1) == "材料が出そろわず":
            rule = "wait"
        out[(r["jcd"], int(r["rno"]), rule)] = (m.group(1) == "該当", r["combo"], "記録のみ" in r["result"])
    return out


def main(a, b):
    days = sorted(p.name[:8] for p in LOG.glob("2026*_s0_lapone.csv") if a <= p.name[:8] <= b)
    cnt, mism, cover = Counter(), [], []
    for hd in days:
        races = [(r["jcd"], int(r["rno"])) for r in csv.DictReader(open(ROOT / f"data/live/{hd}.csv"))]
        lg = read_log(hd)
        judged = {(j, r) for (j, r, _) in lg}
        waits = {(j, r) for (j, r, k) in lg if k == "wait"}
        cover.append((hd, len(races), len(judged & set(races)), len(waits), sorted(set(races) - judged)))
        ori = oriten_snap(hd); st = static(hd)
        et_all = defaultdict(dict)
        for jcd, rno, lane, e in con.execute("select jcd,rno,lane,exhibition_time from beforeinfo where hd=?", (hd,)):
            if ok(e) and e > 0:
                et_all[(jcd, int(rno))][int(lane)] = e
        for (jcd, rno, rule), (hit, combo, quiet) in lg.items():
            if rule in ("wait", "ml", "mak24"):
                continue
            mine = judge_all(ori.get((jcd, rno), {}), et_all.get((jcd, rno), {}), st.get((jcd, rno), {}))
            if rule not in mine:
                cnt[(rule, "再計算できず")] += 1; continue
            m = mine[rule]
            if (m is not None) == hit and (not hit or m == combo):
                cnt[(rule, "一致")] += 1
                if hit and rule in ("lap", "score", "score4") and quiet != (jcd in REC_ONLY):
                    mism.append((hd, jcd, rno, rule, "記録のみの扱いが違う", combo, m))
            else:
                cnt[(rule, "不一致")] += 1
                mism.append((hd, jcd, rno, rule, "記録=" + ("該当 " + combo if hit else "非該当"), "", "再計算=" + (m or "非該当")))
    # ②まくり
    mk = {}
    for r in csv.DictReader(open(ROOT / "data/paper/makuri24_picks.csv")):
        mk[(r["hd"], r["jcd"], int(r["rno"]))] = r
    mk_log = {(hd, j, r) for hd in days for (j, r, k), v in read_log(hd).items() if k == "mak24" and v[0]}
    mk_pick = {k for k in mk if a <= k[0] <= b and k[0] >= "20261210"}
    return cnt, mism, cover, mk_log, mk_pick


if __name__ == "__main__":
    cnt, mism, cover, mk_log, mk_pick = main(sys.argv[1], sys.argv[2])
    print("== 判定した範囲")
    for hd, n, j, w, miss in cover:
        print(hd, f"レース{n} 判定{j} 材料不足{w} 判定なし{n - j}", miss[:8])
    print("== 再計算との一致")
    for k in sorted(cnt):
        print(k, cnt[k])
    print("== 不一致")
    for m in mism:
        print(m)
    print("== ②まくり 前夜の選定", sorted(mk_pick), "\n   知らせの記録", sorted(mk_log))
