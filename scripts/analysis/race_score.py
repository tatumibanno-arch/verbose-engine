"""女子戦の6人を点数で総合評価する（オリジナル展示・女子戦の枠別成績・モーターなど）。運用者の当日判断用。舟券は買わない。

  python scripts/analysis/race_score.py fit                       # 過去の女子戦で配点を決めて検証（重い。結果は race_score_weights.json）
  python scripts/analysis/race_score.py prep --date 20261226 --jcd 12   # その日の出走者の事前データを作る（朝に1回）
  python scripts/analysis/race_score.py live --date 20261226 --jcd 12 --rno 1   # 展示後に採点＋オッズ比較

配点＝条件付きロジット（1〜3着の順番に当てはめ）。各項目はレース内の平均との差で効く。
学習は 2025-06〜2026-07 の女子戦、検証は 2026-08〜。スタート展示は使わない（運用者の教訓）。
"""
import argparse, collections, json, math, pickle, sqlite3, sys, itertools
from datetime import datetime, timedelta
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
DB = f"file:{ROOT}/data/boatrace.db?mode=ro"
WF = Path(__file__).with_name("race_score_weights.json")
CACHE = ROOT / "data/web_cache"
P1 = [0, .54, .15, .14, .10, .05, .02]; P3 = [0, .81, .61, .56, .46, .36, .20]
GROUPS = collections.OrderedDict([
    ("枠", ["c2", "c3", "c4", "c5", "c6"]),
    ("枠別(女子戦)", ["cw", "ct"]),
    ("地力(女子戦)", ["pw", "pt", "nwr"]),
    ("近況", ["f90", "meet"]),
    ("ST", ["st"]),
    ("モーター", ["m60", "m2"]),
    ("展示", ["ex"]),
    ("オリ展", ["lap", "maw", "cho"]),
])
FEATS = [f for g in GROUPS.values() for f in g]
PRE = ["cw", "ct", "pw", "pt", "nwr", "f90", "meet", "st", "m60", "m2"]
day = lambda s: datetime.strptime(s, "%Y%m%d").toordinal()


def females(c):
    s = set()
    for no, d in c.execute("select racer_no,data from racer_stats"):
        if json.loads(d).get("sex") in (2, "2"): s.add(int(no))
    return s


def load(c, frm, to):
    R = collections.defaultdict(dict)
    for hd, j, rno, l, no, d in c.execute("select hd,jcd,rno,lane,racer_no,data from entries where hd between ? and ?", (frm, to)):
        x = json.loads(d)
        R[(hd, j, rno)][l] = dict(no=int(no), nwr=x.get("national_win_rate") or 0, m2=x.get("motor_2ren_rate") or 0, mno=x.get("motor_no"), name=x.get("racer_name"), grade=x.get("grade"), rn=x.get("race_name"), ct_=x.get("close_time"))
    for hd, j, rno, l, p, d in c.execute("select hd,jcd,rno,lane,position,data from results where hd between ? and ?", (frm, to)):
        k = (hd, j, rno)
        if k in R and l in R[k]:
            x = json.loads(d); R[k][l].update(pos=int(p) if p is not None else None, co=x.get("entrance_position"), sti=x.get("st_timing"), res=1)
    return R


class State:
    """日付順に積み上げる。評価する日の前日までしか見ない。"""
    def __init__(s): s.r = collections.defaultdict(list); s.m = collections.defaultdict(list)

    def add(s, k, race, women):
        d = day(k[0]); avg = np.mean([v["nwr"] for v in race.values()])
        for l, v in race.items():
            if not v.get("res") or not v.get("co"): continue
            co, p = v["co"], v.get("pos") or 9
            if women: s.r[v["no"]].append((d, co, (p == 1) - P1[co], (p <= 3) - P3[co], v.get("sti"), k[1]))
            e = min(.97, max(.03, (P3[co] if women else [0, .82, .60, .56, .48, .34, .20][co]) + .09 * (v["nwr"] - avg)))
            s.m[(k[1], v["mno"])].append((d, (p <= 3) - e))

    def feat(s, hd, j, v, lane):
        d = day(hd); h = [x for x in s.r[v["no"]] if d - 730 <= x[0] < d]; vs = [x[4] for x in s.r[v["no"]] if x[5] == j and x[4] is not None and x[0] < d]
        sh = lambda xs, n: sum(xs) / (len(xs) + n)
        pw, pt = sh([x[2] for x in h], 30), sh([x[3] for x in h], 30)
        hc = [x for x in h if x[1] == lane]
        st = [x[4] for x in h[-60:] if x[4] is not None]
        m = [x[1] for x in s.m[(j, v["mno"])] if d - 60 <= x[0] < d]
        return dict(cw=sh([x[2] - pw for x in hc], 20), ct=sh([x[3] - pt for x in hc], 20), pw=pw, pt=pt, nwr=v["nwr"],
                    f90=sh([x[3] for x in h if x[0] >= d - 90], 10), meet=sh([x[3] for x in h if x[0] >= d - 6 and x[5] == j], 5),
                    st=-(sum(st) + .16 * 10) / (len(st) + 10), m60=sh(m, 15), m2=v["m2"], nc=len(hc),
                    c1=(sum(x[2] + P1[lane] for x in hc) / len(hc) if hc else None), c3=(sum(x[3] + P3[lane] for x in hc) / len(hc) if hc else None), mn=len(m), stavg=(sum(st) / len(st) if st else None), stv=(sum(vs) / len(vs) if vs else None), nv=len(vs))


def matrix(rows):
    """rows: 6艇の dict（PRE と ex/lap/maw/cho、欠けは None）→ 6×特徴（レース内平均との差）"""
    X = np.zeros((6, len(FEATS)))
    for i in range(1, 6): X[i, FEATS.index(f"c{i+1}")] = 1
    for f in FEATS:
        if f in ("c2", "c3", "c4", "c5", "c6"): continue
        a = [r.get(f) for r in rows]; ok = [x for x in a if x is not None]
        if len(ok) < 4: continue
        mu = float(np.median(ok)) if f in ("ex", "lap", "maw", "cho") else float(np.mean(ok)); sg = -1 if f in ("ex", "lap", "maw", "cho") else 1
        cap = {"ex": .15, "lap": 1.0, "maw": .5, "cho": .3}.get(f, 1e9)
        X[:, FEATS.index(f)] = [0 if x is None else max(-cap, min(cap, sg * (x - mu))) for x in a]
    return X


def pl(p):
    return {f"{a+1}-{b+1}-{c+1}": p[a] * p[b] / (1 - p[a]) * p[c] / (1 - p[a] - p[b]) for a, b, c in itertools.permutations(range(6), 3)}


def softmax(u): u = u - u.max(-1, keepdims=True); e = np.exp(u); return e / e.sum(-1, keepdims=True)


def before(c, frm, to):
    E = collections.defaultdict(dict)
    for hd, j, n, l, x in c.execute("select hd,jcd,rno,lane,exhibition_time from beforeinfo where hd between ? and ?", (frm, to)): E[(hd, j, n)].setdefault(l, {})["ex"] = x
    for hd, j, n, l, a, b, d in c.execute("select hd,jcd,rno,lane,lap,mawari,chokusen from oriten where hd between ? and ?", (frm, to)): E[(hd, j, n)].setdefault(l, {}).update(lap=a, maw=b, cho=d)
    return E


def fit():
    from scipy.optimize import minimize
    c = sqlite3.connect(DB, uri=True); fem = females(c)
    R = load(c, "20230601", "20261225"); E = before(c, "20250601", "20261225"); S = State(); D = []
    byday = collections.defaultdict(list)
    for k in R: byday[k[0]].append(k)
    for hd in sorted(byday):
        ws = [k for k in byday[hd] if len(R[k]) == 6 and all(v["no"] in fem for v in R[k].values())]
        if hd >= "20250601":
            for k in ws:
                r = R[k]; o = {v.get("pos"): l for l, v in r.items()}
                if k not in E or not all(i in o for i in (1, 2, 3)) or not any(E[k].get(l, {}).get("lap") for l in r): continue
                rows = [dict(S.feat(hd, k[1], r[l], l), **E[k].get(l, {})) for l in range(1, 7)]
                D.append((k, matrix(rows), [o[1] - 1, o[2] - 1, o[3] - 1]))
        w = set(ws)
        for k in byday[hd]: S.add(k, R[k], k in w)
    K = [d[0] for d in D]; X = np.array([d[1] for d in D]); Y = np.array([d[2] for d in D])
    tr = np.array([k[0] < "20260801" for k in K]); te = ~tr; print("学習", tr.sum(), "検証", te.sum())
    sd = X[tr].reshape(-1, X.shape[2]).std(0) + 1e-9; Z = X / sd
    def nll(b, Z, Y, cols, lam):
        u = Z[:, :, cols] @ b; n = len(Y); idx = np.arange(n); alive = np.ones((n, 6), bool); L = 0; g = np.zeros(len(cols))
        for t in range(3):
            uu = np.where(alive, u, -1e9); p = softmax(uu); L -= np.log(p[idx, Y[:, t]] + 1e-300).sum()
            g -= (Z[idx, Y[:, t]][:, cols] - np.einsum("ni,nif->nf", p, Z[:, :, cols])).sum(0); alive[idx, Y[:, t]] = False
        return L / n + lam * b @ b, g / n + 2 * lam * b
    def train(cols): return minimize(nll, np.zeros(len(cols)), args=(Z[tr], Y[tr], cols, 1e-4), jac=True, method="L-BFGS-B").x
    def rep(p, name): print(f"{name}: 1着の対数損失 {-np.log(p[np.arange(len(p)), Y[te][:,0]]).mean():.4f} / 評価1位が1着 {(p.argmax(1)==Y[te][:,0]).mean():.1%}")
    allc = list(range(len(FEATS))); b = train(allc); P = softmax(Z[te] @ b)
    for name, drop in [("枠だけ", [g for g in GROUPS if g != "枠"])] + [(f"{g}なし", [g]) for g in GROUPS if g != "枠"] + [("全部", [])]:
        cols = [i for i, f in enumerate(FEATS) if not any(f in GROUPS[g] for g in drop)]; rep(softmax(Z[te][:, :, cols] @ train(cols)), name)
    # 市場（確定オッズ。締切前とは違う）と比べる
    O = {}
    kt = [k for k, t in zip(K, te) if t]
    for k in kt:
        o = dict(c.execute("select combination,odds from odds where hd=? and jcd=? and rno=? and ticket_type='sanrensho' and odds>0", k))
        if len(o) >= 100: O[k] = o
    ii = [i for i, k in enumerate(kt) if k in O]; M = np.array([[sum(1 / v for q, v in O[kt[i]].items() if q[0] == str(h)) for h in range(1, 7)] for i in ii]); M /= M.sum(1, keepdims=True)
    y = Y[te][ii][:, 0]; P2 = P[ii]; n = np.arange(len(ii))
    print(f"オッズあり {len(ii)}R 市場の対数損失 {-np.log(M[n,y]).mean():.4f} 市場1位が1着 {(M.argmax(1)==y).mean():.1%} / 点数 {-np.log(P2[n,y]).mean():.4f}")
    best = min((-np.log(softmax(a * np.log(P2) + (1 - a) * np.log(M))[n, y]).mean(), a) for a in np.arange(0, 1.01, .05)); print("混ぜたとき最良", best)
    pay = {}
    for k in O:
        q = c.execute("select combination,payout from payouts where hd=? and jcd=? and rno=? and ticket_type='sanrensho'", k).fetchone()
        if q: pay[k] = q
    for a in (1.0, .5, .3):
        for lo in (1.0, 1.2, 1.5, 2.0):
            B = H = RR = 0; days = set()
            for x, i in enumerate(ii):
                k = kt[i]
                if k not in pay: continue
                q = pl(softmax(a * np.log(P2[x]) + (1 - a) * np.log(M[x])))
                s = [z for z, v in O[k].items() if z in q and q[z] * v >= lo and v <= 100]
                B += len(s); RR += len(s) > 0
                if pay[k][0] in s: H += pay[k][1] / 100
            print(f"点数の重み{a} 期待値{lo}以上・100倍以下: {RR}R {B}点 回収率 {H/max(B,1):.1%}")
    # 頭の妙味
    r = P2 / M
    for lo, hi in [(0, .7), (.7, .9), (.9, 1.1), (1.1, 1.3), (1.3, 1.6), (1.6, 9)]:
        m = (r >= lo) & (r < hi) & (M >= .03); w = np.zeros_like(M); w[n, y] = 1
        if m.sum(): print(f"点数の頭率÷市場の頭率 {lo}〜{hi}: {m.sum()}艇 点数{P2[m].mean():.1%} 市場{M[m].mean():.1%} 実際{w[m].mean():.1%}")
    fin = minimize(nll, b, args=(Z, Y, allc, 1e-4), jac=True, method="L-BFGS-B").x
    WF.write_text(json.dumps(dict(w=dict(zip(FEATS, (fin / sd).tolist())), n=len(K), test_n=int(te.sum())), ensure_ascii=False, indent=1)); print({f: round(float(x), 3) for f, x in zip(FEATS, fin)})


def prep(a):
    c = sqlite3.connect(DB, uri=True); fem = females(c); frm = (datetime.strptime(a.date, "%Y%m%d") - timedelta(days=760)).strftime("%Y%m%d")
    R = load(c, frm, a.date); S = State()
    for k in sorted(R):
        if k[0] < a.date: S.add(k, R[k], len(R[k]) == 6 and all(v["no"] in fem for v in R[k].values()))
    out = {k[2]: {l: dict(v, **S.feat(a.date, a.jcd, v, l)) for l, v in R[k].items()} for k in R if k[0] == a.date and k[1] == a.jcd}
    import tenkai as tk
    K = tk.kimarite(int(frm[:4]), int(a.date[:4])); H = collections.defaultdict(list)
    nos = {v["no"] for x in out.values() for v in x.values()}; W = collections.defaultdict(collections.Counter)
    for k, r in R.items():
        if k in K and len(r) == 6 and all(v["no"] in fem for v in r.values()):
            if k[0] < a.date: tk.add(H, k, r, K[k])
            for l, v in r.items():
                if k[0] < a.date and v.get("pos") == 1 and v["no"] in nos: W[v["no"]][K[k]] += 1
    for x in out.values():
        for l, v in x.items(): v["kim"] = dict(W[v["no"]]); v["tk"] = tk.rates(H, v["no"], a.date, l)
    CACHE.mkdir(parents=True, exist_ok=True); (CACHE / f"race_score_{a.date}_{a.jcd}.pkl").write_bytes(pickle.dumps(out)); print("prep", len(out), "R")


def live(a):
    import requests, scrape_web as sw, scrape_oriten as so
    B = pickle.loads((CACHE / f"race_score_{a.date}_{a.jcd}.pkl").read_bytes())[a.rno]; w = json.loads(WF.read_text())["w"]; W = np.array([w[f] for f in FEATS])
    s = requests.Session(); b = sw.parse_beforeinfo(sw.fetch("beforeinfo", a.date, a.jcd, a.rno, s) or "") or []; _, o = so.fetch((a.date, a.jcd, a.rno))
    bi = {x["lane"]: x for x in b}; oi = {x["lane"]: x for x in o or []}
    rows = [dict(B[l], ex=bi.get(l, {}).get("exhibition_time"), lap=oi.get(l, {}).get("lap"), maw=oi.get(l, {}).get("mawari"), cho=oi.get(l, {}).get("chokusen")) for l in range(1, 7)]
    X = matrix(rows); P = softmax(X @ W); od = {q: v for _, q, v, _ in sw.parse_odds3t(sw.fetch("odds3t", a.date, a.jcd, a.rno, s) or "") if v}
    M = np.array([sum(1 / v for q, v in od.items() if q[0] == str(h)) for h in range(1, 7)]) if od else None
    if M is not None: M = M / M.sum()
    r0 = rows[0]; print(f"{a.rno}R {(r0['rn'] or '').strip()} 締切{r0['ct_']}  オリ展{'あり' if oi else 'まだ'} 展示{'あり' if any(x['ex'] for x in rows) else 'まだ'} オッズ{'あり' if od else 'まだ'}")
    if b: print(f"風{b[0].get('wind_speed')}m 向き{b[0].get('wind_direction')} 波{b[0].get('wave_height')}cm")
    C = X * W; g = {k: C[:, [FEATS.index(f) for f in v]].sum(1) for k, v in GROUPS.items()}
    U = X @ W; sc = 50 + 15 * (U - U.mean()); rk = {int(i): n + 1 for n, i in enumerate(np.argsort(-U))}
    U0 = matrix([dict(r, ex=None, lap=None, maw=None, cho=None) for r in rows]) @ W; s0 = 50 + 15 * (U0 - U0.mean()); nl = sc - 15 * (g["枠"] - g["枠"].mean())
    print("展示前→展示後｜枠抜き: " + " ".join(f"{i+1}:{s0[i]:.0f}→{sc[i]:.0f}｜{nl[i]:.0f}" for i in range(6)))
    print("艇 選手 級 総合点 評価 | " + " ".join(GROUPS) + " | 頭率 市場 | 女子戦この枠(1着/3内/走) ST 機(2連/60日残り/走) 展示 一周 まわり 直線 進入 チルト 部品")
    for i, r in enumerate(rows):
        f = lambda z, q="{:.2f}": "-" if z is None else q.format(z); bb = bi.get(i + 1, {})
        print(f"{i+1} {r['name']} {r['grade']} {sc[i]:.0f}点 {rk[i]}位 | " + " ".join(f"{15*(g[k][i]-g[k].mean()):+.0f}" for k in GROUPS) + f" | {P[i]:.0%} {'-' if M is None else format(M[i], '.0%')} | {f(r['c1'],'{:.0%}')}/{f(r['c3'],'{:.0%}')}/{r['nc']} {f(r['stavg'])} {r['mno']}号({r['m2']}%/{r['m60']:+.2f}/{r['mn']}) {f(r['ex'])} {f(r['lap'])} {f(r['maw'])} {f(r['cho'])} {bb.get('start_course')} {bb.get('tilt')} {bb.get('parts_changed') or '-'}")
    rank = lambda xs: [None if x is None else 1 + sum(y is not None and y > x + 1e-9 for y in xs) for x in xs]
    neg = lambda q: [None if r[q] is None else -r[q] for r in rows]
    show = lambda t, v, fm: print(t + ": " + " ＞ ".join(f"{i+1}({fm(i)})" for i in sorted(range(6), key=lambda i: (v[i] is None, -(v[i] or 0)))))
    print("--詳細"); show("ST順(女子戦直近60走)", [r["st"] for r in rows], lambda i: f"{rows[i]['stavg'] or 0:.2f}")
    show("この場のST順(女子戦・走数)", [None if r.get("stv") is None else -r["stv"] for r in rows], lambda i: "走なし" if rows[i].get("stv") is None else f"{rows[i]['stv']:.3f}/{rows[i]['nv']}走"); show("モーター順(直近60日・相手と枠を引いた残り)", [r["m60"] for r in rows], lambda i: f"{rows[i]['m60']:+.2f}"); show("モーター順(公式2連率)", [r["m2"] for r in rows], lambda i: f"{rows[i]['m2']}")
    show("全国勝率", [r["nwr"] for r in rows], lambda i: f"{rows[i]['nwr']}"); show("女子戦の枠別1着率", [r["c1"] for r in rows], lambda i: f"{(rows[i]['c1'] or 0):.0%}")
    for q, t in (("ex", "展示"), ("lap", "一周"), ("maw", "まわり足"), ("cho", "直線")):
        if any(r[q] for r in rows): show(t + "順", neg(q), lambda i: f"{rows[i][q]}")
    for i, r in enumerate(rows):
        n = sum(r["kim"].values()); 
        if n: print(f"{i+1} 勝ち方({n}勝): " + " ".join(f"{k}{v/n:.0%}" for k, v in sorted(r["kim"].items(), key=lambda z: -z[1])))
    # 内隣との比較（makuri_neighbor.py、女子戦9,195R、まくり系で1着になった率）
    T = {3: (.103, .152, .129, .198, .054), 4: (.072, .112, .083, .132, .033), 5: (.038, .060, .044, .071, .021)}
    for l in (3, 4, 5):
        x, y = rows[l - 1], rows[l - 2]; ds, dm = x["st"] - y["st"], x["m60"] - y["m60"]; t = T[l]; e, m = ds >= .015, dm >= .05
        z = t[3] if e and m else t[1] if e else t[2] if m else t[4] if ds <= -.015 and dm <= -.05 else None
        if z: print(f"{l}が{l-1}をまくる形: {'STが早い' if e else ''}{'・' if e and m else ''}{'機が良い' if m else ''}{'STも機も負け' if z == t[4] else ''}（ST差{ds:+.3f} 機差{dm:+.2f}）→ 過去の同じ形は{z:.0%}（枠の平均{t[0]:.0%}）")
    import tenkai as tk
    tk.report({i + 1: r for i, r in enumerate(rows)}, P if M is None else M)  # 検証で頭率は点数よりオッズの方が当たっていた
    if od:
        Q = pl(softmax(a.mix * np.log(P) + (1 - a.mix) * np.log(M)))
        print("確率順: " + " ".join(f"{q} {Q[q]:.1%}/{od.get(q)}倍" for q in sorted(Q, key=lambda z: -Q[z])[:10]))
        v = sorted(((Q[q] * od[q], q) for q in Q if q in od and od[q] <= 150 and Q[q] >= .004), reverse=True)[:12]; print("妙味順(確率×オッズ): " + " ".join(f"{q} {e:.2f}/{od[q]}倍" for e, q in v))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("mode", choices=["fit", "prep", "live"]); ap.add_argument("--date"); ap.add_argument("--jcd", default="12"); ap.add_argument("--rno", type=int); ap.add_argument("--mix", type=float, default=.5)
    a = ap.parse_args(); {"fit": lambda _: fit(), "prep": prep, "live": live}[a.mode](a)
