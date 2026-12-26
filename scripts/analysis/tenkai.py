"""女子戦の展開予想。逃げ率・まくられ率・差され率・まくり率と、展開ごとの2・3着。race_score.py prep/live から使う。
  python scripts/analysis/tenkai.py check   # 過去の率が次のレースでも効くかの検証と、展開ごとの相手の表（tenkai_table.json）を作る
"""
import collections, json, sys
from datetime import datetime
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; TF = Path(__file__).with_name("tenkai_table.json")
MK = ("まくり", "まくり差し")
day = lambda s: datetime.strptime(s, "%Y%m%d").toordinal()


def kimarite(y0, y1):
    import pandas as pd
    K = {}
    for y in range(y0, y1 + 1):
        f = ROOT / f"data/parquet/kimarite_{y}.parquet"
        if f.exists():
            d = pd.read_parquet(f)
            for h, j, r, k in zip(d.hd.astype(str), d.jcd, d.rno, d.kimarite): K[(h, str(j).zfill(2), int(r))] = str(k)
    return K


def add(H, k, race, kim):
    """H[選手] に (日, 進入コース, 出来事)。出来事: 逃げ/まくり/まくり差し/差し=自分が勝った、被まくり/被まくり差し/被差し=外の艇に負けた、他"""
    w = [v for v in race.values() if v.get("pos") == 1]
    if not w or not w[0].get("co"): return
    wc = w[0]["co"]; d = day(k[0])
    for v in race.values():
        co = v.get("co")
        if not co: continue
        e = kim if co == wc else ("被" + kim if wc > co else "他")
        H[v["no"]].append((d, co, e))


AVG = {}
def rates(H, no, hd, lane):
    d = day(hd); h = [x for x in H[no] if d - 730 <= x[0] < d]; o = {}
    c1 = [x[2] for x in h if x[1] == 1]; n = len(c1); o["n1"] = n
    o["逃げ"] = c1.count("逃げ"); o["被まくり"] = c1.count("被まくり"); o["被まくり差し"] = c1.count("被まくり差し"); o["被差し"] = c1.count("被差し")
    cl = [x[2] for x in h if x[1] == lane]; o["n"] = len(cl)
    for q in ("まくり", "まくり差し", "差し"): o["枠" + q] = cl.count(q)
    o["枠被まくり系"] = sum(e in ("被まくり", "被まくり差し") for e in cl)
    out = [x[2] for x in h if x[1] >= 2]; o["no"] = len(out); o["外まくり系"] = sum(e in MK for e in out); o["外差し"] = out.count("差し")
    return o


def check():
    import sqlite3; sys.path.insert(0, str(Path(__file__).parent)); import race_score as rs
    c = sqlite3.connect(rs.DB, uri=True); fem = rs.females(c); R = rs.load(c, "20230601", "20261225"); K = kimarite(2023, 2026); H = collections.defaultdict(list)
    ws = sorted(k for k, r in R.items() if len(r) == 6 and all(v["no"] in fem for v in r.values()) and k in K); D = collections.defaultdict(list); buf = []; cur = None
    T = collections.defaultdict(collections.Counter); C3 = collections.defaultdict(collections.Counter); tot = collections.Counter(); base = collections.defaultdict(collections.Counter)
    for k in ws:
        if k[0] != cur:
            for z in buf: add(H, z, R[z], K[z])
            buf = []; cur = k[0]
        buf.append(k); r = R[k]; p = {v.get("pos"): v.get("co") for v in r.values()}; kim = K[k]
        by = {v.get("co"): v for v in r.values()}
        if not p.get(1) or not p.get(2) or not p.get(3): continue
        key = f"{p[1]}{kim}"; T[key][p[2]] += 1; C3[key][p[3]] += 1; tot[key] += 1
        for co in by:
            if co: base[co]["n"] += 1; base[co]["まくり系"] += p[1] == co and kim in MK; base[co]["差し"] += p[1] == co and kim == "差し"; base[co]["被まくり系"] += (p[1] or 0) > co and kim in MK
        if k[0] < "20250101" or 1 not in by: continue
        a = rates(H, by[1]["no"], k[0], 1); out = p[1] > 1
        if a["n1"] >= 20:
            D["①被まくり"].append(((a["被まくり"] + a["被まくり差し"]) / a["n1"], out and kim in MK)); D["①被差し"].append((a["被差し"] / a["n1"], out and kim == "差し")); D["①逃げ"].append((a["逃げ"] / a["n1"], kim == "逃げ"))
        for co in (3, 4, 5):
            if co in by:
                a = rates(H, by[co]["no"], k[0], co)
                if a["n"] >= 15: D[f"{co}コースまくり系"].append(((a["枠まくり"] + a["枠まくり差し"]) / a["n"], p[1] == co and kim in MK))
        if 2 in by:
            a = rates(H, by[2]["no"], k[0], 2)
            if a["n"] >= 15: D["2コース差し"].append((a["枠差し"] / a["n"], p[1] == 2 and kim == "差し")); D["2コース被まくり系"].append((a["枠被まくり系"] / a["n"], p[1] > 2 and kim in MK))
    print("| 過去の率（直近2年） | 低い1/3: 過去→次 | 中 | 高い1/3 |\n|---|---|---|---|")
    for q, x in D.items():
        x = np.array(sorted(x), float); print(f"| {q}（{len(x)}） | " + " | ".join(f"{z[:,0].mean():.1%}→{z[:,1].mean():.1%}" for z in np.array_split(x, 3)) + " |")
    J = {k: dict(n=n, p2={str(a): b / n for a, b in T[k].items()}, p3={str(a): b / n for a, b in C3[k].items()}) for k, n in tot.items() if n >= 100}
    J["base"] = {str(k): {q: v[q] / v["n"] for q in ("まくり系", "差し", "被まくり系")} for k, v in base.items()}
    J["c1"] = {q: sum(tot[f"{co}{q2}"] for co in cs for q2 in qs) / sum(tot.values()) for q, cs, qs in [("逃げ", [1], ["逃げ"]), ("被まくり", range(2, 7), ["まくり"]), ("被まくり差し", range(2, 7), ["まくり差し"]), ("被差し", range(2, 7), ["差し"])]}
    TF.write_text(json.dumps(J, ensure_ascii=False, indent=1)); print(J["c1"], J["base"])
    for k in sorted(tot, key=lambda z: -tot[z])[:12]: print(k, tot[k], f"{tot[k]/sum(tot.values()):.1%}", "2着", {a: f"{b/tot[k]:.0%}" for a, b in T[k].most_common(4)}, "3着", {a: f"{b/tot[k]:.0%}" for a, b in C3[k].most_common(4)})


def report(B, P):
    """B: 1〜6号艇の dict（tk=rates）、P: 頭率（オッズがあればオッズの頭率、無ければ点数）。展開の割合は「頭率 × その選手の勝ち方（枠平均で薄める）」。"""
    J = json.loads(TF.read_text()); a = B[1]["tk"]; av = J["c1"]; pc = lambda x, n: f"{x/n:.0%}" if n else "-"
    print(f"--展開 ①{B[1]['name']} 1コース{a['n1']}走: 逃げ{pc(a['逃げ'],a['n1'])}(平均{av['逃げ']:.0%}) まくられ{pc(a['被まくり'],a['n1'])}({av['被まくり']:.0%}) まくり差され{pc(a['被まくり差し'],a['n1'])}({av['被まくり差し']:.0%}) 差され{pc(a['被差し'],a['n1'])}({av['被差し']:.0%})")
    S = [("①頭", P[0], "1逃げ")]
    for l in range(2, 7):
        t = B[l]["tk"]; b = J["base"][str(l)]; mk = t["枠まくり"] + t["枠まくり差し"]
        print(f"{l} {B[l]['name']} この枠{t['n']}走: まくり系{pc(mk,t['n'])}(平均{b['まくり系']:.0%}) 差し{pc(t['枠差し'],t['n'])}({b['差し']:.0%}) 外にまくられ{pc(t['枠被まくり系'],t['n'])}({b['被まくり系']:.0%})｜2〜6コース計{t['no']}走 まくり系{pc(t['外まくり系'],t['no'])} 差し{pc(t['外差し'],t['no'])}")
        q = {k: J.get(f"{l}{k}", {}).get("n", 0) for k in ("まくり", "まくり差し", "差し")}; s = sum(q.values()) or 1
        z = {k: t["枠" + k] + 6 * q[k] / s for k in q}; sz = sum(z.values())
        for k in q: S.append((f"{l}{k}", P[l - 1] * z[k] / sz, f"{l}{k}"))
    for n, p, k in sorted(S, key=lambda x: -x[1])[:5]:
        t = J.get(k)
        if t: f = lambda d: " ".join(f"{x}({y:.0%})" for x, y in sorted(d.items(), key=lambda z: -z[1])[:3]); print(f"展開 {n} {p:.0%}｜過去{t['n']}Rの2着 {f(t['p2'])}｜3着 {f(t['p3'])}")


if __name__ == "__main__": check()
