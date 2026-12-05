"""3つの検証（notes/analysis/three-checks-plan.md）。

    python scripts/analysis/three_checks.py
"""
import sys
from pathlib import Path
import duckdb, numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "scripts/analysis"))
A = ROOT / "audits/2026-12-01/4_recalc"
P = ROOT / "data/parquet"
K = ["hd", "jcd", "rno"]
PER = {"前 2024-03〜2025-05": ("20240301", "20250531"), "後 2025-06〜2026-11": ("20250601", "20261130")}
OUT = []
say = lambda *a: (print(*a), OUT.append(" ".join(str(x) for x in a)))


def per(d):
    for name, (f, t) in PER.items():
        yield name, d[(d.hd >= f) & (d.hd <= t)]


# ---------- 1. 止めどき ----------
def part1():
    cb = pd.read_csv(A / "races_combined.csv", dtype={"hd": str, "jcd": str})
    cb = cb[(cb.excl5.astype(str) == "False") & cb.status.isin(["hit", "miss"])].copy()
    cb["jcd"] = cb.jcd.str.zfill(2); cb["rno"] = cb.rno.astype(int)
    ct = duckdb.connect().sql(f"""select hd, jcd, cast(rno as int) rno, min(close_time) ct from '{P}/entries_*.parquet'
      where hd between '20240301' and '20261130' group by 1,2,3""").df()
    cb = cb.merge(ct, on=K, how="left").sort_values(["hd", "ct", "jcd", "rno"]).reset_index(drop=True)
    cb["bet"] = cb.n.astype(int) * 1000
    cb["ret"] = np.where(cb.status == "hit", cb.n.astype(int) * cb.payout.astype(float) * 10, 0)

    def sim(d, mstop=None, streak=None):
        rows = []; cur_m = None; mon = 0; stopped_m = False; run = 0; day = None; stopped_d = False
        for r in d.itertuples():
            m = r.hd[:6]
            if m != cur_m:
                cur_m, mon, stopped_m = m, 0, False
            if r.hd != day:
                day, stopped_d = r.hd, False
            if stopped_m or stopped_d:
                rows.append((m, 0, 0)); continue
            mon += r.ret - r.bet; rows.append((m, r.bet, r.ret))
            run = 0 if r.ret > 0 else run + 1
            if mstop and mon <= -mstop: stopped_m = True
            if streak and run >= streak: stopped_d = True; run = 0
        x = pd.DataFrame(rows, columns=["m", "b", "p"])
        mm = x.groupby("m").agg(b=("b", "sum"), p=("p", "sum")); pl = mm.p - mm.b
        cum = (x.p - x.b).cumsum(); dd = (cum - cum.cummax()).min()
        return dict(収支=int(pl.sum()), 回収=round(x.p.sum() / max(x.b.sum(), 1), 3), 勝ち月=f"{(pl > 0).sum()}/{len(pl)}",
                    最悪月=int(pl.min()), 最大落ち込み=int(dd), 購入=int(x.b.sum()))
    R = {"A 何もしない": {}, "B1 月−1万で止める": dict(mstop=10000), "B2 月−2万": dict(mstop=20000),
         "B3 月−3万": dict(mstop=30000), "B4 月−5万": dict(mstop=50000),
         "C1 15連敗でその日止める": dict(streak=15), "C2 20連敗": dict(streak=20), "C3 30連敗": dict(streak=30)}
    say("\n## 1. 止めどき（買う知らせ、1口1,000円、月ごとに0から）")
    for name, d in per(cb):
        say(f"\n### {name}（{len(d)}レース）")
        say("| ルール | 購入 | 収支 | 回収 | 勝ち月 | 最悪の月 | 最大の落ち込み | 判定 |")
        say("|---|---|---|---|---|---|---|---|")
        base = None
        for rn, kw in R.items():
            s = sim(d, **kw)
            if base is None: base = s
            ok = "" if rn.startswith("A") else ("候補" if s["最悪月"] > base["最悪月"] and (base["収支"] - s["収支"]) <= 0.2 * abs(base["収支"]) else "")
            say(f"| {rn} | {s['購入']:,} | {s['収支']:+,} | {s['回収']} | {s['勝ち月']} | {s['最悪月']:+,} | {s['最大落ち込み']:+,} | {ok} |")


# ---------- 2. 2着・3着 ----------
def part2():
    s = pd.read_csv(A / "races_signals.csv", dtype={"hd": str, "jcd": str})
    s = s[s.status.isin(["hit", "miss"])].copy()
    a = s.combo.str[2].astype(int).values; b = s.combo.str[4].astype(int).values
    key = np.where(s.signal == "lap", 0, 1)
    sc = np.stack([s[f"score{l}"].values for l in range(1, 7)], 1); lp = np.stack([s[f"lap{l}"].values for l in range(1, 7)], 1)
    v = np.where(key[:, None] == 0, lp, sc).astype(float)
    c = []
    for i in range(len(s)):
        cand = [l for l in range(2, 7) if l not in (a[i], b[i]) and not np.isnan(v[i, l - 1])]
        cand.sort(key=lambda l: (v[i, l - 1], l)); c.append(cand[0] if cand else -1)
    c = np.array(c)
    w = s.win_combo.astype(str); h = w.str[0]; x2 = pd.to_numeric(w.str[2], errors="coerce").values; x3 = pd.to_numeric(w.str[4], errors="coerce").values
    one = (h == "1").values; pay = s.payout.astype(float).values
    T = {"T0 1-a-b（1点）": (1, one & (x2 == a) & (x3 == b)),
         "T1 1-a-b・1-b-a（2点）": (2, one & (((x2 == a) & (x3 == b)) | ((x2 == b) & (x3 == a)))),
         "T2 2着ab・3着abc（4点）": (4, one & ((x2 == a) | (x2 == b)) & ((x3 == a) | (x3 == b) | (x3 == c)) & (x2 != x3)),
         "T3 abcの並び全部（6点）": (6, one & (((x2 == a) | (x2 == b) | (x2 == c)) & ((x3 == a) | (x3 == b) | (x3 == c)))),
         "T4 1-a-全（4点）": (4, one & (x2 == a)),
         "T5 1-ab-全（8点）": (8, one & ((x2 == a) | (x2 == b)))}
    say("\n## 2. 2着・3着の選び方（全場、1点100円）")
    for sig in ["lap", "score", "score4"]:
        say(f"\n### {sig}")
        say("| 買い方 | " + " | ".join(f"{n} レース・的中・回収・勝ち月" for n in PER) + " | 判定 |")
        say("|---|---|---|---|")
        res = {}
        for tn, (pts, hit) in T.items():
            cells = []; r_ = []
            for name, (f, t) in PER.items():
                m = (s.signal == sig).values & (s.hd >= f).values & (s.hd <= t).values
                p = np.where(hit & m, pay, 0)
                df = pd.DataFrame({"m": s.hd.str[:6].values[m], "p": p[m]}).groupby("m").agg(n=("p", "size"), p=("p", "sum"))
                roi = p.sum() / (m.sum() * pts * 100); win = int((df.p > df.n * pts * 100).sum())
                cells.append(f"{m.sum()}・{int((hit & m).sum())}・{roi:.3f}・{win}/{len(df)}"); r_.append((roi, win))
            res[tn] = r_
            j = ""
            if not tn.startswith("T0"):
                b0 = res["T0 1-a-b（1点）"]
                j = "候補" if all(r_[k][0] > b0[k][0] and r_[k][0] > 1 and r_[k][1] >= b0[k][1] for k in range(2)) else ""
            say(f"| {tn} | " + " | ".join(cells) + f" | {j} |")


# ---------- 3. 総合⑤-④ ----------
def part3():
    from fixed_ticket import build
    from rank_pattern import z
    w = build("20250601", "20261130", True)
    num = lambda c_: pd.to_numeric(w[c_], errors="coerce").values if c_ in w else np.full(len(w), np.nan)
    st = lambda f: np.stack([f(l) for l in range(1, 7)], 1)
    ok = lambda l: num(f"n{l}_{l}") >= 5
    skill = (z(st(lambda l: num(f"nw_{l}"))) + z(st(lambda l: np.where(ok(l), num(f"w{l}_{l}"), np.nan)))
             + z(st(lambda l: np.where(ok(l), -num(f"s{l}_{l}"), np.nan)))) / 3
    mach = sum(z(st(lambda l, a=a: -num(f"r_{a}_{l}"))) for a in ["lap", "mawari", "chokusen", "ex"])
    mach = (mach + z(st(lambda l: num(f"mo_{l}")))) / 5
    order = np.argsort(-(skill + mach) + np.arange(6) * 1e-9, axis=1, kind="stable") + 1
    a, b = order[:, 0], order[:, 1]
    tw = w.cb_tansho.astype(str).values; n2 = w.cb_nirensho.astype(str).values
    pt, pn = w.p_tansho.values, w.p_nirensho.values
    mon = w.hd.str[:6].values
    C = {"本体 総合⑤-④→単勝5": ((a == 5) & (b == 4), tw == "5", pt),
         "N1 総合1位⑤→単勝5": (a == 5, tw == "5", pt),
         "N2 総合⑤-④か⑥→単勝5": ((a == 5) & np.isin(b, [4, 6]), tw == "5", pt),
         "N3 総合⑤-④→2連単5-4": ((a == 5) & (b == 4), n2 == "5-4", pn)}
    say("\n## 3. 総合⑤-④（2025-06〜2026-11、1点100円）")
    say("| 形 | レース | 的中 | 回収 | 大当たり3本抜き | 勝ち月 |"); say("|---|---|---|---|---|---|")
    for nm, (mk, hit, pay) in C.items():
        p = np.where(mk & hit, pay, 0)[mk]; n = mk.sum()
        top3 = np.sort(p)[-3:].sum()
        df = pd.DataFrame({"m": mon[mk], "p": p}).groupby("m").agg(n=("p", "size"), p=("p", "sum"))
        say(f"| {nm} | {n} | {(p > 0).sum()} | {p.sum() / (n * 100):.3f} | {(p.sum() - top3) / (n * 100):.3f} | {(df.p > df.n * 100).sum()}/{len(df)} |")
        if nm.startswith("本体"):
            say("月ごと: " + "、".join(f"{m[2:4]}/{m[4:]} {r.p / (r.n * 100):.2f}（{r.n}）" for m, r in df.iterrows()))


if __name__ == "__main__":
    part1(); part2(); part3()
    Path(ROOT / "notes/analysis/three-checks-raw.md").write_text("\n".join(OUT) + "\n", encoding="utf-8")
