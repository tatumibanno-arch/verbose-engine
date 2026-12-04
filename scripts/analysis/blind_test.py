"""白紙で作った10条件（notes/analysis/blind-conditions-plan.md）を確定配当で採点する。

    python scripts/analysis/blind_test.py 20150101 20191231 20200101 20241231 20250101 20261129

前夜に分かる情報だけ（番組表と、レース日より前に終わった期の期別成績）。1点100円。条件は計画ファイルのとおりで、ここでは変えない。
"""
import sys, json
from pathlib import Path
import duckdb, numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
P = ROOT / "data/parquet"
PREF = {"01": "群馬", "02": "埼玉", "03": "東京", "04": "東京", "05": "東京", "06": "静岡", "07": "愛知", "08": "愛知",
        "09": "三重", "10": "福井", "11": "滋賀", "12": "大阪", "13": "兵庫", "14": "徳島", "15": "香川", "16": "岡山",
        "17": "広島", "18": "山口", "19": "山口", "20": "福岡", "21": "福岡", "22": "福岡", "23": "佐賀", "24": "長崎"}
K = ["hd", "jcd", "rno"]


def load(f, t):
    c = duckdb.connect()
    en = c.sql(f"""select hd, jcd, rno, lane, cast(racer_no as int) racer, grade,
      cast(json_extract(data,'$.national_win_rate') as double) nw, cast(json_extract(data,'$.local_win_rate') as double) lw,
      json_extract_string(data,'$.branch') br, json_extract_string(data,'$.series_results') sr, race_name rn
      from '{P}/entries_*.parquet' where hd between '{f}' and '{t}'""").df()
    st = c.sql(f"select hd shd, cast(racer_no as int) racer, data from '{P}/racer_stats_*.parquet'").df()
    rows = []
    for shd, racer, d in st.itertuples(index=False):
        j = json.loads(d); r = {"shd": shd, "racer": racer}
        for k in range(1, 7):
            n = j.get(f"c{k}_starts") or 0
            r[f"n{k}"] = n
            r[f"w{k}"] = (j.get(f"c{k}_pos1") or 0) / n if n else np.nan
            r[f"t{k}"] = ((j.get(f"c{k}_pos1") or 0) + (j.get(f"c{k}_pos2") or 0)) / n if n else np.nan
            r[f"s{k}"] = j.get(f"c{k}_avg_st"); r[f"r{k}"] = j.get(f"c{k}_avg_start_rank")
        rows.append(r)
    st = pd.DataFrame(rows).sort_values("shd"); st["racer"] = st.racer.astype("int64")
    en["racer"] = en.racer.astype("int64"); en["d"] = pd.to_datetime(en.hd, format="%Y%m%d"); st["sd"] = pd.to_datetime(st.shd, format="%Y%m%d")
    en = en.sort_values("d")
    en = pd.merge_asof(en, st.drop(columns="shd"), left_on="d", right_on="sd", by="racer", allow_exact_matches=False)
    py = c.sql(f"""select hd, jcd, rno, ticket_type tt, combination cb, payout from '{P}/payouts_*.parquet'
      where hd between '{f}' and '{t}' and ticket_type in ('tansho','fukusho','nirensho','sanrensho')""").df()
    return en, py


def last2_bad(s):
    s = (s or "").strip().replace(" ", "")
    if len(s) < 2:
        return False
    return all((not ch.isdigit()) or int(ch) >= 4 or ch == "0" for ch in s[-2:])


def tickets(en):
    """レースごとに条件を判定し、(条件番号, hd, jcd, rno, 券種, 買い目) の一覧を返す。"""
    out = []
    w = en.pivot_table(index=K, columns="lane", aggfunc="first",
                       values=["grade", "nw", "lw", "br", "sr", "rn"] + [f"{a}{k}" for a in "nwtsr" for k in range(1, 7)])
    g = lambda col, lane: w[(col, lane)] if (col, lane) in w.columns else pd.Series(np.nan, index=w.index)
    for idx in w.index:
        hd, jcd, rno = idx
        row = lambda col, lane: w.at[idx, (col, lane)] if (col, lane) in w.columns else np.nan
        if any(pd.isna(row("grade", l)) for l in range(1, 7)):
            continue
        gr = {l: row("grade", l) for l in range(1, 7)}; nw = {l: row("nw", l) for l in range(1, 7)}
        f = lambda v: v if v is not None and not (isinstance(v, float) and np.isnan(v)) else np.nan
        n = lambda l, k: f(row(f"n{k}", l)) if not pd.isna(row(f"n{k}", l)) else 0
        W = lambda l, k: f(row(f"w{k}", l)); T = lambda l, k: f(row(f"t{k}", l))
        S = lambda l, k: f(row(f"s{k}", l)); R = lambda l, k: f(row(f"r{k}", l))
        others = [l for l in range(1, 7) if l != 1]
        def add(c, tt, cbs):
            for cb in cbs:
                out.append((c, hd, jcd, rno, tt, cb))
        full = lambda x: [f"{x}-{y}" for y in range(1, 7) if y != x]
        # 1
        if gr[1] == "B1" and n(1, 1) >= 6 and W(1, 1) >= .55 and S(1, 1) <= .16 and all(gr[l] != "A1" for l in others):
            add(1, "tansho", ["1"])
        # 2
        if nw[1] < 4.80 and ((n(1, 1) >= 4 and W(1, 1) < .35) or n(1, 1) <= 3):
            cand = [l for l in (2, 3) if gr[l] in ("A1", "A2") and nw[l] >= 6.20 and S(l, l) <= .16]
            if cand:
                x = max(cand, key=lambda l: nw[l]); add(2, "nirensho", full(x))
        # 3
        if n(4, 4) >= 5 and S(4, 4) <= .14 and R(4, 4) <= 2.50 and (n(3, 3) <= 2 or S(3, 3) >= .17) and gr[1] != "A1":
            add(3, "sanrensho", [f"4-1-{z}" for z in range(2, 7) if z != 4] + [f"4-5-{z}" for z in range(1, 7) if z not in (4, 5)])
        # 4
        sr = row("sr", 1)
        if nw[1] >= 6.50 and isinstance(sr, str) and len(sr.strip().replace(" ", "")) >= 2 and last2_bad(sr):
            add(4, "tansho", ["1"])
        # 5
        if nw[5] < 5.50 and n(5, 5) >= 6 and T(5, 5) >= .40:
            add(5, "fukusho", ["5"])
        if nw[6] < 5.50 and n(6, 6) >= 6 and T(6, 6) >= .30 and R(6, 6) <= 3.50:
            add(5, "fukusho", ["6"])
        # 6
        br = row("br", 1); lw = row("lw", 1)
        if gr[1] == "A1" and nw[1] >= 6.80 and isinstance(br, str) and br != PREF.get(jcd) and lw <= nw[1] - 1.00:
            add(6, "tansho", ["1"])
        # 7
        rn = row("rn", 1) or ""
        if any(k in rn for k in ("レディース", "女子", "ヴィーナス", "クイーン")) and nw[1] < 5.50:
            x = max((2, 3, 4), key=lambda l: nw[l])
            if nw[x] >= 6.00:
                add(7, "nirensho", full(x))
        # 8
        if n(1, 1) >= 4 and S(1, 1) >= .18 and n(2, 2) >= 5 and T(2, 2) >= .45 and nw[2] >= 5.80:
            add(8, "nirensho", ["2-1", "2-3", "2-4"])
        # 9
        if n(2, 2) >= 3 and S(2, 2) >= .18 and n(3, 3) >= 4 and S(3, 3) <= .14 and nw[3] >= 5.50 and gr[1] != "A1":
            add(9, "nirensho", full(3))
        # 10
        if gr[1] == "A1" and nw[1] >= 7.00 and n(1, 1) >= 8 and W(1, 1) >= .75 and all(nw[l] < 6.00 for l in others):
            add(10, "nirensho", ["1-2", "1-3", "1-4"])
    return pd.DataFrame(out, columns=["c", "hd", "jcd", "rno", "tt", "cb"])


def score(f, t):
    en, py = load(f, t)
    tk = tickets(en)
    done = py[K].drop_duplicates()  # 払戻のあるレースだけ（中止は除く）
    tk = tk.merge(done, on=K)
    tk = tk.merge(py.rename(columns={"payout": "pay"}), on=K + ["tt", "cb"], how="left").fillna({"pay": 0})
    tk["m"] = tk.hd.str[:6]
    res = {}
    for c, x in tk.groupby("c"):
        races = x[K].drop_duplicates().shape[0]
        hitr = x[x.pay > 0][K].drop_duplicates().shape[0]
        mm = x.groupby("m").agg(b=("pay", "size"), p=("pay", "sum"))
        r = mm.p / (mm.b * 100)
        res[c] = dict(races=races, hits=hitr, bet=len(x) * 100, pay=int(x.pay.sum()), roi=x.pay.sum() / (len(x) * 100),
                      win=int((r > 1).sum()), months=len(r), worst=float(r.min()))
    return res


if __name__ == "__main__":
    a = sys.argv[1:]
    for f, t in zip(a[::2], a[1::2]):
        print(f"== {f}〜{t}")
        for c, v in sorted(score(f, t).items()):
            print(f"{c}: {v['races']}R 的中{v['hits']} 購入{v['bet']:,} 払戻{v['pay']:,} 回収{v['roi']:.3f} 勝ち月{v['win']}/{v['months']} 最悪{v['worst']:.2f}", flush=True)
