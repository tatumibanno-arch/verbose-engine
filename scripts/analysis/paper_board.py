"""紙上の候補を並べて前向きに記録する（notes/bets/paper-board.md を作り直す）。お金は使わない。

    python scripts/analysis/paper_board.py            # 各候補の開始日以降を全部採点
    python scripts/analysis/paper_board.py --from 20251101 --out /tmp/x.md --all-dates   # 動作確認用

Parquet（data/parquet）を読むので、db.py export の後に呼ぶ（日曜の夜）。確定配当・1点100円。
候補は notes/decisions.md に日付つきで固定したものだけを CANDS に入れる。中身を変えたら別の名前で足す。
"""
import argparse, sys
from pathlib import Path
import numpy as np, pandas as pd, duckdb

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "scripts/analysis")); sys.path.insert(0, str(ROOT / "scripts"))
from b1in_grid import wide          # noqa: E402
from b1in_oriten import oriten      # noqa: E402
from common import VENUES           # noqa: E402
from ex100k_rules import RULES as EX_RULES, picks as ex_picks  # noqa: E402
from ex141k_rules import RULES as EX3_RULES, picks as ex3_picks  # noqa: E402

P = ROOT / "data/parquet"
K = ["hd", "jcd", "rno"]

# 名前: (開始日, 説明)。条件の中身は下の picks() に書く
CANDS = {
    "b1in-tan-v1": ("20261204", "①B1・前期1コース出走6以上・1着率55%以上・平均ST0.16以下・②〜⑥にA1なし → 単勝1（1点）"),
    "b1in-weak-12-v1": ("20261204", "上の土台＋②〜⑥の全国勝率がすべて6.00未満 → 3連単 1-2-全（4点）"),
    "b1in-mawari-12-v1": ("20261204", "上の土台＋オリジナル展示で①のまわり足1位 → 3連単 1-2-全（4点）"),
    "b1in-lap-12-v1": ("20261204", "上の土台＋オリジナル展示で①の一周1位 → 3連単 1-2-全（4点）"),
    "night-late48-tan-v1": ("20261204", "締切20:30以降 かつ 4〜8R → 単勝1（1点）"),
    "night-d13-tan-v1": ("20261204", "締切18:00〜20:29 かつ 1〜3R → 単勝1（1点）"),
}
# 10万通りその2で残った8本（scripts/analysis/ex100k_rules.py に条件。X・Y＝頭以外で全国勝率の上位2艇）
CANDS.update({k: ("20261205", v[2]) for k, v in EX_RULES.items()})
# 10万通りその3で新しく残った7本（scripts/analysis/ex141k_rules.py）
CANDS.update({k: ("20261206", v[2]) for k, v in EX3_RULES.items()})


def picks(f, t):
    """戻り値: 候補名, hd, jcd, rno, 点数, 払戻 の表"""
    w = wide(f, t)
    o = oriten(f, t)
    w = w.merge(o, on=K, how="left")
    g = lambda c: w[c] if c in w else pd.Series(np.nan, index=w.index)
    num = lambda c: pd.to_numeric(g(c), errors="coerce")
    base = np.ones(len(w), bool)
    for l in range(1, 7):
        base &= g(f"grade_{l}").notna().values
    base &= (g("grade_1") == "B1").values & (num("n1_1") >= 6).values & (num("w1_1") >= .55).values & (num("s1_1") <= .16).values
    for l in range(2, 7):
        base &= (g(f"grade_{l}") != "A1").values
    weak = np.nanmax(np.stack([num(f"nw_{l}").values for l in range(2, 7)], 1), axis=1) < 6.00
    m1 = (num("r_mawari_1") == 1).values; l1 = (num("r_lap_1") == 1).values
    c = duckdb.connect()
    tan = c.sql(f"""select hd, jcd, rno, payout tp from '{P}/payouts_*.parquet'
      where ticket_type='tansho' and combination='1' and hd between '{f}' and '{t}'""").df()
    w = w.merge(tan.groupby(K).tp.sum().reset_index(), on=K, how="left").fillna({"tp": 0})
    ct = c.sql(f"""select hd, jcd, rno, min(close_time) ct from '{P}/entries_*.parquet'
      where hd between '{f}' and '{t}' group by 1, 2, 3""").df()
    w = w.merge(ct, on=K, how="left")
    hm = pd.to_numeric(w.ct.astype(str).str.replace(":", "").str[:4], errors="coerce").values
    rn = w.rno.astype(int).values
    one2 = (w.cb.str[0] == "1") & (w.cb.str[2] == "2")
    rows = []
    def add(name, mask, pts, pay):
        x = w[mask]
        for (hd, jcd, rno), p in zip(x[K].itertuples(index=False), pay[mask]):
            rows.append((name, hd, jcd, int(rno), pts, int(p)))
    add("b1in-tan-v1", base, 1, w.tp.values)
    p12 = np.where(one2, w.payout, 0)
    add("b1in-weak-12-v1", base & weak, 4, p12)
    add("b1in-mawari-12-v1", base & m1, 4, p12)
    add("b1in-lap-12-v1", base & l1, 4, p12)
    add("night-late48-tan-v1", (hm >= 2030) & (rn >= 4) & (rn <= 8), 1, w.tp.values)
    add("night-d13-tan-v1", (hm >= 1800) & (hm <= 2029) & (rn <= 3), 1, w.tp.values)
    out = pd.DataFrame(rows, columns=["cand", "hd", "jcd", "rno", "pts", "pay"])
    out = out.merge(w[K + ["cb"]].assign(rno=w.rno.astype(int)), on=K, how="left")
    return pd.concat([out, ex_picks(f, t), ex3_picks(f, t)], ignore_index=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="f", default=min(v[0] for v in CANDS.values()))
    ap.add_argument("--to", dest="t", default="20991231")
    ap.add_argument("--all-dates", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "notes/bets/paper-board.md"))
    a = ap.parse_args()
    n = duckdb.connect().sql(f"select count(*) from '{P}/entries_*.parquet' where hd between '{a.f}' and '{a.t}'").fetchall()[0][0]
    x = picks(a.f, a.t) if n else pd.DataFrame(columns=["cand", "hd", "jcd", "rno", "pts", "pay", "cb"])
    if not a.all_dates:
        x = x[np.array([hd >= CANDS[cn][0] for cn, hd in zip(x.cand, x.hd)], dtype=bool)]
    L = ["# 紙上の候補ボード（前向きの記録）", "",
         "お金は使わない。確定配当・1点100円。scripts/analysis/paper_board.py が日曜の夜に作り直す（手で書き換えない）。",
         "合格ライン: 開始日より後の直近12か月で通算回収1.0超かつ勝ち月8以上。ほかの紙上候補は notes/bets/ana-paper.md・ob-paper.md。", ""]
    L += ["| 候補 | 開始 | レース | 的中 | 購入 | 払戻 | 回収 | 勝ち月 |", "|---|---|---|---|---|---|---|---|"]
    for cn, (st, desc) in CANDS.items():
        y = x[x.cand == cn]
        if not len(y):
            L.append(f"| {cn} | {st} | 0 | 0 | 0 | 0 | - | - |"); continue
        bet = (y.pts * 100).sum(); pay = y.pay.sum()
        mm = y.assign(m=y.hd.str[:6], b=y.pts * 100).groupby("m").agg(b=("b", "sum"), p=("pay", "sum"))
        L.append(f"| {cn} | {st} | {len(y)} | {(y.pay > 0).sum()} | {bet:,} | {pay:,} | {pay / bet:.2f} | {(mm.p > mm.b).sum()}/{len(mm)} |")
    for cn, (st, desc) in CANDS.items():
        y = x[x.cand == cn]
        L += ["", f"## {cn}（{st}〜）", "", desc, ""]
        if not len(y):
            L.append("まだ該当なし。"); continue
        mm = y.assign(m=y.hd.str[:6], b=y.pts * 100).groupby("m").agg(n=("b", "size"), h=("pay", lambda s: int((s > 0).sum())), b=("b", "sum"), p=("pay", "sum"))
        L += ["| 月 | レース | 的中 | 購入 | 払戻 | 回収 |", "|---|---|---|---|---|---|"]
        L += [f"| {m} | {r.n} | {r.h} | {r.b:,} | {r.p:,} | {r.p / r.b:.2f} |" for m, r in mm.iterrows()]
        L += ["", "| 日付 | レース | 結果(3連単) | 払戻 |", "|---|---|---|---|"]
        L += [f"| {r.hd} | {VENUES.get(str(r.jcd).zfill(2), r.jcd)}{r.rno}R | {r.cb} | {r.pay:,} |" for r in y.sort_values(["hd", "jcd", "rno"], ascending=False).head(100).itertuples()]
    Path(a.out).write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"{a.out} を書いた。" + "、".join(f"{cn}: {(x.cand == cn).sum()}レース" for cn in CANDS))


if __name__ == "__main__":
    main()
