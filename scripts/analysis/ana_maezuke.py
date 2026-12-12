"""前付け常習の選手が外枠にいるレースは、万舟が取りやすいか（2026-12-12）。

    python scripts/analysis/ana_maezuke.py IN.parquet      （IN は ana_prep.py の表。2025-11〜2026-10）

常習の決め方: 2024-11〜2025-10 に 4〜6号艇で15走以上し、そのうち8割以上で「枠より2つ以上内」に進入した選手（検証期間より前のデータだけで決める）。
対象: 検証期間で、その選手が 4〜6号艇にいるレース。締切時オッズで買い目を選ぶ＝実際より甘い。
"""
import sys, itertools
import numpy as np, pandas as pd, duckdb
df = pd.read_parquet(sys.argv[1]).reset_index(drop=True); N = len(df)
c = duckdb.connect(); P = "data/parquet"
mv = c.sql(f"""select cast(json_extract(data,'$.racer_number') as int) r from '{P}/results_*.parquet'
 where hd between '20241101' and '20251031' and lane>=4 and json_extract(data,'$.entrance_position') is not null group by 1
 having count(*)>=15 and avg(case when cast(json_extract(data,'$.entrance_position') as int)<=lane-2 then 1.0 else 0 end)>=0.8""").df().r.tolist()
print("前付け常習の選手", len(mv), "人")
e = c.sql(f"select hd, cast(jcd as int) jcd, rno, lane from '{P}/entries_*.parquet' where hd between '20251101' and '20261031' and lane>=4 and cast(racer_no as int) in ({','.join(map(str, mv))})").df()
e = e.groupby(["hd", "jcd", "rno"]).lane.min().rename("mlane").reset_index()
df = df.merge(e, on=["hd", "jcd", "rno"], how="left"); assert len(df) == N
m = df.mlane.notna().values
ALL = ["".join(map(str, x)) for x in itertools.permutations(range(1, 7), 3)]; CI = {x: i for i, x in enumerate(ALL)}
Q = df[["t_" + x for x in ALL]].fillna(0).values
with np.errstate(divide="ignore"): O = np.where(Q > 0, 1 / Q, np.inf)
w = df.cb.str.replace("-", "").map(CI).values; pay = df.payout.values / 100; man = pay >= 100
print(f"対象 {int(m.sum())} レース（全体 {N}）")
for lab, x in (("常習の選手がいるレース", m), ("それ以外", ~m)):
    print(f"{lab}: ①1着 {np.mean(df.wh.values[x]==1):.3f}（市場の見立て {df.p_H1.values[x].mean():.3f}） 万舟率 {man[x].mean():.3f} 払戻中央値 {np.median(pay[x])*100:.0f}円")
# 実際の進入（スタ展）で、動いたレースだけ
sc = df[[f"sc{k}" for k in range(1, 7)]].values
ml = df.mlane.fillna(0).astype(int).values
moved = m & np.array([(sc[i, ml[i] - 1] <= 2) if ml[i] else False for i in range(N)])
print(f"\nスタ展で実際に2コース以内に入ったレース: {int(moved.sum())}")
print(f"  ①1着 {np.mean(df.wh.values[moved]==1):.3f}（市場 {df.p_H1.values[moved].mean():.3f}） 万舟率 {man[moved].mean():.3f}")
wc = np.array([sc[i, int(df.wh.values[i]) - 1] for i in range(N)])
print("  勝った艇のスタ展コース: " + " ".join(f"{k}c:{np.mean(wc[moved]==k):.2f}" for k in range(1, 7)), "| 全体: " + " ".join(f"{k}c:{np.mean(wc[~m]==k):.2f}" for k in range(1, 7)))
head = np.array([int(x[0]) for x in ALL])
def strat(name, cond, M, K=5):
    Om = np.where(M & (O >= 100), O, np.inf); order = np.argsort(Om, axis=1)[:, :K]
    valid = np.isfinite(np.take_along_axis(Om, order, 1)); n = valid.sum(1)
    hit = (order == w[:, None]).any(1) & (O[np.arange(N), w] >= 100) & M[np.arange(N), w]
    for per, pm in (("前半", df.hd.values < "20260501"), ("後半", df.hd.values >= "20260501")):
        x = cond & pm
        print(f"  {name} {per}: {int(x.sum())}レース 的中率{hit[x].mean():.3f}（{1/max(hit[x].mean(),1e-9):.0f}回に1回） 回収{pay[x&hit].sum()/max(n[x].sum(),1):.2f} 当たり中央値{np.median(pay[x&hit])*100 if (x&hit).any() else 0:.0f}円")
print("\n100倍以上の目を安い順に5点（各100円）")
ones = np.ones((N, 120), bool)
strat("全レース・全部の目から", np.ones(N, bool), ones)
strat("前付けで動いたレース・全部の目から", moved, ones)
strat("前付けで動いたレース・①頭を除く", moved, np.tile(head != 1, (N, 1)))
# 3〜5コースに入った艇（スタ展）を頭にした目だけ
M35 = np.zeros((N, 120), bool)
for i in np.where(moved)[0]:
    lanes = [k + 1 for k in range(6) if sc[i, k] in (3, 4, 5)]
    M35[i] = np.isin(head, lanes)
strat("前付けで動いたレース・スタ展3〜5コースの艇が頭", moved, M35)
M3 = np.zeros((N, 120), bool)
for i in np.where(moved)[0]:
    lanes = [k + 1 for k in range(6) if sc[i, k] == 3]
    M3[i] = np.isin(head, lanes)
strat("前付けで動いたレース・3コースに出された艇が頭", moved, M3)
