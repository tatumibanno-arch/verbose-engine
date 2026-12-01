"""監査用: 期別成績（その枠の2連率 c2r）の使い始めを変えたときの、知らせ2 score（c2r を使う唯一のルール。score4・lap は使わない）の
判定の入れ替わりと回収率。本番の関数（p2）に、racer_stats の hd を付け替えた写し（p4）を入れて計算した。
 base: 本番どおり（期の最終日の翌日から）／P: 6/15・12/15 から（公開日の推定。推測）／A: 7/1・1/1 から（適用日）
影響する月だけ計算し直し、他の月は base と同じ。出力 stats_timing.csv"""
import glob, sqlite3, numpy as np, pandas as pd
SP = "/tmp/claude-0/-home-user-verbose-engine/968008a0-6ecf-5641-a3ff-006912b41722/scratchpad/audit23/"
OUT = "/home/user/verbose-engine/audits/2026-12-01/2_3_leak_parity/"
K = ["hd", "jcd", "rno"]; BAD = ["01", "02", "04", "07", "21"]
base = pd.concat([pd.read_parquet(f) for f in glob.glob(SP + "prod/*.parquet")])
c = sqlite3.connect("file:/home/user/verbose-engine/data/boatrace.db?mode=ro", uri=True)
p = pd.read_sql("select hd,jcd,rno,combination res,payout from payouts where ticket_type='sanrensho' and hd between '20250601' and '20261130'", c).drop_duplicates(K)
p["rno"] = p.rno.astype(int)
def picks(df, sig="score"):
    x = df[~df.live_wait & ~df[sig].isin(["", "wait"])][K + [sig]].rename(columns={sig: "cb"})
    return x.merge(p, on=K)   # バックテストと同じ数え方（返還0、払戻の無いレースは落とす）
rows = []; B = picks(base)
for v in ("base", "P", "A"):
    if v == "base":
        D = base
    else:
        Vm = pd.concat([pd.read_parquet(f) for f in glob.glob(SP + f"prod_{v}/*.parquet")])
        D = pd.concat([base[~base.hd.str[:6].isin(Vm.hd.str[:6].unique())], Vm])
    S = picks(D); S["pay"] = np.where(S.res == S.cb, S.payout, 0)
    m = B.merge(S, on=K, how="outer", suffixes=("_b", "_v"), indicator=True)
    changed = int((m._merge != "both").sum() + ((m._merge == "both") & (m.cb_b != m.cb_v)).sum())
    for scope, y in (("全場", S), ("5場除く", S[~S.jcd.isin(BAD)])):
        mo = y.groupby(y.hd.str[:6]).apply(lambda s: s.pay.sum() / (100 * len(s)))
        rows.append(dict(使い始め=v, 範囲=scope, 本数=len(y), 的中=int((y.pay > 0).sum()), 回収=round(y.pay.sum() / (100 * len(y)), 4),
                         勝ち月=f"{(mo > 1).sum()}/{len(mo)}", 最悪月=round(mo.min(), 3), base_から入れ替わった買い=changed if scope == "全場" else ""))
R = pd.DataFrame(rows); R.to_csv(OUT + "stats_timing.csv", index=False); print(R.to_string())
