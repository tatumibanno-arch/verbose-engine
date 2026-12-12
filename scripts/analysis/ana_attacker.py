"""「攻め役が強いのに売れていない」形の検証（2026-12-12、運用者の案。条件は結果を見る前に固定）。

    python scripts/analysis/ana_attacker.py IN.parquet

攻め役 k（3〜5号艇）: モーター2連率がレース内2位以内かつ40%以上、当日の展示タイム2位以内、今節平均STが内隣(k-1)より0.03以上速い。
売れていない: 締切時の市場で k の頭シェア15%以下。
買い方: (A) k頭20点、(B) k+1頭20点（kが攻めた外の展開）、(C) k-(k+1)-全 と (k+1)-k-全 の8点。合成買い。締切時オッズ＝甘い。
"""
import sys
import numpy as np, pandas as pd
df = pd.read_parquet(sys.argv[1]).reset_index(drop=True); N = len(df); per = np.where(df.hd < "20260501", "発見", "検証")
mo = df[[f"mo{k}" for k in range(1, 7)]].values; mrank = pd.DataFrame(-mo).rank(axis=1, method="min").values
rows = []
for k in (3, 4, 5):
    c = (mrank[:, k-1] <= 2) & (df[f"mo{k}"].values >= 40) & (df[f"er{k}"].values <= 2) & (df[f"ms{k-1}"].values - df[f"ms{k}"].values >= .03)
    c = np.nan_to_num(c.astype(float)).astype(bool)
    for lab, extra in (("全部", np.ones(N, bool)), ("頭シェア15%以下", df[f"p_H{k}"].values <= .15)):
        cc = c & extra
        a = df[f"r_H{k}"].values; b = df[f"r_H{k+1}"].values if k < 6 else np.zeros(N)
        qa, qb = df[f"q_P{k}{k+1}"].values, df[f"q_P{k+1}{k}"].values
        hit = ((df.wh.values == k) & (df.ws.values == k+1)) | ((df.wh.values == k+1) & (df.ws.values == k))
        cr = np.where(hit, df.qw.values / (qa + qb) * df.payout.values / 100, 0)
        for p in ("発見", "検証"):
            x = cc & (per == p)
            rows.append((f"{k}号艇", lab, p, int(x.sum()), (df.wh.values[x] == k).mean(), df[f"p_H{k}"].values[x].mean(), a[x].mean(), b[x].mean(), cr[x].mean(), np.median(1/(qa+qb))[()] if False else np.median((1/(qa+qb))[x]) if x.any() else np.nan))
t = pd.DataFrame(rows, columns=["攻め役", "絞り", "期間", "レース", "k頭の実際", "k頭の市場", "回収A:k頭", "回収B:k+1頭", "回収C:k⇔k+1の8点", "Cの合成中央"])
pd.set_option("display.width", 200); print(t.round(3).to_string(index=False))
