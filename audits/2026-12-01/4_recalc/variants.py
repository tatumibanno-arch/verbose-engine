"""既存の数字とのずれの原因調べ。recalc.py の出力 races_all_candidates.csv だけを使う（既存コードは使わない）。
python3 -I variants.py"""
import pandas as pd, numpy as np
d = pd.read_csv("races_all_candidates.csv", dtype={"hd": str, "jcd": str, "win_combo": str, "code1": str, "code2": str, "code3": str, "code4": str, "code5": str, "code6": str})
d = d[d.combo.notna()]
d = d[(d.signal != "lap") | d.pass_float]


def swap(c):
    a = c.split("-"); return f"{a[0]}-{a[2]}-{a[1]}"


def roi(x, k_as_loss=False, prod_tie=False):
    x = x.copy()
    if prod_tie:
        m = x.note == "et_tie_readme_ne_prod"
        x.loc[m, "combo"] = x.loc[m, "combo"].map(swap)
        hit = x.combo == x.win_combo
        x["ret"] = np.where(x.status.isin(["hit", "miss"]) & hit, x.payout, 0)
        x.loc[x.status.isin(["hit", "miss"]), "status"] = np.where(hit[x.status.isin(["hit", "miss"])], "hit", "miss")
    bet = x.bet.copy()
    if k_as_loss:
        bet = np.where(x.status == "refund_K", 100, bet)
    return f"{int((bet>0).sum())}本 的中{int((x.status=='hit').sum())} 回収{x.ret.sum()/bet.sum():.3f}"


P = {"dev 2025-06〜2026-11-30": ("20250601", "20261130"), "dev 〜2026-11-23": ("20250601", "20261123"), "dev 〜2026-11-24": ("20250601", "20261124"),
     "unused 2024-03-01〜2025-05": ("20240301", "20250531"), "unused 2024-03-11〜2025-05": ("20240311", "20250531")}
for s in ("lap", "score", "score4"):
    for p, (a, z) in P.items():
        for ex in (False, True):
            x = d[(d.signal == s) & (d.hd >= a) & (d.hd <= z)]
            if ex:
                x = x[~x.jcd.isin(["01", "02", "04", "07", "21"])]
            print(s, p, "5場除く" if ex else "全場", "| 本線", roi(x), "| 欠場を負け扱い", roi(x, True), "| 同タイム本番流", roi(x, prod_tie=True), "| 両方", roi(x, True, True))
