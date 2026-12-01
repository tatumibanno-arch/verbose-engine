"""recalc.py の出力から Markdown の表を作る。python3 -I make_tables.py > tables.md"""
import pandas as pd
S = pd.read_csv("summary_table.csv")
M = pd.read_csv("monthly.csv", dtype={"ym": str})
V = pd.read_csv("venue.csv", dtype={"jcd": str})


def f(x, n=3):
    return "" if pd.isna(x) else f"{x:.{n}f}"


SETORD = ["lap", "score", "score4", "合算(1口)", "合算(知らせ数=口数)"]
for v in ("全場", "除外5場なし"):
    print(f"\n### 期間別（{v}）\n")
    print("| 知らせ | 期間 | 購入 | 口数 | 的中 | 返還K | 不成立 | 的中率 | 購入額 | 払戻額 | 純利益 | 回収率 | 95%CI(日ブートストラップ) | P(回収≤1) | 平均配当 | 中央値 | 上位1除 | 3除 | 5除 | 10除 | 勝ち月 | 最悪月 | 最大連敗 | 最大DD |")
    print("|" + "---|" * 24)
    for s in SETORD:
        for _, r in S[(S.venues == v) & (S.set == s)].iterrows():
            print(f"| {s} | {r.period} | {r.bets} | {r.units:.0f} | {r.hits} | {r.refund_K} | {r.no_payout} | {f(r.hit_rate)} | {r.bet_total:,.0f} | {r.ret_total:,.0f} | {r.profit:+,.0f} | **{f(r.roi)}** | {f(r.ci_lo,2)}〜{f(r.ci_hi,2)} | {f(r.p_roi_le1,3)} | {f(r.hit_pay_mean,0)} | {f(r.hit_pay_median,0)} | {f(r.roi_drop1)} | {f(r.roi_drop3)} | {f(r.roi_drop5)} | {f(r.roi_drop10)} | {r.win_months}/{r.months} | {f(r.worst_month_roi,2)} | {r.max_losing_streak} | {r.max_drawdown:,.0f} |")

for v in ("全場", "除外5場なし"):
    print(f"\n### 月別の回収率（{v}、括弧は購入レース数）\n")
    t = M[M.venues == v]
    print("| 月 | " + " | ".join(SETORD) + " |")
    print("|---|" + "---|" * len(SETORD))
    for ym in sorted(t.ym.unique()):
        cells = []
        for s in SETORD:
            r = t[(t.ym == ym) & (t.set == s)]
            cells.append(f"{r.roi.iloc[0]:.2f} ({int(r.bets.iloc[0])})" if len(r) else "")
        print(f"| {ym} | " + " | ".join(cells) + " |")
    # 直近12か月（採用の合格ライン）
    last = t[(t.ym >= "202512") & (t.ym <= "202611")]
    print("\n直近12か月（2025-12〜2026-11）: " + "、".join(
        f"{s} 回収{last[last.set==s].ret.sum()/last[last.set==s].bet.sum():.3f}・勝ち月{int((last[last.set==s].ret>last[last.set==s].bet).sum())}/12" for s in SETORD))

for p in ("全期間 2024-03〜2026-11", "開発期間 2025-06〜2026-11", "未使用期間 2024-03〜2025-05"):
    print(f"\n### 競艇場別の回収率（{p}、括弧は購入数）\n")
    t = V[V.period == p]
    print("| 場 | " + " | ".join(SETORD) + " |")
    print("|---|" + "---|" * len(SETORD))
    for j in sorted(t.jcd.unique()):
        cells = []
        for s in SETORD:
            r = t[(t.jcd == j) & (t.set == s)]
            cells.append(f"{r.roi.iloc[0]:.2f} ({int(r.bets.iloc[0])})" if len(r) and r.bet.iloc[0] > 0 else "-")
        nm = t[t.jcd == j].venue.iloc[0]
        mark = "※" if j in ("01", "02", "04", "07", "21") else ""
        print(f"| {j}{nm}{mark} | " + " | ".join(cells) + " |")
