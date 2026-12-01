"""監査用: scripts/analysis/three_signals.py の "R=lambda s,col" より前を exec して S（バックテストの知らせ）を得て、
2026-11-24〜11-30 分を CSV に書き出す。本番コード・分析コードは変更しない（読んで exec するだけ）。
DB は読み取りだけ（one_pick.py が sqlite3.connect('data/boatrace.db') を開くが SELECT のみ）。
実行: cd /home/user/verbose-engine && python3 audits/2026-12-01/8_live/bt_signals.py"""
import pandas as pd
src = open('scripts/analysis/three_signals.py').read().split("R=lambda s,col")[0]
g = {}
exec(src, g)
S, E, X = g['S'], g['E'], g['X']
out = 'audits/2026-12-01/8_live/'
print('ob_ent の最終日', E.hd.max())
s = S[(S.hd >= '20261124') & (S.hd <= '20261130')].copy()
s[['hd', 'jcd', 'rno', 'sig', 'cb', 'res', 'payout']].sort_values(['hd', 'jcd', 'rno', 'sig']).to_csv(out + 'bt_signals_1124_1130.csv', index=False)
# 11/24 以降は nw/mo/c2r が欠ける（ob_ent が 11-23 まで）ことの確認
x = X[(X.hd >= '20261124') & (X.hd <= '20261130')]
print('11/24-30 の X 行', len(x), ' nw 欠け率', round(x.nw.isna().mean(), 3), ' mo 欠け率', round(x.mo.isna().mean(), 3))
print(s.groupby('sig').size())
