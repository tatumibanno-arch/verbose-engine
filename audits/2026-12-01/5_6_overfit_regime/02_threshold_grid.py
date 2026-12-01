"""閾値の周辺（lap は丸めずに比べる＝本番 2026-12-01 版と同じ。浮動小数で 0.3999… は 0.40 に入らない）で成績が安定しているか（提案ではなく事実の記録）。lap 0.2〜0.6、score 8〜12、score4 4.0〜7.0。
「≥線」の累積と、線の間の帯（[線, 次の線)）の両方。OOS（未使用）と DEV（開発）、全場と5場除く。"""
import pandas as pd, numpy as np
from common_audit import *
B, R = base()
grid = {'lap': np.round(np.arange(0.20, 0.651, 0.05), 2), 'score': np.arange(8.0, 12.51, 0.5), 'score4': np.arange(4.0, 7.01, 0.5)}
low = {'lap': 0.0, 'score': 0.0, 'score4': 0.0}
S = signals(B, R, th=low)   # 線0で全部出して、あとで gap で切る
rows = []
for sig, ths in grid.items():
    for i, th in enumerate(ths):
        nxt = ths[i + 1] if i + 1 < len(ths) else np.inf
        for kind, cond in (('cum', lambda g: g >= th), ('band', lambda g: (g >= th) & (g < nxt))):
            for per in ('OOS', 'DEV'):
                for v, m in (('全場', S.jcd.notna()), ('5場除く', ~S.jcd.isin(BAD5))):
                    s = S[(S.sig == sig) & (S.per == per) & m & cond(S.gap)]
                    rows.append({'sig': sig, 'th': th, 'kind': kind, 'period': per, 'venues': v, **summ(s)})
T = pd.DataFrame(rows); T.to_csv(OUT + '02_threshold_grid.csv', index=False, float_format='%.4f')
pv = T[(T.kind == 'cum')].pivot_table(index=['sig', 'th'], columns=['venues', 'period'], values=['n', 'roi', 'roi_ex3', 'hit_rate'])
pd.set_option('display.width', 250)
for v in ('全場', '5場除く'):
    print('====', v, '累積（≥線）')
    print(pv.xs(v, axis=1, level=1).round(3).to_string())
pb = T[(T.kind == 'band') & (T.venues == '全場')].pivot_table(index=['sig', 'th'], columns='period', values=['n', 'roi', 'hit_rate'])
print('==== 全場 帯'); print(pb.round(3).to_string())
