"""監査用: 番組表のモーター2連率（entries.data.motor_2ren_rate）に当日以降の成績が入っていないか。
同じ日の同じモーターで値が変わるか、翌日も走ったモーターで値が変わるか（節の途中で更新されるか）を数える。"""
import sqlite3, pandas as pd
c = sqlite3.connect('file:/home/user/verbose-engine/data/boatrace.db?mode=ro', uri=True)
e = pd.read_sql("select hd,jcd,rno,lane,motor_no,json_extract(data,'$.motor_2ren_rate') mo from entries where hd between '20250601' and '20261130'", c)
g = e.groupby(['hd', 'jcd', 'motor_no']).mo.nunique()
print('同じ日・同じ場・同じモーターで複数レース', (e.groupby(['hd', 'jcd', 'motor_no']).size() > 1).sum(), ' 2連率が日中で違う', (g > 1).sum())
d = e.groupby(['hd', 'jcd', 'motor_no']).mo.first().reset_index().sort_values(['jcd', 'motor_no', 'hd'])
d['prev'] = d.groupby(['jcd', 'motor_no']).mo.shift(); d['pd'] = d.groupby(['jcd', 'motor_no']).hd.shift()
d['gap'] = (pd.to_datetime(d.hd) - pd.to_datetime(d.pd)).dt.days
x = d[d.gap == 1]; print('翌日も走ったモーター', len(x), ' 2連率が変わった', (x.mo != x.prev).sum())
x = d[(d.gap > 1) & (d.gap < 40)]; print('間が空いた（2〜39日）', len(x), ' 変わった', (x.mo != x.prev).sum())
