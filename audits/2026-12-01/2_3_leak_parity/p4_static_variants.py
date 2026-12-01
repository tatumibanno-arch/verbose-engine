"""監査用: 期別成績（racer_stats）の「使い始め」を変えた写しを作る。hd（算出期間の最終日）を付け替えるだけ。
load_static は hd < 開催日 の最新行を使うので、付け替えた hd の翌日から使われる。
  P（公開日の推定、約1.5か月後）: 4/30→6/14、10/31→12/14（6/15・12/15 から使う。公開日は実データで確かめていない＝推測）
  A（適用日）: 4/30→6/30、10/31→12/31（7/1・1/1 から使う）"""
import sqlite3, shutil, sys
SP = "/tmp/claude-0/-home-user-verbose-engine/968008a0-6ecf-5641-a3ff-006912b41722/scratchpad/audit23/"
for nm, m in (("P", {"0430": "0614", "1031": "1214"}), ("A", {"0430": "0630", "1031": "1231"})):
    shutil.copy(SP + "static.db", SP + f"static_{nm}.db")
    c = sqlite3.connect(SP + f"static_{nm}.db")
    for a, b in m.items():
        c.execute("update racer_stats set hd = substr(hd,1,4) || ? where substr(hd,5,4) = ?", (b, a))
    c.commit(); print(nm, c.execute("select distinct substr(hd,5,4) from racer_stats").fetchall())
