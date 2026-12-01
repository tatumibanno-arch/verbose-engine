"""監査用: score_one.load_static をそのまま速く回すため、entries（2025-06〜）と racer_stats を
スクラッチの SQLite に写し、racer_stats に (racer_no, hd) の索引を付ける。中身は data/boatrace.db と同じ（読み取りだけ）。
本番のコードは変えない（p2 で score_one.DB をこのファイルに差し替えて呼ぶ）。"""
import sqlite3, sys
SRC = "file:/home/user/verbose-engine/data/boatrace.db?mode=ro"
DST = sys.argv[1]
s = sqlite3.connect(SRC, uri=True)
d = sqlite3.connect(DST)
d.execute("create table entries (hd text, jcd text, rno int, lane int, racer_no text, data text)")
d.execute("create table racer_stats (hd text, racer_no text, data text)")
d.executemany("insert into entries values (?,?,?,?,?,?)",
              s.execute("select hd,jcd,rno,lane,racer_no,data from entries where hd between '20250601' and '20261130'"))
d.executemany("insert into racer_stats values (?,?,?)", s.execute("select hd,racer_no,data from racer_stats"))
d.execute("create index i1 on entries(hd)"); d.execute("create index i2 on racer_stats(racer_no, hd)")
d.commit()
print(d.execute("select count(*) from entries").fetchone(), d.execute("select count(*) from racer_stats").fetchone())
