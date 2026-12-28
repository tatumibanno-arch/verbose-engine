"""1場・1日ぶんの直前情報だけを取り込む（scrape_web.py は全場なので時間がかかる）。使い方: beforeinfo_venue.py YYYYMMDD JCD"""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import scrape_web as w
from db import connect, upsert
hd, jcd = sys.argv[1:3]


def f(r):
    h = w._curl(f"https://www.boatrace.jp/owpc/pc/race/beforeinfo?rno={r}&jcd={jcd}&hd={hd}"); return r, w.parse_beforeinfo(h) if h else []


with ThreadPoolExecutor(6) as ex: got = list(ex.map(f, range(1, 13)))
rows = [{"hd": hd, "jcd": jcd, "rno": r, "lane": x["lane"], "exhibition_time": x["exhibition_time"], "tilt": x["tilt"], "start_course": x["start_course"], "start_st": x["start_st"], "data": x} for r, p in got for x in p]
con = connect(); upsert(con, "beforeinfo", rows); con.commit(); print({r: len(p) for r, p in got}, len(rows))
