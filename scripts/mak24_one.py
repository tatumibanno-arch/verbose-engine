"""②まくりの知らせ mak24（makuri24-13-v1 と同じ中身）。notes/decisions.md 2026-12-09（Ban「②まくり2-4-13 これも知らせに入れようか」）。
舟券は買わない。人が判断して買う。

条件（scripts/analysis/makuri_paper.py と同じ。変えたら別の名前でやり直す）:
- ①の選手: 前日までの365日で、実際に1コースに入ったレース20回以上、そのうち決まり手「まくり」で負けた割合 17.5%以上
- ②の選手: 同じ365日で、実際に2コースに入ったレース20回以上、そのうち自分が1着・決まり手「まくり」の割合 15%以上
買い目: 3連単 2-4-1・2-4-3（2点、v25 から1点500円＝1レース1,000円）。材料は前夜に分かるものだけ。
選定は毎晩の makuri_paper.py --date <明日> が data/paper/makuri24_picks.csv に書いたものを読む（当日は計算し直さない）。
検証: notes/search/2026-12-08-makuri24-result.md（確かめる期間 2025-01〜2026-11 で 587R・回収1.67・3本抜き1.22・勝ち月14/23、直近12か月 1.87）。
"""
from __future__ import annotations
import csv
from pathlib import Path

NAME = "makuri24-13-v1"
COMBO = "2-4-1,2-4-3"
PICKS = Path(__file__).resolve().parent.parent / "data" / "paper" / "makuri24_picks.csv"
_CACHE: dict = {}


def races(hd: str) -> set:
    """{(jcd, rno)}。CSV が無い・その日の行が無ければ空。"""
    if hd not in _CACHE:
        s = set()
        if PICKS.exists():
            with open(PICKS, encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    if r.get("hd") == hd and r.get("rule", NAME) == NAME:
                        s.add((str(r["jcd"]).zfill(2), int(float(r["rno"]))))
        _CACHE[hd] = s
    return _CACHE[hd]


def judge(hd: str, jcd: str, rno: int) -> dict | None:
    return {"combo": COMBO} if (str(jcd).zfill(2), int(rno)) in races(hd) else None


def message(venue: str, rno: int, close: str) -> str:
    return f"{venue}{rno}R（{close}締切）【②まくり】\n3連単 2-4-1 / 2-4-3　2点（1点500円）\n※判断材料です。買うかどうかはご自身で。"
