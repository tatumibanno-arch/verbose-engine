"""3連単の知らせ その6の3本（notes/decisions.md 2026-12-02 に固定。Ban「3本とも LINE、買う」）。舟券は買わない。人が判断して買う。

検証: notes/search/2026-12-02-allperiod2-result.md（scripts/analysis/allperiod2_20261202.py と同じ計算）。
材料: 一周・まわり足・直線（オリジナル展示）、公式展示タイム（速い順が上位）、全国勝率・モーター2連率（高い順が上位）。
順位は6艇の中の「自分より良い艇の数＋1」（同じ値は同じ順位）。使う材料は6艇ぶん全部そろったときだけ判定する。
相手の2艇は頭以外の5艇から選び、同じ値は艇番の小さい方を先にする。

p6a（t3-p6-2head-v1）: ②がまわり足1位・モーター2位以内、①が直線3位以下・モーター3位以下、
      相手＝②以外の一周上位2艇（まわり足で見ても同じ顔ぶれ）。買い目 2-a-b（a=一周が速い方）の1点。
p6b（t3-p6-4head-v1）: ④が直線2位以内・展示1位・全国勝率1位、相手＝④以外の一周上位2艇（まわり足で見ても同じ顔ぶれ）。
      買い目 4-a-b と 4-b-a の2点。
p6c（t3-p6-3head-v1）: ③が一周1位・まわり足1位・展示2位以内、①が展示3位以下、
      相手＝③以外の全国勝率上位2艇。買い目 3-a-b（a=勝率が高い方）の1点。
"""
from __future__ import annotations
import math

NAMES = {"p6a": "t3-p6-2head-v1", "p6b": "t3-p6-4head-v1", "p6c": "t3-p6-3head-v1"}
LANES = range(1, 7)


def _ok(v):
    return v is not None and not (isinstance(v, float) and math.isnan(v))


def _full(d: dict) -> bool:
    return all(_ok(d.get(k)) for k in LANES)


def _rank(d: dict, high_good=False) -> dict:
    s = {k: (-d[k] if high_good else d[k]) for k in LANES}
    return {k: 1 + sum(s[j] < s[k] for j in LANES) for k in LANES}


def _top2(d: dict, head: int, high_good=False) -> list[int]:
    cand = [k for k in LANES if k != head]
    cand.sort(key=lambda k: ((-d[k] if high_good else d[k]), k))
    return cand[:2]


def judge(oriten_rows: list[dict], before_rows: list[dict], static: dict) -> dict:
    """戻り値: {"p6a": 結果か None, "p6b": ..., "p6c": ...}。結果は {"combo": "2-3-4"}（p6b は "4-a-b,4-b-a"）。"""
    lap = {int(r["lane"]): r.get("lap") for r in oriten_rows}
    maw = {int(r["lane"]): r.get("mawari") for r in oriten_rows}
    cho = {int(r["lane"]): r.get("chokusen") for r in oriten_rows}
    et = {int(r["lane"]): r.get("exhibition_time") for r in before_rows}
    wr = {k: (static.get(k) or (None,) * 3)[0] for k in LANES}
    mo = {k: (static.get(k) or (None,) * 3)[1] for k in LANES}
    out = {"p6a": None, "p6b": None, "p6c": None}
    # p6a
    if _full(lap) and _full(maw) and _full(cho) and _full(mo):
        rm, rmo, rc = _rank(maw), _rank(mo, True), _rank(cho)
        if rm[2] == 1 and rmo[2] <= 2 and rc[1] >= 3 and rmo[1] >= 3:
            t = _top2(lap, 2)
            if sorted(t) == sorted(_top2(maw, 2)):
                out["p6a"] = {"combo": f"2-{t[0]}-{t[1]}"}
    # p6b
    if _full(lap) and _full(maw) and _full(cho) and _full(et) and _full(wr):
        rc, re_, rw = _rank(cho), _rank(et), _rank(wr, True)
        if rc[4] <= 2 and re_[4] == 1 and rw[4] == 1:
            t = _top2(lap, 4)
            if sorted(t) == sorted(_top2(maw, 4)):
                out["p6b"] = {"combo": f"4-{t[0]}-{t[1]},4-{t[1]}-{t[0]}"}
    # p6c
    if _full(lap) and _full(maw) and _full(et) and _full(wr):
        rl, rm, re_ = _rank(lap), _rank(maw), _rank(et)
        if rl[3] == 1 and rm[3] == 1 and re_[3] <= 2 and re_[1] >= 3:
            t = _top2(wr, 3, True)
            out["p6c"] = {"combo": f"3-{t[0]}-{t[1]}"}
    return out


def message(venue: str, rno: int, close: str, combo: str) -> str:
    combos = combo.split(",")
    return f"{venue}{rno}R（{close}締切）\n3連単 {' / '.join(combos)}　{len(combos)}点{'（1点500円）' if len(combos) == 2 else ''}\n※判断材料です。買うかどうかはご自身で。"
