"""単勝の知らせ tan4（ex141k-1-v1）。notes/decisions.md 2026-12-05 に固定（Ban「知らせに入れよう」「買う知らせ・1点1,000円」）。舟券は買わない。人が判断して買う。

条件（scripts/analysis/ex141k_rules.py と同じ）:
- ③の直線（オリジナル展示）がレース内1位（同タイムは同順位＝1位なら可）。直線が出ている艇の中で比べる。
- ③の「そのコースの1着率」（期別成績のコース別、3コースの1着数÷出走数、出走5以上）がレース内1位
  （各艇は自分の枠番のコースの1着率。出走5未満の艇は比べない。同率1位は可）。期別成績はレース日より前に出た最新のもの。
買い目: 単勝4（1点）。
検証: notes/analysis/grid100k-c-plan.md（2025-06〜2026-11 で 361レース・回収1.53・勝ち月14/18、探した期間の数字）。
"""
from __future__ import annotations
import json, math, sqlite3
from pathlib import Path

NAME = "t1-tan4-v1"
DB = Path(__file__).resolve().parent.parent / "data" / "boatrace.db"
_CACHE: dict = {}


def _ok(v):
    return v is not None and not (isinstance(v, float) and math.isnan(v)) and v > 0


def load_course(hd: str) -> dict:
    """{(jcd, rno): {lane: そのコースの1着率 or None}}"""
    if hd in _CACHE:
        return _CACHE[hd]
    con = sqlite3.connect(DB)
    out: dict = {}
    for jcd, rno, lane, racer_no in con.execute("select jcd, rno, lane, racer_no from entries where hd=?", (hd,)).fetchall():
        k = int(lane); w = None
        row = con.execute("select data from racer_stats where racer_no=? and hd<? order by hd desc limit 1", (str(racer_no), hd)).fetchone()
        if row:
            s = json.loads(row[0]); n = s.get(f"c{k}_starts") or 0
            if n >= 5:
                w = (s.get(f"c{k}_pos1") or 0) / n
        out.setdefault((jcd, int(rno)), {})[k] = w
    _CACHE[hd] = out
    return out


def judge(oriten_rows: list[dict], hd: str, jcd: str, rno: int) -> dict | None:
    cho = {int(r["lane"]): r.get("chokusen") for r in oriten_rows}
    cho = {k: v for k, v in cho.items() if _ok(v)}
    if 3 not in cho or len(cho) < 2:
        return None
    if any(v < cho[3] for v in cho.values()):
        return None
    cw = load_course(hd).get((jcd, int(rno)), {})
    if cw.get(3) is None:
        return None
    if any(v is not None and v > cw[3] for v in cw.values()):
        return None
    return {"combo": "4", "gap": round(cw[3], 3)}


def message(venue: str, rno: int, close: str, combo: str) -> str:
    return f"{venue}{rno}R（{close}締切）\n単勝 {combo}　1点\n※判断材料です。買うかどうかはご自身で。"
