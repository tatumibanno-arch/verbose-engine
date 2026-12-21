"""全部の記録を1枚にまとめる（1点1,000円にそろえる）。notes/bets/board-all.md を作る。
材料（中身は変えない、読むだけ）:
- 知らせ・記録のみ: notes/bets/ban-log.md の「YYYY年M月」の表と「記録のみ」の表（1点1,000円）
- 紙上: ob-paper.md（1点100円→×10）、ana-paper.md（1レース1,000円のまま）、paper-board.md（1点100円→×10）
使い方: python scripts/analysis/board_all.py [YYYYMM]
"""
import re, sys, datetime
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from signal_names import NAMES, ORDER, PAPER_NAMES, disp  # noqa: E402  表示名（2026-12-08 Ban）
B = ROOT / "notes/bets"
num = lambda s: int(re.sub(r"[^\d\-]", "", s) or 0)
ym = sys.argv[1] if len(sys.argv) > 1 else datetime.date.today().strftime("%Y%m")
y, m = ym[:4], int(ym[4:])

def table_rows(text):
    for line in text.splitlines():
        if line.startswith("|") and not line.startswith("|---"):
            yield [c.strip() for c in line.strip().strip("|").split("|")]

def mtime(p):
    t = re.search(r"採点した期間: \d+〜(\d+)", p.read_text())
    return t.group(1) if t else None

# 知らせ（月の表）
log = (B / "ban-log.md").read_text()
sec = log.split(f"## {y}年{m}月", 1)[1] if f"## {y}年{m}月" in log else ""
main, rec = sec.split("### ", 1)[0], (sec.split(f"### {m}月 記録のみ", 1)[1].split("\n### ", 1)[0] if f"### {m}月 記録のみ" in sec else "")
sig = {}; real = [0, 0, 0, 0]
def add(d, k, b, p, hit):
    v = d.setdefault(k, [0, 0, 0, 0]); v[0] += 1; v[1] += hit; v[2] += b; v[3] += p
for c in table_rows(main):
    if len(c) < 8 or not re.match(r"\d{4}-\d{2}-\d{2}", c[0]): continue
    b, p = num(c[4]), num(c[6]); refund = "返還" in c[5]; hit = p > 0 and not refund
    real[0] += 1; real[1] += hit; real[2] += b; real[3] += p
    names = re.split(r"・", re.sub(r"（.*", "", c[2]))
    k = len(names) if "口" in c[2] and "1口" not in c[2] else 1
    for s in names:
        add(sig, disp(s), b // k, p // k, hit)
recd = {}
for c in table_rows(rec):
    if len(c) < 7 or not re.match(r"\d{4}-\d{2}-\d{2}", c[0]): continue
    p = num(c[5]); add(recd, disp(c[2]), 1000, p, p > 0)

# 紙上
paper = []  # (名前, レース, 的中, 購入, 払戻, 時点)
ob = (B / "ob-paper.md").read_text()
for blk in re.split(r"\n## ", ob)[1:]:
    name = blk.split("（")[0].strip()
    if name.startswith("明細"): continue
    for c in table_rows(blk):
        if c[0] == ym: paper.append((name, num(c[1]), num(c[3]), num(c[2]) * 1000, num(c[5]) * 10, "毎晩"))
ana_p = B / "ana-paper.md"; ana = ana_p.read_text(); at = mtime(ana_p)
for blk in re.split(r"\n## ", ana)[1:]:
    name = blk.split(":")[0].strip()
    for c in table_rows(blk):
        if c[0] == ym: paper.append((name, num(c[1]), num(c[2]), num(c[3]), num(c[4]), f"{at[4:6]}/{at[6:]}まで" if at else ""))
pb_p = B / "paper-board.md"; pb = pb_p.read_text()
pbt = datetime.datetime.fromtimestamp(pb_p.stat().st_mtime).strftime("%m/%d")
for blk in re.split(r"\n## ", pb)[1:]:
    name = blk.split("（")[0].strip()
    got = False
    for c in table_rows(blk):
        if c[0] == ym:
            paper.append((name, num(c[1]), num(c[2]), num(c[3]) * 10, num(c[4]) * 10, f"{pbt}更新")); got = True
    if not got and "まだ該当なし" in blk:
        paper.append((name, 0, 0, 0, 0, f"{pbt}更新"))

def line(name, n, h, b, p, note=""):
    r = f"{p/b*100:.0f}%" if b else "-"
    return f"| {name} | {n} | {h} | {b:,} | {p:,} | {p-b:+,} | {r} |{(' ' + note + ' |') if note is not None else ''}"
out = [f"# 全部の記録（{y}年{m}月、1点1,000円にそろえた一覧）", "",
       "毎晩 scripts/analysis/board_all.py が作り直す（手で書き換えない）。元の記録は ban-log・ob-paper・ana-paper・paper-board のまま。",
       "知らせ＝実際に LINE に流して買う分（知らせどおり。実購入との差は ban-log のメモ）。記録のみ＝5場の知らせ（買わない）。紙上＝まだ採用していない候補（お金は使わない）。",
       "ana は1レース1,000円（3〜4点に振り分け）、ほかは1点1,000円（知らせの2点＝4コース頭・②まくりは 12/9 から1点500円、ban-log の金額のまま）。重なりの2口は種類ごとに半分ずつ。返還は的中に数えない。", ""]
def section(title, rows, with_note=False, total=None):
    out.append(f"## {title}"); out.append("")
    out.append("| 名前 | レース | 的中 | 購入 | 払戻 | 収支 | 回収 |" + (" 時点 |" if with_note else ""))
    out.append("|---|---|---|---|---|---|---|" + ("---|" if with_note else ""))
    t = [0, 0, 0, 0]
    for r in rows:
        out.append(line(*r[:5], r[5] if with_note else None)); t = [a + b for a, b in zip(t, r[1:5])]
    if total: t = total
    out.append(line("**計**" + ("（重なりは1回）" if total else ""), *t, "" if with_note else None)); out.append("")
    return t
order = [NAMES[k] for k in ORDER]
t1 = section("知らせ（本番）", [(k, *sig.get(k, [0, 0, 0, 0])) for k in order] + [(k, *v) for k, v in sig.items() if k not in order], total=real)
t2 = section("記録のみ（5場のイン逃げ・v26 からの単勝と②まくり）", [(k, *v) for k, v in recd.items()])
t3 = section("紙上の候補（記録だけ・お金は使わない）", [(disp(r[0]), *r[1:]) for r in paper], with_note=True)
ov = [r for r in paper if r[0] == "ana-s5-v2"]
tot = [a + b + c for a, b, c in zip(t1, t2, t3)]
out += ["## 全部を買っていたら", "",
        f"- 全部: 購入 {tot[2]:,} / 払戻 {tot[3]:,} / 収支 {tot[3]-tot[2]:+,}（回収 {tot[3]/tot[2]*100:.0f}%）" if tot[2] else "- まだ無し",
        f"- うち「5コース頭 穴2」は「5コース頭 穴1」とレースが重なる（購入 {ov[0][3]:,}）。" if ov else "",
        f"- 単勝だけ（名前に「単勝」が付くもの全部）: " + (lambda rs: f"購入 {sum(r[3] for r in rs):,} / 払戻 {sum(r[4] for r in rs):,} / 収支 {sum(r[4]-r[3] for r in rs):+,}")(
            [r for r in paper if "tan" in r[0] or r[0] in ("ex100k-8-v1", "ex141k-1-v1", "ex141k-3-v1", "ex141k-5-v1", "ex141k-6-v1")] + [(NAMES["tan4"], *sig.get(NAMES["tan4"], [0, 0, 0, 0]))]), ""]
out += ["## 名前の対応（表示名 ← プログラム内の名前。2026-12-08 から）", "", "- 知らせ: " + "、".join(f"{v}←{k}" for k, v in NAMES.items()),
        "- 紙上: " + "、".join(f"{v}←{k}" for k, v in PAPER_NAMES.items()), ""]
(B / "board-all.md").write_text("\n".join(out) + "\n")
print(B / "board-all.md")
