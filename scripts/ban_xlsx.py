"""ban-log.md の月の表を Excel にする（1レース1行、累計つき）。 python scripts/ban_xlsx.py 2026-12 → notes/bets/収支-2026-12.xlsx"""
import re, sys
from pathlib import Path
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment
ROOT = Path(__file__).resolve().parent.parent
ym = sys.argv[1]; y, m = ym.split("-")
sec = (ROOT / "notes/bets/ban-log.md").read_text().split(f"## {y}年{int(m)}月", 1)[1].split("\n### ", 1)[0]
num = lambda s: int(re.sub(r"[^\d-]", "", s) or 0)
wb = Workbook(); ws = wb.active; ws.title = f"{y}年{int(m)}月"
hdr = ["日付", "場・R", "知らせ", "買い目", "結果", "配当(100円)", "的中", "購入", "払戻", "収支", "累計収支"]
ws.append(hdr)
for c in ws[1]: c.font = Font(bold=True, color="FFFFFF"); c.fill = PatternFill("solid", fgColor="1F4E79"); c.alignment = Alignment(horizontal="center")
cum = 0
for line in sec.splitlines():
    c = [x.strip() for x in line.strip().strip("|").split("|")]
    if len(c) < 8 or not re.match(r"\d{4}-\d{2}-\d{2}", c[0]): continue
    b, p = num(c[4]), num(c[6]); cum += p - b
    mres = re.match(r"(\S+?)（([\d,]+)円）", c[5]); res, odds = (mres.group(1), num(mres.group(2))) if mres else (c[5], None)
    ws.append([c[0], c[1], c[2], c[3], res, odds, "的中" if p > 0 else "", b, p, p - b, cum])
    for cell in ws[ws.max_row][9:11]: cell.font = Font(color="C0392B" if cell.value and cell.value > 0 else "1F4E79")
n = ws.max_row
ws.append(["合計", "", "", "", "", "", f'=COUNTIF(G2:G{n},"的中")', f"=SUM(H2:H{n})", f"=SUM(I2:I{n})", f"=SUM(J2:J{n})", f'=IF(H{n+1}=0,"",I{n+1}/H{n+1})'])
for c in ws[ws.max_row]: c.font = Font(bold=True); c.fill = PatternFill("solid", fgColor="EEF3F8")
ws.cell(ws.max_row, 11).number_format = "0%"
for col, w in zip("ABCDEFGHIJK", [12, 12, 24, 9, 9, 11, 6, 9, 9, 9, 11]): ws.column_dimensions[col].width = w
out = ROOT / f"notes/bets/収支-{ym}.xlsx"; wb.save(out); print(out)
