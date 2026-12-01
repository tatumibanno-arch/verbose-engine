"""標本レースの原本を1件ずつ取り直す（同時取得なし、各リクエストの間に1.5秒）。
取得: BOATCAST オリ展（scrape_oriten.fetch）、boatrace.jp の beforeinfo / raceresult / racelist（scrape_web.fetch）。
解析: beforeinfo は scrape_web.parse_beforeinfo（本番のパーサ）、raceresult / racelist はこの監査で独自に書いた
      パーサ（本番にパーサが無いため）。生ページは scratchpad に保存（git に入れない）。
出力: originals.jsonl（1行=1レース×1ソース。再実行時は取得済みを飛ばす）
"""
import json, re, sys, time, csv, os, signal
from pathlib import Path
sys.path.insert(0, "/home/user/verbose-engine/scripts")
import requests
import scrape_web, scrape_oriten
OUT = Path(__file__).resolve().parent
RAW = Path(os.environ.get("RAWDIR", "/tmp/claude-0/-home-user-verbose-engine/968008a0-6ecf-5641-a3ff-006912b41722/scratchpad/raw"))
RAW.mkdir(parents=True, exist_ok=True)
FW = str.maketrans("０１２３４５６７８９", "0123456789")
SLEEP = 1.5

def clean(s): return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", s).replace("&nbsp;", " ")).strip()

def parse_raceresult(h):
    out = {"order": [], "sanrentan": []}
    m = re.search(r'<table class="is-w495">(.*?)</table>', h, flags=re.S)
    if m:
        for body in re.findall(r"<tbody[^>]*>(.*?)</tbody>", m.group(1), flags=re.S):
            tds = re.findall(r"<td[^>]*>(.*?)</td>", body, flags=re.S)
            if len(tds) < 3: continue
            pos = clean(tds[0]).translate(FW); lane = clean(tds[1]); rn = re.search(r"(\d{4})", tds[2])
            out["order"].append({"pos": pos, "lane": int(lane) if lane.isdigit() else None, "racer_no": rn.group(1) if rn else None})
    i = h.find(">3連単<")
    if i >= 0:
        seg = h[i:h.find("3連複", i)]
        for trow in re.findall(r"<tr[^>]*>(.*?)</tr>", "<tr>" + seg, flags=re.S):
            nums = re.findall(r'numberSet1_number[^>]*>(\d)<', trow)
            pay = re.search(r'is-payout1">&yen;([\d,]+)<', trow)
            if len(nums) == 3 and pay:
                out["sanrentan"].append({"combination": "-".join(nums), "payout": int(pay.group(1).replace(",", ""))})
    out["has_table"] = bool(m)
    return out

def parse_racelist(h):
    rows = []
    for body in re.findall(r'<tbody class="\s*is-fs12">(.*?)</tbody>', h, flags=re.S):
        tds = re.findall(r"<td[^>]*>(.*?)</td>", body, flags=re.S)
        if len(tds) < 8: continue
        sp = lambda x: [clean(v) for v in re.split(r"<br\s*/?>", x)]
        lane = clean(tds[0]).translate(FW)
        rn = re.search(r"toban=(\d+)", tds[1] + tds[2])
        nat = sp(tds[4]); mot = sp(tds[6]); grade = re.search(r"/\s*<span[^>]*>\s*([AB][12])\s*<", tds[2])
        rows.append({"lane": int(lane) if lane.isdigit() else None, "racer_no": rn.group(1) if rn else None,
                     "grade": grade.group(1) if grade else None,
                     "national_win_rate": nat[0] if nat else None, "national_2ren_rate": nat[1] if len(nat) > 1 else None,
                     "motor_no": mot[0] if mot else None, "motor_2ren_rate": mot[1] if len(mot) > 1 else None})
    return rows

def main():
    sample = list(csv.DictReader(open(OUT / "sample_races.csv")))
    done = set()
    jf = OUT / "originals.jsonl"
    if jf.exists():
        for l in jf.read_text().splitlines():
            d = json.loads(l)
            if d["status"] != "error": done.add((d["hd"], d["jcd"], d["rno"], d["src"]))
    sess = requests.Session()
    with jf.open("a") as f:
        for s in sample:
            hd, jcd, rno = s["hd"], s["jcd"], int(s["rno"])
            for src in ["oriten", "beforeinfo", "raceresult", "racelist"]:
                if (hd, jcd, rno, src) in done: continue
                rec = {"hd": hd, "jcd": jcd, "rno": rno, "src": src, "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
                signal.signal(signal.SIGALRM, lambda *a: (_ for _ in ()).throw(TimeoutError("hard timeout 150s")))
                signal.alarm(150)  # requests が応答待ちで止まったことがあるため（2026-12-01 監査中に1回）
                try:
                    if src == "oriten":
                        _, rows = scrape_oriten.fetch((hd, jcd, rno))
                        rec["status"] = "error" if rows is None else ("empty" if not rows else "ok"); rec["rows"] = rows
                    else:
                        h = scrape_web.fetch(src, hd, jcd, rno, sess)
                        if h is None: rec["status"] = "404"; rec["rows"] = None
                        else:
                            (RAW / f"{src}_{hd}_{jcd}_{rno:02d}.html").write_text(h)
                            rows = {"beforeinfo": scrape_web.parse_beforeinfo, "raceresult": parse_raceresult, "racelist": parse_racelist}[src](h)
                            rec["rows"] = rows
                            rec["status"] = "ok" if rows and (src != "raceresult" or rows["order"]) else "empty"
                except Exception as e:
                    rec["status"] = "error"; rec["error"] = f"{type(e).__name__}: {e}"
                signal.alarm(0)
                f.write(json.dumps(rec, ensure_ascii=False) + "\n"); f.flush()
                print(hd, jcd, rno, src, rec["status"], flush=True)
                time.sleep(SLEEP)

if __name__ == "__main__":
    main()
