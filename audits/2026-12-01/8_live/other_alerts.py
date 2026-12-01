"""参考（対象外）: 3連単1点の知らせ以外の締切前ログ（単勝 s*.csv、2連単の試し *_2t.csv）の送信数と、送信行の締切までの時間。
3連単1点の知らせは 11/24 開始なので、11/03〜11/23 にあるのはこれらだけ。照合（結果・買ったか）はしていない。"""
import glob
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[3]; OUT = Path(__file__).resolve().parent
sec = lambda s: sum(int(x) * m for x, m in zip(s.split(":"), (3600, 60, 1)))
rows = []
for kind, pat in (("単勝", "data/live/log/*_s[0-9].csv"), ("2連単の試し", "data/live/log/*_s[0-9]_2t.csv")):
    for f in sorted(glob.glob(str(ROOT / pat))):
        d = pd.read_csv(f, dtype=str)
        if not len(d):
            continue
        s = d[d.sent == "1"].copy()
        lead = (s.close.map(sec) - s.checked_at.map(sec)) / 60 if len(s) else pd.Series(dtype=float)
        rows.append(dict(kind=kind, file=Path(f).name, hd=d.hd.iloc[0], rows=len(d), sent=len(s),
                         sent_after_close=int((lead <= 0).sum()), sent_under2=int(((lead > 0) & (lead < 2)).sum()),
                         lead_min_min=round(lead.min(), 2) if len(s) else None))
R = pd.DataFrame(rows); R.to_csv(OUT / "other_alerts_summary.csv", index=False)
print(R.groupby("kind")[["rows", "sent", "sent_after_close", "sent_under2"]].sum())
print("日付の範囲", R.hd.min(), R.hd.max(), " 日数", R.hd.nunique())
print(R[R.sent > 0].groupby("kind").lead_min_min.min())
