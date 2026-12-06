"""10万通りの総当たり その4（notes/analysis/grid100k-d-plan.md）。直前情報の未使用項目、72部品。

    python scripts/analysis/grid100k_d.py notes/analysis/grid100k-d-result.csv
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "scripts/analysis")); sys.path.insert(0, str(ROOT / "scripts"))
import grid100k_b as gb   # noqa: E402
import grid100k_c as gc   # noqa: E402
from grid100k import TK   # noqa: E402
from fixed_ticket import build as fbuild   # noqa: E402
import db   # noqa: E402

LANE = ["軽", "重", "部", "新", "T+", "T-", "調", "S1", "S5", "S10", "進"]
RACE = ["風5", "風2", "波5", "雨", "晴", "寒"]
_BI = None


def bi():
    global _BI
    if _BI is None:
        c = db.connect()
        b = pd.read_sql("select hd,jcd,rno,lane,tilt,start_course,start_st,data from beforeinfo where hd>='20250601'", c)
        d = b.pop("data").map(lambda s: json.loads(s) if s else {})
        g = lambda k: d.map(lambda x: x.get(k))
        b["wt"] = pd.to_numeric(g("weight"), errors="coerce")
        b["parts"] = g("parts_changed").map(lambda v: bool(v))
        b["prop"] = g("propeller").eq("新")
        b["adj"] = pd.to_numeric(g("adjust_weight"), errors="coerce").fillna(0) > 0
        b["ws"] = pd.to_numeric(g("wind_speed"), errors="coerce")
        b["wv"] = pd.to_numeric(g("wave_height"), errors="coerce")
        b["wx"] = g("weather")
        b["tmp"] = pd.to_numeric(g("air_temp"), errors="coerce")
        b["tilt"] = pd.to_numeric(b.tilt, errors="coerce")
        b["st"] = pd.to_numeric(b.start_st.astype(str).str.replace("F", "-", regex=False), errors="coerce")
        b["sc"] = pd.to_numeric(b.start_course, errors="coerce")
        for k in ["hd", "jcd", "rno", "lane"]:
            b[k] = b[k].astype(str).str.lstrip("0").replace("", "0") if k != "hd" else b[k].astype(str)
        _BI = b.drop(columns=["start_course", "start_st"])
    return _BI


def atoms(f, t):
    w = fbuild(f, t, True)
    w = w[np.all([pd.to_numeric(w[f"nw_{l}"], errors="coerce").notna() for l in range(1, 7)], axis=0)].reset_index(drop=True)
    b = bi()
    key = pd.DataFrame({"hd": w.hd.astype(str), "jcd": w.jcd.astype(str).str.lstrip("0"), "rno": w.rno.astype(str).str.lstrip("0")})
    P = {}
    for l in range(1, 7):
        x = key.assign(lane=str(l)).merge(b, on=["hd", "jcd", "rno", "lane"], how="left")
        assert len(x) == len(w)
        P[l] = x
    st = lambda c_: np.stack([P[l][c_].values.astype(float) for l in range(1, 7)], 1)
    WT, ST = st("wt"), st("st")
    wlo = pd.DataFrame(WT).rank(axis=1, method="min").values
    whi = pd.DataFrame(-WT).rank(axis=1, method="min").values
    srk = pd.DataFrame(ST).rank(axis=1, method="min").values
    A = []
    for l in range(1, 7):
        x = P[l]; i = l - 1
        A += [wlo[:, i] == 1, whi[:, i] == 1, x.parts.fillna(False).values.astype(bool), x.prop.fillna(False).values.astype(bool),
              x.tilt.values >= 0.5, x.tilt.values <= -0.5, x.adj.fillna(False).values.astype(bool),
              srk[:, i] == 1, srk[:, i] >= 5, (ST[:, i] >= 0) & (ST[:, i] <= 0.10), (x.sc.values != l) & ~np.isnan(x.sc.values)]
    x = P[1]
    A += [x.ws.values >= 5, x.ws.values <= 2, x.wv.values >= 5, x.wx.eq("雨").values, x.wx.eq("晴").values, x.tmp.values <= 10]
    have = ~np.isnan(WT).all(1)
    return w, np.stack(A, 1).astype(bool), have


def build(f, t):
    mon, _, PM = gb.build(f, t)
    w, A, have = atoms(f, t)
    assert len(w) == len(mon)
    print(f, t, "直前情報あり", int(have.sum()), "/", len(have), "部品の頻度", np.round(A.mean(0), 3).tolist()[:11], A.mean(0)[-6:].round(3).tolist(), flush=True)
    return mon[have], A[have], PM[have]


def name(p):
    return "&".join((f"{LANE[i % 11]}{i // 11 + 1}" if i < 66 else RACE[i - 66]) for i in p)


if __name__ == "__main__":
    data = {k: build(*v) for k, v in gb.PER.items()}; print("built", {k: len(v[0]) for k, v in data.items()}, flush=True)
    R = [gc.score(*data[k]) for k in "dvh"]
    ok, rest = gb.judge(R)
    print("本物: 通過", int(ok.sum()), "残り", int(rest.sum()), flush=True)
    for s in range(5):
        rng = np.random.default_rng(s)
        okn, restn = gb.judge([gc.score(*data[k], rng=rng) for k in "dvh"])
        print(f"シャッフル{s}: 通過", int(okn.sum()), "残り", int(restn.sum()), flush=True)
    ci, ki = np.where(ok)
    rows = [(name(gc.PAIRS[c]), f"{k // 9 + 1}:{TK[k % 9]}", R[0][1][c], R[0][0][c, k], R[0][2][c, k], R[1][1][c], R[1][0][c, k], R[1][2][c, k],
             R[2][1][c], R[2][0][c, k], R[2][2][c, k], bool(rest[c, k])) for c, k in zip(ci, ki)]
    out = pd.DataFrame(rows, columns=["条件", "買い方", "n_d", "roi_d", "win_d", "n_v", "roi_v", "win_v", "n_h", "roi_h", "win_h", "残り"])
    out = out.sort_values(["残り", "roi_h"], ascending=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 300)
    print(out.round(3).head(40).to_string())
    out.round(3).to_csv(sys.argv[1] if len(sys.argv) > 1 else "/dev/null", index=False)
