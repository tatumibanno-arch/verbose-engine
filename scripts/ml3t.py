"""3連単1点の知らせ その4（t3-ml-one-v1、2026-12-01 Ban「それも通知しよう」、記録のみ・試し）。
機械学習で3連単の並びの確率を出し、一番確率の高い1点の確率が下限（rules.yaml t3_one_signals.ml.min_prob）以上なら知らせる。オッズは使わない。
材料（各艇）: 枠、オリ展（一周・まわり足・直線）、公式展示タイム、スタ展ST、全国勝率、モーター2連率、その枠の2連率、レース内の順位と1位との差。
1着・2着・3着の LightGBM 3本 → P(i,j,k)=P1(i)・P2(j|i)・P3(k|i,j)（残りの艇で正規化）。検証は scripts/analysis/ml_trifecta_pick.py。
    python scripts/ml3t.py train --to 20261130      # その日までのデータで学習して data/models/ml3t/ に保存
    python scripts/ml3t.py check --cut 20260201     # cut 前で学習→後を評価（確認用）"""
from __future__ import annotations
import argparse, itertools, json, math, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "data" / "models" / "ml3t"
NAME = "t3-ml-one-v1"
RAW = ["lap", "mawari", "chokusen", "et", "st", "nw", "mo", "c2r"]
LOW_GOOD = ["lap", "mawari", "chokusen", "et", "st"]
FEATS = ["lane"] + RAW + ["r_" + c for c in RAW] + [c + "_d" for c in RAW]
PERMS = list(itertools.permutations(range(6), 3))
_M = None


def build(df: pd.DataFrame, key=("hd", "jcd", "rno")) -> pd.DataFrame:
    df = df.copy(); key = list(key)
    for c in RAW:
        df[c] = pd.to_numeric(df[c], errors="coerce")
        low = c in LOW_GOOD
        df["r_" + c] = df.groupby(key)[c].rank(ascending=low, method="average")
        best = df.groupby(key)[c].transform("min" if low else "max")
        df[c + "_d"] = (df[c] - best) if low else (best - df[c])
    for c in ["r_chokusen", "r_st", "r_mawari"]:
        df[c] = df[c].fillna(3.5)
    return df


def combos(s1, s2, s3):
    """s1,s2,s3: (n,6) のスコア → (n,120) の並びの確率"""
    p1 = s1 / s1.sum(1, keepdims=True)
    out = np.zeros((len(s1), len(PERMS)))
    for t, (i, j, k) in enumerate(PERMS):
        out[:, t] = p1[:, i] * s2[:, j] / (s2.sum(1) - s2[:, i]) * s3[:, k] / (s3.sum(1) - s3[:, i] - s3[:, j])
    return out


def training_frame():
    import warnings; warnings.filterwarnings("ignore")
    g = {}
    import sqlite3, os
    os.chdir(ROOT)
    exec(open(ROOT / "scripts" / "analysis" / "one_pick.py").read().split("rk=lambda")[0], g)
    X = g["X"]
    p = pd.read_sql("select hd,jcd,rno,combination res,payout from payouts where ticket_type='sanrensho' and hd>='20250601'", sqlite3.connect(ROOT / "data" / "boatrace.db")).drop_duplicates(["hd", "jcd", "rno"])
    p["rno"] = p.rno.astype(int)
    X["rno"] = X.rno.astype(int)
    X = build(X)
    X = X.merge(p[["hd", "jcd", "rno", "res"]], on=["hd", "jcd", "rno"])
    X["pos"] = [r.split("-").index(str(l)) + 1 if str(l) in r.split("-") else 9 for r, l in zip(X.res, X.lane)]
    X["hd"] = X.hd.astype(str)
    return X, p


PARAMS = dict(objective="binary", learning_rate=0.05, num_leaves=31, min_data_in_leaf=200, feature_fraction=0.8,
              bagging_fraction=0.8, bagging_freq=1, verbose=-1, num_threads=4, seed=1)


def fit(tr):
    import lightgbm as lgb
    return {k: lgb.train(PARAMS, lgb.Dataset(tr[FEATS], (tr.pos == k).astype(int)), num_boost_round=300) for k in (1, 2, 3)}


def score_races(models, X):
    X = X.sort_values(["hd", "jcd", "rno", "lane"]).copy()
    for k in (1, 2, 3):
        X[f"s{k}"] = models[k].predict(X[FEATS])
    keys, S = [], {1: [], 2: [], 3: []}
    for kk, g in X.groupby(["hd", "jcd", "rno"], sort=False):
        if len(g) != 6:
            continue
        keys.append(kk)
        for k in (1, 2, 3):
            S[k].append(g[f"s{k}"].values)
    pr = combos(np.array(S[1]), np.array(S[2]), np.array(S[3]))
    b = pr.argmax(1)
    out = pd.DataFrame(keys, columns=["hd", "jcd", "rno"])
    out["prob"] = pr.max(1); out["combo"] = [f"{PERMS[i][0]+1}-{PERMS[i][1]+1}-{PERMS[i][2]+1}" for i in b]
    return out


def load_models():
    global _M
    if _M is None:
        import lightgbm as lgb
        meta = json.loads((MODEL_DIR / "meta.json").read_text())
        _M = ({k: lgb.Booster(model_file=str(MODEL_DIR / f"m{k}.txt")) for k in (1, 2, 3)}, meta)
    return _M


def judge(oriten_rows: list[dict], before_rows: list[dict], static: dict, min_prob: float) -> dict | None:
    """live 用。static: {lane: (全国勝率, モーター2連率, 枠の2連率)}（score_one.load_static と同じ）"""
    lap = {int(r["lane"]): r.get("lap") for r in oriten_rows}
    et = {int(r["lane"]): r.get("exhibition_time") for r in before_rows}
    ok = lambda v: v is not None and not (isinstance(v, float) and math.isnan(v))
    if sum(ok(v) for v in lap.values()) < 5 or sum(ok(v) for v in et.values()) < 5:
        return {"wait": True}
    o = {int(r["lane"]): r for r in oriten_rows}; b = {int(r["lane"]): r for r in before_rows}
    rows = []
    for ln in range(1, 7):
        st = (static.get(ln) or (None, None, None))
        rows.append({"hd": "x", "jcd": "x", "rno": 0, "lane": ln, "lap": (o.get(ln) or {}).get("lap"),
                     "mawari": (o.get(ln) or {}).get("mawari"), "chokusen": (o.get(ln) or {}).get("chokusen"),
                     "et": (b.get(ln) or {}).get("exhibition_time"), "st": (b.get(ln) or {}).get("start_st"),
                     "nw": st[0], "mo": st[1], "c2r": st[2]})
    df = build(pd.DataFrame(rows))
    models, meta = load_models()
    s = [models[k].predict(df[FEATS]).reshape(1, 6) for k in (1, 2, 3)]
    pr = combos(*s)[0]; i = int(pr.argmax())
    if pr[i] < min_prob:
        return None
    a, bb, c = PERMS[i]
    return {"combo": f"{a+1}-{bb+1}-{c+1}", "prob": round(float(pr[i]), 3)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd")
    t = sub.add_parser("train"); t.add_argument("--to", required=True)
    ch = sub.add_parser("check"); ch.add_argument("--cut", default="20260201")
    a = ap.parse_args()
    X, p = training_frame()
    if a.cmd == "train":
        tr = X[X.hd <= a.to]; m = fit(tr)
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        for k in (1, 2, 3):
            m[k].save_model(str(MODEL_DIR / f"m{k}.txt"))
        (MODEL_DIR / "meta.json").write_text(json.dumps({"trained_to": a.to, "rows": len(tr), "feats": FEATS}, ensure_ascii=False))
        print("saved", len(tr))
    elif a.cmd == "check":
        m = fit(X[X.hd < a.cut]); sc = score_races(m, X[X.hd >= a.cut])
        sc["hd"] = sc.hd.astype(str)
        pp = p.copy(); pp["hd"] = pp.hd.astype(str)
        sc = sc.merge(pp[["hd", "jcd", "rno", "res", "payout"]], on=["hd", "jcd", "rno"]); sc["ret"] = (sc.res == sc.combo) * sc.payout
        for th in (0.14, 0.16, 0.18):
            s = sc[sc.prob >= th]
            for lab, x, y in (("〜7月", a.cut, "20260801"), ("8〜11月", "20260801", "20261201")):
                q = s[(s.hd >= x) & (s.hd < y)]
                print(th, lab, len(q), round((q.ret > 0).mean(), 3), round(q.ret.sum() / (100 * max(1, len(q))), 3))
