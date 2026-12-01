"""監査用: その4 の特徴量の一致を見る。
 serve : p8 で取り出した本番の判定時の表（ml3t.judge → build）
 train : ml3t.training_frame()（本番モデル data/models/ml3t/ の学習に使った表。中で one_pick.py＋ob_ent.parquet）
 wf    : scripts/analysis/ml_trifecta_pick.py の特徴量（"WF=" より前を exec した D）
特徴量ごとに一致率（両方欠け＝一致、差 1e-9 以内＝一致）を出す。出力 ml_feature_parity.csv"""
import sys, os, glob, numpy as np, pandas as pd, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, "/home/user/verbose-engine/scripts")
import ml3t  # noqa: E402
OUT = "/home/user/verbose-engine/audits/2026-12-01/2_3_leak_parity/"
SP = "/tmp/claude-0/-home-user-verbose-engine/968008a0-6ecf-5641-a3ff-006912b41722/scratchpad/audit23/"
K = ["hd", "jcd", "rno", "lane"]
S = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(SP + "mlf/serve_*.parquet"))])
T, _ = ml3t.training_frame()
os.chdir("/home/user/verbose-engine")
g = {}
exec(open("scripts/analysis/ml_trifecta_pick.py").read().split("import sys\nWF=")[0], g)
W = g["D"]
for d in (S, T, W):
    d["hd"] = d.hd.astype(str); d["jcd"] = d.jcd.astype(str).str.zfill(2); d["rno"] = d.rno.astype(int); d["lane"] = d.lane.astype(int)
# 検証スクリプトの列名 → 本番の列名（中身が同じものとして作られているか比べる）
wmap = {"lane": "lane", "lap": "lap", "mawari": "mawari", "chokusen": "chokusen", "et": "et", "st": "st", "nw": "nw", "mo": "mo",
        "c2": "c2r", "r_lap": "r_lap", "r_maw": "r_mawari", "r_cho": "r_chokusen", "r_ex": "r_et", "r_st": "r_st", "r_nw": "r_nw",
        "r_mo": "r_mo", "r_c2": "r_c2r", "lap_d": "lap_d", "mawari_d": "mawari_d", "chokusen_d": "chokusen_d", "et_d": "et_d",
        "st_d": "st_d", "nw_d": "nw_d", "mo_d": "mo_d", "c2_d": "c2r_d"}
Wr = W[K + [k for k in wmap if k != "lane"]].rename(columns=wmap)
FF = [f for f in ml3t.FEATS if f != "lane"]   # lane はキーに入っている
def cmp(A, B, la, lb):
    m = A[K + FF].merge(B[K + FF], on=K, suffixes=("_a", "_b"))
    rows = []
    for f in FF:
        a = pd.to_numeric(m[f + "_a"], errors="coerce"); b = pd.to_numeric(m[f + "_b"], errors="coerce")
        same = (a.isna() & b.isna()) | ((a - b).abs() < 1e-9)
        rows.append(dict(比較=f"{la} vs {lb}", 特徴量=f, 艇数=len(m), 一致=int(same.sum()), 不一致=int((~same).sum()),
                         片方だけ欠け=int((a.isna() ^ b.isna()).sum()),
                         不一致の月=",".join(sorted(m.loc[~same, "hd"].str[:6].value_counts().head(4).index))))
    return pd.DataFrame(rows), m
R1, m1 = cmp(S, T, "本番判定(serve)", "本番学習(train)")
R2, m2 = cmp(T, Wr, "本番学習(train)", "検証WF(ml_trifecta_pick)")
R = pd.concat([R1, R2]); R.to_csv(OUT + "ml_feature_parity.csv", index=False)
print("serve 艇", len(S), " train 艇", len(T), " wf 艇", len(W))
print(R.to_string())
# 行の集合の違い
ks, kt = set(map(tuple, S[K].values)), set(map(tuple, T[K].values))
print("serve にあって train に無い艇", len(ks - kt), " train にあって serve に無い艇", len(kt - ks))
# serve と train の c2r / nw / mo の違いの中身
for f in ("nw", "mo", "c2r", "et", "st", "lap"):
    a, b = m1[f + "_a"], m1[f + "_b"]; bad = ~((a.isna() & b.isna()) | ((a - b).abs() < 1e-9))
    x = m1[bad]
    print(f, "不一致", int(bad.sum()), " うち serve欠け", int(a[bad].isna().sum()), " train欠け", int(b[bad].isna().sum()),
          " 月別", x.hd.str[:6].value_counts().sort_index().to_dict())
    if f == "c2r":
        print("   train の値（serve 欠けのとき）", b[bad & a.isna()].round(3).value_counts().head(3).to_dict())
