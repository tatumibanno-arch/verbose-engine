"""万舟条件（manshu_alarm.py の合格8通り・10段階）を SG・G1 だけで当て直す（新しい探索はしない）。"""
import runpy, sys, io, contextlib
import numpy as np, pandas as pd
sys.argv = ["x", "/tmp/claude-0/manshu_tmp"]
with contextlib.redirect_stdout(io.StringIO()):
    g = runpy.run_path("scripts/analysis/manshu_alarm.py")
A, man, disc, pay, head1, M, names, combos, ok, X, bb = (g[k] for k in ["A", "man", "disc", "pay", "head1", "M", "names", "combos", "ok", "X", "bb"])
sg = A["SG・G1"]
print("SG・G1 レース", sg.sum(), "万舟率 %.3f（一般 %.3f）" % (man[sg].mean(), man[~sg].mean()))
for i in np.where(ok)[0]:
    m = M[:, combos[i]].all(1)
    print(" & ".join(names[j] for j in combos[i]), "| SG・G1: n", int((m & sg).sum()), "万舟率 %.3f" % (man[m & sg].mean() if (m & sg).any() else np.nan),
          "| 一般: n", int((m & ~sg).sum()), "%.3f" % man[m & ~sg].mean())
p = 1 / (1 + np.exp(-X @ bb)); cut = np.quantile(p[~disc], [.2, .4, .6, .8])
q = np.digitize(p, cut)
for lab, s in [("SG・G1", sg), ("一般", ~sg)]:
    print(lab, "5段階(検証期間の境目で):", [(int((s & (q == k)).sum()), round(man[s & (q == k)].mean(), 3)) for k in range(5)])
