"""監査用: 同着（result_codes の着順が重複）のレースで、3連単の当たりになる並びをすべて作り、
知らせ1〜3（バックテスト）の買い目が当たりなのに払戻表（payouts、1レース1行しか無い）では外れになっていないかを見る。出力 tie_picks.csv"""
import itertools, sqlite3, warnings, pandas as pd
warnings.filterwarnings("ignore")
D = '/tmp/claude-0/-home-user-verbose-engine/968008a0-6ecf-5641-a3ff-006912b41722/scratchpad/n2/'
K = ['hd', 'jcd', 'rno']
rc = pd.read_parquet(D + 'result_codes.parquet'); rc = rc[rc.hd >= '20250601']; rc = rc[rc.pos_raw.str.match(r'^0[1-6]$')].copy(); rc['pos'] = rc.pos_raw.astype(int)
tied = rc.groupby(K).pos.apply(lambda s: s.duplicated().any()); tied = tied[tied].index
win = {}
for k, g in rc.set_index(K).loc[list(tied)].groupby(level=[0, 1, 2]):
    seq = [ls for _, ls in g.groupby('pos').lane.apply(list).sort_index().items()]
    out = set()
    def rec(i, cur):
        if len(cur) >= 3: out.add('-'.join(map(str, cur[:3]))); return
        if i >= len(seq): return
        for perm in itertools.permutations(seq[i]): rec(i + 1, cur + list(perm))
    rec(0, []); win[k] = out
print('同着のレース', len(win), ' 3着以内に同着があるレース', sum(len(v) > 1 for v in win.values()))
bt = pd.read_parquet('/tmp/claude-0/-home-user-verbose-engine/968008a0-6ecf-5641-a3ff-006912b41722/scratchpad/audit23/bt_sig.parquet'); bt['rno'] = bt.rno.astype(int)
c = sqlite3.connect('file:/home/user/verbose-engine/data/boatrace.db?mode=ro', uri=True)
p = pd.read_sql("select hd,jcd,rno,combination res from payouts where ticket_type='sanrensho' and hd>='20250601'", c)
rows = []
for x in bt.itertuples():
    k = (x.hd, x.jcd, x.rno)
    if k in win:
        pr = p[(p.hd == x.hd) & (p.jcd == x.jcd) & (p.rno == x.rno)].res.tolist()
        rows.append((x.sig,) + k + (x.cb, sorted(win[k]), pr, x.cb in win[k], x.cb in pr))
r = pd.DataFrame(rows, columns=['sig', 'hd', 'jcd', 'rno', 'cb', 'win_all', 'payout_rows', '当たり（同着込み）', '払戻表で当たり'])
print(r.to_string()); r.to_csv('tie_picks.csv', index=False)
