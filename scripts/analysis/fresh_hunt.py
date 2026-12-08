"""まっさらからの総当たり（notes/search/2026-12-08-fresh-plan.md）"""
import duckdb, numpy as np, pandas as pd, sys, itertools, pickle
c = duckdb.connect(); P = "data/parquet"
SC = "/tmp/claude-0/-home-user-verbose-engine/968008a0-6ecf-5641-a3ff-006912b41722/scratchpad"
c.sql(f"""create table r as select hd, jcd, rno, lane,
  try_cast(json_extract_string(data,'$.racer_number') as int) racer,
  try_cast(json_extract_string(data,'$.entrance_position') as int) course, position
  from read_parquet('{P}/results_*.parquet', union_by_name=true) where hd between '20230101' and '20261113'""")
c.sql(f"create table k as select hd,jcd,rno,kimarite from read_parquet('{P}/kimarite_*.parquet')")
c.sql("""create table h as select r.racer, r.course, strptime(r.hd,'%Y%m%d')::date d,
  (r.position=1)::int win, (r.position=1 and k.kimarite='まくり')::int mk, (r.position=1 and k.kimarite='差し')::int ss,
  (r.course=1 and k.kimarite='まくり')::int mkr, (r.course=1 and k.kimarite='差し')::int ssr
  from r join k using(hd,jcd,rno) where racer is not null and course between 1 and 6""")
c.sql("create table tgt as select hd,jcd,rno,lane,racer, strptime(hd,'%Y%m%d')::date d from r where hd>='20240101'")
c.sql("""create table st as select t.hd,t.jcd,t.rno,t.lane, count(h.racer) n,
  sum(h.win) win, sum(h.mk) mk, sum(h.ss) ss, sum(h.mkr) mkr, sum(h.ssr) ssr
  from tgt t left join h on h.racer=t.racer and h.course=t.lane and h.d < t.d and h.d >= t.d - interval 365 day group by all""")
print("st done", file=sys.stderr)
c.sql(f"""create table e as select hd,jcd,rno,lane, json_extract_string(data,'$.grade') g,
  try_cast(json_extract_string(data,'$.national_win_rate') as double) wr,
  try_cast(json_extract_string(data,'$.motor_2ren_rate') as double) m2
  from read_parquet('{P}/entries_*.parquet', union_by_name=true) where hd between '20240101' and '20261113'""")
c.sql(f"""create table o as select hd,jcd,rno,lane,
  rank() over (partition by hd,jcd,rno order by lap) rl, rank() over (partition by hd,jcd,rno order by mawari) rm, rank() over (partition by hd,jcd,rno order by chokusen) rc,
  count(lap) over (partition by hd,jcd,rno) nl, count(mawari) over (partition by hd,jcd,rno) nm, count(chokusen) over (partition by hd,jcd,rno) nc
  from read_parquet('{P}/oriten_*.parquet', union_by_name=true) where hd between '20250601' and '20261113'""")
c.sql(f"create table pay as select hd,jcd,rno,ticket_type tt,combination cb,payout from read_parquet('{P}/payouts_*.parquet',union_by_name=true) where hd between '20240101' and '20261113' and ticket_type in ('sanrensho','nirensho')")
races = c.sql("select hd,jcd,rno, first(cb) filter (where tt='sanrensho') w3, sum(payout) filter (where tt='sanrensho') p3, first(cb) filter (where tt='nirensho') w2, sum(payout) filter (where tt='nirensho') p2 from pay group by all having w3 is not null").df()
races = races.sort_values(["hd", "jcd", "rno"]).reset_index(drop=True); races["i"] = np.arange(len(races))
N = len(races); print("races", N, file=sys.stderr)
lane_df = c.sql("""select st.*, e.g, e.wr, e.m2, o.rl, o.rm, o.rc, o.nl, o.nm, o.nc from st left join e using(hd,jcd,rno,lane) left join o using(hd,jcd,rno,lane)""").df()
lane_df = lane_df.merge(races[["hd", "jcd", "rno", "i"]], on=["hd", "jcd", "rno"])
lane_df = lane_df[lane_df.lane.between(1, 6)]
ym = races.hd.str[:6].values
# 6艇の配列
def arr(col, fill=np.nan):
    a = np.full((N, 7), fill, dtype=float)
    a[lane_df.i.values, lane_df.lane.values.astype(int)] = lane_df[col].astype(float).values
    return a
n = arr("n", 0); win = arr("win", 0); mk = arr("mk", 0); ss = arr("ss", 0); mkr = arr("mkr", 0); ssr = arr("ssr", 0)
wr = arr("wr"); m2 = arr("m2"); rl = arr("rl"); rm = arr("rm"); rc = arr("rc"); nl = arr("nl", 0)
G = np.full((N, 7), -1); gm = {"A1": 0, "A2": 1, "B1": 2, "B2": 2}
G[lane_df.i.values, lane_df.lane.values.astype(int)] = lane_df.g.map(gm).fillna(-1).astype(int).values
def rank_bins(x):  # レース内順位 1-2/3-4/5-6（大きいほど上位）
    xx = np.where(np.isnan(x[:, 1:]), -1e9, x[:, 1:]); rk = (-xx).argsort(1).argsort(1) + 1
    b = np.where(rk <= 2, 0, np.where(rk <= 4, 1, 2)); b[np.isnan(x[:, 1:])] = -1
    out = np.full((N, 7), -1); out[:, 1:] = b; return out
WRB = rank_bins(wr); M2B = rank_bins(m2)
disc_pre = ym <= "202412"
def tert(rate, ok, lane):
    v = rate[:, lane]; good = ok[:, lane] & ~np.isnan(v)
    q1, q2 = np.quantile(v[good & disc_pre], [1/3, 2/3]) if (good & disc_pre).sum() > 100 else (np.nan, np.nan)
    b = np.where(v <= q1, 0, np.where(v <= q2, 1, 2)); b[~good] = -1; return b
ok = n >= 10
with np.errstate(divide="ignore", invalid="ignore"):
    ATK = np.full((N, 7), -1); SAS = np.full((N, 7), -1)
    ATK[:, 1] = tert(win / n, ok, 1)
    for L in range(2, 7): ATK[:, L] = tert(mk / n, ok, L); SAS[:, L] = tert(ss / n, ok, L)
    MKR = tert(mkr / n, ok, 1); SSR = tert(ssr / n, ok, 1)
def ori_bins(rk):
    b = np.where(rk == 1, 0, np.where(rk <= 3, 1, 2)).astype(int); b[np.isnan(rk) | (nl < 6)] = -1; return b
LAP = ori_bins(rl); MAW = ori_bins(rm); CHO = ori_bins(rc)
sp = races.w3.str.split("-", expand=True); A3, B3 = sp[0].astype(int).values, sp[1].astype(int).values
s2 = races.w2.fillna("0-0").str.split("-", expand=True); A2, B2 = s2[0].astype(int).values, s2[1].astype(int).values
p3 = races.p3.fillna(0).values; p2 = races.p2.fillna(0).values
PER = {"pre": (ym <= "202412", (ym >= "202501") & (ym <= "202611")), "ori": ((ym >= "202506") & (ym <= "202512"), (ym >= "202601") & (ym <= "202611"))}
last = (ym >= "202512") & (ym <= "202611")
def feats(a, b, with_ori, perm=None):
    f = {"a級": G[:, a], "a勝率": WRB[:, a], "aモーター": M2B[:, a], "a攻め": ATK[:, a], "a差し": SAS[:, a],
         "b級": G[:, b], "b勝率": WRB[:, b], "bモーター": M2B[:, b], "b攻め": ATK[:, b], "b差し": SAS[:, b],
         "①まくられ": MKR, "①差され": SSR}
    if with_ori: f.update({"a一周": LAP[:, a], "aまわり": MAW[:, a], "a直線": CHO[:, a], "b一周": LAP[:, b], "bまわり": MAW[:, b], "b直線": CHO[:, b]})
    if a == 1: f.pop("a差し")
    if perm is not None: f = {k: v[perm] for k, v in f.items()}
    return f
def hunt(with_ori, perm=None):
    dmask, vmask = PER["ori" if with_ori else "pre"]
    res = []
    for a, b in itertools.permutations(range(1, 7), 2):
        pay2 = np.where((A2 == a) & (B2 == b), p2, 0.0); pay3 = np.where((A3 == a) & (B3 == b), p3, 0.0)
        f = feats(a, b, with_ori, perm); keys = list(f)
        conds = [(k,) for k in keys] + list(itertools.combinations(keys, 2))
        for cd in conds:
            if len(cd) == 1: code = f[cd[0]].astype(int); valid = code >= 0; ncell = 3
            else: x, y = f[cd[0]], f[cd[1]]; valid = (x >= 0) & (y >= 0); code = (x * 3 + y).astype(int); ncell = 9
            code = np.where(valid, code, ncell)
            for pm_name, pm in (("d", dmask), ("v", vmask), ("l", last)):
                pass
            cnt = {nm: np.bincount(code[pm], minlength=ncell + 1)[:ncell] for nm, pm in (("d", dmask), ("v", vmask), ("l", last))}
            for bn, pay, kk in (("2連単", pay2, 1), ("3連単-全", pay3, 4)):
                sm = {nm: np.bincount(code[pm], weights=pay[pm], minlength=ncell + 1)[:ncell] for nm, pm in (("d", dmask), ("v", vmask), ("l", last))}
                for cell in range(ncell):
                    nd, nv = cnt["d"][cell], cnt["v"][cell]
                    if nd < 50 or nv < 50: continue
                    rd = sm["d"][cell] / (nd * kk * 100); rv = sm["v"][cell] / (nv * kk * 100)
                    nl_, rl_ = cnt["l"][cell], (sm["l"][cell] / (cnt["l"][cell] * kk * 100) if cnt["l"][cell] else 0)
                    res.append((with_ori, a, b, cd, cell, bn, nd, rd, nv, rv, nl_, rl_))
    return res
out = {}
for wo in (False, True):
    real = hunt(wo); rng = np.random.default_rng(7); shuf = hunt(wo, rng.permutation(N))
    tot = 30 * (len(feats(2, 3, wo)) * 3 + len(list(itertools.combinations(feats(2, 3, wo), 2))) * 9) * 2
    for nm, rs in (("本物", real), ("シャッフル", shuf)):
        d = [x for x in rs if x[7] > 1]; bth = [x for x in d if x[9] > 1]; bl = [x for x in bth if x[10] >= 30 and x[11] > 1]
        print(f"{'展示込み' if wo else '前夜だけ'} {nm}: 約{tot}通り中、50R以上そろったもの {len(rs)} / 探す通過 {len(d)} / 両方通過 {len(bth)} / 直近12も1.0超え {len(bl)}")
    out[wo] = (real, shuf)
pickle.dump(out, open(f"{SC}/fresh.pkl", "wb"))
