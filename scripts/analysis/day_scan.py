"""1日の全レースを一覧する（運用者の遊び用）。①の1コース成績（直近1年）、市場の①頭、機の総合順位、○-1-○（①2着）の頭別の合成。

  python scripts/analysis/day_scan.py 20261206 07 notes/reads/gamagori-takeshima-2026-12.md
"""
import sys,sqlite3,re,requests
sys.path.insert(0,'scripts'); import scrape_web as sw
D,J=sys.argv[1],sys.argv[2]
c=sqlite3.connect('data/boatrace.db')
s=open(sys.argv[3]).read()
sec=s[s.index('## 1. モーター'):s.index('## 2.')]
rk={int(m[2]):int(m[1]) for m in re.finditer(r'\| (\d+) \| (\d+) \|',sec)}
S=requests.Session()
def cstat(rn,course):
    rows=c.execute("""select r.position from entries e join results r using(hd,jcd,rno,lane) where e.racer_no=? and e.hd between date(substr(?,1,4)||'-'||substr(?,5,2)||'-'||substr(?,7,2),'-1 year') and ? and json_extract(r.data,'$.entrance_position')=?""",(rn,D,D,D,str(int(D)-1),course)).fetchall()
    return rows
for rno in range(1,13):
    E=c.execute("select lane,racer_no,racer_name,motor_no,close_time,race_name from entries where hd=? and jcd=? and rno=? order by lane",(D,J,rno)).fetchall()
    if not E: continue
    rn1=E[0][1]
    p=[x[0] for x in c.execute("""select r.position from entries e join results r using(hd,jcd,rno,lane) where e.racer_no=? and e.hd>=? and e.hd<? and cast(json_extract(r.data,'$.entrance_position') as int)=1""",(rn1,str(int(D)-10000),D))]
    n=len(p); w=sum(1 for x in p if x==1); t2=sum(1 for x in p if x in (1,2))
    odds={k:v for _,k,v,_ in sw.parse_odds3t(sw.fetch('odds3t',D,J,rno,S) or '') if v}
    if not odds: print(rno,'オッズ無し'); continue
    inv=sum(1/v for v in odds.values())
    h1=sum(1/v for k,v in odds.items() if k[0]=='1')/inv
    def syn(ks): ks=[k for k in ks if k in odds]; return 1/sum(1/odds[k] for k in ks) if ks else 0
    x1=[k for k in odds if k[2]=='1' and k[0]!='1']
    b={h:syn([k for k in x1 if k[0]==h]) for h in '23456'}
    mot=' '.join(f"{l}:{rk.get(int(m),'?')}" for l,_,_,m,_,_ in E)
    print(f"{rno}R {E[0][4]} {E[0][5]} | {'/'.join(x[2][:4] for x in E)}")
    print(f"   ①1C(1年) {n}走 1着{w/max(n,1):.0%} 2着内{t2/max(n,1):.0%} | 市場の①頭 {h1:.0%} | 機の総合順位 {mot}")
    print(f"   ○-1-○ 合成: 2頭{b['2']:.1f} 3頭{b['3']:.1f} 4頭{b['4']:.1f} 5頭{b['5']:.1f} 6頭{b['6']:.1f} | 2〜4頭まとめ{syn([k for k in x1 if k[0] in '234']):.1f}  3〜5頭まとめ{syn([k for k in x1 if k[0] in '345']):.1f}")
