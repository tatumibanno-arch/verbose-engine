import sqlite3,json,collections,sys
sys.path.insert(0,'/tmp/claude-0/s/923632824894/scratchpad')
c=sqlite3.connect('/home/user/verbose-engine/data/boatrace.db')
QC={2014:'12',2015:'22',2016:'04',2017:'24',2018:'04',2019:'18',2020:'06',2021:'22',2022:'12',2023:'05',2024:'07',2025:'24'}
def races_ser():
    out=[]
    for y,j in QC.items():
        mem=set(r[0] for r in c.execute(f"select racer_no from entries where jcd=? and hd between '{y}1225' and '{y}1231' and race_name like '%トライアル%'",(j,)))
        for hd,rno in c.execute(f"select distinct hd,rno from entries where jcd=? and hd between '{y}1225' and '{y}1231'",(j,)).fetchall():
            rs=set(r[0] for r in c.execute("select racer_no from entries where hd=? and jcd=? and rno=?",(hd,j,rno)))
            if not rs<=mem: out.append((hd,j,rno))
    return out
def analyze(races,label):
    mrank=collections.Counter(); wrank=collections.Counter(); n=0
    one=collections.defaultdict(lambda:[0,0])  # key -> [races, wins]
    rn=collections.Counter()
    for hd,j,rno in races:
        e=[(l,json.loads(d).get('motor_2ren_rate'),json.loads(d).get('national_win_rate'),g,rn_) for l,g,rn_,d in c.execute("select lane,grade,race_name,data from entries where hd=? and jcd=? and rno=? order by lane",(hd,j,rno))]
        res={l:p for l,p in c.execute("select lane,position from results where hd=? and jcd=? and rno=?",(hd,j,rno))}
        win=[l for l,p in res.items() if p is not None and int(p)==1]
        if len(e)!=6 or not win: continue
        win=win[0]; n+=1; rn[e[0][4]]+=1
        def rank(idx,lane):
            vals=sorted([(x[idx] or 0) for x in e],reverse=True); v=[x for x in e if x[0]==lane][0][idx] or 0
            return vals.index(v)+1
        mrank[rank(1,win)]+=1; wrank[rank(2,win)]+=1
        l1=[x for x in e if x[0]==1][0]
        r1m=rank(1,1); r1w=rank(2,1)
        k='①モーター上位2' if r1m<=2 else ('①モーター下位2' if r1m>=5 else '①モーター中')
        one[k][0]+=1; one[k][1]+= win==1
        k='①勝率1位' if r1w==1 else ('①勝率4位以下' if r1w>=4 else '①勝率2-3位')
        one[k][0]+=1; one[k][1]+= win==1
        k='①'+str(l1[3]); one[k][0]+=1; one[k][1]+= win==1
    print(label,n,'R')
    print('  勝者のモーター2連率の順位(6艇中):',{k:f"{v/n:.0%}" for k,v in sorted(mrank.items())})
    print('  勝者の全国勝率の順位:',{k:f"{v/n:.0%}" for k,v in sorted(wrank.items())})
    for k,(a,b) in sorted(one.items()): print(f"  {k}: {a}R ①1着 {b/a:.0%}")
    print('  番組:',rn.most_common(8))
analyze(races_ser(),"QCシリーズ(12回)")
r=c.execute("select distinct hd,jcd,rno from entries where jcd='12' and hd between '20231224' and '20261223'").fetchall()
analyze(r,"住之江 直近3年")
