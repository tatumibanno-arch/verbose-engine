import sqlite3,json,statistics as st,collections
c=sqlite3.connect('/home/user/verbose-engine/data/boatrace.db')
QC={2014:'12',2015:'22',2016:'04',2017:'24',2018:'04',2019:'18',2020:'06',2021:'22',2022:'12',2023:'05',2024:'07',2025:'24'}
def race_info(hd,jcd,rno):
    res=c.execute("select lane,position,data from results where hd=? and jcd=? and rno=?",(hd,jcd,rno)).fetchall()
    pos={};course={}
    for l,p,d in res:
        d=json.loads(d); course[l]=d.get('entrance_position')
        if p is not None: pos[int(p)]=l
    pay=c.execute("select combination,payout from payouts where hd=? and jcd=? and rno=? and ticket_type='sanrensho'",(hd,jcd,rno)).fetchone()
    return pos,course,pay
def summarize(races,label):
    n=w1=in2=o1o=man=0;pays=[];headc=collections.Counter();w1lane=0
    for hd,jcd,rno in races:
        pos,course,pay=race_info(hd,jcd,rno)
        if 1 not in pos: continue
        n+=1
        win=pos[1]; headc[course.get(win)]+=1
        if win==1: w1lane+=1
        if course.get(win)==1: w1+=1
        if win==1 or pos.get(2)==1: in2+=1
        if win!=1 and pos.get(2)==1: o1o+=1
        if pay: pays.append(pay[1]); man+= pay[1]>=10000
    if not n: print(label,'0');return
    print(f"{label}: {n}R 1コース1着 {w1/n:.0%}  ①1着 {w1lane/n:.0%} ①2着内 {in2/n:.0%} ○-1-○ {o1o}({o1o/max(1,n-w1lane):.0%} of ①負け) 万舟 {man/n:.0%} 中央値 {st.median(pays):,.0f} 平均 {st.mean(pays):,.0f}  頭コース {dict(sorted(headc.items(),key=lambda x:(x[0] is None,x[0])))}")
allqc=[];allser=[];allfinal=[]
for y,j in QC.items():
    days=[f"{y}12{d:02d}" for d in range(25,32)]
    tri=c.execute(f"select distinct hd,rno from entries where jcd=? and hd between '{y}1225' and '{y}1231' and race_name like '%トライアル%'",(j,)).fetchall()
    members=set(r[0] for r in c.execute(f"select racer_no from entries where jcd=? and hd between '{y}1225' and '{y}1231' and race_name like '%トライアル%'",(j,)))
    allr=c.execute(f"select distinct hd,rno from entries where jcd=? and hd between '{y}1225' and '{y}1231'",(j,)).fetchall()
    qc=[];ser=[]
    for hd,rno in allr:
        rs=set(r[0] for r in c.execute("select racer_no from entries where hd=? and jcd=? and rno=?",(hd,j,rno)))
        (qc if rs and rs<=members else ser).append((hd,j,rno))
    fin=[x for x in qc if x[0]==f"{y}1231"]
    allqc+=qc;allser+=ser;allfinal+=fin
    summarize(qc,f"{y} jcd{j} QC"); 
    for f in fin:
        pos,course,pay=race_info(*f); nm=c.execute("select racer_name from entries where hd=? and jcd=? and rno=? and lane=?",(f[0],j,f[2],pos.get(1))).fetchone()
        print("   優勝戦",f[2],"R",pay, "優勝", pos.get(1),"枠",nm)
print()
summarize(allqc,"QC全体(トライアル+優勝戦)")
summarize(allser,"QCシリーズ全体")
summarize(allfinal,"QC優勝戦")
# 住之江
r=c.execute("select distinct hd,jcd,rno from entries where jcd='12' and hd between '20231224' and '20261223'").fetchall()
summarize(r,"住之江 直近3年")
r=c.execute("select distinct hd,jcd,rno from entries where jcd='12' and hd between '20231224' and '20261223' and cast(substr(hd,5,2) as int) in (12,1,2)").fetchall()
summarize(r,"住之江 直近3年の冬(12-2月)")
for y,j in [(2014,'12'),(2022,'12')]:
    pass
# 住之江 女子戦: 全員女子= ladies meets; use races where race_name like レディース? approximate by meet title not available; skip
# 住之江 A1多め
r2=[]
for hd,j,rno in r:
    g=[x[0] for x in c.execute("select grade from entries where hd=? and jcd=? and rno=?",(hd,j,rno))]
    if sum(1 for x in g if x=='A1')>=5: r2.append((hd,j,rno))
summarize(r2,"住之江 冬・A1が5人以上")
print('---2着コース')
def sec(races,label):
    cc=collections.Counter();n=0
    for r in races:
        pos,course,pay=race_info(*r)
        if 2 in pos: cc[course.get(pos[2])]+=1;n+=1
    print(label,{k:f"{v/n:.0%}" for k,v in sorted(cc.items(),key=lambda x:(x[0] is None,x[0]))})
sec(allqc,"QC"); sec(r2,"住之江冬A1多")
for y in (2014,2022):
    s=[x for x in allser if x[0].startswith(str(y)) and x[1]=='12']; q=[x for x in allqc if x[0].startswith(str(y)) and x[1]=='12']
    summarize(s,f"{y}住之江 QCシリーズ")
