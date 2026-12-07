"""3連単の締切時オッズの「刻み」から、レースの3連単売上を逆算する。
odds_i = 0.75*P/(100*n_i)（n_i はその目の票数＝100円単位）。人気薄の目は票数が小さい整数なので、
u=0.75P/100 を、u/odds_i が全部ほぼ整数になる最小値として探す。"""
import sqlite3, numpy as np, sys
def est(o, top=30):
    o = np.sort(np.array([x for x in o if x and x > 0]))[::-1][:top]
    best=None
    # n_top を1..400で試し、u=o_top*n_top。他の目も整数に近いか
    for nt in range(1, 401):
        u = o[0]*nt; n = u/o
        err = np.abs(n-np.round(n))/np.maximum(np.round(n),1)
        # 刻み 0.1 の丸めで許す誤差: 0.1/o
        tol = 0.15/o*np.round(n) + 1e-9
        if np.all(np.abs(n-np.round(n)) <= np.maximum(tol*1.0, 0.02*np.round(n)) ) and np.all(np.round(n)>=1):
            # 厳しめ: 誤差の平均が小さいもの
            if np.mean(np.abs(n-np.round(n))) < 0.15:
                return u*100/0.75, nt
    return None, None
if __name__ == "__main__":
    c = sqlite3.connect("data/boatrace.db")
    for hd,j,r in [x.split(":") for x in sys.argv[1:]]:
        o=[x[0] for x in c.execute("select odds from odds where hd=? and jcd=? and rno=? and ticket_type='sanrensho'",(hd,j,int(r)))]
        print(hd,j,r, est(o))
