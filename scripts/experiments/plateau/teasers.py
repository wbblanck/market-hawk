"""Six-point teaser legs through 3 and 7 on nflverse closing lines (favorites -7.5 to -8.5, underdogs +1.5 to +2.5). Run from the repo root. No 2025."""
import pandas as pd,numpy as np
g=pd.read_csv("data/raw/nflverse_games.csv",low_memory=False); g=g[(g.season!=2025)&g.home_score.notna()&g.spread_line.notna()&(g.season>=2003)].copy()
g["m"]=g.home_score-g.away_score; 
a=pd.concat([pd.DataFrame(dict(s=g.season,line=-g.spread_line,mar=g.m,tot=g.total_line,gt=g.game_type)),pd.DataFrame(dict(s=g.season,line=g.spread_line,mar=-g.m,tot=g.total_line,gt=g.game_type))])  # line = side's handicap
P={"2003-14":a.s<=2014,"2015-20":a.s.between(2015,2020),"2021-24":a.s.between(2021,2024),"2026":a.s==2026,"2015-26":a.s>=2015}
def leg(mask,t=6):
    o=[]
    for n,p in P.items():
        z=(a.mar+a.line+t)[mask&p]; w,l=(z>0).sum(),(z<0).sum(); o.append(f"{n}: {w}-{l} {100*w/max(w+l,1):.1f}%")
    return " | ".join(o)
fav=a.line.between(-8.5,-7.5); dog=a.line.between(1.5,2.5)
print("wong fav",leg(fav)); print("wong dog",leg(dog)); print("wong all",leg(fav|dog)); print("wong tot<=49",leg((fav|dog)&(a.tot<=49))); print("every side",leg(a.line.notna()))
print("other sides",leg(~(fav|dog)))
for n,x in(("over",1),("under",-1)):
    z=(g.home_score+g.away_score-g.total_line)*x+6; print("tease total",n,{k:(int((z[q]>0).sum()),int((z[q]<0).sum()),round(100*(z[q]>0).sum()/((z[q]!=0).sum()),1)) for k,q in(("2015-24",g.season.between(2015,2024)),("2026",g.season==2026))})
be=lambda pay:(1/(1+pay))**.5
print("break-even per leg two-team 6pt: -110",be(100/110),"-120",be(100/120),"-130",be(100/130),"-135",be(100/135))
# volatility: is miss size predictable?
g["e"]=(g.m-g.spread_line).abs(); g["et"]=(g.home_score+g.away_score-g.total_line).abs(); g["absl"]=g.spread_line.abs()
from numpy.linalg import lstsq
for y in("e","et"):
    r=[]
    for S in list(range(2015,2025))+[2026]:
        tr,te=g[(g.season<S)],g[g.season==S]; X=lambda q:np.c_[np.ones(len(q)),q.total_line,q.absl]
        b=lstsq(X(tr),tr[y],rcond=None)[0]; r.append(pd.DataFrame(dict(p=X(te)@b,y=te[y],s=S)))
    r=pd.concat(r); r["q"]=pd.qcut(r.p,4,labels=False); print(y,"oos corr",round(r.p.corr(r.y),3)); print(r.groupby("q").agg(p=("p","mean"),y=("y","mean"),n=("y","size")).round(2).T.to_string())
# season by season, intervals and returns
g=pd.read_csv("data/raw/nflverse_games.csv",low_memory=False); g=g[(g.season!=2025)&(g.season>=2003)&g.home_score.notna()&g.spread_line.notna()]; m=g.home_score-g.away_score
a=pd.concat([pd.DataFrame(dict(s=g.season,line=-g.spread_line,mar=m,g=g.game_id)),pd.DataFrame(dict(s=g.season,line=g.spread_line,mar=-m,g=g.game_id))]); x=a[a.line.between(-8.5,-7.5)|a.line.between(1.5,2.5)].copy(); x["z"]=x.mar+x.line+6; x=x[x.z!=0]; x["w"]=x.z>0
t=x.groupby("s").w.agg(["sum","size"]); t["pct"]=(100*t["sum"]/t["size"]).round(1); print(t.T.to_string())
for n,y in(("2003-26",x),("2015-26",x[x.s>=2015]),("dog 2015-26",x[(x.s>=2015)&(x.line>0)]),("dog 2003-26",x[x.line>0]),("fav 2003-26",x[x.line<0])):
    p=y.w.mean();se=(p*(1-p)/len(y))**.5; print(n,int(y.w.sum()),len(y)-int(y.w.sum()),f"{100*p:.1f}% [{100*(p-1.96*se):.1f},{100*(p+1.96*se):.1f}]  two-team return -120 {100*(p*p*(1+100/120)-1):+.1f}% -130 {100*(p*p*(1+100/130)-1):+.1f}% -140 {100*(p*p*(1+100/140)-1):+.1f}%")
