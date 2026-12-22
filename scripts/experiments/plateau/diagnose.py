"""Why the models plateau: overlap between models, what the disagreement with the line is worth, value of a better number (exploratory, no 2025)."""
import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1] / "tweaks"))
from eval_ideas import *
import math
L=d.season.between(2015,2024)|(d.season==2026); wk=g
rng=np.random.default_rng(0)
def slope(x,y,gr):
    ok=x.notna()&y.notna(); x,y,gr=x[ok],y[ok],gr[ok]
    s=pd.DataFrame(dict(a=(x-x.mean())*(y-y.mean()),b=(x-x.mean())**2,g=gr)).groupby("g")[["a","b"]].sum().to_numpy()
    i=rng.integers(0,len(s),(2000,len(s))); b=s[i].sum(1); b=b[:,0]/b[:,1]; return s[:,0].sum()/s[:,1].sum(),*np.quantile(b,[.025,.975]),len(x)
for t,ln,k in(("margin","spread_line","spread"),("total","total_line","total")):
    y=d[t]; line=d[ln]; print("\n==",k)
    P={m:get(m,"base",t) for m in NAMES}; P["all five"]=get("all five","base",t)
    M=L&line.notna()
    v=y[M].var(); print("SD outcome %.2f, SD around line %.2f, line explains %.1f%%"%(y[M].std(),(y-line)[M].std(),100*(1-((y-line)[M]**2).mean()/v)))
    for m,p in P.items():
        ok=M&p.notna(); 
        if ok.sum()<500: continue
        s=slope((p-line)[ok],(y-line)[ok],wk[ok])
        print(f"{m:9s} n={ok.sum()} explains {100*(1-((y-p)[ok]**2).mean()/y[ok].var()):.1f}% (line {100*(1-((y-line)[ok]**2).mean()/y[ok].var()):.1f}%) SD disagreement {(p-line)[ok].std():.2f}  slope {s[0]:+.3f} [{s[1]:+.3f},{s[2]:+.3f}]")
    D=pd.DataFrame({m:(p-line) for m,p in P.items() if m!="all five"}); q=D[M&(d.season>=2021)].dropna(); print("corr of disagreements\n",q.corr().round(2).to_string()); ev=np.linalg.eigvalsh(q.corr()); print("effective number of opinions %.1f"%(ev.sum()**2/(ev**2).sum()))
    # value of a better number
    p=P["ridge"]
    for nm,p in(("ridge",P["ridge"]),("all five",P["all five"]),("coin(home)",line+1)):
        ok=M&p.notna(); side=np.sign(p-line)[ok]; r=((y-line)[ok]*side)
        out=[]
        for h in(0,.5,1,1.5,2):
            z=r+h; w,l=(z>0).sum(),(z<0).sum(); out.append(f"+{h}: {100*w/(w+l):.1f}%")
        print(nm,ok.sum(),out)
    # persistence of ridge-line disagreement by team
    e=(line-P["ridge"])[M]; f=d[M]
    if t=="margin":
        a=pd.concat([pd.DataFrame(dict(team=f.home_team,season=f.season,week=f.week,x=e)),pd.DataFrame(dict(team=f.away_team,season=f.season,week=f.week,x=-e))])
    else: a=pd.concat([pd.DataFrame(dict(team=f[c],season=f.season,week=f.week,x=e)) for c in("home_team","away_team")])
    a=a.sort_values(["team","season","week"]); a["x"]-=a.groupby(["season","week"]).x.transform("mean"); a["lag"]=a.groupby(["team","season"]).x.shift(); print("line-minus-ridge week-to-week corr per team %.2f"%a[["x","lag"]].corr().iloc[0,1])
def need(p,q=.5238):
    # games so that one-sided 95% test beats break-even with 80% power
    return ((1.645*math.sqrt(q*(1-q))+.8416*math.sqrt(p*(1-p)))/(p-q))**2
print({p:round(need(p)) for p in(.53,.54,.55,.56,.58)})
