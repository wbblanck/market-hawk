"""Situations test (Will, 2026-12-22): every model in every one- and two-way situation, found on early seasons, checked on later ones, against a luck null; plus a model that learns when to trust a pick. No 2025."""
import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1] / "tweaks"))
from eval_ideas import *
import itertools
raw=pd.read_csv(ROOT/"data/raw/nflverse_games.csv",low_memory=False).set_index("game_id").reindex(d.game_id).reset_index()
hr=pd.to_numeric(raw.gametime.str[:2],errors="coerce")
S={}
def bins(n,x,ed,lab):
    for a,b,l in zip(ed[:-1],ed[1:],lab): S[f"{l}"]=((x>=a)&(x<b)).to_numpy()
w=d.week; bins("wk",w,[1,5,10,15,19,30],["weeks 1-4","weeks 5-9","weeks 10-14","weeks 15-18","playoffs"])
S["Thursday"]=(raw.weekday=="Thursday").to_numpy(); S["Monday"]=(raw.weekday=="Monday").to_numpy(); S["night game"]=(hr>=19).to_numpy(); S["Sunday afternoon"]=((raw.weekday=="Sunday")&(hr<19)).to_numpy()
S["division"]=(d.div_game==1).to_numpy(); S["non-division"]=(d.div_game==0).to_numpy(); S["indoors"]=(d.wx_outdoor==0).to_numpy(); S["outdoors"]=(d.wx_outdoor==1).to_numpy()
S["wind 12+"]=(d.wx_wind>=12).to_numpy(); S["cold"]=(d.wx_cold>0).to_numpy()
S["rest edge"]=(d.rest_diff.abs()>=3).to_numpy(); S["off a bye"]=((d.home_rest>=13)|(d.away_rest>=13)).to_numpy()
al=d.spread_line.abs(); bins("s",al,[0,3,3.5,7,10,30],["line under 3","line exactly 3","line 3.5-6.5","line 7-9.5","line 10+"])
bins("t",d.total_line,[0,41.5,45,48.5,90],["total under 41.5","total 41.5-44.5","total 45-48","total 48.5+"])
S["QB out"]=((d.home_qb_out>0)|(d.away_qb_out>0)).to_numpy(); S["home favored"]=(d.spread_line>0).to_numpy(); S["road favored"]=(d.spread_line<0).to_numpy()
for k_,c in(("strong offenses",(d.home_off_epa_ewm+d.away_off_epa_ewm)),("QB quality",d.home_qb_epa+d.away_qb_epa)):
    q=c.groupby(d.season).rank(pct=True); S["high "+k_]=(q>.67).to_numpy(); S["low "+k_]=(q<.33).to_numpy()
seas=d.season.to_numpy()
def run(kind,models,A,B,C,mn=60):
    t,ln=("margin","spread_line") if kind=="spread" else ("total","total_line")
    res=np.sign((d[t]-d[ln]).fillna(0).to_numpy()); gm=[];nm=[];rr=[]
    per={"A":A,"B":B,"C":C}; out=[]; segm=[];names=[]
    for m in models:
        p=get(m,"base",t); e=(p-d[ln]).to_numpy(); sd=np.sign(np.nan_to_num(e))
        T=dict(S); a=np.abs(np.nan_to_num(e)); T["disagree <1"]=a<1; T["disagree 1-3"]=(a>=1)&(a<3); T["disagree 3-5"]=(a>=3)&(a<5); T["disagree 5+"]=a>=5
        if kind=="spread": T["picks home"]=sd>0; T["picks road"]=sd<0; T["picks favorite"]=sd==np.sign(d.spread_line.to_numpy()); T["picks underdog"]=sd==-np.sign(d.spread_line.to_numpy())
        else: T["picks over"]=sd>0; T["picks under"]=sd<0
        ks=list(T); X=[T[k] for k in ks]; N=[(k,) for k in ks]
        for i,j in itertools.combinations(range(len(ks)),2): X.append(T[ks[i]]&T[ks[j]]); N.append((ks[i],ks[j]))
        X=np.array(X,dtype=np.float32)*(np.abs(sd)*np.abs(res)); segm.append((X,sd)); names+= [(m,)+n for n in N]
    def score(rs,mask):
        W=[];Q=[]
        for X,sd in segm: y=((rs*sd)>0).astype(np.float32)*mask; W.append(X@y); Q.append(X@mask.astype(np.float32))
        return np.concatenate(W),np.concatenate(Q)
    ma,mb,mc=[np.isin(seas,x) for x in(A,B,C)]
    wa,na=score(res,ma); wb,nb=score(res,mb); wc,nc=score(res,mc)
    z=lambda w,n:(w-n*.5)/np.sqrt(np.maximum(n,1)*.25); ok=na>=mn; za=np.where(ok,z(wa,na),-9)
    rng=np.random.default_rng(0); nul=[];mx=[]
    for _ in range(200):
        rs=res*rng.choice([-1,1],len(res)); w_,n_=score(rs,ma); zz=np.where(ok,z(w_,n_),-9); nul.append((zz>2.33).sum()); mx.append(zz.max())
    print(f"\n== {kind} {models}: {ok.sum()} model-situations; strong in discovery (z>2.33): {(za>2.33).sum()} vs luck median {np.median(nul):.0f} [95th {np.quantile(nul,.95):.0f}]; best z {za.max():.2f} vs luck best median {np.median(mx):.2f}")
    top=np.argsort(-za)[:30]; f=lambda w,n:f"{int(w)}-{int(n-w)} {100*w/max(n,1):.1f}%"
    print("top 30 pooled: discovery",f(wa[top].sum(),na[top].sum())," next",f(wb[top].sum(),nb[top].sum())," last",f(wc[top].sum(),nc[top].sum()))
    for i in top[:8]: print("  ",names[i],f(wa[i],na[i]),"|",f(wb[i],nb[i]),"|",f(wc[i],nc[i]))
    h=ok&(nb>=40)&(nc>=15)&(wa/np.maximum(na,1)>.5238)&(wb/np.maximum(nb,1)>.5238)&(wc/np.maximum(nc,1)>.5238)
    ex=[]
    for _ in range(100):
        rs=res*rng.choice([-1,1],len(res)); a_=score(rs,ma);b_=score(rs,mb);c_=score(rs,mc); ex.append((ok&(nb>=40)&(nc>=15)&(a_[0]/np.maximum(na,1)>.5238)&(b_[0]/np.maximum(nb,1)>.5238)&(c_[0]/np.maximum(nc,1)>.5238)).sum())
    print("above 52.4% in all three periods:",h.sum(),"luck median",np.median(ex),"95th",np.quantile(ex,.95))
    tot=(wa+wb+wc)/(na+nb+nc+1e-9); ii=[i for i in np.argsort(-z(wa+wb+wc,na+nb+nc)) if h[i]][:8]
    for i in ii: print("   all3",names[i],f(wa[i],na[i]),"|",f(wb[i],nb[i]),"|",f(wc[i],nc[i]))
for k in("spread","total"):
    run(k,["ridge","xgb","lgbm","tft"],range(2015,2021),range(2021,2025),[2026]); run(k,["tabpfn"],[2021,2022],[2023,2024],[2026],mn=40)
# meta model: learn when to trust
from sklearn.ensemble import HistGradientBoostingClassifier as H
from sklearn.linear_model import LogisticRegression as LR
from sklearn.preprocessing import StandardScaler as SS
Z=pd.DataFrame({k:v.astype(float) for k,v in S.items()})
for k,t,ln in(("spread","margin","spread_line"),("total","total","total_line")):
    for m in("ridge","xgb","tft"):
        p=get(m,"base",t); e=p-d[ln]; X=Z.assign(a=e.abs(),s=np.sign(e),l=d[ln],w=d.week); y=np.sign(d[t]-d[ln])*np.sign(e); 
        o={"logit":[], "trees":[]}
        for T_ in [2019,2020,2021,2022,2023,2024,2026]:
            tr=(d.season>=2015)&(d.season<T_)&(y!=0)&y.notna(); te=(d.season==T_)&(y!=0)&y.notna(); sc=SS().fit(X[tr])
            for n,c,f in(("logit",LR(C=.02,max_iter=500),sc.transform),("trees",H(max_iter=60,learning_rate=.05,max_leaf_nodes=6,min_samples_leaf=60),lambda q:q)):
                c.fit(f(X[tr]),y[tr]>0); o[n].append(pd.DataFrame(dict(p=c.predict_proba(f(X[te]))[:,1],y=(y[te]>0),s=T_)))
        for n in o:
            q=pd.concat(o[n]); q["r"]=q.groupby("s").p.rank(pct=True); hi=q[q.r>.8]; lo=q[q.r<=.2]; print(k,m,n,f"trusted top fifth {hi.y.sum()}-{(~hi.y).sum()} {100*hi.y.mean():.1f}%  bottom fifth {100*lo.y.mean():.1f}%  all {100*q.y.mean():.1f}% | 2026 top: {hi[hi.s==2026].y.sum()}-{(~hi[hi.s==2026].y).sum()}")
