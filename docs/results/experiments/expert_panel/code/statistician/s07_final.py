# final checks: chosen-early/tested-late totals rules, residual-vs-line ridge for both markets, per-season, bootstrap, ROI
from lib import *
from s05_totals import walk
g=load();L=g.total_line;m=g.season>=2019;wk=g.season*100+g.week
inc=g.wx_dd__t-g.d1_dd__t;x=g.d1_dd__t-L;y=g.total-L;base=wl(g.wx_dd__t,g,'t')
own=g.game_id.map(walk(14,2006)[0])
def show(n,p,k='t',b=base):
    o=wl(p,g,k);d=(o!=b)&~np.isnan(o)&~np.isnan(b);X=blocks(o,g);print(f'{n:36s}',X['15-18'],X['19-21'],X['22-24'],X['19-24'],f'changed {d.sum()} won {int((o[d]==1).sum())}',{s:rec(o[g.season==s]).split(' ')[0] for s in range(2019,2025)});return o
show('DD+wx',g.wx_dd__t)
P=pd.Series(np.nan,index=g.index)
for s in range(2020,2025):
    q=(g.season>=2019)&(g.season<s);b,_=ols(np.column_stack([x[q],inc[q]]),y[q].clip(-14,14).values,wk[q].values);t=g.season==s;P[t]=L[t]+b[0]+b[1]*x[t]+b[2]*inc[t];print(s,b.round(2))
show('refit each yr a+b*x+c*inc (2020+)',P);show(' DD on 2020+',g.wx_dd__t.where(g.season>=2020))
b,_=ols(np.column_stack([x[g.season.between(2019,2021)],inc[g.season.between(2019,2021)]]),y[g.season.between(2019,2021)].values,wk[g.season.between(2019,2021)].values);print('2019-21 fit',b.round(2),'ratio',b[2]/b[1])
A=show('K=12 (from 2019-21 fit)',g.d1_dd__t+12*inc);A3=show('K=3',g.d1_dd__t+3*inc)
O=show('own weather model',L+own);H=show('own + inc average',L+(own+inc)/2)
q=(own.abs()>=0);print('own/inc same side',(np.sign(own)==np.sign(inc))[m].mean().round(2),'when same',rec(A[m&(np.sign(own)==np.sign(inc))]))
th=1.0;T=show('DD, under if own<=-1',g.wx_dd__t.where(~(own<=-th),L-1))
k=m&(own<=-th);print('  those games',rec(T[k]),'DD same',rec(base[k]),'19-21',rec(T[k&(g.season<=2021)]),'22-24',rec(T[k&(g.season>2021)]))
for n,o in [('K12',A),('K3',A3),('own',O),('own+inc',H),('DD<=-1',T)]:
    # week-clustered bootstrap of paired gain in win pct
    df=pd.DataFrame({'d':o-base,'w':wk})[m].dropna().groupby('w').d.agg(['sum','size']).values;r=np.random.default_rng(0);z=np.array([(lambda j:df[j,0].sum()/df[j,1].sum())(r.integers(0,len(df),len(df))) for _ in range(4000)])*100
    dec=lambda a:np.where(a<0,1+100/-a,1+a/100)
    pu=np.where(np.asarray({'K12':g.d1_dd__t+12*inc-L,'K3':g.d1_dd__t+3*inc-L,'own':own,'own+inc':own+inc,'DD<=-1':(g.wx_dd__t-L).where(~(own<=-1),-1)}[n])>0,dec(g.over_odds),dec(g.under_odds))
    roi=np.nanmean(np.where(o==1,pu-1,np.where(o==0,-1,np.nan))[m])
    print(n,'gain pts',z.mean().round(2),'95%',np.quantile(z,[.025,.975]).round(2),'P(gain>0)',(z>0).mean().round(3),'ROI at listed odds',roi.round(3))
# residual-vs-line ridge, trained 2006+ walk-forward, no knowledge of result
f=pd.read_parquet(S+'features.parquet');f=f[f.game_type=='REG'].copy()
D=lambda a:f['home_'+a]-f['away_'+a]
Z={'m':pd.DataFrame({a:D(a) for a in ['elo','pf_l8','pa_l8','off_epa_ewm','def_epa_ewm','off_pass_epa_ewm','def_pass_epa_ewm','qb_epa','qb_out','rest']}).assign(line=f.past_spread_line,kal=f.kalman-f.past_spread_line,neutral=f.neutral,div=f.div_game),
   't':pd.DataFrame({a:f['home_'+a]+f['away_'+a] for a in ['pf_l8','pa_l8','off_epa_ewm','def_epa_ewm','off_pass_epa_ewm','def_pass_epa_ewm','qb_epa','qb_out']}).assign(line=f.past_total_line,lvl=f.league_total_l256-f.past_total_line,dome=f.is_dome,week=f.week)}
for k,Y,bb in [('m',f.y_margin-f.past_spread_line,wl(g.d1_dd__m,g,'m')),('t',f.y_total-f.past_total_line,wl(g.d1_dd__t,g,'t'))]:
    for al in [100,1000,5000]:
        out=pd.Series(np.nan,index=f.game_id)
        for s in range(2015,2025):
            te=f.season==s;tr=(f.label_available_at_utc<f.prediction_time_utc[te].min());X=Z[k].fillna(Z[k][tr].mean());mu,sd=X[tr].mean(),X[tr].std()+1e-9
            X=((X-mu)/sd).values;r=Y.clip(-14,14);c=r[tr].mean();w=np.linalg.solve(X[tr].T@X[tr]+al*np.eye(X.shape[1]),X[tr].T@(r[tr]-c));out[f.game_id[te]]=(c+X[te]@w)
        show(f'resid-vs-line ridge {k} a={al}',g[LINE[k]]+g.game_id.map(out),k,bb)
show('d1 DD m',g.d1_dd__m,'m',wl(g.d1_dd__m,g,'m'));show('d1 DD t',g.d1_dd__t,'t',wl(g.d1_dd__t,g,'t'))
# spreads: how small an edge can 2551 games detect
print('SE win% 2551 games',(50/np.sqrt(2551)).round(2),'1582',(50/np.sqrt(1582)).round(2),'spread slope .09 implied win% at mean |edge|',50+100*.09*(g.d1_dd__m-g.spread_line).abs().mean()*.399/12.8)
