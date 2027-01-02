# final checks: robustness of the cover-streak fade; side ridge with weather; votes; paired tests
from memory_lib import *
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from scipy.stats import binomtest
f=load(); g=games()
f['fade_m']=-memory(f,'rm',-1,.5,.3,0.)
bad={'game_id','season','game_type','away','home','rm','rt','y_margin','y_total','label_available_at_utc','prediction_time_utc','fade_m'}
X0=[c for c in f if c not in bad and not c.startswith(('rec_','fc_'))]; WX=['outdoor','wind','wind_10','cold','precip']
def side_ridge(res,a=3000,wx=False,first=2007):
    out=np.full(len(f),np.nan)
    for s in range(2019 if wx else 2015,2025):
        tr=(f.season<s)&(f.season>=first);te=f.season==s
        A=f.loc[tr,X0].copy();T=f.loc[te,X0].copy()
        if wx:
            for w in WX: A['w_'+w]=f.loc[tr,'rec_wx_'+w];T['w_'+w]=f.loc[te,'fc_wx_'+w]
        med=A.median();sc=StandardScaler().fit(A.fillna(med))
        out[te]=Ridge(alpha=a).fit(sc.transform(A.fillna(med)),np.clip(f.loc[tr,res],-21,21)).predict(sc.transform(T.fillna(med)))
    return out
f['sr_m']=side_ridge('rm');f['sr_t']=side_ridge('rt');f['srw_t']=side_ridge('rt',wx=True);f['srw_m']=side_ridge('rm',wx=True)
f['skew']=f.season.map({s:(np.median(f.rt[f.season<s])-f.rt[f.season<s].mean()) for s in range(2007,2025)})
g=g.merge(f[['game_id','fade_m','sr_m','sr_t','srw_t','srw_m','skew']],on='game_id')
g['em']=g.d1_dd__m-g.spread_line;g['et']=g.d1_dd__t-g.total_line;g['wt']=g.wx_dd__t-g.total_line;g['wm']=g.wx_dd__m-g.spread_line
s=g.season
def paired(n,new,old,r):
    o=np.isfinite(new)&np.isfinite(old)&(r!=0)
    a=((np.sign(new)==np.sign(r))&(np.sign(old)!=np.sign(r))&o).sum();b=((np.sign(new)!=np.sign(r))&(np.sign(old)==np.sign(r))&o).sum()
    print(f'   paired {n}: {a} fixed vs {b} broken, two-sided p={binomtest(int(a),int(a+b)).pvalue:.3f}')
print('=== SPREADS'); r=g.rm
row('double dip',g.em,r,s);row('fade only',g.fade_m,r,s);paired('fade vs dd',g.fade_m,g.em,r)
row('dd+3*fade',g.em+3*g.fade_m,r,s);paired('dd+3fade vs dd',g.em+3*g.fade_m,g.em,r)
row('side ridge',g.sr_m,r,s);paired('side ridge vs dd',g.sr_m,g.em,r)
v=np.sign(g.em)+np.sign(g.fade_m)+np.sign(g.sr_m);row('vote dd/fade/side ridge',v,r,s);paired('vote vs dd',v,g.em,r);row('all three agree',v,r,s,v.abs()==3);row('2-1 split',v,r,s,v.abs()==1)
q=pd.qcut(g.fade_m.abs(),4,labels=False)
for i in range(4): row(f'fade size q{i+1} ({g.fade_m.abs()[q==i].mean():.1f})',g.fade_m,r,s,q==i)
row('fade wk1',g.fade_m,r,s,g.week==1);row('fade wk2-6',g.fade_m,r,s,g.week.between(2,6));row('fade wk7+',g.fade_m,r,s,g.week>=7)
row('fade picks home',g.fade_m,r,s,g.fade_m>0);row('fade picks away',g.fade_m,r,s,g.fade_m<0)
dog=np.sign(g.fade_m)==-np.sign(g.spread_line);row('fade picks dog',g.fade_m,r,s,dog);row('fade picks favorite',g.fade_m,r,s,~dog&(g.spread_line!=0))
for h in (.5,1): row(f'fade, line {h} worse for us',g.fade_m,r-h*np.sign(g.fade_m),s)
row('dd+3fade, line .5 worse',g.em+3*g.fade_m,r-.5*np.sign(g.em+3*g.fade_m),s)
print('by season fade',[(y,)+rec(g.fade_m,r,s==y) for y in range(2015,2025)])
rng=np.random.default_rng(0)
print('=== TOTALS');r=g.rt
row('double dip',g.et,r,s);row('dd+skew',g.et+g['skew'],r,s);paired('skew',g.et+g['skew'],g.et,r)
row('side ridge',g.sr_t,r,s);paired('side ridge vs dd',g.sr_t,g.et,r);ag=np.sign(g.sr_t)==np.sign(g.et);row('dd & side ridge agree',g.et,r,s,ag);row('disagree (dd side)',g.et,r,s,~ag)
b=[(2019,2020),(2021,2024)]
row('wx dd',g.wt,r,s,blocks=b);row('wx dd+skew',g.wt+g['skew'],r,s,blocks=b);row('wx side ridge',g.srw_t,r,s,blocks=b);ag=np.sign(g.srw_t)==np.sign(g.wt);row('wx agree',g.wt,r,s,ag,blocks=b);row('wx disagree (dd side)',g.wt,r,s,~ag,blocks=b)
row('wx dd unders',g.wt,r,s,g.wt<0,blocks=b);row('wx dd overs',g.wt,r,s,g.wt>0,blocks=b)
print('=== noise: 5000 random sign-flip pickers, 95th/99th pct win rate over 2551 games',np.quantile(rng.binomial(2551,.5,5000)/2551,[.95,.99]).round(4))
