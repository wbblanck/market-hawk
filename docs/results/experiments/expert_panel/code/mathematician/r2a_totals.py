# round 2: independent rebuild of the statistician's P1, P2; analyst wind rule; look-ahead and sensitivity
from memory_lib import *
import warnings; warnings.filterwarnings('ignore')
f=load(); g=games(); V=['outdoor','wind','wind_10','cold','precip']
g=g.merge(f[['game_id','prediction_time_utc','label_available_at_utc']+['rec_wx_'+v for v in V]+['fc_wx_'+v for v in V]],on='game_id')
g=g[g.season>=2019].reset_index(drop=True); s=g.season; b=[(2019,2021),(2022,2024)]; r=g.rt
A=g.d1_dd__t-g.total_line; I=g.wx_dd__t-g.d1_dd__t
def fit(m): X=np.c_[A[m],I[m]]; return np.linalg.lstsq(X,r[m],rcond=None)[0]
print('refit weights 2019-21',fit(s<=2021).round(3),' 2022-24',fit(s>=2022).round(3))
row('wx dd',A+I,r,s,blocks=b); p1=.13*A+1.56*I; row('P1 rebuilt .13/1.56',p1,r,s,blocks=b)
print('unders',rec(p1,r,p1<0),'overs',rec(p1,r,p1>0)); ch=np.sign(p1)!=np.sign(A+I); print('changed',rec(p1,r,ch))
for q in (0,.02,.05,.083,.12,.2,.3,.5,1): row(f' ratio A:I = {q}',q*A+I,r,s,blocks=b)
rng=np.random.default_rng(1); m=np.where((s<=2021))[0]; res=[]
for _ in range(2000):
    i=rng.choice(m,len(m)); w=np.linalg.lstsq(np.c_[A[i],I[i]],r[i],rcond=None)[0]; W,L=rec(w[0]*A+w[1]*I,r,s>=2022); res.append(W/(W+L))
print('check-years win rate over bootstrap-refitted weights: 5/50/95%',np.quantile(res,[.05,.5,.95]).round(4),'share above wx dd 51.5%',(np.array(res)>416/807).mean())
e=np.full(len(g),np.nan)
for y in range(2020,2025): w=fit(s<y); e[s==y]=(w[0]*A+w[1]*I)[s==y]
row('P1 weights refit yearly',e,r,s,blocks=[(2020,2021),(2022,2024)])
# look-ahead: does the increment follow the forecast rather than the weather that actually happened?
Z=lambda p:np.nan_to_num(np.column_stack([g[p+v] for v in V]).astype(float))
def r2(X): X=np.c_[np.ones(len(X)),X]; return 1-((I-X@np.linalg.lstsq(X,I,rcond=None)[0])**2).sum()/((I-I.mean())**2).sum()
print('increment R2: forecast',r2(Z('fc_wx_')).round(3),'recorded',r2(Z('rec_wx_')).round(3),'both',r2(np.c_[Z('fc_wx_'),Z('rec_wx_')]).round(3))
print('corr fc/rec wind outdoors',g[g.fc_wx_outdoor==1][['fc_wx_wind','rec_wx_wind']].corr().iloc[0,1].round(3))
# P2
f2=f.copy()
for p in ('rec','fc'):
    for v in ('wind','cold','precip'): f2[f'{p}_wx_{v}']=np.where(f2[f'{p}_wx_outdoor']==0,0,f2[f'{p}_wx_{v}'])
c=['outdoor','wind','cold','precip']
def p2(clip=14,drop=True,first=2006):
    o=np.full(len(f2),np.nan)
    for y in range(2019,2025):
        tr=(f2.season<y)&(f2.season>=first)&f2.rec_wx_wind.notna(); te=(f2.season==y).values
        X=np.c_[np.ones(tr.sum()),f2.loc[tr,['rec_wx_'+v for v in c]].fillna(0)]; B=np.linalg.lstsq(X,np.clip(f2.loc[tr,'rt'],-clip,clip),rcond=None)[0]
        o[te]=np.c_[np.ones(te.sum()),f2.loc[te,['fc_wx_'+v for v in c]].fillna(0)]@B
    return o,B
o,B=p2(); g['p2']=g.game_id.map(dict(zip(f2.game_id,o))); print('P2 coefs (const,outdoor,wind,cold,precip) for 2024',B.round(3)); row('P2 rebuilt',g.p2,r,s,blocks=b)
for cl,fi in ((99,2006),(7,2006),(14,2012)): x,_=p2(cl,True,fi); row(f'P2 clip {cl} from {fi}',g.game_id.map(dict(zip(f2.game_id,x))),r,s,blocks=b)
dome=g.fc_wx_outdoor==0; print('P2 indoor pick over share',(g.p2[dome]>0).mean().round(2)); row('indoor games over',np.ones(len(g)),r,s,dome,blocks=b)
# wind rule
w=g.fc_wx_wind.fillna(0); wr=lambda base,c=10:pd.Series(np.where(w>=c,-1.,base),index=g.index)
row('d1 dd + wind rule',wr(A),r,s,blocks=b); row('wx dd + wind rule',wr(A+I),r,s,blocks=b)
hi=w>=10; row('windy unders',-np.ones(len(g)),r,s,hi,blocks=b); print('mean windy wind',w[hi].mean().round(1),'windy mean miss',r[hi].mean().round(2),'se',(r[hi].std()/hi.sum()**.5).round(2),'sd',r[hi].std().round(1))
for lo,hi_ in ((0.01,5),(5,8),(8,10),(10,13),(13,17),(17,60)): row(f' wind {lo}-{hi_} under',-np.ones(len(g)),r,s,(w>=lo)&(w<hi_),blocks=b)
nw=w<10
for n,x in (('P1',p1),('P2',g.p2),('dd',A),('wx dd',A+I),('my P2 totals',None)):
    if x is not None: row(f'{n} non-windy',x,r,s,nw,blocks=b); row(f'{n} windy',x,r,s,~nw,blocks=b)
row('P1 + wind rule',wr(p1),r,s,blocks=b); row('vote P1,P2,wx dd',np.sign(p1)+np.sign(g.p2)+np.sign(A+I),r,s,blocks=b); row('P1&P2 agree',p1,r,s,np.sign(p1)==np.sign(g.p2),blocks=b)
print('agree P1/P2',(np.sign(p1)==np.sign(g.p2)).mean().round(3)); print('P1 by season',[(y,)+rec(p1,r,s==y) for y in range(2019,2025)])
