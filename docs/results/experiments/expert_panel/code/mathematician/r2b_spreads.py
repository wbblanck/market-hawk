# round 2: three line-miss ridges rebuilt from the written definitions, their overlap, and an honest null for the fade
import io,contextlib
with contextlib.redirect_stdout(io.StringIO()):
    from s7_final import *
F=pd.read_parquet(f'{S}/features.parquet'); F['rm']=F.y_margin-F.past_spread_line
drop={'game_id','season','game_type','label_available_at_utc','prediction_time_utc','y_margin','y_total','past_spread_line','past_total_line','rm'}
XA=[c for c in F if c not in drop and not c.startswith(('rec_','fc_'))]; F['an']=np.nan
for y in range(2015,2025):
    for a,z_ in ((1,5),(5,9),(9,13),(13,17),(17,30)):
        te=(F.season==y)&(F.week>=a)&(F.week<z_)&(F.game_type=='REG')
        if not te.any(): continue
        tr=(F.season>=2007)&(F.label_available_at_utc<F.prediction_time_utc[te].min()); med=F.loc[tr,XA].median(); sc=StandardScaler().fit(F.loc[tr,XA].fillna(med))
        F.loc[te,'an']=Ridge(alpha=3000).fit(sc.transform(F.loc[tr,XA].fillna(med)),F.rm[tr]).predict(sc.transform(F.loc[te,XA].fillna(med)))
G=F[F.game_type=='REG'].copy(); base=['elo','pf_l8','pa_l8','off_epa_ewm','def_epa_ewm','off_pass_epa_ewm','def_pass_epa_ewm','qb_epa','qb_out','rest']
D=pd.DataFrame({k:G['home_'+k]-G['away_'+k] for k in base}); D['line']=G.past_spread_line; D['kl']=G.kalman-G.past_spread_line; D['neu']=G.neutral; D['div']=G.div_game; G['st']=np.nan
for y in range(2015,2025):
    tr=G.season<y;te=G.season==y;med=D[tr].median();sc=StandardScaler().fit(D[tr].fillna(med))
    G.loc[te,'st']=Ridge(alpha=1000).fit(sc.transform(D[tr].fillna(med)),np.clip(G.rm[tr],-14,14)).predict(sc.transform(D[te].fillna(med)))
g=g.merge(F[['game_id','an']],on='game_id').merge(G[['game_id','st']],on='game_id'); s=g.season; r=g.rm
R={'analyst':g.an,'statistician':g.st,'mine':g.sr_m}
for n,x in R.items(): row(n,x,r,s); print('   away share',(x<0).mean().round(2))
K=list(R); print('same side',[(a,b_,round((np.sign(R[a])==np.sign(R[b_])).mean(),3)) for i,a in enumerate(K) for b_ in K[i+1:]]); print('corr\n',np.corrcoef([R[k] for k in K]).round(2))
v=sum(np.sign(x) for x in R.values()); row('3-ridge majority',v,r,s); row('all 3 ridges agree',v,r,s,v.abs()==3); row('ridges split',v,r,s,v.abs()==1); print('all-agree share',(v.abs()==3).mean().round(3))
W=np.array([np.sign(x)==np.sign(r) for x in R.values()])[:,r!=0]; print('corr of correct picks\n',np.corrcoef(W).round(2)); c=np.corrcoef(W)[np.triu_indices(3,1)].mean(); print('effective independent tests',round(3/(1+2*c),2))
row('always away',-np.ones(len(g)),r,s)
v0=np.sign(g.em)+np.sign(g.fade_m)+np.sign(g.sr_m); row('my vote',v0,r,s)
for n in ('analyst','statistician'): row(f'vote with {n} ridge',np.sign(g.em)+np.sign(g.fade_m)+np.sign(R[n]),r,s)
vm=np.sign(g.em)+np.sign(g.fade_m)+np.sign(v); row('vote with ridge majority',vm,r,s); 
row('dd+side ridge, no fade (z sum)',g.em/g.em.std()+g.sr_m/g.sr_m.std(),r,s); print('my vote away share',(v0<0).mean().round(2)); row('my vote, home picks',v0,r,s,v0>0); row('my vote, away picks',v0,r,s,v0<0)
# null for the fade: coin-flip every game's cover result (keeps sizes), rerun the search in BOTH directions
from memory_lib import load,memory
q=f[f.season>=2006][['season','week','home','away','rm']].reset_index(drop=True); rng=np.random.default_rng(7); obs=None; sims=[]
SET=[(k,c) for k in (.1,.3,.5,.8) for c in (.3,.7)]; tr=((q.season>=2007)&(q.season<=2014)).values; te=(q.season>=2015).values; base_r=q.rm.values.copy()
def stat(y):
    q['z']=y; best=[]; 
    for k,c in SET:
        m=memory(q,'z',-1,k,c,0.); a,b_=rec(-m,y,tr); a2,b2=rec(-m,y,te); best.append((a/(a+b_)-.5,a2/(a2+b2)-.5))
    B_=np.array(best); free=np.abs(B_[:,1]).max(); d=np.sign(B_[:,1].mean()); i=np.argmax(d*B_[:,0]); return d*B_[i,1],d*B_[:,0].mean(),free
obs=stat(base_r); import time; t=time.time()
while len(sims)<400 and time.time()-t<150: sims.append(stat(base_r*rng.choice([-1,1],len(q))))
Z=np.array(sims); print('observed: test-years edge, 2007-14 avg edge, best edge',np.round(obs,4),'sims',len(Z)); print('p: direction picked on 2015-24 then setting on 2007-14:',((Z[:,0]>=obs[0]).sum()+1)/(len(Z)+1),' p: 2007-14 alone, average setting, direction from 2015-24:',((Z[:,1]>=obs[1]).sum()+1)/(len(Z)+1),' p: best of all in test',((Z[:,2]>=obs[2]).sum()+1)/(len(Z)+1))
