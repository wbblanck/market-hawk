# audit: what is the weather increment (wx minus d1), and is it leaking anything?
from lib import *
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import cross_val_predict,GroupKFold
g=load();g['wk']=g.season*100+g.week;g=g[g.wx_dd__t.notna()].reset_index(drop=True)
y=(g.total-g.total_line).values
fc=['fc_wx_outdoor','fc_wx_wind','fc_wx_wind_10','fc_wx_cold','fc_wx_precip'];rc=[c.replace('fc','rec') for c in fc]
print('missing fc',g[fc].isna().sum().to_dict());print('missing rec',g[rc].isna().sum().to_dict())
def zb(names,cols):
    X=np.column_stack(cols).astype(float);ok=~np.isnan(X).any(1);b,se=ols(X[ok],y[ok],g.wk.values[ok]);print(dict(zip(['c']+names,[f'{a:+.2f}(t{a/s:+.1f})' for a,s in zip(b,se)])),'n',ok.sum())
import sklearn.linear_model as lm
for nm in ['ridge','xgb','huber','dd']:
    inc=(g[f'wx_{nm}__t']-g[f'd1_{nm}__t']).values
    F=g[fc+['is_dome','is_retractable']].fillna(0).values;R=g[rc].fillna(0).values
    r=lm.LinearRegression().fit(F,inc);r2=r.score(F,inc);rr=lm.LinearRegression().fit(np.hstack([F,R]),inc).score(np.hstack([F,R]),inc)
    p=cross_val_predict(RandomForestRegressor(200,min_samples_leaf=8,random_state=0),F,inc,cv=GroupKFold(6),groups=g.season)
    print(nm,'R2 inc~forecast lin',round(r2,3),'+recorded',round(rr,3),'rf oos',round(1-((inc-p)**2).sum()/((inc-inc.mean())**2).sum(),3),'coef',dict(zip(fc+['dome','retr'],r.coef_.round(2))))
    zb(['inc_explained_by_fc(rf)','inc_unexplained'],[p,inc-p])
    print('   increment vs actual margin corr (should be ~0)',np.corrcoef(inc,g.margin)[0,1].round(3))
inc=(g.wx_dd__t-g.d1_dd__t).values
zb(['inc','fc_wind','rec_wind'],[inc,g.fc_wx_wind.fillna(0),g.rec_wx_wind.fillna(0)])
zb(['fc_wind_outdoor','outdoor','cold','precip'],[g.fc_wx_wind.fillna(0),g.fc_wx_outdoor,g.fc_wx_cold.fillna(0),g.fc_wx_precip.fillna(0)])
out=g.fc_wx_outdoor==1
for lab,m in [('outdoor',out),('indoor',~out)]:
    b,se=ols(inc[m],y[m],g.wk.values[m]);print(lab,'slope',b.round(2),(b/se).round(1),'n',m.sum(),'inc mean/sd',inc[m].mean().round(2),inc[m].std().round(2))
for yv in range(2019,2025):
    m=(g.season==yv).values;b,se=ols(inc[m],y[m],g.wk.values[m]);print(yv,'inc slope',b[1].round(2),'t',(b[1]/se[1]).round(1),'inc mean',inc[m].mean().round(2))
# games where models with/without weather disagree on side
a=wl(g.wx_dd__t,g,'t');b=wl(g.d1_dd__t,g,'t');d=(np.sign(g.wx_dd__t-g.total_line)!=np.sign(g.d1_dd__t-g.total_line)).values
print('sides changed',d.sum(),'wx on those',rec(a[d]))
for K in [0,1,2,3,4,6,99]:
    o=wl(g.d1_dd__t+K*inc if K<99 else g.total_line+inc-0,g,'t');print('d1+K*inc',K,blocks(o,g))
