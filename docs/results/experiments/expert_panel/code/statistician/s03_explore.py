from lib import *
g=load();f=pd.read_parquet(S+'features.parquet');f=f[f.game_type=='REG'].copy()
f['rt']=f.y_total-f.past_total_line;f['rm']=f.y_margin-f.past_spread_line
print('line cover from 2006',f.past_total_line.notna().groupby(f.season).mean().to_dict())
f['era']=pd.cut(f.season,[2005,2010,2014,2018,2021,2024])
print('median/mean resid by era');print(f.groupby('era',observed=True)[['rt','rm']].agg(['mean','median']).round(2))
f['under']=np.where(f.rt==0,np.nan,f.rt<0);f['home']=np.where(f.rm==0,np.nan,f.rm>0)
print(f.groupby('season')[['under','home']].mean().round(3).T.to_string())
f['wb']=pd.cut(f.rec_wx_wind.where(f.rec_wx_outdoor==1),[-1,5,10,12.5,15,20,60])
print('recorded wind under rate');print(f.pivot_table(index='wb',columns='era',values='under',aggfunc=['mean','count'],observed=True).round(3).to_string())
f['fb']=pd.cut(f.fc_wx_wind.where(f.fc_wx_outdoor==1),[-1,5,10,12.5,15,20,60])
print('forecast wind under');print(f.pivot_table(index='fb',columns='season',values='under',aggfunc=['mean','count'],observed=True).round(2).to_string())
m=f.fc_wx_wind.notna()&(f.fc_wx_outdoor==1);print('corr fc/rec wind',f[m][['fc_wx_wind','rec_wx_wind','fc_wx_wind_10','rec_wx_wind_10','fc_wx_precip','rec_wx_precip','fc_wx_cold','rec_wx_cold']].corr().round(2).iloc[:,:2].to_string())
print(f[m][['fc_wx_wind','rec_wx_wind','fc_wx_wind_10','rec_wx_wind_10','fc_wx_precip','rec_wx_precip','fc_wx_cold','rec_wx_cold']].describe().round(2).to_string())
g['wk']=g.season*100+g.week
yt=g.total-g.total_line
m=g.wx_dd__t.notna()
for nm in ['dd','xgb','huber','ridge']:
    inc=(g[f'wx_{nm}__t']-g[f'd1_{nm}__t']);b,se=ols(np.column_stack([(g[f'd1_{nm}__t']-g.total_line)[m],inc[m]]),yt[m].values,g.wk[m].values)
    print('totals resid ~ d1 edge + weather increment',nm,b.round(2),(b/se).round(1),'inc sd',inc.std().round(2))
for a,z in [(2019,2021),(2022,2024)]:
    q=m&g.season.between(a,z);inc=(g.wx_dd__t-g.d1_dd__t);b,se=ols(np.column_stack([(g.d1_dd__t-g.total_line)[q],inc[q]]),yt[q].values,g.wk[q].values);print(a,z,b.round(2),(b/se).round(1))
# within DD increments buckets
for lo,hi in [(-20,-3),(-3,-1.5),(-1.5,-.5),(-.5,.5),(.5,1.5),(1.5,20)]:
    q=inc.between(lo,hi)&m;print('inc',lo,hi,'n',q.sum(),'under rate',(yt[q]<0).sum(),(yt[q]>0).sum())
