"""Clean, leak-safe version. Team ratings are read before the week and updated only after the whole week is over."""
from common import *
FIX={'STL':'LA','LAR':'LA','SD':'LAC','OAK':'LV'}
def load():
    f=pd.read_parquet(f'{S}/features.parquet'); f=f[f.game_type=='REG'].copy()
    x=f.game_id.str.split('_',expand=True); f['away']=x[2].replace(FIX); f['home']=x[3].replace(FIX)
    f=f.sort_values(['season','week','prediction_time_utc','game_id']).reset_index(drop=True)
    f['rm']=f.y_margin-f.past_spread_line; f['rt']=f.y_total-f.past_total_line
    return f
def memory(f,col,sgn,k,carry,init):
    r={};c=init;out=np.zeros(len(f));y=f[col].values;h=f.home.values;a=f.away.values;prev=None
    for (s,w),ix in f.groupby(['season','week'],sort=True).indices.items():
        if s!=prev: r={t:v*carry for t,v in r.items()}; prev=s
        for i in ix: out[i]=c+r.get(h[i],0)+sgn*r.get(a[i],0)
        ds=[]
        for i in ix:
            d=y[i]-out[i]; ds.append(d)
            r[h[i]]=r.get(h[i],0)+k*d/2; r[a[i]]=r.get(a[i],0)+sgn*k*d/2
        c+=.05*np.mean(ds)
    return out
B=[(2007,2010),(2011,2014),(2015,2017),(2018,2020),(2021,2024)]
