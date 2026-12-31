# independent rebuild, from written definitions only, of analyst wind rule + line-miss ridge and mathematician fade/ridge/vote
from lib import *
g=load();f=pd.read_parquet(S+'features.parquet').sort_values(['prediction_time_utc','game_id']).reset_index(drop=True)
NOT={'game_id','season','game_type','prediction_time_utc','label_available_at_utc'}
COLS=[c for c in f.columns if c not in NOT and not c.startswith(('rec_wx','fc_wx','y_','past_'))]
YR=lambda o,g,B:' '.join(rec(np.where(g.season.between(a,z),o,np.nan)) for a,z in B)
def fitpred(tr,te,al,cols,y):
    X=f.loc[tr,cols].astype(float);md=X.median();X=X.fillna(md);mu=X.mean();sd=X.std(ddof=0).replace(0,1)
    A=((X-mu)/sd).values;t=y[tr].values;c=t.mean();w=np.linalg.solve(A.T@A+al*np.eye(len(cols)),A.T@(t-c))
    return c+((f.loc[te,cols].astype(float).fillna(md)-mu)/sd).values@w
def linemiss(al=3000):
    y=f.y_margin-f.past_spread_line;o=pd.Series(np.nan,index=f.index)
    for s in range(2015,2025):
        for a,z in [(1,4),(5,8),(9,12),(13,16),(17,99)]:
            te=(f.season==s)&(f.game_type=='REG')&f.week.between(a,z)
            if not te.any():continue
            t0=f.prediction_time_utc[te].min();tr=(f.season>=2007)&(f.label_available_at_utc<t0)
            assert f.label_available_at_utc[tr].max()<t0
            o[te]=fitpred(tr,te,al,COLS,y)
    return g.game_id.map(pd.Series(o.values,index=f.game_id))
def sideridge(al=3000):
    f['bl']=f.past_spread_line;y=(f.y_margin-f.past_spread_line).clip(-21,21);o=pd.Series(np.nan,index=f.index)
    for s in range(2015,2025):
        te=(f.season==s)&(f.game_type=='REG');o[te]=fitpred(f.season.between(2007,s-1),te,al,COLS+['bl'],y)
    return g.game_id.map(pd.Series(o.values,index=f.game_id))
def fade(k=.25,carry=.3,kc=.05,post=True,start=2006):
    """returns expected miss (home view) known before each week"""
    d=f if post else f[f.game_type=='REG'];d=d[d.season>=start];sp=d.game_id.str.split('_');H=sp.str[3];A=sp.str[2]
    R={};c=0;last=None;E={}
    for (s,w),x in d.groupby(['season','week'],sort=True):
        if s!=last:R={t:v*carry for t,v in R.items()};last=s
        ms=[];up=[]
        for i in x.index:
            h,a=H[i],A[i];e=c+R.get(h,0)-R.get(a,0);E[d.game_id[i]]=e;m=d.y_margin[i]-d.past_spread_line[i]-e;ms.append(m);up.append((h,a,m))
        for h,a,m in up:R[h]=R.get(h,0)+k*m;R[a]=R.get(a,0)-k*m
        c+=kc*np.mean(ms)
    return pd.Series(E)
if __name__=='__main__':
    print(len(COLS),'inputs')
    wind=g.fc_wx_wind.where(g.fc_wx_outdoor==1,0);m=(g.season>=2019)
    B=[(2019,2020),(2021,2022),(2023,2024),(2019,2024)]
    for n,p in [('d1',g.d1_dd__t),('wx',g.wx_dd__t),('tue',g.tue_dd__t)]:
        q=p.where(m);r=q.where(~(wind>=10),g.total_line-1);print(n,'|',YR(wl(q,g,'t'),g,B),'| +rule',YR(wl(r,g,'t'),g,B))
    print('windy unders',rec(wl(g.total_line-1,g,'t')[m&(wind>=10)]),'d1 there',rec(wl(g.d1_dd__t,g,'t')[m&(wind>=10)]))
    BB=[(2015,2018),(2019,2020),(2021,2022),(2023,2024),(2015,2024)];L=g.spread_line;b=wl(g.d1_dd__m,g,'m')
    lm=linemiss();o=wl(L+lm,g,'m');print('line-miss a3000',YR(o,g,BB));d=(o!=b)&~np.isnan(o);print('  disagree',(o[d]==1).sum(),(o[d]==0).sum())
    BM=[(2015,2017),(2018,2020),(2021,2024),(2015,2024)]
    sr=sideridge();print('side ridge',YR(wl(L+sr,g,'m'),g,BM))
    for post in [True,False]:
        for st in [2006,2007]:
            e=g.game_id.map(fade(post=post,start=st));fo=wl(L-e,g,'m');v=np.sign(g.d1_dd__m-L)+np.sign(-e)+np.sign(sr);print('post',post,st,'fade',YR(fo,g,BM),'| vote',YR(wl(L+v,g,'m'),g,BM))
