from lib import *
from s08_resid_spread import run,Z,f,Y,yy,rc
g=load();wk=(g.season*100+g.week)
o,_=run(list(Z.columns));p=g.game_id.map(pd.Series(o,index=f.game_id))+g.spread_line
new=wl(p,g,'m');b=wl(g.d1_dd__m,g,'m');aw=wl(g.spread_line-1,g,'m')
print('line-miss ridge',blocks(new,g));print('DD d1',blocks(b,g));print('all away',blocks(aw,g))
d=(new!=b)&~np.isnan(new);print('changed',d.sum(),'won',(new[d]==1).sum());d=(new!=aw)&~np.isnan(new);print('vs all-away changed',d.sum(),'won',(new[d]==1).sum())
def boot(n,b,m):
    df=pd.DataFrame({'d':n-b,'w':wk})[m].dropna().groupby('w').d.agg(['sum','size']).values;r=np.random.default_rng(0)
    z=np.array([(lambda j:df[j,0].sum()/df[j,1].sum())(r.integers(0,len(df),len(df))) for _ in range(4000)])*100;return z.mean().round(2),np.quantile(z,[.025,.975]).round(2),(z>0).mean().round(3)
print('spread gain vs DD',boot(new,b,g.season>=2015),'vs away',boot(new,aw,g.season>=2015))
# weather evidence BEFORE any forecast season (independent of 2019-24): recorded wind vs totals line
r=(f.y_total-f.past_total_line)
for a,z in [(2006,2010),(2011,2014),(2015,2018),(2006,2018),(2019,2024)]:
    q=(f.season.between(a,z)&~((f.rec_wx_outdoor==1)&f.rec_wx_wind.isna())).values
    X=np.column_stack([f.rec_wx_outdoor.fillna(0)[q],(f.rec_wx_wind.fillna(0)*f.rec_wx_outdoor)[q]]).astype(float)
    B,se=ols(X,r[q].clip(-14,14).values,(f.season*100+f.week).values[q]);w=q&(f.rec_wx_wind>=12.5).values&(f.rec_wx_outdoor==1).values
    print(a,z,'wind slope/mph',B[2].round(3),'t',(B[2]/se[2]).round(1),'wind>=12.5 unders',(r[w]<0).sum(),'-',(r[w]>0).sum())
# final totals rule by outdoors, by season block; and with threshold on forecast
inc=g.wx_dd__t-g.d1_dd__t;s=.13*(g.d1_dd__t-g.total_line)+1.56*inc
n=wl(g.total_line+s,g,'t');bb=wl(g.wx_dd__t,g,'t');m=g.season>=2019;out=g.fc_wx_outdoor==1
print('P1',blocks(n,g),'gain',boot(n,bb,m),'2022-24 gain',boot(n,bb,g.season>=2022))
print('P1 outdoors',blocks(np.where(out,n,np.nan),g),'\n indoor',blocks(np.where(m&~out,n,np.nan),g))
print('P1 unders',blocks(np.where(s<0,n,np.nan),g),'\n overs',blocks(np.where(s>0,n,np.nan),g))
for t in [1,1.5,2]:print('P1 |score|>=',t,blocks(np.where(s.abs()>=t,n,np.nan),g))
