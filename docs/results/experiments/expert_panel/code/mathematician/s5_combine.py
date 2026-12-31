# add memory signals to Double Dip; pick size on 2015-20, check 2021-24
from memory_lib import *
f=load()
f['fade_m']=-memory(f,'rm',-1,.5,.3,0.); f['fade_t']=-memory(f,'rt',1,1.0,.7,0.)
f['mkt_m']=memory(f,'past_spread_line',-1,.7,.3,2.3)
g=games().merge(f[['game_id','fade_m','fade_t','mkt_m','league_total_l256']],on='game_id')
g['old_m']=g.mkt_m-g.spread_line
# walk-forward skew shift for totals: median minus mean of (result - line) over all earlier seasons
g['skew']=g.season.map({s:(np.median(f.rt[f.season<s])-f.rt[f.season<s].mean()) for s in g.season.unique()})
g['skew_m']=g.season.map({s:(np.median(f.rm[f.season<s])-f.rm[f.season<s].mean()) for s in g.season.unique()})
print(g.groupby('season')[['skew','skew_m']].first().round(2).T)
for k,line,res in [('m','spread_line','rm'),('t','total_line','rt')]:
    r=g[res]; print('=====',k)
    early=(f.season>=2007)&(f.season<=2014); x=f['fade_'+k]; b=np.cov(x[early],f['r'+k][early])[0,1]/x[early].var(); print('fade sd',x.std().round(2),'slope 07-14',b.round(3),'slope 15-24',(np.cov(x[~early],f['r'+k][~early])[0,1]/x[~early].var()).round(3))
    for s in ['d1','tue']:
        e=g[f'{s}_dd__{k}']-g[line]; row(f'{s} double dip',e,r,g.season); print('   corr dd edge with fade',np.corrcoef(e,g['fade_'+k])[0,1].round(3))
        for lam in (.25,.5,1,1.5,2,3,5): row(f'{s} dd + {lam}*fade',e+lam*g['fade_'+k],r,g.season)
        row(f'{s} fade only',g['fade_'+k],r,g.season)
        ag=np.sign(e)==np.sign(g['fade_'+k]); row(f'{s} dd when fade agrees',e,r,g.season,ag); row(f'{s} dd when fade disagrees',e,r,g.season,~ag)
        if k=='m':
            for lam in (.5,1,2): row(f'{s} dd+{lam}*(oldmkt-line)',e+lam*g.old_m,r,g.season)
            row(f'{s} dd + 1 old + 1 fade',e+g.old_m+g.fade_m,r,g.season)
            row(f'{s} vote of 3',np.sign(e)+np.sign(g.old_m)+np.sign(g.fade_m),r,g.season)
            for n in (3,2,1,0): 
                v=(np.sign(e)>0).astype(int)+(g.old_m>0)+(g.fade_m>0)
            u=v.isin([0,3]) if hasattr(v,'isin') else np.isin(v,[0,3]); row(f'{s} all 3 agree',e,r,g.season,u)
        else:
            row(f'{s} dd + skew shift',e+g['skew'],r,g.season)
            for lam in (1,2): row(f'{s} dd+skew+{lam}*fade',e+g['skew']+lam*g.fade_t,r,g.season)
    if k=='t':
        e=g.wx_dd__t-g.total_line; bl=[(2019,2020),(2021,2024)]
        row('wx double dip',e,r,g.season,blocks=bl); row('wx dd + skew',e+g['skew'],r,g.season,blocks=bl); row('wx dd+1*fade',e+g.fade_t,r,g.season,blocks=bl); row('wx dd+skew+1*fade',e+g['skew']+g.fade_t,r,g.season,blocks=bl)
    else:
        row('wx double dip',g.wx_dd__m-g.spread_line,r,g.season,blocks=[(2019,2020),(2021,2024)])
g.to_parquet('combo.parquet')
