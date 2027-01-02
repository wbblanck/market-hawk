from common import *
pd.set_option('display.width',220)
# leaning rules: shifts applied to DD; walk-forward offsets from earlier seasons + fixed ones
for b0,k,L in(('tue_dd','m','spread_line'),('d1_dd','m','spread_line'),('tue_dd','t','total_line'),('d1_dd','t','total_line')):
    b=G[f'{b0}__{k}'];y=G['margin' if k=='m' else 'total'];p={'DD':b}
    for c in(.5,1,1.5,2): p[f'-{c}']=b-c
    wm=b*np.nan;wl=b*np.nan
    for s in range(2016,2025):
        t=G.season<s;wm[G.season==s]=b[G.season==s]+(y-b)[t].median()
    p['walkfwd median']=wm;ok=G.season>=2016
    print(b0,k);table({n:v.where(ok) for n,v in p.items()},k);R=res(b,k);print('   home/over picks',rec(R,b>G[L]),'away/under picks',rec(R,b<G[L]),'| 21-24',rec(R,(b>G[L])&(G.season>2020)),rec(R,(b<G[L])&(G.season>2020)))
# hooks: fav cover rate by line, past
F=pd.read_parquet(S+'features.parquet');F=F[F.game_type=='REG'];ab=F.past_spread_line.abs();e=(F.y_margin-F.past_spread_line)*np.sign(F.past_spread_line)
for n,ls in(('fav -2.5/-6.5',(2.5,6.5)),('fav -3',(3,)),('fav -3.5/-7.5',(3.5,7.5)),('fav -7',(7,)),('1-2',(1,1.5,2)),('4-6',(4,4.5,5,5.5,6)),('8+',tuple(np.arange(8,25,.5)))):
    print(n,{f'{a}-{c}':rec(np.sign(e),ab.isin(ls)&F.season.between(a,c)) for a,c in((2007,2014),(2015,2020),(2021,2024))})
