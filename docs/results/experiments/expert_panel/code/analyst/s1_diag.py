from common import *
pd.set_option('display.width',220)
for k,n in (('m','SPREAD'),('t','TOTAL')):
    print(n); table({c:G[f'{c}__{k}'] for c in ['tue_dd','tue_ridge','tue_xgb','tue_huber','tue_shallow','d1_dd','d1_ridge','d1_xgb','d1_huber','d1_elo','d1_ridge_basic']+(['d1_kalman'] if k=='m' else [])},k)
    table({c:G[f'{c}__{k}'] for c in ['d1_dd','wx_dd','wx_ridge','wx_xgb','wx_huber']},k)
G['e_t']=G.total-G.total_line
print(G.groupby('season').apply(lambda d:pd.Series(dict(overpct=((d.total>d.total_line).sum()/(d.total!=d.total_line).sum()),mean_e=d.e_t.mean(),med_e=d.e_t.median(),pickover=(d.d1_dd__t>d.total_line).mean(),bias=(d.d1_dd__t-d.total_line).mean(),homecov=((d.margin>d.spread_line).sum()/(d.margin!=d.spread_line).sum()),pickhome=(d.d1_dd__m>d.spread_line).mean(),mbias=(d.d1_dd__m-d.spread_line).mean(),maeT=(d.total-d.d1_dd__t).abs().mean(),maeTL=d.e_t.abs().mean(),maeM=(d.margin-d.d1_dd__m).abs().mean(),maeML=(d.margin-d.spread_line).abs().mean()))).round(3))
# by gap, by pick side, week
for k in 'mt':
    L=G['spread_line' if k=='m' else 'total_line'];p=G[f'd1_dd__{k}'];r=res(p,k);g=(p-L)
    print(k,'by gap');print({str(b):rec(r,pd.cut(g,[-99,-6,-4,-2,-1,0,1,2,4,6,99])==b) for b in pd.cut(g,[-99,-6,-4,-2,-1,0,1,2,4,6,99]).cat.categories})
    print({f'{a}-{b}':(rec(r,G.week.between(a,b)&(G.season<=2020)),rec(r,G.week.between(a,b)&(G.season>2020))) for a,b in ((1,3),(4,8),(9,13),(14,18))})
