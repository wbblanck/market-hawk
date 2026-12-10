import sys, numpy as np, pandas as pd
sys.path[:0]=['src','scripts/experiments']
import blend_2026_backfill as b
from nfl_market.data.games import load_games, _read_raw
p=pd.read_parquet(b.OUT)
g=load_games(); g=g[g.season==2026][['game_id','week','home_score','away_score']]
raw=_read_raw(None)[['game_id','spread_line','total_line','over_odds','under_odds','home_spread_odds','away_spread_odds']]
w=p.pivot_table(index='game_id',columns='model_id',values=['pred_total','pred_margin']).dropna()
d=pd.DataFrame({'ridge':w[('pred_total','ridge_v3')],'xgb':w[('pred_total','xgb_v3')]}); d['blend']=(d.ridge+d.xgb)/2
d=d.join(g.set_index('game_id')).join(raw.set_index('game_id'))
d['total']=d.home_score+d.away_score
print(len(d), d.isna().any().sum())
for m in ['ridge','xgb','blend']: d['e_'+m]=(d[m]-d.total).abs()
d['e_line']=(d.total_line-d.total).abs()
print({k:round(d['e_'+k].mean(),3) for k in ['ridge','xgb','blend','line']})
cl=d.week.to_numpy()
for a,c in [('blend','ridge'),('xgb','ridge')]:
    x=(d['e_'+a]-d['e_'+c]).to_numpy(); print(a,'minus',c, round(x.mean(),3), b.boot(x,cl).round(3), 'weeks better', int(sum(x[cl==k].mean()<0 for k in np.unique(cl))),'/',len(np.unique(cl)))
x=(d.e_ridge-d.e_line).to_numpy(); print('ridge minus line',round(x.mean(),3),b.boot(x,cl).round(3))
x=(d.e_blend-d.e_line).to_numpy(); print('blend minus line',round(x.mean(),3),b.boot(x,cl).round(3))
print('sd paired',round((d.e_blend-d.e_ridge).std(),3))
# bets
res=np.sign(d.total-d.total_line)
rows=[]
for m in ['ridge','blend']:
    for thr in [0.0,1.0,2.0]:
        edge=d[m]-d.total_line; side=np.sign(edge); ok=(edge.abs()>=max(thr,1e-9))&(side!=0)
        price=np.where(side>0,d.over_odds,d.under_odds).astype(float); out=side*res
        pr=np.where(out>0,b.payout(price),np.where(out<0,-1.0,0.0))[ok.to_numpy()]
        wl=out[ok]; rows.append((m,thr,int(ok.sum()),int((wl>0).sum()),int((wl<0).sum()),int((wl==0).sum()),round(pr.sum(),2),round(100*pr.mean(),1)))
print(pd.DataFrame(rows,columns=['model','min_edge','bets','w','l','p','units','roi%']).to_string(index=False))
d.to_pickle('/tmp/d2026.pkl')
