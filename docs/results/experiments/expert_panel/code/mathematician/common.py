import pandas as pd, numpy as np, os
S=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','shared')
W=dict(ridge=.25,xgb=.5,huber=.25)
def games():
    g=pd.read_parquet(f'{S}/games.parquet').sort_values(['season','week','gameday','gametime','game_id']).reset_index(drop=True)
    for s in ['tue','d1','wx']:
        for k in 'mt': g[f'{s}_dd__{k}']=sum(w*g[f'{s}_{m}__{k}'] for m,w in W.items())
    g['rm']=g.margin-g.spread_line; g['rt']=g.total-g.total_line
    return g
BL=[(2015,2017),(2018,2020),(2021,2024)]
def rec(edge,res,mask=None):
    e=np.asarray(edge,float);r=np.asarray(res,float)
    ok=np.isfinite(e)&(e!=0)&(r!=0)
    if mask is not None: ok&=np.asarray(mask)
    w=int((np.sign(e[ok])==np.sign(r[ok])).sum()); return w,int(ok.sum())-w
def row(name,edge,res,season,mask=None,blocks=BL):
    season=np.asarray(season); m=np.ones(len(season),bool) if mask is None else np.asarray(mask)
    out=[]
    for a,b in blocks+[(blocks[0][0],blocks[-1][1])]:
        w,l=rec(edge,res,m&(season>=a)&(season<=b)); out.append(f'{a}-{b%100}: {w}-{l} {100*w/max(w+l,1):.1f}%')
    print(f'{name:34s}',' | '.join(out))
