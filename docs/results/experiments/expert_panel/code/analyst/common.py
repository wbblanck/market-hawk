import pandas as pd, numpy as np
S='/home/user/panel/shared/'
G=pd.read_parquet(S+'games.parquet')
W=dict(ridge=.25,xgb=.5,huber=.25)
def dd(s,k): return sum(w*G[f'{s}_{m}__{k}'] for m,w in W.items())
for s in ['tue','d1','wx']:
    for k in 'mt': G[f'{s}_dd__{k}']=dd(s,k)
BL=[('15-18',2015,2018),('19-20',2019,2020),('21-22',2021,2022),('23-24',2023,2024)]
SEL=[('SEL15-20',2015,2020),('CHK21-24',2021,2024),('ALL',2015,2024)]
def res(pred,k,line=None):
    line=line if line is not None else G['spread_line' if k=='m' else 'total_line']
    y=G['margin' if k=='m' else 'total']
    r=np.sign(pred-line)*np.sign(y-line); r=r.astype(float); r[pred.isna()]=np.nan
    return r   # +1 win -1 loss 0 push
def rec(r,mask=None):
    r=r if mask is None else r[mask]
    w=int((r>0).sum());l=int((r<0).sum()); return f"{w}-{l} {100*w/max(1,w+l):.1f}%"
def table(preds,k,blocks=BL+SEL,common=True):
    R={n:res(p,k) for n,p in preds.items()}
    ok=np.ones(len(G),bool)
    if common:
        for r in R.values(): ok&=r.notna().values
    out=pd.DataFrame({b:{n:rec(r,ok&G.season.between(a,c).values) for n,r in R.items()} for b,a,c in blocks})
    print(out.to_string()); return R
def flips(base,new,k):
    a,b=res(base,k),res(new,k); f=(a*b<0)
    return {bn:rec(b,f&G.season.between(x,y)) for bn,x,y in BL+SEL}
