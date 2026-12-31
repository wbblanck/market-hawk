import pandas as pd,numpy as np
S='/home/user/panel/shared/'
def load():
    g=pd.read_parquet(S+'games.parquet')
    f=pd.read_parquet(S+'features.parquet')
    dup=[c for c in f.columns if c in g.columns and c!='game_id']
    g=g.merge(f.drop(columns=dup),on='game_id',how='left')
    for s in ['tue','d1','wx']:
        for k in 'mt':
            g[f'{s}_dd__{k}']=.25*g[f'{s}_ridge__{k}']+.5*g[f'{s}_xgb__{k}']+.25*g[f'{s}_huber__{k}']
    for k in 'mt':
        g[f'tue_c5__{k}']=g[[f'tue_{m}__{k}' for m in ['ridge','xgb','huber','shallow']]].mean(axis=1)
        # best available day-before DD: weather version 2019+, else none
        g[f'best_dd__{k}']=g[f'wx_dd__{k}'].fillna(g[f'd1_dd__{k}'])
    return g
LINE={'m':'spread_line','t':'total_line'};RES={'m':'margin','t':'total'}
def wl(pred,g,k,mask=None):
    """win/loss array: 1 win,0 loss,nan push/no pick"""
    p=np.asarray(pred,float);l=g[LINE[k]].values;r=g[RES[k]].values
    s=np.sign(p-l)*np.sign(r-l)
    o=np.where(s>0,1.,np.where(s<0,0.,np.nan));o[np.isnan(p)]=np.nan
    if mask is not None:o[~np.asarray(mask)]=np.nan
    return o
def rec(o):
    w=int(np.nansum(o==1));l=int(np.nansum(o==0));return f'{w}-{l} ({100*w/max(1,w+l):.1f}%)'
BL={'15-18':(2015,2018),'19-21':(2019,2021),'22-24':(2022,2024),'15-24':(2015,2024),'19-24':(2019,2024)}
def blocks(o,g):
    s=g.season.values
    return {b:rec(np.where((s>=a)&(s<=z),o,np.nan)) for b,(a,z) in BL.items()}
def ols(X,y,c):
    X=np.column_stack([np.ones(len(y)),X]);A=np.linalg.inv(X.T@X);b=A@X.T@y;e=y-X@b
    S=np.zeros((X.shape[1],)*2)
    for u in np.unique(c):
        v=X[c==u].T@e[c==u];S+=np.outer(v,v)
    V=A@S@A;return b,np.sqrt(np.diag(V))
