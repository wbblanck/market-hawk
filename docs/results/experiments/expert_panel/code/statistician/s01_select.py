# selection effect of best-of-35, DD vs c5 paired; replicates brief baselines
import itertools
from lib import *
g=load()
for s in ['tue','d1','wx']:
    for k in 'mt': print(s,k,blocks(wl(g[f'{s}_dd__{k}'],g,k),g))
M=['ridge','xgb','huber','shallow'];W=[w for w in itertools.product(range(5),repeat=4) if sum(w)==4];print(len(W))
O={}
for k in 'mt':
    P=g[[f'tue_{m}__{k}' for m in M]].values
    O[k]=np.array([wl(P@np.array(w)/4,g,k) for w in W])
dd=W.index((1,2,1,0));c5=W.index((1,1,1,1))
R={k:np.nansum(O[k]==1,1)/np.nansum(~np.isnan(O[k]),1) for k in 'mt'}
comb=(R['m']+R['t'])/2
o=np.argsort(-comb)
for i in o[:5]:print(W[i],R['m'][i].round(4),R['t'][i].round(4))
print('range',comb.min(),comb.max(),'rank dd',list(o).index(dd)+1,'rank c5',list(o).index(c5)+1)
for k in 'mt':
    d=O[k][dd]-O[k][c5];n=np.nansum(d!=0)-np.isnan(d).sum() if False else np.sum((d==1)|(d==-1))
    print(k,'c5',rec(O[k][c5]),'dd',rec(O[k][dd]),'disagree',n,'dd wins',np.sum(d==1))
# null: every weighting coin flip but same pick correlation -> flip each game's result sign at random
rng=np.random.default_rng(0);B=4000;mx=[];adv=[]
w=np.hstack([np.nan_to_num(O['m']*2-1),np.nan_to_num(O['t']*2-1)]);n=(w[0]!=0).sum()
fl=rng.choice([-1.,1.],size=(B,w.shape[1]));T=fl@w.T/n/2+.5
print('obs dd pooled',(w[dd].sum()/n/2+.5),'obs dd-c5',(w[dd]-w[c5]).sum()/n/2)
print('null: best35 mean',T.max(1).mean(),'best35 - c5 mean',(T.max(1)-T[:,c5]).mean(),'95%',np.quantile(T.max(1)-T[:,c5],.95),'P(best-c5>=obs)',((T.max(1)-T[:,c5])>=(w[dd]-w[c5]).sum()/n/2).mean())
# choose best weighting on earlier seasons, test next season
s=g.season.values
for k in 'mt':
    pk=[];
    for y in range(2018,2025):
        tr=s<y;r=np.nanmean(O[k][:,tr],1);pk.append(O[k][np.argmax(r)][s==y])
    a=np.concatenate(pk);print('walk-fwd best35',k,rec(a),'dd',rec(O[k][dd][s>=2018]),'c5',rec(O[k][c5][s>=2018]))
