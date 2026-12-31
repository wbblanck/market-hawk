from common import *
from scipy import stats
g=games(); ms=['ridge','xgb','huber']
for k,line,res,y in [('m','spread_line','rm','margin'),('t','total_line','rt','total')]:
    print('=====',k)
    for s in ['tue','d1']: row(f'{s} double dip',g[f'{s}_dd__{k}']-g[line],g[res],g.season)
    row('wx double dip',g[f'wx_dd__{k}']-g[line],g[res],g.season,blocks=[(2019,2020),(2021,2024)])
    E=np.column_stack([g[f'd1_{m}__{k}']-g[y] for m in ms]); D=np.column_stack([g[f'd1_{m}__{k}']-g[line] for m in ms]); R=g[res].values
    print('err corr\n',np.corrcoef(E.T).round(3)); print('edge corr\n',np.corrcoef(D.T).round(3))
    print('eig share of edges',(np.linalg.eigvalsh(np.cov(D.T))/np.trace(np.cov(D.T))).round(4))
    dd=D@np.array([.25,.5,.25])
    print('RMSE each',np.sqrt((E**2).mean(0)).round(3),'dd',np.sqrt(((dd+g[line]-g[y])**2).mean()).round(3),'line',np.sqrt((R**2).mean()).round(3))
    # optimal weights (sum 1) in sample
    C=np.cov(E.T);w=np.linalg.solve(C,np.ones(3));w/=w.sum();print('oracle min-var weights',w.round(2),'rmse',np.sqrt(w@C@w).round(3))
    X=D-D.mean(0);b,*_=np.linalg.lstsq(X,R-R.mean(),rcond=None);r2=1-((R-R.mean()-X@b)**2).sum()/((R-R.mean())**2).sum()
    rho=np.corrcoef(dd,R)[0,1]
    f=lambda r:.5+np.arcsin(r)/np.pi
    print(f'corr(dd edge,resid)={rho:.4f}->win {f(rho):.4f}; in-sample best linear R={np.sqrt(r2):.4f}->win {f(np.sqrt(r2)):.4f}; chance R={np.sqrt(3/len(R)):.4f}; coef {b.round(3)}')
    print('sd edge',dd.std().round(2),'sd resid',R.std().round(2),'slope',(rho*R.std()/dd.std()).round(3))
    print('bias: mean edge',dd.mean().round(3),'mean resid',R.mean().round(3),'median resid',np.median(R),'share pick pos',(dd>0).mean().round(3),'share res pos',(R>0).sum()/(R!=0).sum())
    q=pd.qcut(np.abs(dd),5,labels=False)
    for i in range(5): row(f' |edge| q{i+1} mean{np.abs(dd)[q==i].mean():.2f}',dd,R,g.season,q==i)
    for sgn,n in [(1,'picks home/over'),(-1,'picks away/under')]: row(n,dd,R,g.season,np.sign(dd)==sgn)
    n=(np.sign(D)==np.sign(D[:,[1]])).all(1); row('all three agree',dd,R,g.season,n); row('split',dd,R,g.season,~n); print('agree share',n.mean())
