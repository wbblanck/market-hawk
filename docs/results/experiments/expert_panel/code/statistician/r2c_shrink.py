# plant a true fade effect of known size, rerun the whole search; what planted size makes the reported 53.3% typical?
import sys;sys.argv=['x','0']
from r2b_search import *
def plant(Y,dl,rng):
    """flip results week by week so setting 12 (k .25, carry .3) fades correctly with prob .5+dl"""
    B=len(Y);R=np.zeros((len(T),B));c=np.zeros(B);prev=None;E0=np.zeros((B,n))
    for (se,w),ix in WK:
        if se!=prev:R*=.3;prev=se
        E=c+R[H[ix]]-R[A[ix]];y=Y[:,ix].T;fl=(np.sign(y)==np.sign(E))&(rng.random(y.shape)<2*dl);y=np.where(fl,-y,y);Y[:,ix]=y.T;E0[:,ix]=E.T
        d=y-E;R[H[ix]]+=.25*d;R[A[ix]]-=.25*d;c=c+.05*d.mean(0)
    return Y,E0
rng=np.random.default_rng(11);sr0=None;TOT={}
for dl in (0,.005,.01,.015,.02,.03):
    N=3000 if dl==0 else 1000;out=[]
    for b in range(N//50):
        Y=np.tile(y0,(50,1))
        for se in np.unique(s):
            j=np.where(s==se)[0]
            for i in range(50):Y[i,j]=y0[rng.permutation(j)]
        if dl:Y,_=plant(Y,dl,rng)
        M=memory(Y);SR=side(Y)
        for i in range(50):
            r=search(Y[i],M[i],SR[:,i]);r['plainvote']=rate(np.sign(dd)-np.sign(M[i][12])+np.sign(SR[2,i]),Y[i],E2);r['plainfade']=rate(-M[i][12],Y[i],E2);out.append(r)
    d=pd.DataFrame(out);TOT[dl]=d;print(f'planted {100*dl:.1f} | reported best mean {100*d.best.mean():.2f} p95 {100*d.best.quantile(.95):.2f} | searched vote mean {100*d.vote.mean():.2f} | pre-fixed vote {100*d.plainvote.mean():.2f} pre-fixed fade {100*d.plainfade.mean():.2f} | P(best>=53.31) {(d.best>=.53312).mean():.4f} P(vote>=53.31) {(d.vote>=.53312).mean():.4f} | P(best-dd>=2.63) {((d.best-d.dd)>=.0262).mean():.3f}',flush=True)
# prior-free reweight: which planted size explains reported 53.3 (+-0.3)?
w={k:((d.best-.5331).abs()<.003).mean() for k,d in TOT.items()};z=sum(w.values());print('relative support',{100*k:round(v/z,2) for k,v in w.items()},'support-weighted pre-fixed vote',round(100*sum(w[k]/z*TOT[k].plainvote.mean() for k in w),2))
