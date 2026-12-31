# grid chosen on 2007-2014 only, then graded on 2015-2024
from memory_lib import *
f=load(); tr=(f.season>=2007)&(f.season<=2014); te=f.season>=2015
for nm,col,sgn,init,res,sg in [('SPREAD market memory','past_spread_line',-1,2.3,'rm',1),('TOTAL market memory','past_total_line',1,43.,'rt',1),('SPREAD result fade','rm',-1,0.,'rm',-1),('TOTAL result fade','rt',1,0.,'rt',-1)]:
    L=[]
    for k in (.1,.2,.3,.4,.5,.6,.7,.8,1.):
        for c in (.3,.5,.7):
            m=memory(f,col,sgn,k,c,init); e=(m-f[col]) if sg>0 else -m
            w,l=rec(e,f[res],tr); W2,L2=rec(e,f[res],te); L.append((w/(w+l),k,c,W2/(W2+L2),e))
    L.sort(key=lambda t:-t[0]); a=np.array([t[:4] for t in L])
    print(f'\n{nm}: 27 settings. 2007-14 mean {a[:,0].mean():.4f}; 2015-24 mean {a[:,3].mean():.4f} min {a[:,3].min():.4f} max {a[:,3].max():.4f}; settings >50% in 2015-24: {(a[:,3]>.5).sum()}')
    for t in L[:3]: row(f' k={t[1]} carry={t[2]}',t[4],f[res],f.season,blocks=B)
