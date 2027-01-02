# repeat the mathematician's whole spread search on shuffled seasons: signal hunt (either sign) -> 27-setting tuning on 2007-14 -> side ridge alpha -> best combination
import sys,time
from lib import *
from s06_spreads_persist import persist
NS=int(sys.argv[1]) if len(sys.argv)>1 else 400
f=pd.read_parquet(S+'features.parquet');f=f[f.game_type=='REG'].sort_values(['season','week','prediction_time_utc','game_id']).reset_index(drop=True)
g=load().set_index('game_id').reindex(f.game_id).reset_index()
FX={'STL':'LA','LAR':'LA','SD':'LAC','OAK':'LV'};sp=f.game_id.str.split('_',expand=True)
T={t:i for i,t in enumerate(sorted(set(sp[2].replace(FX))|set(sp[3].replace(FX))))};A=sp[2].replace(FX).map(T).values;H=sp[3].replace(FX).map(T).values
s=f.season.values;L=f.past_spread_line.values;y0=(f.y_margin-f.past_spread_line).values;n=len(f)
K=np.array([k/2 for k in (.1,.2,.3,.4,.5,.6,.7,.8,1.) for c in (.3,.5,.7)]);CR=np.array([c for k in range(9) for c in (.3,.5,.7)])
WK=list(f.groupby(['season','week'],sort=True).indices.items())
def memory(Y,sgn=-1,init=0.):
    """Y sims x games -> expected before week, sims x settings x games"""
    B=Y.shape[0];R=np.zeros((len(T),B,27));c=np.full((B,27),init);o=np.zeros((n,B,27),np.float32);prev=None
    for (se,w),ix in WK:
        if se!=prev:R*=CR;prev=se
        E=c+R[H[ix]]+sgn*R[A[ix]];o[ix]=E;d=Y[:,ix].T[:,:,None]-E
        R[H[ix]]+=K*d;R[A[ix]]+=sgn*K*d;c=c+.05*d.mean(0)
    return o.transpose(1,2,0)
bad={'game_id','season','game_type','y_margin','y_total','label_available_at_utc','prediction_time_utc'}
X0=f[[c for c in f if c not in bad and not c.startswith(('rec_','fc_'))]].astype(float)
AL=[300,1000,3000,10000,30000];HAT={}
for se in list(range(2012,2025)):
    tr=(s<se)&(s>=2007);te=s==se;md=X0[tr].median();a=X0[tr].fillna(md);mu,sd=a.mean(),a.std(ddof=0).replace(0,1);a=((a-mu)/sd).values;b=((X0[te].fillna(md)-mu)/sd).values
    HAT[se]=(tr,te,[b@np.linalg.solve(a.T@a+al*np.eye(a.shape[1]),a.T) for al in AL])
def side(Y):
    C=np.clip(Y,-21,21);o=np.full((5,)+Y.shape,np.nan,np.float32)
    for tr,te,hs in HAT.values():
        m=C[:,tr].mean(1,keepdims=True)
        for j,h in enumerate(hs):o[j][:,te]=m+(C[:,tr]-m)@h.T
    return o
old=memory(np.repeat(L[None],1,0),-1,2.3)[0]-L   # market memory, 27 settings (does not use results)
dd=(g.d1_dd__m-g.spread_line).values
fixed={'elo':(g.d1_elo__m-g.spread_line).values,'kal':(g.d1_kalman__m-g.spread_line).values,'rb':(g.d1_ridge_basic__m-g.spread_line).values}
for hl in (4,8):
    q=s>=2015;gg=g[q].reset_index(drop=True);v=np.full(n,np.nan);v[q]=persist(gg,dd[q],hl);fixed[f'pers{hl}']=v;fixed[f'fresh{hl}']=dd-v
E1=(s>=2007)&(s<=2014);E2=s>=2015;E3=(s>=2012)&(s<=2014)
def rate(p,y,m):
    z=np.sign(p[m])*np.sign(y[m]);return (z>0).sum()/max(1,(z!=0).sum())
def search(y,mem,sr):
    """mem 27 x games, sr 5 x games. returns dict"""
    j0=[3,9,15,21]                       # settings first looked at
    cand=[('mem',mem[j]) for j in j0]+[('old',old[j]) for j in (3,9,15,21)]+list(fixed.items())
    r=[(abs(rate(p,y,E2)-.5),k,1 if rate(p,y,E2)>=.5 else -1,p) for k,p in cand];_,k,sg,p=max(r,key=lambda t:t[0])
    if k in('mem','old'):
        M=mem if k=='mem' else old;p=max(M,key=lambda q:rate(sg*q,y,E1))
    x=sg*p;S1=max(sr,key=lambda q:rate(q,y,E3))
    sc=np.nanstd(dd[E2])/np.nanstd(x[E2]);sg_=np.sign
    C=[x]+[dd+w*x for w in (.25,.5,1,2,3,5)]+[sg_(dd)+sg_(x)+sg_(S1),sg_(dd)+sg_(x)+sg_(old[15]),dd+x*sc+S1*3]
    q=[rate(c,y,E2) for c in C];return dict(src=k,sign=sg,single=q[0],vote=q[7],best=max(q),dd=rate(dd,y,E2))
if __name__=='__main__':
    m=memory(y0[None])[0];sr=side(y0[None])[:,0]
    def R(p):return rec(wl(p[E2]+L[E2],g[E2].reset_index(drop=True),'m'))
    v=np.sign(dd)-np.sign(m[12])+np.sign(sr[2]);print('check fade',R(-m[12]),'side',R(sr[2]),'vote',R(v));print('real search',search(y0,m,sr))
    # non-search evidence: average setting before the seasons where it was spotted
    print('fade avg of 27, 2007-14',np.mean([rate(-q,y0,E1) for q in m]).round(4))
    # honest forward selection: sign, setting, combo chosen on seasons before each test season
    hit=[]
    for t in range(2018,2025):
        pm=(s>=2015)&(s<t);te=s==t;C=[]
        S1=sr[2]
        for sg in (1,-1):
            for P in list(m[[3,9,12,15,21]])+list(old[[3,9,15,21]])+list(fixed.values()):
                x=sg*P;C+=[x,dd+x,dd+3*x,np.sign(dd)+np.sign(x)+np.sign(S1)]
        b=max(C,key=lambda q:rate(q,y0,pm));z=np.sign(b[te])*np.sign(y0[te]);d=np.sign(dd[te])*np.sign(y0[te]);w=np.sign(v[te])*np.sign(y0[te]);hit.append([(z>0).sum(),(z<0).sum(),(d>0).sum(),(d<0).sum(),(w>0).sum(),(w<0).sum()])
    print('chosen on past only 2018-24 (W,L), DD, fixed vote',np.sum(hit,0))
    rng=np.random.default_rng(5);out=[];t0=time.time();B=50
    for b in range(NS//B):
        Y=np.tile(y0,(B,1))
        for se in np.unique(s):
            j=np.where(s==se)[0]
            for i in range(B):Y[i,j]=y0[rng.permutation(j)]
        M=memory(Y);SR=side(Y)
        out+=[search(Y[i],M[i],SR[:,i]) for i in range(B)]
    d=pd.DataFrame(out);print('sims',len(d),round(time.time()-t0),'s');print(d.describe().round(4).to_string());print(d.src.value_counts().to_dict())
    print('P(vote>=.5331)',(d.vote>=.5331).mean(),'P(best>=.5331)',(d.best>=.5331).mean(),'P(best-dd >= .0263)',((d.best-d.dd)>=.0263).mean(),'mean best-dd',(d.best-d.dd).mean(),'mean vote-dd',(d.vote-d.dd).mean())
