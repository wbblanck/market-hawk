# totals candidates; own weather-vs-line model trained only on past recorded weather
from lib import *
g=load();f=pd.read_parquet(S+'features.parquet');f=f[f.game_type=='REG'].copy()
f['r']=f.y_total-f.past_total_line
f=f.sort_values('prediction_time_utc').reset_index(drop=True)
rec_=['outdoor','wind','cold','precip']
def feats(d,p):
    o=d[f'{p}_wx_outdoor'].fillna(0).values
    return np.column_stack([o]+[d[f'{p}_wx_{c}'].fillna(0).values*o for c in ['wind','cold','precip']]).astype(float)
def walk(clip,start,alpha=0,cols=(0,1,2,3),decay=None,intercept='fit'):
    """fit residual-vs-line ~ recorded weather on games finished before each test season; score with forecasts"""
    out=pd.Series(np.nan,index=f.game_id);B={}
    for y in range(2019,2025):
        te=f.season==y;t0=f.prediction_time_utc[te].min()
        tr=(f.label_available_at_utc<t0)&(f.season>=start)&~((f.rec_wx_outdoor==1)&f.rec_wx_wind.isna())
        X=feats(f[tr],'rec')[:,cols];r=f.r[tr].clip(-clip,clip).values
        mu=X.mean(0);w=np.ones(len(r)) if decay is None else .5**((y-f.season[tr].values)/decay)
        A=np.column_stack([np.ones(len(r)),X-mu]);P=np.diag([0]+[alpha]*len(cols))
        b=np.linalg.solve(A.T@(A*w[:,None])+P,A.T@(w*r));Xt=feats(f[te],'fc')[:,cols]
        c=0 if intercept=='zero' else b[0]
        out[f.game_id[te]]=c+(Xt-mu)@b[1:];B[y]=b.round(2)
    return out,B
if __name__=='__main__':
    m=g.season>=2019;inc=g.wx_dd__t-g.d1_dd__t;L=g.total_line
    base=wl(g.wx_dd__t,g,'t')
    def show(n,p):
        o=wl(p,g,'t');d=(o!=base)&~np.isnan(o)&~np.isnan(base);x=blocks(o,g)
        print(f'{n:34s}',x['19-21'],x['22-24'],x['19-24'],f'changed {d.sum()} won {int((o[d]==1).sum())} | overs picked {np.nanmean((p>L)[m]):.2f}')
        return o
    show('DD+wx',g.wx_dd__t);show('all under',L.where(m)-1)
    show('inc only',L+inc);show('.25 football+inc',L+.25*(g.d1_dd__t-L)+inc)
    for nm in ['ridge','xgb','huber']:show('inc only '+nm,L+g[f'wx_{nm}__t']-g[f'd1_{nm}__t'])
    for kw in [dict(clip=99,start=2006),dict(clip=99,start=2011),dict(clip=14,start=2006),dict(clip=14,start=2011),dict(clip=14,start=2006,intercept='zero'),dict(clip=14,start=2006,cols=(0,1)),dict(clip=14,start=2006,cols=(1,)),dict(clip=14,start=2006,cols=(1,3))]:
        o,B=walk(**kw);z=g.game_id.map(o)
        show(str(kw)[:33],L+z);print('     coef 2019',B[2019],'2024',B[2024],'slope',(lambda b:(b[0][1].round(2),(b[0][1]/b[1][1]).round(1)))(ols(z[m].values,(g.total-L)[m].values,(g.season*100+g.week)[m].values)))
    # inc: indoor/outdoor split and size
    o=wl(L+inc,g,'t');out=g.fc_wx_outdoor==1
    print('inc-only outdoor',rec(o[m&out]),'indoor',rec(o[m&~out]),'| outdoor overs',rec(o[m&out&(inc>0)]),'outdoor unders',rec(o[m&out&(inc<0)]))
    ob=base;print('DD outdoor',rec(ob[m&out]),'indoor',rec(ob[m&~out]))
    q=(inc.abs()>=1)&m;print('|inc|>=1',rec(o[q]),'DD same',rec(base[q]),'unders',rec(o[q&(inc<0)]),'overs',rec(o[q&(inc>0)]))
    for a,z in [(2019,2021),(2022,2024)]:print(a,'inc<=-1',rec(o[(inc<=-1)&g.season.between(a,z)]))
    # override: only flip football pick when |inc|>=c (few changes)
    for c in [.5,.75,1,1.5]:show(f'DD unless |inc|>={c}',(g.wx_dd__t).where(inc.abs()<c,L+inc))
    # pre2019 dome overs
    r=f.r;dm=f.is_dome==1
    for a,z in [(2006,2010),(2011,2014),(2015,2018),(2019,2021),(2022,2024)]:
        k=dm&f.season.between(a,z);print('dome over',a,(r[k]>0).sum(),(r[k]<0).sum(),end=' ; ')
    print()
    # permutation: shuffle increments among games in the same season -> null distribution of inc-only & K=2 records
    rng=np.random.default_rng(1);M=g[m&inc.notna()];I=inc[M.index].values;yy=np.sign(M.total-M.total_line).values;s=M.season.values;obs=(np.sign(I)*yy).sum()
    N=[]
    for _ in range(4000):
        p=I.copy()
        for u in np.unique(s):
            j=np.where(s==u)[0];p[j]=I[rng.permutation(j)]
        N.append((np.sign(p)*yy).sum())
    print('perm p inc-only',np.mean(np.array(N)>=obs))
