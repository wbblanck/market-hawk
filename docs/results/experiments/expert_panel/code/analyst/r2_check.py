# Round 2: independent rebuild of mathematician P1 + audit; statistician P1 vs wind rule
from common import *
import warnings;warnings.filterwarnings('ignore')
from sklearn.linear_model import Ridge
pd.set_option('display.width',240)
F=pd.read_parquet(S+'features.parquet').sort_values('prediction_time_utc').reset_index(drop=True)
A={'STL':'LA','SD':'LAC','OAK':'LV','LAR':'LA'}
F['a']=F.game_id.str.split('_').str[2].replace(A);F['h']=F.game_id.str.split('_').str[3].replace(A)
def fade(post=False,strict=False,delay=0):
    d=F if post else F[F.game_type=='REG'];r={};c=0.;out={}
    if not strict:
        for s,ds in d.groupby('season'):
            r={k:.3*v for k,v in r.items()}
            for w,g in ds.groupby('week'):
                e=np.array([c+r.get(h,0)-r.get(a,0) for h,a in zip(g.h,g.a)]);out.update(zip(g.game_id,e))
                miss=(g.y_margin-g.past_spread_line).values-e
                for h,a,m in zip(g.h,g.a,miss): r[h]=r.get(h,0)+.25*m;r[a]=r.get(a,0)-.25*m
                c+=.05*miss.mean()
        return out
    # strict: a week is absorbed only once every label in it was available before the individual game's prediction time
    for s,ds in d.groupby('season'):
        r={k:.3*v for k,v in r.items()};pend=[]
        def absorb(P):
            nonlocal_c=0
            miss=[(m-l)-e for h,a,m,l,e in P]
            for (h,a,*_),m in zip(P,miss): r[h]=r.get(h,0)+.25*m;r[a]=r.get(a,0)-.25*m
            return .05*np.mean(miss)
        for w,g in ds.groupby('week'):
            P=[]
            for x in g.sort_values('prediction_time_utc').itertuples():
                while pend and pend[0][0]<x.prediction_time_utc: c+=absorb(pend.pop(0)[1])
                e=c+r.get(x.h,0)-r.get(x.a,0);out[x.game_id]=e;P.append((x.h,x.a,x.y_margin,x.past_spread_line,e))
            pend.append((g.label_available_at_utc.max(),P))
        for _,P in pend: c+=absorb(P)
    return out
cols=[c for c in F.columns if c not in('game_id','season','game_type','a','h','y_margin','y_total','label_available_at_utc','prediction_time_utc','past_spread_line','past_total_line') and 'wx' not in c]
def side(post=False,line=('past_spread_line',),k='m'):
    y='y_margin' if k=='m' else 'y_total';l='past_spread_line' if k=='m' else 'past_total_line';o={};C=cols+list(line)
    for s in range(2015,2025):
        tr=F.season.between(2007,s-1)&((F.game_type=='REG')|post);te=(F.season==s)&(F.game_type=='REG')
        X,B=F.loc[tr,C].astype(float),F.loc[te,C].astype(float);md=X.median();X,B=X.fillna(md),B.fillna(md);mu,sd=X.mean(),X.std().replace(0,1)
        o.update(zip(F.game_id[te],Ridge(alpha=3000).fit((X-mu)/sd,(F[y]-F[l])[tr].clip(-21,21)).predict((B-mu)/sd)))
    return o
mp=lambda d:G.game_id.map(d)
SL=G.spread_line;B3=[('15-17',2015,2017),('18-20',2018,2020),('21-24',2021,2024),('23-24',2023,2024),('ALL',2015,2024)]
g=np.sign(G.d1_dd__m-SL)
if __name__=='__main__':
    q={'DD':g}
    fs={}
    for n,kw in(('REG',{}),('REG strict times',dict(strict=True)),('+post',dict(post=True))): fs[n]=-np.sign(mp(fade(**kw)));q['fade '+n]=fs[n]
    ss={}
    for n,kw in(('REG',{}),('+post',dict(post=True)),('REG both lines',dict(line=('past_spread_line','past_total_line')))): ss[n]=np.sign(mp(side(**kw)));q['side '+n]=ss[n]
    for a in fs:
        for b in ss: q[f'vote {a}|{b}']=np.sign(g+fs[a]+ss[b])
    q['vote Tuesday DD']=np.sign(np.sign(G.tue_dd__m-SL)+fs['REG strict times']+ss['REG'])
    q['vote w/ my ridge']=np.sign(g+fs['REG']+np.sign(pd.read_parquet('miss.parquet')['base_3000__m']))
    q['always away']=pd.Series(-1.,index=G.index)
    table({k:SL+v for k,v in q.items()},'m',B3)
    v=q['vote REG strict times|REG'];r=res(SL+v,'m');print('vote by yr',{int(y):rec(r,G.season==y) for y in range(2015,2025)})
    print('picks differing strict vs plain fade',int((fs['REG']!=fs['REG strict times']).sum()),'| away share fade',(fs['REG']<0).mean().round(3),'vote',(v<0).mean().round(3))
    print('vote flips vs DD',flips(G.d1_dd__m,SL+v,'m'))
    # line-early audit: score with half-point worse line on every pick
    y=G.margin;print('vote with line .5 worse',rec(np.sign((y-(SL+.5*v))*v)))
    f=F[F.game_type=='REG'];e=f.game_id.map(fade());rr=np.sign((f.y_margin-f.past_spread_line)*-e);print('fade by era',{f'{a}-{b}':rec(rr,f.season.between(a,b)) for a,b in((2007,2010),(2011,2014),(2015,2018),(2019,2022),(2023,2024))})
    # totals
    TL=G.total_line;inc=G.wx_dd__t-G.d1_dd__t;P1=.13*(G.d1_dd__t-TL)+1.56*inc;wind=mp(F.set_index('game_id').fc_wx_wind);out=mp(F.set_index('game_id').fc_wx_outdoor)
    ok=P1.notna();W=pd.Series(np.where(wind>=10,-1.,np.sign(G.d1_dd__t-TL)),index=G.index).where(ok);WW=pd.Series(np.where(wind>=10,-1.,np.sign(G.wx_dd__t-TL)),index=G.index).where(ok)
    T={'DD':np.sign(G.d1_dd__t-TL).where(ok),'wxDD':np.sign(G.wx_dd__t-TL),'my wind rule':W,'wxDD+wind':WW,'stat P1':np.sign(P1),'stat P1+wind':pd.Series(np.where(wind>=10,-1.,np.sign(P1)),index=G.index).where(ok),'over unless wind>=10':pd.Series(np.where(wind>=10,-1.,1.),index=G.index).where(ok)}
    BT=[('19-21',2019,2021),('22-24',2022,2024),('23-24',2023,2024),('2024',2024,2024),('ALL',2019,2024)];TT={k:TL+v for k,v in T.items()};table(TT,'t',BT)
    seg={'wind>=10':wind>=10,'outdoor 5-10':(out==1)&wind.between(5,9.9999),'outdoor <5':(out==1)&(wind<5),'indoor':out==0}
    print(pd.DataFrame({s:{k:rec(res(v,'t'),m) for k,v in TT.items()} for s,m in seg.items()}).to_string())
    print('P1 under share by segment',{s:round((P1<0)[m&ok].mean(),2) for s,m in seg.items()});print('mean increment',{s:round(inc[m].mean(),2) for s,m in seg.items()})
    print('changed: wind rule -> P1',{n:v for n,v in [('all',flips(TT['my wind rule'],TT['stat P1'],'t')['ALL']),('chk22-24',rec(res(TT['stat P1'],'t'),(np.sign(P1)!=W)&(G.season>=2022)))]})
