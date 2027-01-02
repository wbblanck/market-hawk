# walk-forward corrections: b fit each season on ALL earlier seasons, y-base ~ signals (no intercept unless stated)
from common import *
import warnings;warnings.filterwarnings('ignore')
pd.set_option('display.width',220)
D=pd.read_parquet('sig.parquet');D['s_qbchg']=(D.hq-D.hqu)+(D.aq-D.aqu);D['d_qbchg']=(D.hq-D.hqu)-(D.aq-D.aqu)
F=pd.read_parquet(S+'features.parquet')
for c in ['rec_wx_wind','rec_wx_wind_10','fc_wx_wind','fc_wx_wind_10','rec_wx_cold','fc_wx_cold','rec_wx_precip','fc_wx_precip']: D[c]=D.game_id.map(F.set_index('game_id')[c])
D['h_out']=D.game_id.map(F.set_index('game_id').home_qb_out)
R=D[D.game_type=='REG'].reset_index(drop=True)
Gs=G[['game_id','season','spread_line','total_line']+[c for c in G if c.endswith('dd__m') or c.endswith('dd__t')]].merge(D.drop(columns='season'),on='game_id',how='left')
def ols(X,y,k=1e-6): 
    ok=X.notna().all(axis=1)&y.notna();X=X[ok].values.astype(float);y=y[ok].values;return np.linalg.solve(X.T@X+k*np.eye(X.shape[1]),X.T@y)
def corr_dd(base,k,cols,start):      # signal learned on DD's own past misses
    o=pd.Series(np.nan,index=G.index)
    for s in range(start,2025):
        tr=(Gs.season<s)&Gs[base].notna();b=ols(Gs.loc[tr,cols],(Gs['y_margin' if k=='m' else 'y_total']-Gs[base])[tr]);te=Gs.season==s
        o[te]=Gs.loc[te,base]+Gs.loc[te,cols].fillna(0).values@b
    return o
def corr_line(base,k,cols,test=None,start=2015,lam=1.,only=False,verbose=False): # signal learned on past closing-line misses 2007+
    test=test or cols;o=pd.Series(np.nan,index=G.index);y=R['y_margin']-R.past_spread_line if k=='m' else R.y_total-R.past_total_line
    for s in range(start,2025):
        tr=(R.season<s)&(R.season>=2007);b=ols(R.loc[tr,cols],y[tr]);te=Gs.season==s
        if verbose and s in(2015,2019,2024):print('   ',s,dict(zip(cols,b.round(2))))
        adj=lam*(Gs.loc[te,test].fillna(0).values@b);o[te]=(G['spread_line' if k=='m' else 'total_line'][te] if only else Gs.loc[te,base])+adj
    return o
if __name__=='__main__':
    print('TOTAL, QB change, Tues+day-before bases, 2016-24')
    for b in('tue_dd__t','d1_dd__t'):
        p={'DD':G[b].where(G.season>=2016),'DD+qb(own misses)':corr_dd(b,'t',['s_qbchg'],2016),'DD+qb(line misses)':corr_line(b,'t',['s_qbchg'],verbose=b[0]=='t')};table(p,'t')
        print(' changed sides:',flips(p['DD'],p['DD+qb(own misses)'],'t'))
    print('SPREAD, QB change')
    for b in('tue_dd__m','d1_dd__m'):
        p={'DD':G[b].where(G.season>=2016),'DD+qb(own)':corr_dd(b,'m',['d_qbchg'],2016),'DD+qb(line)':corr_line(b,'m',['d_qbchg'],verbose=b[0]=='t'),
           'DD+succ(own)':corr_dd(b,'m',['d_nsucc'],2016),'DD+succ(line)':corr_line(b,'m',['d_nsucc']),'DD+qb+succ(own)':corr_dd(b,'m',['d_qbchg','d_nsucc'],2016)};table(p,'m')
        print(' changed sides qb:',flips(p['DD'],p['DD+qb(own)'],'m'));print(' succ:',flips(p['DD'],p['DD+succ(own)'],'m'))
    print('TOTAL wind 2019-24')
    wr,wf=['rec_wx_wind'],['fc_wx_wind']
    p={'d1 DD':G.d1_dd__t.where(G.season>=2019),'wx DD':G.wx_dd__t,'d1+wind(line)':corr_line('d1_dd__t','t',wr,wf,2019,verbose=True),'wx+wind(line)':corr_line('wx_dd__t','t',wr,wf,2019),
       'wx+wind+qb(line)':corr_line('wx_dd__t','t',wr+['s_qbchg'],wf+['s_qbchg'],2019),'wx+qb(line)':corr_line('wx_dd__t','t',['s_qbchg'],None,2019),'d1+wind+qb(line)':corr_line('d1_dd__t','t',wr+['s_qbchg'],wf+['s_qbchg'],2019)}
    table(p,'t');print(' changed wx->wx+wind+qb',flips(p['wx DD'],p['wx+wind+qb(line)'],'t'))
    w=(Gs.fc_wx_wind);y=res(G.wx_dd__t,'t');u=pd.Series(np.sign(G.total_line-G.total),index=G.index)
    for lo in(5,8,10,12,15): 
        m=w>=lo;print('wind excess>=',lo,m.sum(),'under',{n:rec(u,m&G.season.between(a,b)) for n,a,b in(('19-21',2019,2021),('22-24',2022,2024))},'wxDD',rec(y,m),'wxDD under pct',(G.wx_dd__t<G.total_line)[m].mean().round(2))
