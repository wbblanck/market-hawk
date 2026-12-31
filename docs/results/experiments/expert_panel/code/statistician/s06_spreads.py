# spread candidates: which single terms explain margin-minus-line; then fixed rules
from lib import *
g=load();f=pd.read_parquet(S+'features.parquet');f=f[f.game_type=='REG']
g=g.sort_values(['season','week','prediction_time_utc','game_id']).reset_index(drop=True)
y=(g.margin-g.spread_line);wk=(g.season*100+g.week).values;x=g.d1_dd__m-g.spread_line
# persistent team disagreement: mean of past x (team perspective) over last n games using past lines
def persist(col,n,same=True):
    H={};o=np.zeros(len(g));order=g.sort_values('prediction_time_utc').index
    # batch by week so nothing from the same week leaks
    for w,ix in g.groupby(['season','week'],sort=True).groups.items():
        for i in ix:
            a=[v for s,v in H.get(g.home_team[i],[]) if (s==w[0] or not same)][-n:];b=[v for s,v in H.get(g.away_team[i],[]) if (s==w[0] or not same)][-n:]
            o[i]=(sum(a)/(len(a)+2) if a else 0)-(sum(b)/(len(b)+2) if b else 0)
        for i in ix:
            H.setdefault(g.home_team[i],[]).append((w[0],col[i]));H.setdefault(g.away_team[i],[]).append((w[0],-col[i]))
    return o
g['pers']=persist(x,8);g['ats']=persist(y,8)
g['novel']=x-g.pers
# line movement of market opinion: recent surprise (elo) etc
C={'x':x,'pers':g.pers,'ats_last8':g.ats,'spread':g.spread_line,'rest':g.rest_diff,'div*spread':g.div_game*g.spread_line,'qb_out':g.home_qb_out.fillna(0)-g.away_qb_out.fillna(0),'qb_epa':g.home_qb_epa.fillna(0)-g.away_qb_epa.fillna(0),'elo-ridge':g.d1_elo__m-g.d1_ridge__m,'wxinc':(g.wx_dd__m-g.d1_dd__m).fillna(0),'xgb-ridge':g.d1_xgb__m-g.d1_ridge__m,'epa_off':(g.home_off_epa_ewm-g.away_off_epa_ewm),'epa_def':(g.home_def_epa_ewm-g.away_def_epa_ewm)}
for n,v in C.items():
    s=[]
    for a,z in [(2015,2024),(2015,2018),(2019,2021),(2022,2024)]:
        m=(g.season.between(a,z)&pd.Series(np.asarray(v)).notna()).values
        if np.nanstd(np.asarray(v)[m])==0:s.append('--');continue
        b,se=ols(np.column_stack([x[m],np.asarray(v)[m]]) if n!='x' else x[m].values,y[m].values,wk[m]);s.append(f'{b[-1]:+.2f}(t{b[-1]/se[-1]:+.1f})')
    print(f'{n:18s}',s)
base=wl(g.d1_dd__m,g,'m');base2=wl(g.tue_dd__m,g,'m')
def show(n,p,b=base):
    o=wl(p,g,'m');d=(o!=b)&~np.isnan(o)&~np.isnan(b);X=blocks(o,g);print(f'{n:34s}',X['15-18'],X['19-21'],X['22-24'],X['15-24'],f'changed {d.sum()} won {int((o[d]==1).sum())}')
show('d1 DD',g.d1_dd__m)
# rolling debias (previous weeks only)
def roll(e,n):
    e=pd.Series(e);wkm=pd.Series(wk);o=np.zeros(len(g))
    for w in np.unique(wk):
        p=e[wkm<w].tail(n);o[(wkm==w).values]=p.mean() if len(p)>=min(n,100) else 0
    return o
for n in [128,256,512]:show(f'minus past mean(pred-line) n={n}',g.d1_dd__m-roll(x,n));
show('minus past mean(pred-result) 512',g.d1_dd__m-roll(g.d1_dd__m-g.margin,512))
for c in [.25,.5,1,1.5]:show(f'minus {c}',g.d1_dd__m-c)
show('minus persistent team gap',g.d1_dd__m-g.pers)
show('persistent only',g.spread_line+g.pers.where(g.pers!=0))
E5=g[['d1_ridge__m','d1_xgb__m','d1_huber__m','d1_elo__m','d1_kalman__m']]
show('mean5 (+elo,kalman)',E5.mean(axis=1));show('.75DD+.25kalman',.75*g.d1_dd__m+.25*g.d1_kalman__m);show('.5DD+.25elo+.25kal',.5*g.d1_dd__m+.25*g.d1_elo__m+.25*g.d1_kalman__m)
show('.75DD+.25ridge_basic',.75*g.d1_dd__m+.25*g.d1_ridge_basic__m)
show('all away',g.spread_line-1)
