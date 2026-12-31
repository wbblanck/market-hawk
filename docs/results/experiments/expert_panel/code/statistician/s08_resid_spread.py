# stress test of "Line-miss ridge" for spreads: untouched 2010-14 seasons, ablation, sides, permutation, clip/alpha/window sensitivity
from lib import *
g=load();f=pd.read_parquet(S+'features.parquet');f=f[f.game_type=='REG'].reset_index(drop=True)
D=lambda a:f['home_'+a]-f['away_'+a]
B=['elo','pf_l8','pa_l8','off_epa_ewm','def_epa_ewm','off_pass_epa_ewm','def_pass_epa_ewm','qb_epa','qb_out','rest']
Z=pd.DataFrame({a:D(a) for a in B}).assign(line=f.past_spread_line,kal=f.kalman-f.past_spread_line,neutral=f.neutral,div=f.div_game)
Y=f.y_margin-f.past_spread_line
def run(cols,al=1000,clip=14,Y=Y,icpt=True,win=None,y0=2010):
    out=np.full(len(f),np.nan);co={}
    for s in range(y0,2025):
        te=(f.season==s).values;tr=(f.label_available_at_utc<f.prediction_time_utc[te].min()).values
        if win:tr=tr&(f.season>=s-win).values
        X=Z[cols];X=X.fillna(X[tr].mean());X=((X-X[tr].mean())/(X[tr].std()+1e-9)).values;r=Y.clip(-clip,clip).values;c=r[tr].mean() if icpt else 0
        w=np.linalg.solve(X[tr].T@X[tr]+al*np.eye(X.shape[1]),X[tr].T@(r[tr]-r[tr].mean()));out[te]=c+X[te]@w;co[s]=w
    return out,co
yy=np.sign(Y).values
def rc(o,a,z,extra=True):
    q=f.season.between(a,z).values&extra&(yy!=0)&~np.isnan(o);w=(np.sign(o)==yy)[q];return f'{w.sum()}-{(~w).sum()} ({100*w.mean():.1f}%)'
def pr(n,o):print(f'{n:26s}',*[f'{a%100}-{z%100}: '+rc(o,a,z) for a,z in [(2010,2014),(2015,2018),(2019,2021),(2022,2024),(2010,2024)]],f'home {np.nanmean(o>0):.2f}')
if __name__=='__main__':
    A=list(Z.columns);o,co=run(A);pr('all a=1000',o)
    print(pd.DataFrame(co,index=A)[[2010,2015,2019,2022,2024]].round(2).to_string())
    for al in [100,300,3000]:pr(f'alpha {al}',run(A,al)[0])
    for c in [7,10,99]:pr(f'clip {c}',run(A,clip=c)[0])
    pr('no intercept',run(A,icpt=False)[0]);pr('last 6 seasons',run(A,win=6)[0])
    for d in [['line'],['kal'],['line','kal'],['qb_epa','qb_out'],['off_epa_ewm','def_epa_ewm','off_pass_epa_ewm','def_pass_epa_ewm'],['elo','pf_l8','pa_l8'],['rest','neutral','div']]:pr('drop '+'+'.join(d)[:20],run([a for a in A if a not in d])[0])
    ln=f.past_spread_line.values
    for lab,q in [('home pick',o>0),('away pick',o<0),('fav pick',np.sign(o)==np.sign(ln)),('dog pick',np.sign(o)==-np.sign(ln)),('|o|>=1',np.abs(o)>=1),('|o|<1',np.abs(o)<1)]:print(lab,rc(o,2010,2014,q),rc(o,2015,2024,q))
    b,se=ols(o[f.season>=2015],Y[f.season>=2015].values,(f.season*100+f.week)[f.season>=2015].values);print('slope 2015-24',b.round(2),(b/se).round(1))
    q=((f.season>=2010)&(f.season<2015)).values;b,se=ols(o[q],Y[q].values,(f.season*100+f.week)[q].values);print('slope 2010-14',b.round(2),(b/se).round(1))
    dd=(g.set_index('game_id').d1_dd__m.reindex(f.game_id).values-ln);q=~np.isnan(dd);same=np.sign(dd)==np.sign(o)
    print('vs DD 15-24: agree',rc(o,2015,2024,same&q),'disagree(new wins)',rc(o,2015,2024,~same&q))
    pr('new + .09*DD edge',np.where(q,o+.09*dd,np.nan));pr('DD',np.where(q,dd,np.nan))
    # null: shuffle result-minus-line within season, rerun whole procedure
    rng=np.random.default_rng(0);k=f.season.between(2015,2024).values;ob=np.mean((np.sign(o)==yy)[k&(yy!=0)]);n=[]
    for _ in range(300):
        P=Y.values.copy()
        for s in f.season.unique():
            j=np.where(f.season==s)[0];P[j]=P[rng.permutation(j)]
        oo=run(A,Y=pd.Series(P),y0=2015)[0];n.append(np.mean((np.sign(oo)==np.sign(P))[k&(P!=0)]))
    print('obs',ob.round(4),'null mean',np.mean(n).round(4),'sd',np.std(n).round(4),'p',np.mean(np.array(n)>=ob))
