from common import *
D=pd.read_parquet('sig.parquet').drop(columns=['season','week','div_game','home_rest','away_rest'])
X=G.merge(D,on='game_id',how='left');assert (X.game_id==G.game_id).all()
L=pd.read_parquet(S+'features.parquet')
X['d_qbchg']=(X.hq-X.hqu)-(X.aq-X.aqu);X['s_qbchg']=(X.hq-X.hqu)+(X.aq-X.aqu)
X['one']=1.;X['rest']=X.home_rest.clip(4,11)-X.away_rest.clip(4,11);X['bye']=(X.home_rest>=13)*1.-(X.away_rest>=13)*1.
X['short']=((X.home_rest<=5)|(X.away_rest<=5))*1.
X['fav']=np.sign(X.d1_dd__m)*1.;X['fav_div']=X.fav*X.div_game;X['fav_late']=X.fav*(X.week>=15);X['fav_early']=X.fav*(X.week<=4)
west=['LV','LAC','SF','SEA','ARI','LA','OAK','SD'];east1=pd.to_numeric(X.gametime.str[:2])<=13
X['west1pm']=(X.away_team.isin(west)&east1&~X.home_team.isin(west))*1.
X['luck']=X.d_nepa-X.d_nsucc*(X.d_nepa.std()/X.d_nsucc.std());X['lucksum']=X.s_sepa-X.s_ssucc*(X.s_sepa.std()/X.s_ssucc.std())
X['prime']=(pd.to_numeric(X.gametime.str[:2])>=19)*1.;X['early']=(X.week<=4)*1.;X['late']=(X.week>=14)*1.
X['absm']=X.d1_dd__m.abs();X['total_hi']=X.d1_dd__t;X['open_wind']=X.fc_wx_wind
X['rookcoach']=0
gapm=X.d1_dd__m-X.spread_line;gapt=X.d1_dd__t-X.total_line
M=['one','d_qbchg','luck','d_nsucc','d_nrush','d_ptsmepa','d_ats1','d_ats4','d_ats16','d_m1','rest','bye','west1pm','fav','fav_div','fav_early','fav_late','d_plays','d_pr']
T=['one','s_plays','s_pr','lucksum','s_ssucc','s_totmepa','s_qbchg','s_ou1','s_ou4','s_ou16','lg_ou64','div_game','short','prime','early','late','absm','total_hi','open_wind','is_dome']
import warnings;warnings.filterwarnings('ignore')
def sl(x,y,o):
    ok=x.notna()&y.notna();x,y=x[ok],y[ok]
    if o: b=(x*y).sum()/(x*x).sum();e=y-b*x;return b*x.std() if x.std()>0 else b, b/np.sqrt((e**2).sum()/(len(x)-1)/(x*x).sum())
    b,a=np.polyfit(x,y,1);e=y-a-b*x;return b*x.std(),b/np.sqrt((e**2).sum()/(len(x)-2)/((x-x.mean())**2).sum())
a=X.season<=2020;b=~a
for nm,sg,dd,li,y in(('SPREAD',M,'d1_dd__m','spread_line','margin'),('TOTAL',T,'d1_dd__t','total_line','total')):
    rows=[]
    for s in sg:
        o=s in('one','fav','fav_div','fav_late','fav_early','bye')
        r={'sig':s}
        for n,mk in(('SEL',a),('CHK',b)):
            for q,p in(('DD',dd),('LINE',li)):
                c,t=sl(X[s][mk].astype(float),(X[y]-X[p])[mk],o);r[f'{n}_{q}']=f'{c:+.2f} (t{t:+.1f})'
        rows.append(r)
    print(nm);print(pd.DataFrame(rows).to_string(index=False))
