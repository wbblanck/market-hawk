# point-in-time football signals for every 2006-2024 game; every rolling value uses only games on an earlier date
from common import *
F=pd.read_parquet(S+'features.parquet');T=pd.read_parquet(S+'team_game_epa.parquet');Q=pd.read_parquet(S+'qb_game.parquet')
F['home_team']=F.game_id.str.split('_').str[3];F['away_team']=F.game_id.str.split('_').str[2]
F=F.sort_values('prediction_time_utc').reset_index(drop=True)
when=F.set_index('game_id').prediction_time_utc
# team keys in the game_id may be historical abbreviations
A={'STL':'LA','SD':'LAC','OAK':'LV','LAR':'LA'}
nm=lambda s:s.replace(A)
F['home_team']=nm(F.home_team);F['away_team']=nm(F.away_team);T['team']=nm(T.team);Q['team']=nm(Q.team)
h=F[['game_id','season','home_team','y_margin','y_total','past_spread_line','past_total_line']].copy();h.columns=['game_id','season','team','m','tot','sl','tl']
a=h.copy();a['team']=F.away_team;a['m']*=-1;a['sl']*=-1
L=pd.concat([h,a]).merge(T.drop(columns='season'),on=['game_id','team'],how='left')
L['t']=L.game_id.map(when);L['ats']=L.m-L.sl;L['ou']=L.tot-L.tl
L['pts']=(L.tot+L.m)/2;L['opp']=(L.tot-L.m)/2
L['plays']=L.plays_off+L.plays_def;L['ptsmepa']=(L.m)-(L.epa_off-L.epa_def)
L['totmepa']=L.tot-(L.epa_off+L.epa_def)
L['pr']=L.pass_plays_off/(L.pass_plays_off+L.rush_plays_off)
L['nepa']=L.epa_off/L.plays_off-L.epa_def/L.plays_def;L['nsucc']=L.succ_off/L.plays_off-L.succ_def/L.plays_def
L['sepa']=L.epa_off/L.plays_off+L.epa_def/L.plays_def;L['ssucc']=L.succ_off/L.plays_off+L.succ_def/L.plays_def
L['nrush']=L.rush_epa_off/L.rush_plays_off-L.rush_epa_def/L.rush_plays_def
# QB: career rating = EWMA of dropbacks/epa, half-life 12 games, shrunk with 200 dropbacks of -0.05
Q['t']=Q.game_id.map(when);Q=Q.sort_values('t')
Q['yr']=0.
def qr(d):
    dec=.5**(1/12);n=e=0.;o=[]
    for db,ep in zip(d.dropbacks,d.qb_epa): o.append((e-.05*200)/(n+200));n=n*dec+db;e=e*dec+ep
    return pd.Series(o,index=d.index),( e-.05*200)/(n+200)
Q['pre']=np.nan
for p,d in Q.groupby('player_id'): Q.loc[d.index,'pre']=qr(d)[0]
st=Q.sort_values('dropbacks').groupby(['game_id','team']).tail(1).set_index(['game_id','team'])  # diag only
Q['w']=Q.pre*Q.dropbacks
u=Q.groupby(['game_id','team'])[['w','dropbacks']].sum().reset_index();L=L.merge(u,on=['game_id','team'],how='left')
L=L.sort_values(['team','t']).reset_index(drop=True)
g=L.groupby('team')
ro=lambda c,n,mp=3:g[c].transform(lambda s:s.shift().rolling(n,min_periods=mp).mean())
ew=lambda c,hl=6:g[c].transform(lambda s:s.shift().ewm(halflife=hl,min_periods=3).mean())
for c in ['plays','pr','nepa','nsucc','sepa','ssucc','nrush','ptsmepa','totmepa']: L['r_'+c]=ew(c)
L['r_ats1']=g.ats.shift();L['r_ats4']=ro('ats',4);L['r_ats16']=ro('ats',16);L['r_ou1']=g.ou.shift();L['r_ou4']=ro('ou',4);L['r_ou16']=ro('ou',16)
L['r_m1']=g.m.shift()
L['r_qbused']=g.w.transform(lambda s:s.shift().rolling(8,min_periods=3).sum())/g.dropbacks.transform(lambda s:s.shift().rolling(8,min_periods=3).sum())
R=[c for c in L if c.startswith('r_')]
X=L.set_index(['game_id','team'])[R]
H=X.reindex(pd.MultiIndex.from_frame(F[['game_id','home_team']]));Aw=X.reindex(pd.MultiIndex.from_frame(F[['game_id','away_team']]))
D=F[['game_id','season','week','game_type','prediction_time_utc','label_available_at_utc','y_margin','y_total','past_spread_line','past_total_line','div_game','home_rest','away_rest','fc_wx_wind','fc_wx_cold','is_dome','rec_wx_wind']].copy()
for c in R: D['d'+c[1:]]=H[c].values-Aw[c].values;D['s'+c[1:]]=H[c].values+Aw[c].values
# expected starter rating is the shared point-in-time home_qb_epa; put on same scale by comparing to its own used-QB average
D['hq']=F.home_qb_epa.values;D['aq']=F.away_qb_epa.values;D['hqu']=H.r_qbused.values;D['aqu']=Aw.r_qbused.values
D['hout']=F.home_qb_out.fillna(0).values;D['aout']=F.away_qb_out.fillna(0).values
# league drift: mean over/under surprise in the last 64 games with known labels
ou=(D.y_total-D.past_total_line)
o=F[['label_available_at_utc']].assign(ou=ou.values).sort_values('label_available_at_utc');o['l']=o.ou.rolling(64).mean()
D=pd.merge_asof(D.sort_values('prediction_time_utc'),o[['label_available_at_utc','l']].rename(columns={'label_available_at_utc':'lt','l':'lg_ou64'}),left_on='prediction_time_utc',right_on='lt').drop(columns='lt')
D.to_parquet('sig.parquet');print(D[[c for c in D if c not in('game_id','game_type')]].describe().T[['count','mean','std']].round(3).to_string())
