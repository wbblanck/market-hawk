# retrain ridge + xgb with and without added football inputs (pace, pass rate, success rate, rush EPA, QB change), 4-week refits
from common import *
import xgboost as xgb, sys, warnings;warnings.filterwarnings('ignore')
from sklearn.linear_model import Ridge
pd.set_option('display.width',220)
F=pd.read_parquet(S+'features.parquet');D=pd.read_parquet('sig.parquet').set_index('game_id')
base=[c for c in F.columns if c not in('game_id','season','game_type','y_margin','y_total','label_available_at_utc','prediction_time_utc','past_spread_line','past_total_line') and 'wx' not in c]
D['d_qbchg']=(D.hq-D.hqu)-(D.aq-D.aqu);D['s_qbchg']=(D.hq-D.hqu)+(D.aq-D.aqu)
new=['plays','pr','nsucc','ssucc','nrush','ptsmepa','totmepa']
ex=[p+n for n in new for p in('d_','s_')]+['d_qbchg','s_qbchg']
for c in ex: F[c]=F.game_id.map(D[c])
F=F.sort_values('prediction_time_utc').reset_index(drop=True)
P=dict(max_depth=3,learning_rate=.03,n_estimators=300,subsample=.7,colsample_bytree=.5,min_child_weight=20,reg_lambda=10,n_jobs=1,tree_method='hist',max_bin=64)
o={}
for s in range(2015,2025):
    for lo in(1,5,9,13,17):
        te=(F.season==s)&(F.game_type=='REG')&F.week.between(lo,min(lo+3,18))
        if not te.any(): continue
        cut=F.prediction_time_utc[te].min();tr=(F.label_available_at_utc<cut)&(F.season>=2007)
        for nm,cols in(('base',base),('ext',base+ex)):
            A,B=F.loc[tr,cols].astype(float),F.loc[te,cols].astype(float);md=A.median();A0,B0=A.fillna(md),B.fillna(md);mu,sd=A0.mean(),A0.std().replace(0,1);Az,Bz=(A0-mu)/sd,(B0-mu)/sd
            for k,y,ln in(('m','y_margin','past_spread_line'),('t','y_total','past_total_line')):
                Y=F.loc[tr,y]
                r=Ridge(alpha=300).fit(Az,Y).predict(Bz);x=xgb.XGBRegressor(**P).fit(A,Y).predict(B)
                for n,v in(('ridge',r),('xgb',x)): o.setdefault(f'{nm}_{n}__{k}',{}).update(zip(F.game_id[te],v))
                if nm=='ext': # market-miss: predict (result - line) with a strongly shrunk ridge, then add to the line
                    r=Ridge(alpha=3000).fit(Az,Y-F.loc[tr,ln]).predict(Bz);o.setdefault(f'miss_ridge__{k}',{}).update(zip(F.game_id[te],r+F.loc[te,ln].values))
O=pd.DataFrame(o).reindex(G.game_id).reset_index();O.to_parquet('retrain.parquet')
for k in 'mt':
    p={'DoubleDip':G[f'd1_dd__{k}']}
    for n in('base','ext'):
        for q in('ridge','xgb'): p[f'{n}_{q}']=O[f'{n}_{q}__{k}']
        p[f'{n}_avg']=(O[f'{n}_ridge__{k}']+3*O[f'{n}_xgb__{k}'])/4
    p['DD+ext_avg']=(p['DoubleDip']+p['ext_avg'])/2;p['miss_ridge']=O[f'miss_ridge__{k}']
    print('SPREAD' if k=='m' else 'TOTAL');table(p,k);print(' ext vs base changed',flips(p['base_avg'],p['ext_avg'],k))
    y=G['margin' if k=='m' else 'total'];print(' MAE',{n:round((y-v).abs().mean(),3) for n,v in p.items()})
