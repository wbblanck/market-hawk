# decomposition of the model-minus-line edge, market-implied ratings, median shift, key-number, juice
from common import *
g=games(); f=pd.read_parquet(f'{S}/features.parquet')
f=f[f.game_type=='REG'].copy()
id_=f.game_id.str.split('_',expand=True); f['away']=id_[2]; f['home']=id_[3]
f=f.sort_values('prediction_time_utc').reset_index(drop=True)
def implied(f,col,sgn,k,carry,init):
    """sequential team ratings that explain `col` as c + r_home + sgn*r_away ; returns pre-game expectation"""
    r={};c=init;out=[];last={}
    for h,a,s,y in zip(f.home,f.away,f.season,f[col]):
        for t in (h,a):
            if last.get(t)!=s: r[t]=carry*r.get(t,0.); last[t]=s
        e=c+r[h]+sgn*r[a]; out.append(e)
        if np.isfinite(y):
            d=y-e; c+=.005*d; r[h]+=k*d/2; r[a]+=sgn*k*d/2
    return np.array(out)
import re
for k in (.3,.6):
    f[f'imp_m_{k}']=implied(f,'past_spread_line',-1,k,.6,2.3)
    f[f'imp_t_{k}']=implied(f,'past_total_line',1,k,.6,43.)
# past result vs line memory
f['rm0']=f.y_margin-f.past_spread_line; f['rt0']=f.y_total-f.past_total_line
f['ats_m']=implied(f,'rm0',-1,.2,.5,0); f['ats_t']=implied(f,'rt0',1,.2,.5,0)
new=[c for c in f if c.startswith(('imp_','ats_'))]
g=g.merge(f[['game_id','home','away','prediction_time_utc']+new+['home_qb_out','away_qb_out','league_total_l256','kalman']],on='game_id',how='left')
g=g.sort_values('prediction_time_utc').reset_index(drop=True)
for s in ['tue','d1']:
    for k,line,sgn in [('m','spread_line',-1),('t','total_line',1)]:
        g[f'{s}_e{k}']=g[f'{s}_dd__{k}']-g[line]
        for kk in (.15,.3): g[f'{s}_mem{k}_{kk}']=implied(g,f'{s}_e{k}',sgn,kk,.5,0)
g.to_parquet('ingr.parquet')
if __name__=='__main__':
    for k,line,res in [('m','spread_line','rm'),('t','total_line','rt')]:
        print('=====',k); e=g[f'd1_e{k}']; r=g[res]; se=g.season
        row('double dip',e,r,se)
        for kk in (.15,.3):
            m=g[f'd1_mem{k}_{kk}']; row(f'persistent part {kk}',m,r,se); row(f'fresh part {kk}',e-m,r,se)
            print('   corr persistent/fresh with edge',np.corrcoef(m,e)[0,1].round(2),' with resid',np.corrcoef(m,r)[0,1].round(3),np.corrcoef(e-m,r)[0,1].round(3))
        for kk in (.3,.6):
            i=g[f'imp_{k}_{kk}']-g[line]; row(f'old market - line {kk}',i,r,se); row(f'dd + oldmkt {kk}',e+i,r,se); print('   corr w edge',np.corrcoef(i,e)[0,1].round(2),'sd',i.std().round(2),'resid corr',np.corrcoef(i,r)[0,1].round(3))
        row('past ats memory',g[f'ats_{k}'],r,se)
        for m in ['elo','kalman','ridge_basic','tabpfn']:
            row(m,g[f'd1_{m}__{k}']-g[line],r,se)
    print('--- totals shift')
    for d in (0,-.5,-1,-1.5,-2,-3): row(f'total shift {d}',g.d1_et+d,g.rt,g.season)
    print('--- juice')
    po=lambda o: np.where(o<0,-o/(-o+100),100/(o+100))
    jm=po(g.home_spread_odds)-po(g.away_spread_odds); jt=po(g.over_odds)-po(g.under_odds)
    row('juice side spreads',jm,g.rm,g.season); row('juice side totals',jt,g.rt,g.season)
    row('spread dd agrees w juice',g.d1_em,g.rm,g.season,np.sign(jm)==np.sign(g.d1_em)); row('spread dd against juice',g.d1_em,g.rm,g.season,np.sign(jm)==-np.sign(g.d1_em))
    row('total dd agrees w juice',g.d1_et,g.rt,g.season,np.sign(jt)==np.sign(g.d1_et)); row('total dd against juice',g.d1_et,g.rt,g.season,np.sign(jt)==-np.sign(g.d1_et))
    row('disagree tue vs d1 -> d1 spread',g.d1_em,g.rm,g.season,np.sign(g.tue_em)!=np.sign(g.d1_em)); row('disagree tue vs d1 -> d1 total',g.d1_et,g.rt,g.season,np.sign(g.tue_et)!=np.sign(g.d1_et))
