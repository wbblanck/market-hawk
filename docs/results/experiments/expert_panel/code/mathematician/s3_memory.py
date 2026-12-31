# market memory: choose settings on 2007-2014 (never used for Double Dip), check on 2015-2024
from common import *
from s2_ingredients import implied
f=pd.read_parquet(f'{S}/features.parquet'); f=f[f.game_type=='REG'].copy()
x=f.game_id.str.split('_',expand=True); f['away']=x[2]; f['home']=x[3]
f=f.sort_values('prediction_time_utc').reset_index(drop=True)
f['rm']=f.y_margin-f.past_spread_line; f['rt']=f.y_total-f.past_total_line
B=[(2007,2010),(2011,2014),(2015,2017),(2018,2020),(2021,2024)]
if __name__=='__main__':
    for k,col,sgn,init in [('m','past_spread_line',-1,2.3),('t','past_total_line',1,43.)]:
        print('=====old market minus line',k)
        for carry in (.4,.6,.8):
            for kk in (.2,.4,.6,.8,1.):
                e=implied(f,col,sgn,kk,carry,init)-f[col]; row(f'k={kk} carry={carry}',e,f['r'+k],f.season,blocks=B)
        e=implied(f,col,sgn,.6,.6,init)-f[col]; a=e.abs(); q=pd.qcut(a,4,labels=False)
        for i in range(4): row(f'  size q{i+1} mean {a[q==i].mean():.1f}',e,f['r'+k],f.season,q==i,blocks=B)
        row('  wk1-4',e,f['r'+k],f.season,f.week<=4,blocks=B); row('  wk5+',e,f['r'+k],f.season,f.week>4,blocks=B)
        qb=(f.home_qb_out.fillna(0)+f.away_qb_out.fillna(0))>0
        row('  a qb flagged out',e,f['r'+k],f.season,qb,blocks=B); row('  no qb flagged',e,f['r'+k],f.season,~qb,blocks=B)
        row('  implies home/over',e,f['r'+k],f.season,e>0,blocks=B); row('  implies away/under',e,f['r'+k],f.season,e<0,blocks=B)
        row('  always home/over',np.ones(len(f)),f['r'+k],f.season,blocks=B)
        row('  always underdog',-f[col] if k=='m' else -np.ones(len(f)),f['r'+k],f.season,blocks=B)
        print('=====fade past line results',k)
        for kk in (.1,.2,.4,.8): row(f'k={kk}',-implied(f,'r'+k,sgn,kk,.5,0),f['r'+k],f.season,blocks=B)
