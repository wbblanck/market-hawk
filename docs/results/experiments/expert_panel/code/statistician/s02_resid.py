# (result-line) ~ a + b*(pred-line), clustered by week
from lib import *
g=load();cl=(g.season*100+g.week).values
g['season_']=g.season
for k in 'mt':
    y=g[RES[k]]-g[LINE[k]]
    print('====',k,'line bias',y.mean().round(2),'sd',y.std().round(2))
    for p in ['tue_ridge','tue_xgb','tue_huber','tue_shallow','tue_c5','tue_dd','d1_ridge','d1_xgb','d1_huber','d1_dd','wx_ridge','wx_xgb','wx_huber','wx_dd','d1_elo','d1_kalman','d1_ridge_basic','d1_tabpfn']:
        x=g[f'{p}__{k}']-g[LINE[k]];out=[]
        for a,z in [(2015,2024),(2015,2018),(2019,2021),(2022,2024)]:
            m=(x.notna()&g.season.between(a,z)).values
            if m.sum()<300:out.append('  --  ');continue
            b,se=ols(x[m].values,y[m].values,cl[m]);out.append(f'b={b[1]:+.2f} t={b[1]/se[1]:+.1f}')
        q=wl(g[f'{p}__{k}'],g,k);mm=x.notna()
        rm=np.sqrt(((g[RES[k]]-g[f'{p}__{k}'])[mm]**2).mean());rl=np.sqrt((y[mm]**2).mean())
        print(f'{p:15s}',' | '.join(out),f'| bias pred-line {x.mean():+.2f} pred-res {(g[p+"__"+k]-g[RES[k]]).mean():+.2f} rmse {rm:.2f} line {rl:.2f}',rec(q))
    print('multi: ridge,xgb,huber')
    for s in ['tue','d1','wx']:
        X=np.column_stack([g[f'{s}_{m}__{k}']-g[LINE[k]] for m in ['ridge','xgb','huber']]);m=~np.isnan(X).any(1)
        b,se=ols(X[m],y[m].values,cl[m]);print(s,b.round(2),(b/se).round(1))
    for p in ['tue_dd','d1_dd','wx_dd']:
        x=g[f'{p}__{k}']-g[LINE[k]];o=wl(g[f'{p}__{k}'],g,k)
        print(p,'by |edge|',{f'{a}-{z}':rec(o[(x.abs()>=a)&(x.abs()<z)]) for a,z in [(0,1),(1,2),(2,3),(3,4.5),(4.5,99)]})
        print('   by side: pred>line',rec(o[x>0]),' pred<line',rec(o[x<0]))
        print('   wk1-4',rec(o[g.week<=4]),'5-9',rec(o[g.week.between(5,9)]),'10-14',rec(o[g.week.between(10,14)]),'15+',rec(o[g.week>=15]))
        for wks,mm in [('1-4',g.week<=4),('5+',g.week>4)]:
            print('    bias pred-res',wks,(g[f'{p}__{k}']-g[RES[k]])[mm].mean().round(2),'line',(g[LINE[k]]-g[RES[k]])[mm].mean().round(2))
