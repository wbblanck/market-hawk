"""Post-hoc check of net special-teams form against the spread (2015-2024), added after drives_backtest.py.

    python scripts/experiments/drives_st_check.py
"""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import numpy as np, pandas as pd
import drives_backtest as d
from nfl_market.data.games import load_games, load_nflverse_lines
from scipy.stats import binomtest
g=load_games(); g=g[g.season<=2024].reset_index(drop=True)
test=g[g.season.between(2015,2024)]
f=d.DriveFeatures(g,d.load_drive_panel()).features(test); f.index=test.game_id.values
L=load_nflverse_lines()[['game_id','spread_line']]
t=test.merge(L,on='game_id').set_index('game_id')
t['x']=f.home_st_net_ewm-f.away_st_net_ewm
t['y']=t.home_score-t.away_score-t.spread_line
t=t.dropna(subset=['x','y','spread_line'])
sdx=t.x.std()
rows=[]
for name,m in [('2015-2019',t.season<=2019),('2020-2024',t.season>=2020)]+[(str(s),t.season==s) for s in range(2015,2025)]:
    u=t[m]; b,se=d._ols(u.y.values,(u.x/sdx).values[:,None]); rows.append({'seasons':name,'n':len(u),'coef_per_sd':b[1],'se':se[1],'t':b[1]/se[1]})
by=pd.DataFrame(rows)
q=pd.qcut(t.x,5,labels=False)
hit=[]
for k in range(5):
    u=t[(q==k)&(t.y!=0)]; side=np.sign(u.x) ; w=int((np.sign(u.y)==side).sum()); n=len(u)
    hit.append({'st_net quintile':k+1,'mean edge (EPA/g)':u.x.mean(),'n':n,'side with better ST covers':w/n,'p':binomtest(w,n,.5).pvalue})
print(d.md(by)); print(); print(d.md(pd.DataFrame(hit)))
