# my proposals vs the panel's on the same games; combos considered for the freeze (all counted); look-ahead checks
from r2a_rebuild import *
import r2b_search as Q
from s08_resid_spread import run,Z,f as f8
from s05_totals import walk
f=globals()['f'];L=g.spread_line;TL=g.total_line;m=g.season>=2019
my=g.game_id.map(pd.Series(run(list(Z.columns))[0],index=f8.game_id))
E=g.game_id.map(pd.Series(Q.memory(Q.y0[None])[0][12],index=Q.f.game_id));sr=g.game_id.map(pd.Series(Q.side(Q.y0[None])[2,0],index=Q.f.game_id))
dd=g.d1_dd__m-L;sg=np.sign;BM=[(2015,2018),(2019,2021),(2022,2024),(2015,2024)]
b=wl(L+dd,g,'m')
def sh(nm,p,k='m',base=b,B=BM):
    o=wl(g[LINE[k]]+p,g,k);d=(o!=base)&~np.isnan(o)&~np.isnan(base);print(f'{nm:30s}',YR(o,g,B),f'fixed {(o[d]==1).sum()} broke {(o[d]==0).sum()}');return o
sh('DD',dd);sh('my line-miss',my);sh('fade',-E);sh('side ridge',sr);sh('vote math',sg(dd)-sg(E)+sg(sr));sh('vote with my ridge',sg(dd)-sg(E)+sg(my))
print('my ridge vs side ridge corr',my.corr(sr).round(2),'same side',(sg(my)==sg(sr)).mean().round(2))
BT=[(2019,2021),(2022,2024),(2019,2024)];bt=wl(g.wx_dd__t,g,'t');inc=g.wx_dd__t-g.d1_dd__t;wind=g.fc_wx_wind.where(g.fc_wx_outdoor==1,0)
own=g.game_id.map(walk(14,2006)[0]);P1=.13*(g.d1_dd__t-TL)+1.56*inc;wd=(g.wx_dd__t-TL)
sh('wxDD',wd,'t',bt,BT);o1=sh('my P1',P1,'t',bt,BT);sh('own weather',own,'t',bt,BT);w10=sh('wxDD+wind10',wd.where(~(wind>=10),-1),'t',bt,BT);sh('P1+wind10',P1.where(~(wind>=10),-1),'t',bt,BT)
sh('vote wxDD,P1,own',sg(wd)+sg(P1)+sg(own),'t',bt,BT)
q=(wind>=10)&m;print('windy: P1',rec(o1[q]),'wind rule',rec(w10[q]),'P1 under share',(P1[q]<0).mean().round(2));print('not windy: P1',YR(np.where(~q&m,o1,np.nan),g,BT),'| wxDD',YR(np.where(~q&m,bt,np.nan),g,BT))
print('P1 non-windy unders',rec(np.where(~q&(P1<0),o1,np.nan)),'overs',rec(np.where(~q&(P1>0),o1,np.nan)),'indoor',rec(np.where(m&(g.fc_wx_outdoor!=1),o1,np.nan)))
# forecast-only calibration: wind>=10 null: 244 random same-season outdoor games
r=np.random.default_rng(0);u=(g.total<TL).astype(float).where(g.total!=TL);od=m&(g.fc_wx_outdoor==1);ob=u[q].mean();N=[]
for _ in range(3000):
    N.append(np.nanmean(np.concatenate([u[od&(g.season==s)].sample(int((q&(g.season==s)).sum()),random_state=int(r.integers(1e9))).values for s in range(2019,2025)])))
print('windy under rate',ob.round(3),'random outdoor',np.mean(N).round(3),'p one cutoff',np.mean(np.array(N)>=ob))
