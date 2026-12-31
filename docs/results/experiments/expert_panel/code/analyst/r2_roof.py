from r2_check import *
TL=G.total_line
r=F.set_index('game_id');ok=G.season>=2019
print(pd.crosstab(G.roof[ok],[mp(r.is_retractable)[ok],mp(r.fc_wx_outdoor)[ok]]))
w=mp(r.fc_wx_wind)>=10;print('windy by roof',G.roof[w].value_counts().to_dict(),'retractable windy',int((w&(mp(r.is_retractable)==1)).sum()))
u=np.sign(G.total_line-G.total);print('windy unders, fixed outdoor stadiums',rec(u,w&(mp(r.is_retractable)==0)))
e=F.past_total_line-F.y_total;m=F.season.between(2006,2018)&(F.game_type=='REG')
print('overs 2006-18 indoor',rec(-np.sign(e),m&(F.rec_wx_outdoor==0)),'outdoor <5 recorded',rec(-np.sign(e),m&(F.rec_wx_outdoor==1)&(F.rec_wx_wind<5)))
P1=.13*(G.d1_dd__t-TL)+1.56*(G.wx_dd__t-G.d1_dd__t);T=G.season>=2022;ind=mp(r.fc_wx_outdoor)==0
for n,k in(('indoor',ind),('outdoor<10',~ind&~w)): print('2022-24',n,'P1',rec(res(TL+np.sign(P1),'t'),T&k),'DD',rec(res(G.d1_dd__t,'t'),T&k))
a=np.sign(G.d1_dd__m-SL);v=np.sign(a-np.sign(mp(fade()))+np.sign(mp(side(line=('past_spread_line','past_total_line')))))
print('vote rebuilt',rec(res(SL+v,'m')),'half point worse',rec(np.sign((G.margin-(SL+.5*v))*v)),'side w/ postseason+both lines',rec(res(SL+np.sign(mp(side(post=True,line=('past_spread_line','past_total_line')))),'m')))
print('DD half point worse',rec(np.sign((G.margin-(SL+.5*a))*a)))
