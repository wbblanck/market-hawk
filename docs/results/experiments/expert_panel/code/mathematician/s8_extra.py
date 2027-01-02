import io,contextlib
with contextlib.redirect_stdout(io.StringIO()):
    from s7_final import *
z=lambda x:x/np.nanstd(x)
print('spread edge corr dd/fade/side ridge\n',np.corrcoef([g.em,g.fade_m,g.sr_m]).round(2)); print('total corr dd/side',np.corrcoef(g.et,g.sr_t)[0,1].round(2))
row('totals z(dd)+z(side)',z(g.et)+z(g.sr_t),g.rt,s)
row('wx totals z(dd)+z(side)',z(g.wt)+z(g.srw_t),g.rt,s,blocks=b)
row('wx totals dd+skew+side(raw)',g.wt+g['skew']+g.srw_t,g.rt,s,blocks=b)
pay=lambda o:np.where(o<0,100/-o,o/100)
def roi(e,r,oh,oa):
    o=np.where(e>0,oh,oa).astype(float);p=np.where(r==0,0,np.where(np.sign(e)==np.sign(r),pay(o),-1.));ok=np.isfinite(o)&np.isfinite(e);return p[ok].mean().round(4)
v=np.sign(g.em)+np.sign(g.fade_m)+np.sign(g.sr_m)
for n,e in [('dd',g.em),('fade',g.fade_m),('side',g.sr_m),('vote',v)]: print('profit per unit at recorded odds, spreads',n,roi(e.values,g.rm.values,g.home_spread_odds,g.away_spread_odds))
for n,e in [('dd',g.et),('side',g.sr_t)]: print('profit per unit, totals',n,roi(e.values,g.rt.values,g.over_odds,g.under_odds))
for y in range(2015,2025): print(y,'dd',rec(g.em,g.rm,s==y),'vote',rec(v,g.rm,s==y))
t=g.et+g['skew']+g.sr_t; row('no-wx totals dd+skew+side(raw)',t,g.rt,s); paired('vs dd',t,g.et,g.rt)
t=g.wt+g['skew']+g.srw_t; paired('wx vs wx dd',t,g.wt,g.rt); print('features in side ridge',len(X0))
