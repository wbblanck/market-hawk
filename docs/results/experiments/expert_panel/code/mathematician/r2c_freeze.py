# frozen spread rule: fade ratings restart at zero every season (so no locked 2025 results are needed)
import io,contextlib
with contextlib.redirect_stdout(io.StringIO()):
    from s7_final import *
f['f0']=-memory(f,'rm',-1,.5,0.,0.); g=g.merge(f[['game_id','f0']],on='game_id'); s=g.season; r=g.rm
row('fade alone, carry 0, 2007-14',f.f0,f.rm,f.season,blocks=[(2007,2010),(2011,2014)])
row('fade alone, carry 0',g.f0,r,s); v=np.sign(g.em)+np.sign(g.f0)+np.sign(g.sr_m); row('vote, carry 0',v,r,s); paired('vs dd',v,g.em,r)
def m0(y0=True): # c also restarts at zero each season: nothing at all carried over
    o=np.zeros(len(f))
    for y in f.season.unique(): i=np.where(f.season==y)[0]; o[i]=-memory(f.iloc[i].reset_index(drop=True),'rm',-1,.5,0.,0.)
    return o
f['f00']=m0(); g=g.merge(f[['game_id','f00']],on='game_id'); row('fade alone, full restart',g.f00,r,s)
v=np.sign(g.em)+np.sign(g.sr_m)+np.sign(g.f00); e=pd.Series(np.where(v==0,g.em,v)); row('vote, full restart (tie->DD)',e,r,s); paired('vs dd',e,g.em,r); print('ties',(v==0).sum())
row('fade full restart 2007-14',f.f00,f.rm,f.season,blocks=[(2007,2010),(2011,2014)])
