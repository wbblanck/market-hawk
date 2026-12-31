# "Market-miss" model: shrunk ridge on (result - closing line) of past games; variants + blends with Double Dip + wind rule
from common import *
import warnings;warnings.filterwarnings('ignore')
from sklearn.linear_model import Ridge
pd.set_option('display.width',240)
F=pd.read_parquet(S+'features.parquet');D=pd.read_parquet('sig.parquet').set_index('game_id')
base=[c for c in F.columns if c not in('game_id','season','game_type','y_margin','y_total','label_available_at_utc','prediction_time_utc','past_spread_line','past_total_line') and 'wx' not in c]
D['d_qbchg']=(D.hq-D.hqu)-(D.aq-D.aqu);D['s_qbchg']=(D.hq-D.hqu)+(D.aq-D.aqu)
ex=[p+n for n in ['plays','pr','nsucc','ssucc','nrush','ptsmepa','totmepa'] for p in('d_','s_')]+['d_qbchg','s_qbchg']
for c in ex: F[c]=F.game_id.map(D[c])
F['abs_sl']=F.past_spread_line.abs()
WX=['wind','wind_10','cold','precip','outdoor'];ln=['past_spread_line','past_total_line','abs_sl']
F=F.sort_values('prediction_time_utc').reset_index(drop=True)
sets={'base':base,'ext':base+ex,'ext+line':base+ex+ln}
conf=[('base',3000),('ext',300),('ext',3000),('ext',30000),('ext+line',3000)]
o={}
for s in range(2015,2025):
    for lo in(1,5,9,13,17):
        te=(F.season==s)&(F.game_type=='REG')&F.week.between(lo,min(lo+3,18))
        if not te.any(): continue
        cut=F.prediction_time_utc[te].min();tr=(F.label_available_at_utc<cut)&(F.season>=2007)
        for wx in(0,1):
            if wx and s<2019: continue
            for nm,al in conf:
                if wx and nm!='ext': continue
                A,B=F.loc[tr,sets[nm]].astype(float),F.loc[te,sets[nm]].astype(float)
                if wx:
                    for w in WX: A[w]=F.loc[tr,'rec_wx_'+w].astype(float);B[w]=F.loc[te,'fc_wx_'+w].astype(float)
                md=A.median();A,B=A.fillna(md),B.fillna(md);mu,sd=A.mean(),A.std().replace(0,1)
                for k,y,l in(('m','y_margin','past_spread_line'),('t','y_total','past_total_line')):
                    v=Ridge(alpha=al).fit((A-mu)/sd,F.loc[tr,y]-F.loc[tr,l]).predict((B-mu)/sd)
                    o.setdefault(f"{'wx_' if wx else ''}{nm}_{al}__{k}",{}).update(zip(F.game_id[te],v))
O=pd.DataFrame(o).reindex(G.game_id).reset_index();O.to_parquet('miss.parquet')
wind=pd.Series(G.game_id.map(F.set_index('game_id').fc_wx_wind)>=10)
for k,L in(('m','spread_line'),('t','total_line')):
    g=G[f'd1_dd__{k}']-G[L];tg=G[f'tue_dd__{k}']-G[L];ms=O[f'ext_3000__{k}']
    p={'DD d1':g,'DD tue':tg};p|={c:O[f'{c}__{k}'] for c in['base_3000','ext_300','ext_3000','ext_30000','ext+line_3000']}
    for w in(.1,.25): p[f'miss+{w}*DDgap']=ms+w*g
    p['miss+.1*TUEgap']=ms+.1*tg
    print('=== ',L);table({n:G[L]+v for n,v in p.items()},k)
    r=res(G[f'd1_dd__{k}'],k);print(' agree DD&miss',{b:rec(r,(np.sign(g)==np.sign(ms))&G.season.between(x,z)) for b,x,z in SEL},'disagree: miss side',flips(G[f'd1_dd__{k}'],G[L]+ms,k))
    wg=G[f'wx_dd__{k}']-G[L];q={'DD wx':wg,'DD d1':g,'miss':ms.where(G.season>=2019)}|{c:O[f'{c}__{k}'] for c in['wx_ext_300','wx_ext_3000','wx_ext_30000']};q['wxmiss+.1*wxgap']=O[f'wx_ext_3000__{k}']+.1*wg
    if k=='t':
        for n in('DD d1','DD wx','miss','wxmiss+.1*wxgap'): q[n+' +WIND10under']=q[n].mask(wind,-1.)
        for n in('DD tue',): q[n+' +WIND10under']=tg.where(G.season>=2019).mask(wind,-1.);q[n]=tg.where(G.season>=2019)
    print(' 2019-24');table({n:G[L]+v for n,v in q.items()},k)
