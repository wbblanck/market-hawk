# final checks: wind-rule threshold sensitivity, year by year, changed sides; market-miss spread model neighbours; under shift
from common import *
import warnings;warnings.filterwarnings('ignore')
from sklearn.linear_model import Ridge
from scipy.stats import binomtest
pd.set_option('display.width',240)
F=pd.read_parquet(S+'features.parquet').sort_values('prediction_time_utc').reset_index(drop=True)
wind=G.game_id.map(F.set_index('game_id').fc_wx_wind)
print('line in games == line in features:',(G.game_id.map(F.set_index('game_id').past_spread_line)==G.spread_line).mean(),(G.game_id.map(F.set_index('game_id').past_total_line)==G.total_line).mean())
D=pd.read_parquet('sig.parquet')
def yr(r): return {int(y):rec(r,G.season==y) for y in range(2015,2025) if r[G.season==y].notna().any()}
ok=G.season>=2019
for b in('tue_dd','d1_dd','wx_dd'):
    x=G[f'{b}__t'].where(ok);print(b,'plain',rec(res(x,'t')))
    for th in(8,9,10,11,12,13):
        n=x.mask(wind>=th,G.total_line-1);f=flips(x,n,'t');print('  under if fc wind>=',th,rec(res(n,'t')),'| on windy games',rec(res(n,'t'),wind>=th),'plain there',rec(res(x,'t'),wind>=th),'| changed',f['ALL'],f['19-20'],f['21-22'],f['23-24'])
x=G.d1_dd__t.where(ok);n=x.mask(wind>=10,G.total_line-1);print('DD d1 yr',yr(res(x,'t')));print('+wind  yr',yr(res(n,'t')))
r=res(n,'t')[wind>=10];w,l=(r>0).sum(),(r<0).sum();print('windy one-sided p vs 50%',binomtest(int(w),int(w+l),.5,alternative='greater').pvalue.round(4))
print('under shift inside non-windy games:',{c:rec(res((x-c),'t'),(wind<10)) for c in(0,.5,1,1.5,2)})
base=[c for c in F.columns if c not in('game_id','season','game_type','y_margin','y_total','label_available_at_utc','prediction_time_utc','past_spread_line','past_total_line') and 'wx' not in c]
o={}
for s in range(2015,2025):
    for lo in(1,5,9,13,17):
        te=(F.season==s)&(F.game_type=='REG')&F.week.between(lo,min(lo+3,18))
        if not te.any(): continue
        cut=F.prediction_time_utc[te].min()
        for st in(2007,2010):
            tr=(F.label_available_at_utc<cut)&(F.season>=st);A,B=F.loc[tr,base].astype(float),F.loc[te,base].astype(float);md=A.median();A,B=A.fillna(md),B.fillna(md);mu,sd=A.mean(),A.std().replace(0,1)
            for al in(1000,3000,10000):
                v=Ridge(alpha=al).fit((A-mu)/sd,(F.y_margin-F.past_spread_line)[tr]).predict((B-mu)/sd);o.setdefault((st,al),{}).update(zip(F.game_id[te],v))
O=pd.DataFrame({f'{a}_{b}':v for (a,b),v in o.items()}).reindex(G.game_id).reset_index(drop=True)
g=G.d1_dd__m-G.spread_line;tg=G.tue_dd__m-G.spread_line;M=O['2007_3000']
q={'DD d1':g}|{c:O[c] for c in O}|{f'miss+{w}gap':M+w*g for w in(.1,.25,.5)}
table({k:G.spread_line+v for k,v in q.items()},'m');print('miss yr',yr(res(G.spread_line+M,'m')));print('DD   yr',yr(res(G.d1_dd__m,'m')))
f=flips(G.d1_dd__m,G.spread_line+M,'m');print('changed sides, miss record',f)
print('home pick share by season',{int(y):round((M>0)[G.season==y].mean(),2) for y in range(2015,2025)},'always-away',yr(pd.Series(np.sign(G.spread_line-G.margin))))
