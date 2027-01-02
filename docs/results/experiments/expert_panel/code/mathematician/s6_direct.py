# side-aimed learners trained on (result - closing line), and key-number tilt. Walk-forward by season.
from memory_lib import *
from sklearn.linear_model import Ridge, LogisticRegression, QuantileRegressor
from sklearn.preprocessing import StandardScaler
import warnings; warnings.filterwarnings('ignore')
f=load(); g=games()
bad={'game_id','season','game_type','away','home','rm','rt','y_margin','y_total','label_available_at_utc','prediction_time_utc'}
X0=[c for c in f if c not in bad and not c.startswith(('rec_','fc_'))]
for res,nm in [('rm','spread'),('rt','total')]:
    P={}
    for a in (300,3000,30000): P[f'ridge{a}']=np.full(len(f),np.nan)
    for c in (.0003,.003): P[f'logit{c}']=np.full(len(f),np.nan)
    for s in range(2012,2025):
        tr=(f.season<s)&(f.season>=2007); te=f.season==s
        med=f.loc[tr,X0].median(); sc=StandardScaler().fit(f.loc[tr,X0].fillna(med)); A=sc.transform(f.loc[tr,X0].fillna(med)); T=sc.transform(f.loc[te,X0].fillna(med)); y=f.loc[tr,res].values
        for a in (300,3000,30000): P[f'ridge{a}'][te]=Ridge(alpha=a).fit(A,np.clip(y,-21,21)).predict(T)
        n=y!=0
        for c in (.0003,.003): P[f'logit{c}'][te]=LogisticRegression(C=c,max_iter=500).fit(A[n],y[n]>0).decision_function(T)
    print('=====direct side models',nm)
    for q,v in P.items(): row(q,v,f[res],f.season,f.season>=2012,blocks=[(2012,2014)]+BL)
# key-number tilt: P(cover) from past games with nearby line, tilted by the model edge
print('=====key-number tilt')
for k,line,res,y,past in [('m','spread_line','rm','y_margin','past_spread_line'),('t','total_line','rt','y_total','past_total_line')]:
    e=(g[f'd1_dd__{k}']-g[line]).values; r=g[res]
    for bw in (.5,1.5):
        for th in (.0005,.0015):
            out=np.zeros(len(g))
            for s in range(2015,2025):
                h=f[f.season<s]; L=h[past].values; Y=h[y].values
                for i in np.where(g.season==s)[0]:
                    l=g[line].iloc[i]
                    if k=='m': # use symmetry: mirror past games
                        LL=np.r_[L,-L]; YY=np.r_[Y,-Y]
                    else: LL,YY=L,Y
                    w=np.exp(-.5*((LL-l)/bw)**2)*np.exp(th*e[i]*(YY-l)); out[i]=(w[YY>l].sum()-w[YY<l].sum())/w.sum()
            row(f'{k} bw={bw} tilt={th}',out,r,g.season)
