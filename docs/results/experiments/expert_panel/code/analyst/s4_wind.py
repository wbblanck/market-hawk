from common import *
F=pd.read_parquet(S+'features.parquet');F=F[F.game_type=='REG']
print(F[F.season>=2019][['rec_wx_outdoor','rec_wx_wind','rec_wx_wind_10','rec_wx_cold','rec_wx_precip','fc_wx_outdoor','fc_wx_wind','fc_wx_wind_10','fc_wx_cold','fc_wx_precip']].describe().round(2).to_string())
print(F[(F.season>=2019)&(F.fc_wx_wind>0)][['fc_wx_wind','rec_wx_wind','fc_wx_wind_10']].sample(8,random_state=1))
e=F.y_total-F.past_total_line
def u(m): return f"{int((e[m]<0).sum())}-{int((e[m]>0).sum())} {100*(e[m]<0).sum()/max(1,(e[m]!=0).sum()):.1f}% ({e[m].mean():+.1f})"
for n,a,b in(('07-10',2007,2010),('11-14',2011,2014),('15-18',2015,2018),('19-20',2019,2020),('21-22',2021,2022),('23-24',2023,2024)):
    s=F.season.between(a,b);print(n,'all',u(s),'| recorded', {k:u(s&(F.rec_wx_wind>=k)) for k in(8,10,12,15,18)});
    if a>=2019: print('      forecast',{k:u(s&(F.fc_wx_wind>=k)) for k in(8,10,12,15,18)})
s=F.season>=2019
print('19-24 by year fc>=10',{y:u((F.season==y)&(F.fc_wx_wind>=10)) for y in range(2019,2025)})
print('fc>=10 & cold0',u(s&(F.fc_wx_wind>=10)&(F.fc_wx_cold==0)),'cold>0',u(s&(F.fc_wx_wind>=10)&(F.fc_wx_cold>0)),'cold only',u(s&(F.fc_wx_wind<10)&(F.fc_wx_cold>0)),'precip',u(s&(F.fc_wx_precip>0)),'dome',u(s&(F.is_dome==1)),'any indoor (fc_outdoor=0)',u(s&(F.fc_wx_outdoor==0)))
print('indoor 07-18',u((F.season<2019)&(F.rec_wx_outdoor==0)),' 15-18',u(F.season.between(2015,2018)&(F.rec_wx_outdoor==0)),' 19-20',u(F.season.between(2019,2020)&(F.fc_wx_outdoor==0)),' 21-24',u(F.season.between(2021,2024)&(F.fc_wx_outdoor==0)))
