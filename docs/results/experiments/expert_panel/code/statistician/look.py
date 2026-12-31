import pandas as pd
pd.set_option('display.width',250,'display.max_columns',300,'display.max_rows',400)
S='/home/user/panel/shared/'
g=pd.read_parquet(S+'games.parquet');f=pd.read_parquet(S+'features.parquet')
print(g.dtypes.to_string());print(g.head(3).T.to_string())
print(f.shape);print(f.dtypes.to_string())
for n in ['team_game_epa','qb_game']:
    x=pd.read_parquet(S+n+'.parquet');print(n,x.shape);print(x.dtypes.to_string());print(x.head(2).T.to_string())
print(g.isna().sum()[lambda s:s>0].to_string())
