import numpy as np
def persist(g,col,n,same=True):
    H={};o=np.zeros(len(g));pass
    # batch by week so nothing from the same week leaks
    for w,ix in g.groupby(['season','week'],sort=True).groups.items():
        for i in ix:
            a=[v for s,v in H.get(g.home_team[i],[]) if (s==w[0] or not same)][-n:];b=[v for s,v in H.get(g.away_team[i],[]) if (s==w[0] or not same)][-n:]
            o[i]=(sum(a)/(len(a)+2) if a else 0)-(sum(b)/(len(b)+2) if b else 0)
        for i in ix:
            H.setdefault(g.home_team[i],[]).append((w[0],col[i]));H.setdefault(g.away_team[i],[]).append((w[0],-col[i]))
    return o
