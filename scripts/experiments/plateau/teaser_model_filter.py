"""Teaser legs split by whether a model is on the same side. No 2025."""
import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1] / "tweaks"))
from eval_ideas import *
M=d.season.between(2015,2024)|(d.season==2026)
for m in("ridge","xgb","tft","tabpfn"):
    p=get(m,"base","margin"); o=[]
    for nm,sg in(("agree",1),("disagree",-1)):
        for per,mk in(("15-24",M&(d.season<2025)),("26",M&(d.season==2026))):
            w=l=0
            for side in(1,-1):
                line=-d.spread_line*side; leg=(line.between(-8.5,-7.5)|line.between(1.5,2.5))&mk&p.notna()&(np.sign(p-d.spread_line)*side==sg)
                z=(d.margin*side+line+6)[leg]; w+=(z>0).sum(); l+=(z<0).sum()
            o.append(f"{nm} {per}: {w}-{l} {100*w/max(w+l,1):.1f}%")
    print(m," | ".join(o))
