"""Compare independent and mechanically linked survivor movement on identical grids."""
import csv, math
import numpy as np
from experiment import ROOT,room,starts,BASE_H,BASE_G
h,g=BASE_H,BASE_G
with (ROOT/'coupling.csv').open('w') as f:
    w=csv.writer(f);w.writerow(['side','movement','joint_value_after_rescue','lambda_50','p_at_full_group'])
    for n in [2,3,5]:
        a,b=starts(n,h,g)
        cells,edges,_,_=room(n,h,g)
        # Independent legal action pairs versus a shared move on aligned local grids.
        # A linked pair starts aligned and only visits the diagonal of joint space.
        for linked in [False,True]:
            if linked:
                v=np.zeros(len(cells))
                for _ in range(h):
                    v=np.array([np.logaddexp.reduce(g*v[e]) for e in edges])
                pair=v[0]
            else:
                v=np.zeros((len(cells),len(cells)))
                for _ in range(h):
                    v=np.array([[np.logaddexp.reduce((g*v[np.ix_(e,d)]).ravel()) for d in edges] for e in edges])
                pair=v[0,0]
            assert np.isclose(pair,b if linked else 2*b)
            w.writerow([n,'linked' if linked else 'independent',pair,a/pair if pair>=a else '',1/(1+math.exp(-g*(pair-a)))])
