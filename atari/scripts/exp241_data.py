"""Common numerical benchmark. No model imports."""
from itertools import product
import hashlib
from functools import lru_cache
def clip(z,a=0,b=9):return min(b,max(a,z))
def fold(z):return 9-abs(z%18-9)
@lru_cache(None)
def held(obs):return int(hashlib.sha256(bytes(obs)).hexdigest(),16)%5==0
def scenes(kind):
    for phase in range(18):
        for speed in {'normal':[1,2],'fast':[3],'stop':[0],'reverse':[1,2]}[kind]:
            times=[0,1,2,3,2,1] if kind=='reverse' else range(6)
            clean=tuple(fold(phase+speed*i) for i in times)
            for eps in product((-1,0,1),repeat=5):
                obs=tuple(clip(p+e) for p,e in zip(clean,eps))
                yield obs,clean[-1],clean
def extra():
    for p,z in product(range(10),repeat=2):
        yield 'mix',p,z,(p+z+(z>p))//2
        yield 'diff',p,z,3+clip(z-p,-3,3)
    for v,r in product(range(7),repeat=2):
        yield 'nudge',v,r,clip(v+(r>=5)-(r<=1),0,6)
def sets():
    train=[(o,t) for o,t,_ in scenes('normal') if not held(o)]
    test=sorted({o for k in ('normal','fast','stop','reverse') for o,t,_ in scenes(k) if held(o)})
    assert not set(test).intersection(o for o,t in train)
    return train,test
