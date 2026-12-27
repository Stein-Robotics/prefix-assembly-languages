"""Training trajectories and matched held-out interventions."""
from exp241_data import *
def tracks(rule,kind):
    if rule=='bounce':
        yield from scenes(kind)
        return
    assert rule=='wrap'
    for phase in range(10):
        for speed in {'normal':[-2,-1,1,2],'fast':[-3,3]}[kind]:
            clean=tuple((phase+speed*i)%10 for i in range(6))
            for eps in product((-1,0,1),repeat=5):
                obs=tuple(clip(p+e) for p,e in zip(clean,eps))
                yield obs,clean[-1],clean
def examples():
    train=[]
    test=set()
    for rule in ['bounce','wrap']:
        for kind in ['normal','fast']:
            for o,t,c in tracks(rule,kind):
                if held(o):test.add(o)
                elif kind=='normal':train.append(((rule,)+o,t))
    test=sorted([(r,)+o for o in test for r in ['bounce','wrap']])
    assert not {o[1:] for o,t in train}.intersection(o[1:] for o in test)
    return train,test
def products():
    yield from extra()
    for a,b in product(range(10),repeat=2):
        yield 'high',a,b,a*b//10
        yield 'low',a,b,a*b%10
