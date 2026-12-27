"""Tracking reference and programs composed from recorded Smol outputs."""
import sys,math
from pathlib import Path
from collections import Counter
from functools import lru_cache
here=Path(__file__).resolve().parent
root=here.parents[1]
sys.path.insert(0,str(root/'scripts'))
from exp242_data import tracks,held,clip,fold
def gains():
    # State [position, velocity]. Prediction F=[[1,1],[0,1]].
    # Observation variance of uniform -1,0,+1 before clipping.
    R=2/3
    a,b,c=R,0,2.5
    for _ in range(4):
        a,b=a+2*b+c,b+c
        k,h=a/(a+R),b/(a+R)
        yield k,h
        a,b,c=a*(1-k),b*(1-k),c-h*b
K=tuple(gains())
def project(p,v,rule):
    p+=v
    if rule=='wrap':return p%10,v
    if p<0 or p>9:return fold(p),-v if (p//9)%2 else v
    return p,v
def residual(z,p,rule):
    r=z-p
    return (r+5)%10-5 if rule=='wrap' else r
def output(p,rule):
    d=math.floor(p+.5)
    return d%10 if rule=='wrap' else clip(d)
def kalman(o,rule):
    p,v=o[0],0
    for z,(k,h) in zip(o[1:],K):
        p,v=project(p,v,rule)
        e=residual(z,p,rule)
        p+=k*e;v+=h*e
        if rule=='wrap':p%=10
    return output(project(p,v,rule)[0],rule)
def digital(o,tab):
    # Start with two measurements. Commands read predicted state.
    def step(p,v):
        if not v:return p,v
        code=abs(v)-1+3*int(v>0)
        d=tab['turn',p,code]
        if d>1:raise ValueError()
        return tab['move',p,code],abs(v)*(2*d-1)
    p=o[1]
    sign=tab['dir',o[0],p]
    if sign>1:return None
    v=min(3,tab['gap',o[0],p])*(2*sign-1)
    try:
        for z in o[2:]:
            p,v=step(p,v)
            v=tab['nudge',v+3,tab['diff',p,z]]-3
            p=tab['mix',p,z]
        return step(p,v)[0]
    except (KeyError,ValueError):return None

def digits(tab):
    # Host does signs, comparison, routing, radix shifts, carry/borrow control.
    # General decimal addition, including cases outside single-digit ADD's domain.
    def plus(a,b):
        if a<0 and b<0:return -plus(-a,-b)
        if a<0 or b<0:
            x,y=sorted((abs(a),abs(b)),reverse=True)
            borrow=s=0;power=1
            while x or y:
                x,u=divmod(x,10);y,w=divmod(y,10)
                if borrow:
                    if u:u=tab['sub',u,1];borrow=0
                    else:u=9
                if u>=w:r=tab['sub',u,w]
                else:
                    borrow=1
                    r=tab['add',tab['sub',9,tab['sub',w,u]],1]
                s+=r*power;power*=10
            return -s if -a>b else s
        s=carry=0;power=1
        while a or b:
            a,u=divmod(a,10);b,w=divmod(b,10)
            if carry:
                if u==9:u=0
                else:u=tab['add',u,1];carry=0
            t=tab['sub',9,w]
            if u>t:r=tab['sub',tab['sub',u,t],1];carry=1
            else:r=tab['add',u,w]
            s+=r*power;power*=10
        return s+power*carry
    def times(a,b):
        s=0
        for i,x in enumerate(str(abs(a))[::-1]):
            for j,y in enumerate(str(abs(b))[::-1]):
                pair=(int(x),int(y))
                d=10*tab[('high',)+pair]+tab[('low',)+pair]
                s=plus(s,d*10**(i+j))
        return -s if (a<0)!=(b<0) else s
    return plus,times

def fixed(ops=None,schedule=K,trace=None):
    plus,times=ops if ops else (int.__add__,int.__mul__)
    def run(o,rule):
        def advance(p,v):
            p=plus(p,v)
            if rule=='wrap':return p%1000,v
            if p<0:return -p,-v
            if p>900:return plus(1800,-p),-v
            return p,v
        p,v=100*o[0],0
        for z,(k,h) in zip(o[1:],schedule):
            p,v=advance(p,v)
            e=plus(100*z,-p)
            if rule=='wrap':
                if e>=500:e=plus(e,-1000)
                elif e< -500:e=plus(e,1000)
            def scaled(k):
                d=times(round(100*k),e)
                return (1 if d>=0 else -1)*(plus(abs(d),50)//100)
            p,v=plus(p,scaled(k)),plus(v,scaled(h))
            if rule=='wrap':p%=1000
            if trace is not None:trace.append((z,k,h,p,v))
        return output(advance(p,v)[0]/100,rule)
    return run

def hypothesis(tab,rule,speeds=(0,1,2,3),switch=False):
    """Bank indexed by x,v. Forward update with bounded sensor noise."""
    @lru_cache(None)
    def advance(p,v):
        if v==0:return p,v
        if rule=='wrap':
            for _ in range(abs(v)):
                if v>0:p=0 if tab['eq',p,9] else tab['add',p,1]
                else:p=9 if tab['eq',p,0] else tab['sub',p,1]
            return p,v
        b=abs(v)-1+3*(v>0)
        sign=tab['turn',p,b]
        if sign>1:raise ValueError()
        return tab['move',p,b],abs(v)*(2*sign-1)
    initial=Counter()
    for s in speeds:
        if rule=='bounce':
            for j in range(18):initial[fold(j),s if j<9 else -s]+=1
        else:
            for j in range(10):
                for d in (-1,1):initial[j,d*s]+=1
    def run(o):
        state=initial
        for i,z in enumerate(o):
            out=Counter()
            for (p,v),w in state.items():
                if tab['gap',p,z]>1:continue
                if p==z and z in (0,9):w*=2
                if switch and i<4:
                    out[advance(p,-v)]+=w
                    w*=9
                out[advance(p,v)]+=w
            state=out
        tally=Counter()
        for (p,v),w in state.items():tally[p]+=w
        if not tally:return None
        return min(tally,key=lambda x:(-tally[x],x))
    return run
