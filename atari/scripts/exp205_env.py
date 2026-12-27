"""Matched Pong trials. RGB only. No ALE RAM. Can also run CPU-only calibration."""
import json,random,time,resource,sys
from pathlib import Path
import numpy as np
import ale_py as ale
ROOT=Path('results/exp204')
assert json.loads((ROOT/'draw.json').read_text())['game']=='pong'
ale.ALEInterface.setLoggerMode(ale.LoggerMode.Error)
ACTIONS=[3,0,4]  # up, idle, down after observing control directions
FRAMES=900
SKIP=4
def make(seed):
    e=ale.ALEInterface()
    e.setInt('random_seed',seed)
    e.setInt('frame_skip',1)
    e.setFloat('repeat_action_probability',.25)
    e.loadROM(str(Path(ale.__file__).parent/'roms/pong.bin'))
    return e
def start(seed,warmup=None):
    e=make(seed)
    r=random.Random(seed)
    for i in range(r.randrange(60,101)):
        a=1 if i<56 else r.choice(warmup or ACTIONS)
        assert e.act(a)==0
    return e

def origin(seed):
    return seed,tuple(ACTIONS)

def measure(rgb):
    # A short target and the right-edge vertical bar, recognised by palette and shape.
    red=rgb[34:194,:,0]
    yy,xx=np.nonzero(red==236)
    py=np.flatnonzero(red[:,141]==92)
    if not len(py) or not 1<=len(xx)<=8:
        return None
    x=float(xx[0]+xx[-1])/2
    y=float(yy[0]+yy[-1])/2
    paddle=float(py[0]+py[-1])/2
    return tuple(max(-20,min(20,round(u/5))) for u in (x-141.5,y-paddle))

def play(e,state,fn,record=False):
    seed,warmup=state
    e=start(seed,warmup)
    score=0
    demo=[]
    visits=[0]*5
    missing=0
    for step in range(FRAMES//SKIP):
        pt=measure(e.getScreenRGB())
        if pt is None:
            action=1
            missing+=1
        else:
            z,action=fn(pt)
            visits[z]+=1
        reward=0
        for _ in range(SKIP):
            reward+=e.act(ACTIONS[action])
        score+=reward
        if record:demo.append((pt,action,reward))
        if e.game_over():break
    return dict(score=score,visits=visits,missing=missing,frames=(step+1)*SKIP,ended=e.game_over(),events=demo)

if __name__=='__main__':
    e=make(1200)
    state=origin(2227)
    t=time.monotonic()
    one=play(e,state,lambda pt:(0,1),True)
    assert one==play(e,state,lambda pt:(0,1),True)
    print('s per trial',(time.monotonic()-t)/2,'blank',one['missing'],'frames',one['frames'])
    print('RAM KiB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
