"""Development controller checks only. No learned model here."""
from exp246_env import *
root=Path('results/exp251')
root.mkdir(exist_ok=True,parents=True)
def sense(rgb):
    area=rgb[34:194,:,0]
    y,x=np.where(area==236)
    p=np.flatnonzero(area[:,141]==92)
    if not len(p) or not len(x):return None
    return int(x[0]),int(y[0]),int(p[0])
def play(seed,repeat=2,offset=0,dead=1,horizon=3500,verbose=False):
    e=start('pong',seed)
    s=0;events=[];log=[]
    for i in range(0,horizon,repeat):
        o=sense(e.getScreenRGB())
        if o:
            x,y,p=o
            dy=y-p-6+offset
            action=3 if dy< -dead else 4 if dy>dead else 0
        else:action=0
        for j in range(repeat):
            r=e.act(action)
            if r:events.append([i+j,r])
            s+=r
            if e.game_over():break
        if verbose:log.append([i,o,action,s])
        if e.game_over():break
    if verbose:(root/'sample.json').write_text(json.dumps(log))
    return dict(seed=seed,repeat=repeat,offset=offset,dead=dead,frames=i+j+1,events=events,score=s,done=e.game_over())
if __name__=='__main__':
    dst=root/'sweep.json'
    trials={}
    for repeat in [2,1,3,4]:
        for off in [0,-4,4,-2,2]:
            key=f'{repeat}_{off}'
            trials[key]=[play(i,repeat,off,verbose=(i==25100 and key=='1_0')) for i in range(25100,25103)]
            print(key,[(r['score'],len(r['events'])) for r in trials[key]])
            dst.with_suffix('.tmp').write_text(json.dumps(trials))
            dst.with_suffix('.tmp').replace(dst)
    print('DONE')
