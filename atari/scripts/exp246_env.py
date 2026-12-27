from pathlib import Path
import ale_py as ale
import numpy as np,random,json,time
from PIL import Image
ale.ALEInterface.setLoggerMode(ale.LoggerMode.Error)
def start(game,seed):
    assert game in ('pong','freeway')
    e=ale.ALEInterface()
    e.setInt('random_seed',seed)
    e.setInt('frame_skip',1)
    e.setFloat('repeat_action_probability',.25)
    e.loadROM(str(Path(ale.__file__).parent/('roms/'+game+'.bin')))
    rng=random.Random(seed)
    for i in range(rng.randrange(60,101)):
        a=(1 if i<56 else rng.choice([3,0,4])) if game=='pong' else 0
        assert e.act(a)==0
    return e
if __name__=='__main__':
    dest=Path('results/exp246');dest.mkdir(exist_ok=True,parents=True)
    e=start('freeway',246)
    print(ale.__version__,e.getMinimalActionSet())
    frames=[];rewards=[]
    for i in range(6000):
        if i in (0,24,48,72,96,120,144,168):
            im=e.getScreenRGB().copy()
            frames.append(im)
            if not i:print(np.unique(im.reshape(-1,3),axis=0).tolist())
        r=e.act(2)
        if r:rewards.append(i)
        if e.game_over():break
    print(i,rewards)
    im=Image.fromarray(np.vstack([np.hstack(frames[:4]),np.hstack(frames[4:])]))
    im.save(dest/'inspection.png')
    print('DONE')
