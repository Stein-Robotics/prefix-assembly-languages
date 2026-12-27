"""Raw RGB only. One SmolVLM instance and compiled sensor/action vocabulary."""
from exp247_sensor import X,torch,sys,time,Path,json,resource,start,image,setup,extend,keep,D,VIEW
import exp204_arcade as M
import hashlib
from exp249_direction import loadbase,store,Image,resize
from dataclasses import dataclass,asdict
root=Path('results/exp250');root.mkdir(exist_ok=True,parents=True)
programs=Path('writeup/two-games/programs')
sensors=['ORDER_X','ORDER_Y','AHEAD','AHEAD_LEFT']
moves=['UP','WAIT','DOWN']
@dataclass(frozen=True)
class Program:
    view:tuple
    sensor:str
    cuts:tuple
    actions:tuple
    repeat:int
    mirror:int=0
    def render(self,rgb):
        im=Image.fromarray(rgb).crop(self.view)
        if self.mirror:
            rect=(0,0,im.width,self.mirror-self.view[1])
            im.paste(im.crop(rect).transpose(Image.Transpose.FLIP_LEFT_RIGHT),rect)
        return resize(im)
    def slot(self,margin):
        return sum(margin>x for x in self.cuts) if margin else 2
    def code(self):
        return ''.join('ABC'[moves.index(a)] for a in self.actions)
def assemble(src):
    rows=[s.split() for s in src.splitlines() if s.strip() and not s.startswith('#')]
    flip=0
    if len(rows)>1 and rows[1][0]=='MIRROR_TOP' and len(rows[1])==2:
        flip=int(rows.pop(1)[1])
    if [r[0] for r in rows]!=['VIEW','SENSE','CUT','ACT','REPEAT'] or list(map(len,rows))!=[5,2,5,6,2]:
        raise ValueError(src)
    v=tuple(map(int,rows[0][1:]));a=rows[1][1];c=tuple(map(float,rows[2][1:]));m=tuple(rows[3][1:]);k=int(rows[4][1])
    if not (0<=v[0]<v[2]<=160 and 0<=v[1]<v[3]<=210 and a in sensors and tuple(sorted(c))==c and
            set(m)<=set(moves) and 1<=k<=16):raise ValueError(src)
    if flip and not v[1]<flip<=v[3]:raise ValueError(src)
    return Program(v,a,c,m,k,flip)
def load(name):return assemble((programs/(name+'.pal')).read_text())
def act(game,i):return {'pong':[3,0,4],'freeway':[2,0,5]}[game][i]
class Runtime:
    @torch.no_grad()
    def __init__(self,tag):
        self.machine=M.Machine('arc1')
        self.v=v=self.machine.v
        assert self.machine.start_step==1200
        self.model=m=loadbase(v)
        ck=torch.load(store/(tag+'.pt'),map_location=D,weights_only=True)
        assert len(ck['trace'])==int(tag.split('-')[1])
        assert torch.equal(m.lm,ck['model']['lm']) and torch.equal(m.vis[:3],ck['model']['vis'][:3])
        m.load_state_dict(ck['model']);m.requires_grad_(False)
        self.tables={}
        self.machine.p.requires_grad_(False)
        self.fingerprints=self.digest()
    def digest(self):
        return [hashlib.sha256(t.detach().cpu().numpy().tobytes()).hexdigest() for t in (self.model.lm,self.model.vis,self.machine.p)]
    @torch.no_grad()
    def compile(self,program):
        key=program.code()
        if key not in self.tables:
            row=tuple('ABC'.index(x) for x in key)
            output=self.machine.tables([row],axis=1)[0]
            assert list(row)==list(output),(key,output)
            self.tables[key]=output
        return self.tables[key]
    @torch.no_grad()
    def read(self,ims,ix):
        z=self.model(self.v,ims,torch.tensor(ix,device=D))
        assert torch.isfinite(z).all()
        return (z[:,1]-z[:,0]).tolist()
def play(rt,jobs,limit,clock):
    rows=[];envs=[];tables=[]
    for game,p,seed,name in jobs:
        tables.append(rt.compile(p))
        envs.append(start(game,seed))
        rows.append(dict(game=game,seed=seed,name=name,source=asdict(p),table=tables[-1],score=0,frames=0,done=False,trace=[]))
    while True:
        active=[j for j,r in enumerate(rows) if not r['done'] and r['frames']<limit]
        if not active:break
        ims=[];ix=[]
        for j in active:
            p=jobs[j][1]
            ims.append(p.render(envs[j].getScreenRGB().copy()))
            ix.append(sensors.index(p.sensor))
        margins=rt.read(ims,ix)
        for j,z in zip(active,margins):
            p=jobs[j][1];env=envs[j];r=rows[j]
            slot=p.slot(z);cmd=tables[j][slot]
            reward=0
            for k in range(min(p.repeat,limit-r['frames'])):
                reward+=env.act(act(r['game'],cmd))
                r['frames']+=1
                if env.game_over():r['done']=True;break
            r['score']+=reward
            r['trace'].append([z,slot,cmd,reward])
        if len(rows[active[0]]['trace'])%500==0:
            print('progress',rows[active[0]]['frames'],[r['score'] for r in rows],round(time.monotonic()-clock,1))
    return rows
def main():
    t=time.monotonic()
    tag,name,base,count,limit,*specs=sys.argv[1:]
    dst=root/(name+'.json')
    if dst.exists() and json.loads(dst.read_text()).get('done'):return 'DONE'
    rt=Runtime(tag)
    groups=[(g,p) for g,p in [s.split('/') for s in specs]]
    jobs=[(g,load(p),int(base)+k,p) for k in range(int(count)) for g,p in groups]
    assert len(jobs)<=16
    rows=play(rt,jobs,int(limit),t)
    for r in rows:
        print(r['name'],r['seed'],r['frames'],r['score'],r['done'],[sum(t[2]==i for t in r['trace']) for i in range(3)])
    assert rt.digest()==rt.fingerprints
    M.save(dst,dict(done=True,tag=tag,hashes=rt.fingerprints,runs=rows))
    print('peak',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,torch.cuda.max_memory_allocated(),time.monotonic()-t)
    return 'DONE'
if __name__=='__main__':print(main())
