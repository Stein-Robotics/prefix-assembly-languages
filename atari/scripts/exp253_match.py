"""Frozen sensor, Smol digit KV and action bank. Host interprets geometry and routes calls."""
from exp252_query import torch,sys,time,Path,json,resource,start,D,F,np,read,projection,kernel,store
from exp250_play import Runtime,Program,act
from functools import lru_cache
import hashlib
sys.path.insert(0,str(Path('writeup/motion').resolve()))
from filters import digits
root=Path('results/exp253')
root.mkdir(exist_ok=True,parents=True)
@torch.no_grad()
def arithmetic(v):
    labels=[v.enc(str(i))[0] for i in range(10)]
    pre=torch.load(store.parent/'exp244/236-900.pt',map_location=D,weights_only=True)
    info=json.loads(Path('results/exp244/236-900.json').read_text())
    keys=[tuple(r[:3]) for r in info['local'] if r[0] in ('add','sub','low','high')]
    mem={}
    for i in range(0,len(keys),48):
        group=keys[i:i+48]
        ids,att,pos=v.batch([[v.bos]+v.enc(f'{op.upper()} {a} {b} = ') for op,a,b in group],'left')
        h,_=v.dec.run(v.embed(ids,None),pos,pre.expand(len(group),-1,-1,-1,-1),att)
        z=F.linear(h[:,-1].float(),v.dec.head.weight[labels].float())
        assert torch.isfinite(z).all()
        mem.update(zip(group,z.argmax(1).tolist()))
    assert len(mem)==310 and all(mem[tuple(r[:3])]==r[3] for r in info['local'] if r[0] in ('add','sub','low','high'))
    return mem
def controller(rt,ops,src):
    rows=[s.split() for s in src.splitlines() if s.strip()]
    assert [r[0] for r in rows]==['VIEW','PEAK','PROJECT_X','REFLECT_Y','OUTWARD','BRAKE','CUT','ACT','REPEAT']
    assert rows[0][1:]==['0','34','160','194'] and rows[1][1:]==['BRIGHT_SMALL','GREEN_TALL']
    line,lead=map(int,rows[2][1:]);lo,hi=map(int,rows[3][1:])
    offset=int(rows[4][1]);brake=int(rows[5][1]);repeat=int(rows[8][1])
    program=Program((0,34,160,194),'PEAK',tuple(map(int,rows[6][1:])),tuple(rows[7][1:]),repeat)
    table=rt.compile(program)
    add,mul=ops
    @lru_cache(maxsize=65536)
    def project(x,y,b):
        h=min(lead,max(0,add(line,-x)))
        # Doubled units keep odd horizons exact. One reflection suffices after velocity clipping.
        vel=max(-4,min(4,add(y,-b)))
        z=add(mul(2,y),mul(h,vel))
        if z<2*lo:z=add(4*lo,-z)
        if z>2*hi:z=add(4*hi,-z)
        return add(z,mul(2,-offset if z<lo+hi else offset))
    def step(obs,prev):
        x,y,p=obs
        _,b,q=prev or obs
        target=project(x,y,b)
        err=add(target,-mul(2,add(p,mul(brake,add(p,-q)))))
        slot=sum(err>2*c for c in program.cuts)
        return act('pong',table[slot]),target,err
    assert repeat==2
    return step
@torch.no_grad()
def main():
    tag,first,count,cap=sys.argv[1:]
    src=Path('writeup/intercept/attack.pal').read_text()
    if tag in ('center','steadyA','steadyB'):src=src.replace('OUTWARD 6','OUTWARD 0')
    if tag=='timed':src=Path('writeup/intercept/timed.pal').read_text()
    if tag=='chase':src=src.replace('OUTWARD 6','OUTWARD 0').replace('141 24','141 0').replace('BRAKE 1','BRAKE 0')
    rt=Runtime('249-600')
    q=torch.load(store/'q.pt',map_location=D,weights_only=True)
    k=kernel(q,projection(rt.v))
    mem=arithmetic(rt.v)
    ops=tuple(lru_cache(maxsize=65536)(f) for f in digits(mem))
    if tag=='timed':
        lines=src.splitlines()
        assert lines[4]=='OUTWARD 0 AFTER 30000 6'
        threshold=int(lines[4].split()[3])
        early,late=[controller(rt,ops,src.replace(lines[4],'OUTWARD '+s)) for s in ('0','6')]
    else:step=controller(rt,ops,src)
    meta=dict(src=src,fingerprints=rt.fingerprints,kernel=hashlib.sha256(k.cpu().numpy().tobytes()).hexdigest(),
              digits=[[*key,val] for key,val in mem.items()],cap=int(cap))
    path=root/(tag+'.json')
    if path.exists():
        out=json.loads(path.read_text());assert out['meta']==meta
    else:out=dict(meta=meta,games={})
    def save():
        path.with_suffix('.tmp').write_text(json.dumps(out))
        path.with_suffix('.tmp').replace(path)
    save()
    seeds=[i for i in range(int(first),int(first)+int(count)) if str(i) not in out['games']]
    env={i:start('pong',i) for i in seeds}
    events={i:[] for i in seeds};prev={};trace=[]
    actions={i:bytearray() for i in seeds}
    t=time.time()
    print(tag,len(seeds),len(mem),meta['kernel'])
    for frame in range(0,int(cap),2):
        if not env:break
        if frame%5000==0:
            print(frame,round(time.time()-t,2),[sum(r for _,r in events[i]) for i in env])
            if time.time()-t>430:
                print('RESUME');return
        active=list(env)
        if tag=='timed':step=early if frame<threshold else late
        coords=read(np.stack([env[i].getScreenRGB()[34:194] for i in active]),k)
        for i,obs in zip(active,coords):
            a,target,err=step(obs,prev.get(i))
            actions[i].append(a)
            if i==int(first):trace.append([frame,*obs,target,err,a])
            prev[i]=obs
            e=env[i]
            for j in range(2):
                r=e.act(a)
                if r:events[i].append((frame+j,r))
                if e.game_over():break
            if e.game_over() or frame+2>=int(cap):
                row=dict(score=sum(r for _,r in events[i]),events=events[i],frames=frame+j+1,done=e.game_over())
                out['games'][str(i)]=row
                (root/f'{tag}-{i}.bin').write_bytes(actions[i])
                if i==int(first):(root/(tag+'-trace.json')).write_text(json.dumps(trace))
                print('end',i,row['score'],row['frames'],row['done'])
                del env[i];save()
    assert rt.digest()==rt.fingerprints
    print('peak',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,torch.cuda.max_memory_allocated());print('DONE')
if __name__=='__main__':main()
