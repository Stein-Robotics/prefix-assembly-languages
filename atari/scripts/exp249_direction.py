"""One additional argument for a left-offset region above the marker."""
from exp247_sensor import *
import exp247_sensor as S
root=Path('results/exp249')
store=keep.parent/'exp249'
for d in (root,store):d.mkdir(parents=True,exist_ok=True)
(store/'README.md').write_text('exp249_direction.py extends exp247-1100. notes/log-two-games.md\n')
def draw(seed,pos):
    r=random.Random(seed)
    w,h=80,176
    gray=r.randint(124,158)
    im=Image.new('RGB',(w,h),(gray,)*3)
    x=r.randint(32,48)
    y=r.randint(23,172)
    cy=y-r.randint(7,23)
    pitch=r.choice((15,16,16,17))
    color=(r.randint(235,255),r.randint(230,255),r.randint(54,105))
    def car(a,b):
        c=r.choice([(172,36,42),(37,38,168),(163,96,27),(145,174,69),(90,93,205),(108,105,24),(220,112,112)])
        c=tuple(max(0,min(255,u+r.randint(-20,20))) for u in c)
        im.paste(c,(a-4,b-4,a+4,b+4))
        for j in (-1,1):
            im.paste((12,12,12),(a+2*j-1,b-2,a+2*j,b+2))
    for b in range(cy-13*pitch,cy+13*pitch,pitch):
        if not -6<b<h+6:continue
        line=(r.randint(160,225),)*3
        for a in range(r.randrange(8),w,8):im.paste(line,(a,b+7,a+r.choice((2,4)),b+8))
        if b!=cy and r.random()<.5:
            u=r.randrange(w)
            if 3<=y-b<=26 and -22<=u-x<=7:continue
            car(u,b)
    if r.random()<.8:
        j=r.randint(60,115)
        for a in range(r.randrange(8),w,8):
            for t in [j-2,j+2]:im.paste(color,(a,t,a+4,t+1))
    off=r.randint(-19,3)
    far=r.choice([r.randint(5,22),r.randint(-30,-21)])
    car(x+(off if pos else far),cy)
    im.paste(color,(x-2,y-3,x+2,y+3))
    im.paste(color,(x-3,y-1,x+3,y+2))
    im.paste((245,245,245),(x-3,y,x-1,y+2))
    return resize(im)
def batch(seed):return [draw(seed+j//2,j%2) for j in range(12)]
def loadbase(v):
    m=extend(setup(v))
    ck=torch.load(keep/'247-1100.pt',weights_only=True,map_location=D)
    m.load_state_dict(ck['model'])
    m.vis=nn.Parameter(torch.cat([m.vis,m.vis[2:3].clone()],0))
    return m
def main():
    t=time.monotonic()
    seed,steps=map(int,sys.argv[1:3]);tag=f'{seed}-{steps}'
    v=X.VLM()
    m=loadbase(v)
    old=m.vis[:3].detach().clone()
    opt=torch.optim.Adam([m.vis],lr=.032)
    ck=store/(tag+'.pt')
    trace=[]
    if ck.exists():
        obj=torch.load(ck,weights_only=True,map_location=D)
        m.load_state_dict(obj['model']);opt.load_state_dict(obj['opt']);trace=obj['trace']
    q=torch.full((12,),3,device=D,dtype=torch.long)
    y=torch.arange(12,device=D)%2
    for i in range(len(trace),steps):
        if i==int(.8*steps):opt.param_groups[0]['lr']*=.25
        ims=batch(32000000+seed*10000+6*i)
        opt.zero_grad(set_to_none=True)
        z=m(v,ims,q)
        loss=F.cross_entropy(z,y)
        loss.backward()
        nn.utils.clip_grad_norm_([m.vis],1,error_if_nonfinite=True)
        opt.step()
        trace.append((loss.item(),int((z.argmax(1)==y).sum())))
        if (i+1)%100==0 or i+1==steps or time.monotonic()-t>300:
            assert torch.equal(old,m.vis[:3])
            torch.save(dict(model=m.state_dict(),opt=opt.state_dict(),trace=trace),ck.with_suffix('.tmp'))
            ck.with_suffix('.tmp').replace(ck)
            print(tag,i+1,sum(b for a,b in trace[-100:]),round(time.monotonic()-t,1),torch.cuda.max_memory_allocated())
            if time.monotonic()-t>300:return 'RESUME'
    with torch.no_grad():
        mar=[]
        for j in range(1 if steps<10 else 32):
            z=m(v,batch(73000000+j*6),q)
            mar+=(z[:,1]-z[:,0]).tolist()
        print('test',sum((p>0)==bool(j%2) for j,p in enumerate(mar)),len(mar),'both',sum(a<0<b for a,b in zip(mar[::2],mar[1::2])))
        X.savej(str(root/(tag+'.json')),dict(trace=trace,margins=mar))
    print('RAM KiB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return 'DONE'
if __name__=='__main__':print(main())
