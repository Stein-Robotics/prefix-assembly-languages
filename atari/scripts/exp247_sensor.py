"""One shared Smol prefix, a visual vocabulary and synthetic traffic fields."""
from exp226_transfer import A,L,X,D,F,torch,Image,Path,sys,time,json,resource,random,np,resize
from exp246_env import start
from torch import nn
root=Path('results/exp247')
from pal_work import KEPT
keep=KEPT/'exp247'
for d in (root,keep):d.mkdir(parents=True,exist_ok=True)
(keep/'README.md').write_text('exp247_sensor.py. See notes/log-two-games.md. Requires exp226/231-1400-48-vision.\n')
VIEW=(8,20,88,196)
def image(rgb,view=VIEW):
    im=Image.fromarray(rgb)
    return resize(im.crop(view) if view else im)
def scene(seed,positive,easy=False):
    r=random.Random(seed)
    w,h=80,176
    gray=r.randint(116,162)
    im=Image.new('RGB',(w,h),(gray,)*3)
    x=r.randint(30,48)
    dy=r.randint(10,18) if easy else r.randint(7,23)
    y=r.randint(26,168)
    cy=y-dy
    pitch=r.randint(15,18)
    def car(a,b):
        base=r.choice([(172,36,42),(37,38,168),(163,96,27),(145,174,69),(90,93,205),(108,105,24),(220,112,112)])
        c=tuple(max(0,min(255,u+r.randint(-25,25))) for u in base)
        ww=r.randint(3,5)
        im.paste(c,(a-ww,b-4,a+ww,b+4))
        for j in (-1,1):
            im.paste((20,20,20),(a+2*j-1,b-2,a+2*j,b+2))
    if not easy:
        for b in range(cy-12*pitch,cy+12*pitch,pitch):
            if not -6<b<h+6:continue
            color=(r.randint(170,230),)*3
            for a in range(r.randrange(8),w,8):im.paste(color,(a,b+7,a+r.choice((2,4)),b+8))
            if b!=cy and r.random()<.55:
                a=r.randrange(w)
                if 4<=y-b<=26 and abs(a-x)<=18:continue
                car(a,b)
    off=r.randint(0,8 if easy else 12)
    far=r.randint(24 if easy else 14,29)
    sign=r.choice([-1,1])
    car(x+sign*(off if positive else far),cy)
    col=(r.randrange(229,256),r.randrange(222,256),r.randrange(45,117))
    im.paste(col,(x-2,y-3,x+2,y+3))
    im.paste(col,(x-3,y-1,x+3,y+2))
    im.paste((245,245,245),(x-3,y,x-1,y+2))
    return resize(im)
def setup(v):
    v.model.to(torch.bfloat16)
    v.dtype=torch.bfloat16
    v.ab=[v.enc(' '+c)[0] for c in 'AB']
    model=A.Program(L.calibrate(v),'vision',4)
    ck=torch.load(keep.parent/'exp226/231-1400-48-vision.pt',weights_only=True,map_location=D)
    model.load_state_dict(ck['model'])
    model.requires_grad_(False)
    return model
def extend(m):
    m.vis=nn.Parameter(torch.cat([m.vis,m.vis[1:2].clone()],dim=0))
    return m
def batch(seed,easy=False):
    return [scene(seed+j//2,j%2,easy) for j in range(12)]
def main():
    t=time.monotonic()
    seed,steps=map(int,sys.argv[1:3]);tag=f'{seed}-{steps}'
    v=X.VLM()
    m=extend(setup(v))
    old=m.vis[:2].detach().clone()
    opt=torch.optim.Adam([m.vis],lr=.065)
    ck=keep/(tag+'.pt')
    trace=[]
    if ck.exists():
        obj=torch.load(ck,weights_only=True,map_location=D)
        m.load_state_dict(obj['model']);opt.load_state_dict(obj['opt']);trace=obj['trace']
    q=torch.full((12,),2,device=D,dtype=torch.long)
    y=torch.arange(12,device=D)%2
    for i in range(len(trace),steps):
        if i==int(.8*steps):opt.param_groups[0]['lr']*=.25
        ims=batch(24700000+seed*10000+6*i,i<steps//6)
        opt.zero_grad(set_to_none=True)
        z=m(v,ims,q)
        loss=F.cross_entropy(z,y)
        loss.backward()
        nn.utils.clip_grad_norm_([m.vis],1,error_if_nonfinite=True)
        opt.step()
        trace.append((loss.item(),int((z.argmax(1)==y).sum())))
        if (i+1)%100==0 or i+1==steps or time.monotonic()-t>300:
            assert torch.equal(old,m.vis[:2])
            torch.save(dict(model=m.state_dict(),opt=opt.state_dict(),trace=trace),ck.with_suffix('.tmp'))
            ck.with_suffix('.tmp').replace(ck)
            print(tag,i+1,sum(b for a,b in trace[-100:]),round(time.monotonic()-t,1),torch.cuda.max_memory_allocated())
            if time.monotonic()-t>300:return 'RESUME'
    with torch.no_grad():
        mar=[]
        for j in range(1 if steps<10 else 32):
            z=m(v,batch(70000000+j*6),q)
            mar+=(z[:,1]-z[:,0]).tolist()
        print('test',sum((p>0)==bool(j%2) for j,p in enumerate(mar)),len(mar),'both',sum(a<0<b for a,b in zip(mar[::2],mar[1::2])))
        X.savej(str(root/(tag+'.json')),dict(trace=trace,margins=mar))
    print('RAM KiB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return 'DONE'
if __name__=='__main__':print(main())
