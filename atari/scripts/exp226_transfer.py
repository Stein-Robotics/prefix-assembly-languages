"""Axis-coded white-dot vs green-bar comparison. Train synthetic, evaluate raw ALE."""
from pathlib import Path
import sys, time, json, random, resource
import exp220_axis as A
from exp220_axis import L,X,F,D,torch
import exp205_env as E
import numpy as np
from PIL import Image
root=Path('results/exp226')
from pal_work import KEPT
keep=KEPT/'exp226'
for d in [root,keep]:d.mkdir(parents=True,exist_ok=True)
(keep/'README.md').write_text('exp226_transfer.py. Synthetic-only training, notes/log-sensors.md\n')
def resize(im):return im.resize((512,512),Image.Resampling.NEAREST)
def scene(seed,simple):
    r=random.Random(seed)
    bg=(r.randint(45,170),r.randint(35,95),r.randint(20,85))
    im=Image.new('RGB',(160,210),bg)
    white=(r.randint(207,255),)*3
    green=(r.randint(50,110),r.randint(165,225),r.randint(45,110))
    if not simple:
        for top in (True,False):
            h=r.randint(9,32) if top else r.randint(5,12)
            col=(r.randint(0,165),)*3
            im.paste(col,(0,0,160,h) if top else (0,210-h,160,210))
        for j in range(r.randint(0,4)):
            a=r.randint(1,145)
            b=r.randint(0,20)
            colour=r.choice([green,(200,120,80),(145,145,145)])
            for k in range(5):
                x=a+r.randint(0,8);y=b+r.randint(0,10)
                im.paste(colour,(x,y,x+4,y+4))
    while True:
        x,u=r.sample(range(4,156),2)
        y,w=r.sample(range(43,186),2)
        if abs(x-u)>=6 and (not simple or abs(y-w)>=12):break
    if not simple:
        for j in range(r.randint(0,3)):
            a,b=r.randint(3,156),r.randint(45,184)
            if min(abs(a-x),abs(a-u))>5:im.paste((210,112,74),(a-2,b-8,a+2,b+8))
    dot,bar=(2,8) if simple else (r.choice([1,2,2,3]),r.choice([6,8,10]))
    im.paste(white,(x-1,y-dot,x+1,y+dot))
    im.paste(green,(u-2,w-bar,u+2,w+bar))
    return resize(im),[int(x>u),int(y>w)]

def batch(seed,simple):
    ims=[];labels=[]
    for j in range(3):
        im,y=scene(seed+j,simple)
        ims.extend([im,im,im.transpose(Image.Transpose.ROTATE_180),im.transpose(Image.Transpose.ROTATE_180)])
        labels.extend(y+[1-a for a in y])
    return ims,torch.arange(2,device=D).repeat(6),torch.tensor(labels,device=D)

def frames(n):
    for k in range(8):
        seed=822600+k
        env=E.start(seed)
        r=random.Random(seed)
        count=0
        for step in range(500):
            action=r.choice(E.ACTIONS)
            for _ in range(4):env.act(action)
            if step%3:continue
            rgb=env.getScreenRGB().copy()
            # These pixels are used only for offline scoring and deletion.
            y,x=np.nonzero(rgb[34:194,:,0]==236)
            bar=np.flatnonzero(rgb[34:194,141,0]==92)
            if len(x)!=8 or len(bar)!=16:continue
            dx,dy=float(x.mean()-141.5),float(y.mean()-bar.mean())
            if not dx or not dy:continue
            blank=rgb.copy()
            blank[y+34,x]=rgb[100,0]
            yield resize(Image.fromarray(rgb)),resize(Image.fromarray(blank)),dict(seed=seed,step=step,dx=dx,dy=dy)
            count+=1
            if count==n:break
        assert count==n,(seed,count)

@torch.no_grad()
def test(v,m,n):
    data=[]
    for i in range(0,8*n,6):
        examples=[scene(91100000+j,False) for j in range(i,min(i+6,8*n))]
        ims=[im for im,y in examples for _ in range(2)]
        z=m(v,ims,torch.arange(2,device=D).repeat(len(examples)))
        for (_,y),mar in zip(examples,(z[:,0]-z[:,1]).reshape(-1,2).tolist()):
            data.append(dict(y=y,m=mar))
    ale=[]
    buf=[]
    for orig,blank,row in frames(n):
        buf.append((orig,blank,row))
        if len(buf)==3 or len(buf)+len(ale)==8*n:
            ims=[im for a,b,_ in buf for im in [a,a,b,b]]
            z=m(v,ims,torch.arange(2,device=D).repeat(len(ims)//2))
            assert torch.isfinite(z).all()
            for (_,_,info),mar in zip(buf,(z[:,0]-z[:,1]).reshape(-1,4).tolist()):
                ale.append(dict(**info,m=mar))
            buf=[]
    assert len(ale)==len(data)==8*n
    for idx in [1,3]:
        print('Y',idx,[sum(r['m'][idx]*r['dy']<0 for r in ale if (r['dy']>0)==a) for a in [False,True]],
              [sum((r['dy']>0)==a for r in ale) for a in [False,True]])
    return dict(synthetic=data,ale=ale)

def main():
    t=time.monotonic()
    seed,steps,n=map(int,sys.argv[1:4])
    v=X.VLM()
    v.model.to(torch.bfloat16)
    v.dtype=torch.bfloat16
    v.ab=[v.enc(' '+c)[0] for c in 'AB']
    cal=L.calibrate(v)
    for mode in sys.argv[4:]:
        name=f'{seed}-{steps}-{n}-{mode}'
        dst=root/(name+'.json')
        if dst.exists() and json.loads(dst.read_text())['done']:continue
        torch.manual_seed(seed)
        m=A.Program(cal,mode,4)
        opt=torch.optim.Adam(m.groups)
        path=keep/(name+'.pt')
        trace=[]
        if path.exists():
            obj=torch.load(path,map_location=D,weights_only=True)
            m.load_state_dict(obj['model'])
            opt.load_state_dict(obj['opt'])
            trace=obj['trace']
        for i in range(len(trace),steps):
            if i==int(.8*steps):
                for g in opt.param_groups:g['lr']*=.25
            ims,q,y=batch(600000000+seed*100000+3*i,i<steps//5)
            opt.zero_grad(set_to_none=True)
            z=m(v,ims,q)
            loss=F.cross_entropy(z,y)
            loss.backward()
            for p in m.parameters():torch.nn.utils.clip_grad_norm_([p],1,error_if_nonfinite=True)
            opt.step()
            trace.append([loss.item(),int((z.argmax(1)==y).sum())])
            if (i+1)%100==0 or i+1==steps or time.monotonic()-t>305:
                torch.save(dict(model=m.state_dict(),opt=opt.state_dict(),trace=trace),path.with_suffix('.tmp'))
                path.with_suffix('.tmp').replace(path)
                print(name,i+1,sum(a[1] for a in trace[-100:]),round(time.monotonic()-t,1),torch.cuda.max_memory_allocated())
                if time.monotonic()-t>305:return 'RESUME'
        results=test(v,m,n)
        X.savej(str(dst),dict(name=name,results=results,trace=trace,done=True))
        if time.monotonic()-t>285:return 'RESUME'
    print('RAM KiB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return 'DONE'
if __name__=='__main__': print(main())
