"""Learn a single X/Y program bit. No state or image-derived prefix values."""
from pathlib import Path
import time,sys,json,random,resource
import exp215_siglip as L
from exp215_siglip import torch,F,D,X,nn
root=Path('results/exp220')
from pal_work import KEPT
keep=KEPT/'exp220'
root.mkdir(exist_ok=True,parents=True)
keep.mkdir(exist_ok=True,parents=True)
(keep/'README.md').write_text('exp220_axis.py, static KV banks plus optimiser. See notes/log-sensors.md.\n')
def batch(seed,n=3,novel=False):
    r=random.Random(seed)
    ims=[]; y=[]; q=[]
    for _ in range(n):
        ds=[12,24] if novel else [8,16,32]
        coords=[]
        for _ in range(2):
            gap=r.choice(ds)
            a=64*r.randrange(8)+r.randint(4,60-gap)
            coords.append(r.sample([a,a+gap],2))
        bg=tuple(r.randrange(10,96) for _ in range(3))
        colors=[(r.randint(200,255),r.randint(15,65),r.randint(15,65)),(r.randint(15,65),r.randint(200,255),r.randint(15,65))]
        for p in (0,1):
            im=X.Image.new('RGB',(512,512),bg)
            for j,(x,z) in enumerate(zip(*coords)):im.paste(colors[p^j],(x-3,z-3,x+3,z+3))
            for axis in [0,1]:
                q.append(axis)
                ims.append(im)
                y.append(int(coords[axis][p]>coords[axis][1-p]))
    return ims,torch.tensor(q,device=D),torch.tensor(y,device=D)
class Program(nn.Module):
    def __init__(self,cal,mode,first):
        super().__init__()
        self.mode,self.first=mode,first
        self.vcount,self.tcount={'smol':(0,4),'vision':(10,0),'both':(5,2),'static':(10,2)}[mode]
        self.groups=[]
        if self.vcount:
            self.vi=cal[0][first:first+3,:,:self.vcount]
            self.vs=cal[1][first:first+3]
            self.vis=nn.Parameter(torch.randn(1 if mode=='static' else 2,*self.vi.shape,device=D)*.015)
            self.groups.append(dict(params=[self.vis],lr=.075))
        self.ti,self.ts=cal[2][:,:,:8+self.tcount],cal[3]
        self.lm=nn.Parameter(torch.zeros(2,30,8+2*self.tcount,192,device=D))
        if self.tcount:
            self.lm.data[:,:,8:].normal_(0,.015)
        self.groups.append(dict(params=[self.lm],lr=.018))
        assert sum(p.numel() for p in self.parameters())==184320
    def forward(self,v,ims,q,ablation=None):
        b=len(ims)
        prefix={}
        if self.vcount and ablation!='off':
            sel=(1-q if ablation=='flip' else q) if self.mode!='static' else torch.zeros_like(q)
            kv=self.vi+self.vs*self.vis[sel]
            prefix={i+self.first:t.transpose(0,1) for i,t in enumerate(kv.unbind(1))}
        f=L.visual(v,v.pixels(ims).to(v.dtype),prefix)
        text=self.lm[:,:,:8].expand(b,-1,-1,-1,-1)
        if self.tcount:
            tail=self.lm[:,:,8:].reshape(2,30,2,self.tcount,192)[:,:,q].permute(2,0,1,3,4)
            text=torch.cat([text,tail],3)
        pre=self.ti+self.ts*text
        ids,att,pos=v.batch([[v.bos]+v.block+v.enc('Read the sensor. Answer:')]*b)
        z=v.dec.emb(ids).clone()
        z[ids==v.IMG]=f.flatten(0,1)
        h,_=v.dec.run(z,pos,pre,att)
        return F.linear(h[:,-1].float(),v.dec.head.weight[v.ab].float())
@torch.no_grad()
def evaluate(v,m,n,case):
    records=[]
    for i in range(0,n,3):
        ims,q,y=batch(1000000+i if case!='novel' else 2000000+i,min(3,n-i),case=='novel')
        z=m(v,ims,q,case)
        margins=(z[:,0]-z[:,1]).view(-1,4)
        assert torch.isfinite(margins).all()
        for a,b in zip(margins.tolist(),y.view(-1,4).tolist()):
            records.append(dict(m=a,y=b))
    print(case,'strict',sum((1-2*y)*x>0 for r in records for x,y in zip(r['m'],r['y'])),'of',4*n)
    return records
def main():
    t=time.monotonic()
    seed,steps,n=map(int,sys.argv[1:4])
    v=X.VLM()
    v.model.to(torch.bfloat16)
    v.dtype=torch.bfloat16
    v.ab=[v.enc(' '+c)[0] for c in 'AB']
    cal=L.calibrate(v)
    for spec in sys.argv[4:]:
        name=f'{seed}-{steps}-{n}-{spec}'
        dst=root/(name+'.json')
        if dst.exists() and json.loads(dst.read_text())['done']:continue
        mode,first=spec.split('_')
        torch.manual_seed(seed)
        m=Program(cal,mode,int(first))
        opt=torch.optim.Adam(m.groups)
        ck=keep/(name+'.pt')
        trace=[]
        if ck.exists():
            obj=torch.load(ck,map_location=D,weights_only=True)
            m.load_state_dict(obj['model'])
            opt.load_state_dict(obj['opt'])
            trace=obj['trace']
        for i in range(len(trace),steps):
            if i==int(steps*.8):
                for g in opt.param_groups:g['lr']*=.25
            opt.zero_grad(set_to_none=True)
            ims,q,y=batch(seed*100000+i)
            z=m(v,ims,q)
            loss=F.cross_entropy(z,y)
            loss.backward()
            for p in m.parameters():nn.utils.clip_grad_norm_([p],1,error_if_nonfinite=True)
            opt.step()
            trace.append([loss.item(),int((z.argmax(1)==y).sum())])
            if (i+1)%80==0 or i+1==steps or time.monotonic()-t>310:
                torch.save(dict(trace=trace,model=m.state_dict(),opt=opt.state_dict()),ck.with_suffix('.tmp'))
                ck.with_suffix('.tmp').replace(ck)
                print(name,i+1,sum(a[1] for a in trace[-80:]),round(time.monotonic()-t,1),torch.cuda.max_memory_allocated())
                if time.monotonic()-t>310:return 'RESUME'
        out={}
        for case in ['normal','novel']+(['off'] if mode!='smol' else [])+(['flip'] if mode in ('both','vision') else []):
            out[case]=evaluate(v,m,n if case=='normal' else n//2,case)
        X.savej(str(dst),dict(name=name,results=out,params=sum(p.numel() for p in m.parameters()),trace=trace,done=True))
        if time.monotonic()-t>300:return 'RESUME'
    print('peak RAM KiB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'GPU',torch.cuda.max_memory_allocated())
    return 'DONE'
if __name__=='__main__':print(main())
