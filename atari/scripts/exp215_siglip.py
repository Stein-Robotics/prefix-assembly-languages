"""Is a signed subcell relation easier to read with a static SigLIP prefix?"""
import sys,time,json,random,resource
from pathlib import Path
import exp185_vision as X
X.C._g.cancel()
import torch
from torch import nn
import torch.nn.functional as F
D='cuda'
ROOT=Path('results/exp215')
ROOT.mkdir(parents=True,exist_ok=True)
from pal_work import KEPT
KEEP=KEPT/'exp215'
KEEP.mkdir(exist_ok=True,parents=True)
(KEEP/'README.md').write_text('exp215_siglip.py. Only reader and static prefix parameters. See notes/log-siglip.md.\n')
def images(seed,n=4,gap=None):
    r=random.Random(seed)
    batch=[]
    for _ in range(n):
        x,y=r.randrange(8)*64+r.randint(5,59),r.randrange(8)*64
        g=gap or r.choice([8,16,32])
        y+=r.randint(4,60-g)
        bg=tuple(r.randrange(10,96) for _ in range(3))
        a=(r.randint(200,255),r.randint(15,65),r.randint(15,65))
        b=(r.randint(15,65),r.randint(200,255),r.randint(15,65))
        for u,v in [(a,b),(b,a)]:
            im=X.Image.new('RGB',(512,512),bg)
            im.paste(u,(x-3,y-3,x+3,y+3))
            im.paste(v,(x-3,y+g-3,x+3,y+g+3))
            batch.append(im)
    return batch

def visual(v,px,prefix,collect=None):
    net=v.vision
    B=len(px)
    h=net.embeddings(pixel_values=px,patch_attention_mask=torch.ones(B,32,32,dtype=torch.bool,device=D))
    for i,L in enumerate(net.encoder.layers):
        if i not in prefix and collect is None:
            h=L(h,attention_mask=None)
            continue
        a=L.self_attn
        z=L.layer_norm1(h)
        q,k,u=[fn(z) for fn in [a.q_proj,a.k_proj,a.v_proj]]
        if collect is not None:
            collect.append(torch.stack([k,u]))
        if i in prefix:
            k,u=[torch.cat([p.to(z.dtype).expand(B,-1,-1),t],1) for p,t in zip(prefix[i],(k,u))]
        q,k,u=[t.reshape(B,-1,12,64).transpose(1,2) for t in (q,k,u)]
        z=F.scaled_dot_product_attention(q,k,u)
        h=h+a.out_proj(z.transpose(1,2).reshape(B,-1,768))
        h=h+L.mlp(L.layer_norm2(h))
    return v.conn(net.post_layernorm(h))

class Arm(nn.Module):
    def __init__(self,v,band,kind,cal):
        super().__init__()
        self.kind=kind
        self.band=band
        self.params=[]
        self.skip=False
        if band>=0:
            self.init,self.scale=cal[0][band:band+3],cal[1][band:band+3]
            self.vis=nn.Parameter(torch.zeros_like(self.init))
            self.params.append(dict(params=[self.vis],lr=.08))
        if kind.startswith('s'):
            size=int(kind[1:])
            self.init_t,self.scale_t=cal[2][:,:,:size],cal[3]
            self.lm=nn.Parameter(torch.zeros_like(self.init_t))
            self.params.append(dict(params=[self.lm],lr=.025))
        else:
            self.head=(nn.Linear(576,2) if kind=='linear' else nn.Sequential(nn.Linear(576,80),nn.GELU(),nn.Linear(80,2))).to(D)
            self.params.append(dict(params=self.head.parameters(),lr=.012))
        self.mu,self.std=cal[4:6]
    def forward(self,v,ims):
        prefix={}
        if self.band>=0 and not self.skip:
            kv=self.init+self.scale*self.vis
            prefix={self.band+i:t for i,t in enumerate(kv)}
        f=visual(v,v.pixels(ims).to(v.dtype),prefix)
        if not self.kind.startswith('s'):
            return self.head((f.float()-self.mu)/self.std).mean(1)*8
        ids,att,pos=v.batch([[v.bos]+v.block+v.enc('Is red above green? A yes B no. Answer:')]*len(f))
        pre=(self.init_t+self.scale_t*self.lm).expand(len(f),-1,-1,-1,-1)
        # The original embedding helper is inference-only. Keep gradients to visual KVs.
        emb=v.dec.emb(ids).clone()
        emb[ids==v.IMG]=f.flatten(0,1)
        h,_=v.dec.run(emb,pos,pre,att)
        return F.linear(h[:,-1],v.dec.head.weight[v.ab]).float()

@torch.no_grad()
def calibrate(v):
    ims=images(901)
    px=v.pixels(ims).to(v.dtype)
    base=v.encode(ims)
    raw=visual(v,px,{})
    bank=[]
    out=visual(v,px,{},bank)
    print('baseline and attention replay max errors',*(float((x-base).abs().max()) for x in (raw,out)))
    torch.testing.assert_close(raw,base,atol=.02,rtol=.02)
    torch.testing.assert_close(out,base,atol=.02,rtol=.02)
    kv=torch.stack(bank).float()
    start=kv[:,:,0,::101][:,:,:10].contiguous()
    scale=kv.std((2,3,4),keepdim=False)[:,:,None,None]
    t,a,p=v.batch([[v.bos]+v.enc('Read the two small coloured objects carefully and answer the question about their positions.')])
    _,cache=v.dec.run(v.embed(t,None),p,None,a)
    text=torch.stack([torch.stack([L[i][0].transpose(0,1).reshape(t.shape[1],-1) for L in cache]) for i in (0,1)]).float()
    print('shapes',start.shape,text.shape,'scales',scale.flatten().tolist())
    return start,scale,text[:,:,1:13],text.std((2,3),keepdim=True),base.float().mean((0,1)),base.float().std((0,1)).clamp_min(.01)

@torch.no_grad()
def evaluate(v,m,n):
    out={}
    for g in (8,16,32):
        scores=[]
        for j in range(0,n,8):
            z=m(v,images(700000+g*1000+j,min(n-j,8),g))
            scores+= (z[:,0]-z[:,1]).tolist()
        assert all(abs(x)<1e6 for x in scores)
        correct=[int(x>0) if i%2==0 else int(x<0) for i,x in enumerate(scores)]
        out[g]=dict(correct=sum(correct),pairs=sum(a*b for a,b in zip(correct[::2],correct[1::2])),margins=scores)
    return out
def main():
    seed,steps,n=map(int,sys.argv[1:4])
    start=time.monotonic()
    v=X.VLM()
    v.model.to(torch.bfloat16)
    v.dtype=torch.bfloat16
    tokens=[v.enc(' '+c) for c in 'AB']
    assert all(len(q)==1 for q in tokens)
    v.ab=[q[0] for q in tokens]
    cal=calibrate(v)
    y=torch.arange(8,device=D)%2
    for arm in sys.argv[4:]:
        kind,band=arm.split('_')
        band=int(band)
        name=f'{seed}-{steps}-{n}-{arm}'
        path=ROOT/(name+'.json')
        if path.exists() and json.loads(path.read_text()).get('done'):continue
        torch.manual_seed(seed)
        m=Arm(v,band,kind,cal)
        opt=torch.optim.Adam(m.params)
        trace=[]
        t=time.monotonic()
        for i in range(steps):
            if i==int(.8*steps):
                for group in opt.param_groups:group['lr']*=.25
            opt.zero_grad(set_to_none=True)
            z=m(v,images(seed*10000+i))
            loss=F.cross_entropy(z,y)
            loss.backward()
            if i==0:
                print(name,'initial grads',[(k,p.grad.norm().item()) for k,p in m.named_parameters()])
            for p in m.parameters():torch.nn.utils.clip_grad_norm_([p],1,error_if_nonfinite=True)
            opt.step()
            trace.append([loss.item(),int((z.argmax(1)==y).sum())])
            if (i+1)%40==0:print(name,i+1,sum(r[1] for r in trace[-40:]),round(time.monotonic()-t,2))
        res=evaluate(v,m,n)
        removed=None
        if band>=0:
            m.skip=True
            removed=evaluate(v,m,n)
        print(name,'test',[(d['correct'],d['pairs']) for d in res.values()],'removed',None if not removed else [d['correct'] for d in removed.values()],round(time.monotonic()-t,2))
        torch.save(m.state_dict(),KEEP/(name+'.pt'))
        X.savej(str(path),dict(seed=seed,steps=steps,n=n,arm=arm,params=sum(p.numel() for p in m.parameters()),trace=trace,res=res,removed=removed,done=True))
        print('peak RAM KiB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'GPU',torch.cuda.max_memory_allocated())
        if time.monotonic()-start>320:return 'RESUME'
    return 'DONE'
if __name__=='__main__':print(main())
