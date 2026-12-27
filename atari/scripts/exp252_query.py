"""Stride-one learned spatial queries over the frozen SmolVLM patch projection."""
from exp247_sensor import X,torch,sys,time,Path,json,resource,start,D,nn,F,np
dest=Path('results/exp252')
from pal_work import KEPT
store=KEPT/'exp252'
def projection(v):
    w=v.vision.embeddings.patch_embedding.weight.detach().float()
    assert w.shape[1:]==(3,16,16),w.shape
    return w.flatten(1)
def scenes(n):
    def rnd(a,b):return torch.randint(a,b,(n,1,1,1),device=D)
    a,b=torch.arange(48,device=D)[None,None,:,None],torch.arange(48,device=D)[None,None,None,:]
    x,y=rnd(8,28),rnd(8,41)
    u,p=rnd(32,41),rnd(8,41)
    def color(r,g,t):
        return torch.tensor([r,g,t],device=D)[None,:,None,None]+torch.rand(n,3,1,1,device=D)*38-19
    field=color(145,75,30).expand(n,3,48,48)
    for i,j,w,h,c in [(rnd(2,6),rnd(8,41),2,8,color(210,130,80)),(u,p,2,8,color(90,180,90)),(x,y,1,2,color(230,230,230))]:
        field=torch.where((b>=i-w)&(b<i+w)&(a>=j-h)&(a<j+h),c,field)
    label=torch.cat([(y-8)*33+x-8,(p-8)*33+u-8],1)
    return field/127.5-1,label.flatten()
def kernel(q,w):return (q@w).view(2,3,16,16)
def field(rgb):
    t=torch.as_tensor(rgb,device=D).permute(0,3,1,2).float()/127.5-1
    return F.pad(t-t.mean((2,3),keepdim=True),(8,7,8,7))
def read(rgb,k):
    logits=F.conv2d(field(rgb),k).flatten(2)
    ix=logits.argmax(-1)
    return torch.stack((ix[:,0]%160,ix[:,0]//160,ix[:,1]//160),1).tolist()
@torch.no_grad()
def check(q,w):
    from exp251_ceiling import sense
    e=start('pong',25210);xs=[];ref=[]
    for i in range(2400):
        rgb=e.getScreenRGB()
        r=sense(rgb)
        if r:
            x,y,p=r
            xs.append(rgb[34:194].copy());ref.append([x+1,y+2,p+8])
        e.act([0,3,4][(i//12)%3])
    def metrics(k):
        pr=np.array(sum([read(np.stack(xs[i:i+32]),k) for i in range(0,len(xs),32)],[]))
        diff=abs(pr-ref)
        return dict(n=len(xs),exact=(diff==0).mean(0).tolist(),mae=diff.mean(0).tolist(),
                    errors=[[a,b.tolist()] for a,b in zip(ref,pr) if a!=b.tolist()][:5])
    px=field(np.stack(xs[:2]))
    patches=F.unfold(px,16)[:,:,::31]
    err=((q@(w@patches))-F.conv2d(px,kernel(q,w)).flatten(2)[:,:,::31]).abs().max().item()
    return dict(learned=metrics(kernel(q,w)),random=metrics(kernel(torch.randn_like(q),w)),max_error=err)
if __name__=='__main__':
    dest.mkdir(exist_ok=True);store.mkdir(exist_ok=True)
    (store/'README.md').write_text('scripts/exp252_query.py. Synthetic localizers. See notes/log-intercept.md.\n')
    torch.manual_seed(252)
    v=X.VLM();w=projection(v);print(w.shape)
    q=nn.Parameter(torch.zeros(2,w.shape[0],device=D))
    opt=torch.optim.Adam([q],lr=.025)
    for i in range(601):
        inputs,target=scenes(48)
        scores=F.conv2d(inputs,kernel(q,w)).flatten(2).flatten(0,1)
        loss=F.cross_entropy(scores,target)
        opt.zero_grad();loss.backward();opt.step()
        if i%100==0:print(i,loss.item(),(scores.argmax(-1)==target).float().mean().item())
    torch.save(q.detach().cpu(),store/'q.pt')
    out=check(q,w)
    print(out);(dest/'query.json').write_text(json.dumps(out))
    print('peak',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,torch.cuda.max_memory_allocated());print('DONE')
