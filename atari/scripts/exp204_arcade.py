"""Frozen SmolVLM. Synthetic sensor, compiled actions, reward editor. No ALE import."""
import os,sys,time,resource,traceback,random,json,itertools
from pathlib import Path
os.environ["HF_HUB_OFFLINE"]="1"
import exp185_vision as X
X.C._g.cancel()
import torch
import torch.nn.functional as F
from PIL import Image,ImageDraw

ROOT=Path('results/exp204')
from pal_work import KEPT
KEEP=KEPT/'exp204'
KEEP.mkdir(exist_ok=True,parents=True)
ROOT.mkdir(exist_ok=True,parents=True)
def save(path,obj):
    path.with_suffix('.tmp').write_text(json.dumps(obj,indent=1)+'\n')
    path.with_suffix('.tmp').replace(path)
def zone(v):
    return sum(v>e for e in (-7,-2,1,6))
def picture(pair):
    im=Image.new('RGB',(512,512),'white')
    d=ImageDraw.Draw(im)
    for v,y,col in zip(pair,(150,362),('#db3628','#2064db')):
        for i,(a,b) in enumerate(zip((-20,-6,-1,2,7),(-7,-2,1,6,20))):
            d.rectangle([251+a*11,y-51,261+b*11,y+51],fill='#ecedf0' if i%2 else '#cdd4d9')
        x=256+11*v
        d.rectangle([x-7,y-68,x+7,y+68],fill=col)
    return im
def best(scores,old):
    return old if scores[old]==max(scores) else scores.index(max(scores))
A='ABC'
Z='01234'
ALL=list(itertools.product(range(-20,21),repeat=2))
HOLD=set(random.Random(2004).sample(ALL,337))
TRAIN=[p for p in ALL if p not in HOLD]
def score_query(j,old,s):
    return f"slot {j} old {A[old]}\nA {s[0]} B {s[1]} C {s[2]}\nPATCH {j} ="
def choose_query(j):
    return f"zone {j}\nact ="
def sense_query(q):
    return 'read '+('red','blue')[q]+' ='
class Machine:
    def __init__(self,tag):
        self.v=v=X.VLM()
        v.model.to(torch.bfloat16)
        v.dtype=torch.bfloat16
        self.tag=tag
        self.path=KEEP/(tag+'.pt')
        self.start_step=0
        self.opt_state=None
        self.words=[v.enc(x) for x in Z]+[v.enc(' '+x) for x in A]
        assert all(len(w)==1 for w in self.words),self.words
        self.vocab=torch.tensor([w[0] for w in self.words],device='cuda')
        with torch.no_grad():
            text="This is a display with two tracks. Read the indicated position and choose an action according to the program. Keep the best score."
            t,att,pos=v.batch([[v.bos]+v.enc(text)])
            _,kv=v.dec.run(v.embed(t,None),pos,None,att)
            raw=torch.stack([torch.stack([l[i][0].transpose(0,1).reshape(len(t[0]),-1) for l in kv]) for i in (0,1)]).float()
            self.start=raw[:,:,[*range(1,14)]+[14]*5]
            self.scale=raw.std((2,3),keepdim=True)
        self.p=torch.nn.Parameter(torch.zeros(2,v.dec.NL,23,v.dec.KVW,device='cuda'))
        if self.path.exists():
            ck=torch.load(self.path,weights_only=True,map_location='cuda')
            self.p.data.copy_(ck['p'])
            self.start_step=ck['i']
            self.opt_state=ck['opt']
        print('machine',tag,self.start_step,self.start.shape,self.vocab.tolist())
    def pre(self,programs,queries):
        # 12 drivers, a track selector, then five keyed action slots
        p=self.p
        b=len(programs)
        idx=torch.tensor(programs,device='cuda')
        axis=torch.tensor(queries,device='cuda')
        keys=p[0,:,14:19][:,None].expand(-1,b,-1,-1)
        vals=p[1,:,19:22][:,idx]
        rules=torch.stack([keys,vals],0)
        driver=p[:,:,:12][:,:,None].expand(-1,-1,b,-1,-1)
        sensor=p[:,:,12:14][:,:,axis].unsqueeze(3)
        d=torch.cat([driver,sensor,rules],dim=3).permute(2,0,1,3,4)
        return self.start+self.scale*d
    def logits(self,progs,axes,text,features=None):
        v=self.v
        ids,att,pos=v.batch([[v.bos]+(v.block if features is not None else [])+v.enc(s) for s in text],'left')
        emb=v.embed(ids,features)
        h,_=v.dec.run(emb,pos,self.pre(progs,axes),att)
        return v.dec.head(h[:,-1]).float()
    def train_step(self,i,b,bank):
        r=random.Random(204000+i)
        programs=[r.choices(range(3),k=5) for _ in range(3*b)]
        axes=r.choices(range(2),k=3*b)
        pairs=r.choices(TRAIN,k=b)
        labels=[zone(pair[q]) for pair,q in zip(pairs,axes)]
        # Selector is specified by a compiled part alone.
        loss=F.cross_entropy(self.logits(programs[:b],axes[:b],['read =']*b,
                      bank[[index[p] for p in pairs]]),self.vocab[labels])
        loss.backward()
        text=[]; y=[]
        for prog in programs[b:2*b]:
            j=r.randrange(5)
            text.append(choose_query(j)); y.append(5+prog[j])
        for prog in programs[2*b:]:
            j=r.randrange(5)
            s=r.choices(range(10),k=3)
            if r.random()<.2:
                s=[r.randrange(4)]*3
            text.append(score_query(j,prog[j],s)); y.append(5+best(s,prog[j]))
        other=F.cross_entropy(self.logits(programs[b:],axes[b:],text),self.vocab[y])
        other.backward()
        return round(loss.item(),4),round(other.item(),4)
    @torch.no_grad()
    def predict(self,programs,axes,text,features=None,kind='act'):
        cutoff=5 if kind=='act' else 0
        size=3 if cutoff else 5
        logits=self.logits(programs,axes,text,features)
        picks=logits[:,self.vocab[cutoff:cutoff+size]].argmax(1)
        return picks.tolist(),(logits.argmax(1)!=self.vocab[cutoff+picks]).sum().item()
    @torch.no_grad()
    def tables(self,programs,axis=0):
        pred=[]
        for off in range(0,len(programs),12):
            part=programs[off:off+12]
            z,_=self.predict([p for p in part for _ in range(5)],[axis]*5*len(part),
                           [choose_query(j) for p in part for j in range(5)])
            pred.extend([z[k:k+5] for k in range(0,len(z),5)])
        return pred
    @torch.no_grad()
    def images(self,pairs):
        return torch.cat([self.v.encode([picture(x) for x in pairs[i:i+24]]) for i in range(0,len(pairs),24)])
    @torch.no_grad()
    def test(self,bank,tiny=False):
        r=random.Random(204)
        programs=list(itertools.product(range(3),repeat=5))
        if tiny: programs=programs[:3]
        policies=self.tables(programs)
        edits=[]
        for _ in range(4 if tiny else 512):
            p=r.choice(programs)
            j=r.randrange(5)
            s=r.choices(range(10),k=3)
            if r.random()<.1:s=[1,1,1]
            edits.append((p,score_query(j,p[j],s),best(s,p[j])))
        pred=[]
        for k in range(0,len(edits),32):
            ex=edits[k:k+32]
            pred+=self.predict([a for a,t,y in ex],[0]*len(ex),[t for a,t,y in ex])[0]
        print('tables',sum(list(a)==b for a,b in zip(programs,policies)),len(programs),'edits',sum(a==y for a,(_,_,y) in zip(pred,edits)),len(edits))
        stats=dict(programs=len(programs),exact_programs=sum(list(a)==b for a,b in zip(programs,policies)),
                   actions=sum(x==y for a,b in zip(programs,policies) for x,y in zip(a,b)),
                   edits=len(edits),correct_edits=sum(a==y for a,(_,_,y) in zip(pred,edits)))
        # Full sensor inputs include the program. Check interference across programs.
        for axis in [0,1]:
            pairs=sorted(HOLD)[:4 if tiny else None]
            out=[]; invalid=0
            for k in range(0,len(pairs),24):
                part=pairs[k:k+24]
                f=self.images(part)
                z,bad=self.predict(r.choices(programs,k=len(part)),[axis]*len(part),['read =']*len(part),f,'sense')
                out+=z; invalid+=bad
            truth=[zone(pair[axis]) for pair in pairs]
            stats[f'track{axis}']=dict(n=len(pairs),exact=sum(x==y for x,y in zip(out,truth)),invalid=invalid,
                  confusion=[[sum(a==x and b==y for a,b in zip(truth,out)) for y in range(5)] for x in range(5)])
        print(stats)
        save(ROOT/f'{self.tag}-test.json',stats)

index={x:i for i,x in enumerate(TRAIN)}
def main():
    tag,steps,b=sys.argv[1:4]
    steps,b=int(steps),int(b)
    t=time.monotonic()
    torch.manual_seed(204)
    model=Machine(tag)
    opt=torch.optim.Adam([model.p],lr=.012)
    if model.opt_state:opt.load_state_dict(model.opt_state)
    tiny=tag.startswith('tiny')
    if model.start_step<steps:
        if tiny:
            global TRAIN
            TRAIN=TRAIN[:16]
        bank=model.images(TRAIN)
        print('bank',bank.shape,round(time.monotonic()-t,1))
        for i in range(model.start_step,steps):
            if i>=steps*.8:opt.param_groups[0]['lr']=.004
            opt.zero_grad(set_to_none=True)
            losses=model.train_step(i,b,bank)
            torch.nn.utils.clip_grad_norm_([model.p],1,error_if_nonfinite=True)
            opt.step()
            if (i+1)%50==0 or i+1==steps or time.monotonic()-t>350:
                print(i+1,losses,round(time.monotonic()-t,2),torch.cuda.max_memory_allocated())
                torch.save(dict(i=i+1,p=model.p.detach(),opt=opt.state_dict()),model.path.with_suffix('.tmp'))
                model.path.with_suffix('.tmp').replace(model.path)
                if i+1<steps and time.monotonic()-t>350:return 'RESUME'
    model.test(None,tiny)
    (KEEP/'README.md').write_text('exp204_arcade.py: SmolVLM prefix and Adam only. See notes/log-arcade.md.\n')
    print('elapsed',time.monotonic()-t)
    return 'DONE'
if __name__=='__main__':
    try:
        status=main()
        print('RAM KiB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'GPU',torch.cuda.max_memory_allocated())
        print(status)
    except Exception:
        traceback.print_exc()
        print('FAILED')
        raise
