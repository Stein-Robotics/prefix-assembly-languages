"""exp263 (follow-up 88): a printed book of arithmetic. N free prefix tokens trained directly on fixed tables, never edited afterwards.

The facts: add, sub, mul, div and less over exp261's 53 numbers (0-10 exact, then x1.2 up to about 179, signed). 5 x 2,809 = 14,045 facts.
One symbol a number. Page lines `add G C = D`, 12% of earlier lines wrong (no loss there). Weights frozen.
Scoring asks EVERY fact once, on pages that never repeat a question.

Usage: exp263_book.py <tag> <tokens> <steps>
Predictions: 64 tokens, 3,000 steps: 98% or more of all facts, misses mostly one step away on the number line. 16 tokens: 85-95%.
"""
import json, math, random, sys, time
from pathlib import Path
import exp185_vision as X
X.C._g.cancel()
import torch
import torch.nn.functional as F
from exp261_prims import Prims, line

from pal_work import KEPT
KEEP, OUT = KEPT / 'exp263', Path('results/exp263')
OPS = 'add sub mul div less'.split()
k = Prims(line(10, 1.2))
NUM = [-x for x in k.mags[:0:-1]] + k.mags
AT = {x: i for i, x in enumerate(NUM)}


def fact(op, a, b):
    if op == 'less':
        return AT[int(a < b)]
    if op == 'div':
        return AT[k.g(0 if b == 0 else int(math.copysign((2 * abs(a) + abs(b)) // (2 * abs(b)), a * b)) if a else 0)]
    return AT[k.g(dict(add=a + b, sub=a - b, mul=a * b)[op])]


FACTS = [(o, i, j, fact(op, a, b)) for o, op in enumerate(OPS) for i, a in enumerate(NUM) for j, b in enumerate(NUM)]


assert all(0 <= y < 53 for *_, y in FACTS) and NUM[fact('add', 5, 3)] == 8 and NUM[fact('mul', -3, 4)] == -12 and NUM[fact('mul', NUM[-1], NUM[-1])] == NUM[-1]


class Book:
    def __init__(self, tag, n):
        self.v = v = X.VLM()
        v.model.to(torch.bfloat16)
        v.dtype = torch.bfloat16
        one = lambda s: v.enc(s)[0] if len(v.enc(s)) == 1 else 1 / 0
        letters = [chr(65 + i) for i in range(26)] + [chr(97 + i) for i in range(26)] + ['@']
        assert len(NUM) == 53 == len(letters)
        self.sym, self.op, self.eq, self.nl = [one(' ' + x) for x in letters], [one(' ' + x) for x in OPS], one(' ='), one('\n')
        with torch.no_grad():
            text = 'This page is worked line by line. Each line names an operation and two numbers, and the answer comes from the book of tables. ' * 8
            ids, att, pos = v.batch([[v.bos] + v.enc(text)])
            _, kv = v.dec.run(v.embed(ids, None), pos, None, att)
            raw = torch.stack([torch.stack([l[i][0].transpose(0, 1).reshape(ids.shape[1], -1) for l in kv]) for i in (0, 1)]).float()
        self.start, self.scale = raw[:, :, [1 + i % (raw.shape[2] - 1) for i in range(n)]], raw.std((2, 3), keepdim=True)
        self.p = torch.nn.Parameter(torch.randn(self.start.shape, device='cuda', generator=torch.Generator('cuda').manual_seed(263)) * .02)
        KEEP.mkdir(exist_ok=True)
        self.path = KEEP / f'{tag}.pt'

    def page(self, rng, facts, lies=0.):
        s, where, want = [self.v.bos], [], []
        for o, a, b, y in facts:
            head = [self.op[o], self.sym[a], self.sym[b], self.eq]
            if rng.random() < lies:
                s += head + [self.sym[rng.randrange(53)], self.nl]
                continue
            where.append(len(s) + 3)
            want.append(self.sym[y])
            s += head + [self.sym[y], self.nl]
        return s, where, want

    def logits(self, pages, empty=False):
        ids, att, pos = self.v.batch([p[0] for p in pages])
        pre = None if empty else (self.start + self.scale * self.p)[None].expand(len(pages), -1, -1, -1, -1)
        h, _ = self.v.dec.run(self.v.embed(ids, None), pos, pre, att)
        i = torch.tensor([[b, w] for b, p in enumerate(pages) for w in p[1]], device='cuda')
        return F.linear(h[i[:, 0], i[:, 1]], self.v.dec.head.weight).float(), torch.tensor([w for p in pages for w in p[2]], device='cuda')

    @torch.no_grad()
    def score(self, empty=False):
        order, back, res = random.Random(26300).sample(FACTS, len(FACTS)), {t: i for i, t in enumerate(self.sym)}, {op: [0, 0, 0] for op in OPS}
        for i in range(0, len(order), 640):
            part = order[i:i + 640]
            z, _ = self.logits([self.page(random, part[j:j + 40]) for j in range(0, len(part), 40)], empty)
            for (o, a, b, y), t in zip(part, z.argmax(-1).tolist()):
                r = res[OPS[o]]
                r[0] += 1
                r[1] += back.get(t) == y
                r[2] += t in back and abs(back[t] - y) <= 1
        n = [sum(r[j] for r in res.values()) for j in range(3)]
        return dict(all=round(100 * n[1] / n[0], 2), within_one=round(100 * n[2] / n[0], 2), **{op: round(100 * r[1] / r[0], 2) for op, r in res.items()})


def main():
    tag, n, steps, t0 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), time.time()
    m, i, log = Book(tag, n), 0, []
    opt = torch.optim.Adam([m.p], lr=.01)
    if m.path.exists():
        ck = torch.load(m.path, weights_only=True, map_location='cuda')
        m.p.data.copy_(ck['p'])
        opt.load_state_dict(ck['opt'])
        i = ck['i']
    while i < steps and time.time() - t0 < 400:
        rng = random.Random(263000000 + i)
        for q in opt.param_groups:
            q['lr'] = .01 * min(1, (i + 1) / 50) * (.05 + .95 * (1 + math.cos(math.pi * i / steps)) / 2)
        z, w = m.logits([m.page(rng, rng.sample(FACTS, rng.randint(8, 64)), .12) for _ in range(16)])
        loss = F.cross_entropy(z, w)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_([m.p], 1.)
        opt.step()
        log.append((loss.item(), (z.argmax(-1) == w).float().mean().item()))
        i += 1
        if i % 100 == 0:
            a = log[-100:]
            print(i, 'loss', round(sum(x for x, _ in a) / len(a), 3), 'right', round(sum(x for _, x in a) / len(a), 3), 'seconds', round(time.time() - t0), flush=True)
    torch.save(dict(p=m.p.data, opt=opt.state_dict(), i=i), m.path)
    print('trained', i, 'of', steps, 'peak', torch.cuda.max_memory_allocated())
    if i < steps:
        print('RESUME')
        return
    res = dict(tokens=n, steps=steps, facts=len(FACTS), book=m.score(), no_book=m.score(True))
    print(json.dumps(res))
    OUT.mkdir(exist_ok=True)
    (OUT / f'{tag}.json').write_text(json.dumps(res, indent=1))
    print('DONE')


if __name__ == '__main__':
    main()
