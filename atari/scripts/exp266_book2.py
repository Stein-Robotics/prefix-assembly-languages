"""exp266: the smaller book (follow-up 88, table-math.md). Full add, one multiply, four one-input tables. Subtract, compare and divide become short programs.

Arms, 64 tokens each:
  n53    53 numbers (0-10 exact, then x1.2), letters. add 2,809 + times 2,809 + 4 x 53
  n53d   the same, but 0-9 are written with the model's own digit tokens
  n81    81 numbers (0-14 exact, then x1.1). add 6,561 + times 81 x 41 (second factor up to 24) + 4 x 81. Letters, then words
Scored on every fact: exact, within one step, and by size of the answer. `off by` is the mean distance in real units.

Usage: exp266_book2.py <n53|n53d|n81> <steps>
Predictions at 3,000 steps: n53 add 90-94% (87% in the five-table book); n53d 1-4 points better than n53; n81 add 75-88% exact but no larger
mean distance than n53.
"""
import json, math, random, sys, time
from pathlib import Path
import exp263_book as B
from exp263_book import torch, F, X, Prims, line
from exp260_machine import WORDS

from pal_work import KEPT
KEEP, OUT = KEPT / 'exp266', Path('results/exp266')
TWO, ONE = ['add', 'times'], ['flip', 'size', 'sign', 'quarter']


def book(arm):
    k = Prims(line(14, 1.1) if arm == 'n81' else line(10, 1.2))
    num = [-x for x in k.mags[:0:-1]] + k.mags
    at = {x: i for i, x in enumerate(num)}
    small = [x for x in num if arm != 'n81' or abs(x) <= 24]
    facts = [('add', (at[a], at[b]), at[k.g(a + b)]) for a in num for b in num] + [('times', (at[a], at[b]), at[k.g(a * b)]) for a in num for b in small]
    one = dict(flip=lambda x: -x, size=abs, sign=lambda x: (x > 0) - (x < 0), quarter=lambda x: (2 * abs(x) + 4) // 8 * (1 if x >= 0 else -1))
    facts += [(o, (at[a],), at[k.g(f(a))]) for o, f in one.items() for a in num]
    return num, facts


class Book2(B.Book):
    def __init__(self, arm, n=64):
        self.v = v = X.VLM()
        v.model.to(torch.bfloat16)
        v.dtype = torch.bfloat16
        one = lambda s: v.enc(s)[0] if len(v.enc(s)) == 1 else 1 / 0
        self.num, self.facts = book(arm)
        words = [chr(65 + i) for i in range(26)] + [chr(97 + i) for i in range(26)] + ['@'] + WORDS
        self.sym = [one(' ' + w) for w in words[:len(self.num)]]
        if arm == 'n53d':
            for i, x in enumerate(self.num):
                if 0 <= x <= 9:
                    self.sym[i] = one(str(x))
        assert len(set(self.sym)) == len(self.num)
        self.op, self.eq, self.nl = {o: one(' ' + o) for o in TWO + ONE}, one(' ='), one('\n')
        with torch.no_grad():
            text = 'This page is worked line by line. Each line names an operation and two numbers, and the answer comes from the book of tables. ' * 8
            ids, att, pos = v.batch([[v.bos] + v.enc(text)])
            _, kv = v.dec.run(v.embed(ids, None), pos, None, att)
            raw = torch.stack([torch.stack([l[i][0].transpose(0, 1).reshape(ids.shape[1], -1) for l in kv]) for i in (0, 1)]).float()
        self.start, self.scale = raw[:, :, [1 + i % (raw.shape[2] - 1) for i in range(n)]], raw.std((2, 3), keepdim=True)
        self.p = torch.nn.Parameter(torch.randn(self.start.shape, device='cuda', generator=torch.Generator('cuda').manual_seed(263)) * .02)
        KEEP.mkdir(exist_ok=True)
        self.path = KEEP / f'{arm}.pt'

    def page(self, rng, facts, lies=0.):
        s, where, want = [self.v.bos], [], []
        for o, a, y in facts:
            s += [self.op[o]] + [self.sym[x] for x in a] + [self.eq]
            if rng.random() < lies:
                s += [self.sym[rng.randrange(len(self.num))], self.nl]
                continue
            where.append(len(s) - 1)
            want.append(self.sym[y])
            s += [self.sym[y], self.nl]
        return s, where, want

    @torch.no_grad()
    def score(self):
        order, back, rows = random.Random(26600).sample(self.facts, len(self.facts)), {t: i for i, t in enumerate(self.sym)}, []
        for i in range(0, len(order), 640):
            part = order[i:i + 640]
            z, _ = self.logits([self.page(random, part[j:j + 40]) for j in range(0, len(part), 40)])
            rows += [(o, y, back.get(t)) for (o, _, y), t in zip(part, z.argmax(-1).tolist())]
        num, res = self.num, {}
        for o in TWO + ONE:
            r = [(y, g) for q, y, g in rows if q == o]
            pc = lambda c, r=r: round(100 * sum(map(c, r)) / max(1, len(r)), 2)
            res[o] = dict(facts=len(r), exact=pc(lambda t: t[0] == t[1]), within_one=pc(lambda t: t[1] is not None and abs(t[0] - t[1]) <= 1),
                          off_by=round(sum(abs(num[y] - num[g]) for y, g in r if g is not None) / len(r), 3), not_a_number=sum(g is None for _, g in r))
            for lab, c in (('answer to 10', lambda y: abs(num[y]) <= 10), ('answer over 10', lambda y: abs(num[y]) > 10)):
                s = [(y, g) for y, g in r if c(y)]
                res[o][lab] = round(100 * sum(y == g for y, g in s) / max(1, len(s)), 2)
        return res


def main():
    arm, steps, t0 = sys.argv[1], int(sys.argv[2]), time.time()
    m, i, log = Book2(arm), 0, []
    two, one = [f for f in m.facts if f[0] in TWO], [f for f in m.facts if f[0] in ONE]
    opt = torch.optim.Adam([m.p], lr=.01)
    if m.path.exists():
        ck = torch.load(m.path, weights_only=True, map_location='cuda')
        m.p.data.copy_(ck['p'])
        opt.load_state_dict(ck['opt'])
        i = ck['i']
    while i < steps and time.time() - t0 < 400:
        rng = random.Random(266000000 + i)
        for q in opt.param_groups:
            q['lr'] = .01 * min(1, (i + 1) / 50) * (.05 + .95 * (1 + math.cos(math.pi * i / steps)) / 2)
        pages = []
        for _ in range(16):
            n = rng.randint(8, 64)
            pages.append(m.page(rng, rng.sample(rng.sample(two, n) + rng.sample(one, n // 8), n + n // 8), .12))
        z, w = m.logits(pages)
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
    res = m.score()
    for o, r in res.items():
        print(o, json.dumps(r))
    OUT.mkdir(exist_ok=True)
    (OUT / f'{arm}-{steps}.json').write_text(json.dumps(dict(arm=arm, steps=steps, numbers=m.num, **res), indent=1))
    print('DONE')


if __name__ == '__main__':
    main()
