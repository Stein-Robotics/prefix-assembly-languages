"""exp258: compiled lookup tables inside the frozen SmolVLM. One prefix token per table entry, assembled, never tuned per program.

entry token  key   = start + base + table part + one part per (input position, input symbol)
             value = start + base + answer part
plus 12 driver tokens. The parts are tuned jointly on RANDOM tables; the page writes lines `name G C = B` and every
right answer is scored. 12% of earlier lines show a wrong answer (no loss there) so the page cannot be trusted over the tokens.
The tables of pong-tables.pal and lookout-tables.pal are never trained on; they are the held-out whole programs.

Stage 2 (growing to 2,400 entries from the 256-entry parts): predictions: random 2,400 85-93%, real programs whole 85-95%,
wrong answer shown first over 90%.

Stage 3 (`spread`): inputs use all 40 symbols evenly. Predictions: Pong whole 95% or more, Freeway whole 98.5% or more.

Stage 4 (`both`): predictions: Pong whole 95% or more, Freeway whole 98% or more, small tables no longer worse in company.

Usage: exp258_tables.py <tag> <entries> <steps> [from=<tag>]   the same command continues; scores when the steps are done.
Predictions (before any run): 256 entries, 1,500 steps: fresh random tables 90% or more; real tables with up to two inputs
85-95%, three inputs lower; 1,024 entries without retraining under 60%; entries removed: near the commonest answer.
"""
import sys, time, json, random, math
from pathlib import Path
import exp185_vision as X
X.C._g.cancel()
import torch
import torch.nn.functional as F

NAMES = 'red blue green black white gold north south east west river stone cloud fire tree star'.split()
SYM = [chr(65 + i) for i in range(26)] + [chr(97 + i) for i in range(14)]
from pal_work import KEPT
KEEP, OUT = KEPT / 'exp258', Path('results/exp258')
KEEP.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)


def random_tables(rng, n):
    """-> [(table, inputs, answer)] with exactly n entries."""
    out, both = [], 'both' in sys.argv      # stage 4: all 40 answers; half the programs number every input from A
    spread = 'spread' in sys.argv or both and rng.random() < .5
    for t in rng.sample(range(16), 16):
        k = rng.choice([1, 2, 2, 2, 2, 3])
        dims = [rng.randint(2, 27 if k < 3 else 9) for _ in range(k)]
        if k == 3 and n > 512:         # stage 2: wider three-input tables, as in the real programs
            dims = next(d for d in ([rng.randint(2, 18) for _ in range(3)] for _ in range(99)) if math.prod(d) <= 1200)
        m = rng.randint(2, 40 if both else 20)
        first = rng.randint(0, 40 - m) if both and rng.random() < .5 else 0
        keys = [()]
        for d in dims:
            keys = [a + (b,) for a in keys for b in range(d)]
        if rng.random() < .5:
            w = [rng.uniform(-1, 1) for _ in dims]
            z = [sum(p * q for p, q in zip(w, a)) for a in keys]
            lo, hi = min(z), max(z) + 1e-6
            vals = [int((v - lo) / (hi - lo) * m) for v in z]
        else:
            vals = [rng.randrange(m) for _ in keys]
        vals = [first + min(v, m - 1) for v in vals]
        if spread:       # stage 3: every symbol equally often in every position
            use = [(lambda o: list(range(o, o + d)))(rng.randint(0, 40 - d)) if rng.random() < .5 else rng.sample(range(40), d) for d in dims]
            keys = [tuple(u[x] for u, x in zip(use, a)) for a in keys]
        new = list(zip([t] * len(keys), keys, vals))
        if len(new) > n - len(out):
            new = rng.sample(new, n - len(out))
        out += new
        if len(out) == n:
            return rng.sample(out, n)
    return random_tables(rng, n)


def real_tables(name):
    from exp254_lang import Program, MOVES
    p = Program(Path(f'writeup/one-machine/programs/{name}.pal').read_text(), lambda m: [MOVES.index(x) for x in m])
    out = {}
    for t, (n, tab) in enumerate(p.tables.items()):
        dom = [{v: i for i, v in enumerate(sorted({k[j] for k in tab}))} for j in range(len(next(iter(tab))))]
        ans = {v: i for i, v in enumerate(sorted(set(tab.values())))}
        out[next(r[3][0] for r in p.rows if r[0] == n)] = [(t, tuple(d[x] for d, x in zip(dom, k)), ans[v]) for k, v in tab.items()]
    return out


class Tables:
    def __init__(self, tag):
        self.v = v = X.VLM()
        v.model.to(torch.bfloat16)
        v.dtype = torch.bfloat16
        one = lambda s: v.enc(s)[0] if len(v.enc(s)) == 1 else 1 / 0
        self.name, self.sym, self.eq, self.nl = [one(x) for x in NAMES], [one(' ' + x) for x in SYM], one(' ='), one('\n')
        self.path, self.step0, self.opt = KEEP / f'{tag}.pt', 0, None
        with torch.no_grad():
            ids, att, pos = v.batch([[v.bos] + v.enc('This page is worked line by line. Each line names a table and its inputs, and the answer is read from the table.')])
            _, kv = v.dec.run(v.embed(ids, None), pos, None, att)
            raw = torch.stack([torch.stack([l[i][0].transpose(0, 1).reshape(ids.shape[1], -1) for l in kv]) for i in (0, 1)]).float()
        self.start, self.scale = raw[:, :, 1:14], raw.std((2, 3), keepdim=True)     # 12 drivers, then the entry start
        self.p = torch.nn.Parameter(torch.randn(2, v.dec.NL, 13 + 16 + 3 * 40 + 40, v.dec.KVW, device='cuda', generator=torch.Generator('cuda').manual_seed(258)) * .05)

    def load(self, path):
        ck = torch.load(path, weights_only=True, map_location='cuda')
        self.p.data.copy_(ck['p'])
        return ck

    def prefix(self, programs):
        p, out = self.p, []
        for prog in programs:
            q = self.start + self.scale * p[:, :, :13]
            if not prog:
                out.append(q[:, :, :12])
                continue
            pad = 13 + 16 + 160
            idx = torch.tensor([[13 + t] + [29 + 40 * j + x for j, x in enumerate(a)] + [pad] * (3 - len(a)) for t, a, _ in prog], device='cuda')
            table = torch.cat([p[0], torch.zeros_like(p[0, :, :1])], 1)
            k = q[0, :, 12:] + self.scale[0] * table[:, idx].sum(2)
            w = q[1, :, 12:] + self.scale[1] * p[1][:, torch.tensor([149 + y for *_, y in prog], device='cuda')]
            out.append(torch.cat([q[:, :, :12], torch.stack([k, w])], 2))
        return torch.stack(out)

    def line(self, t, a, y):
        return [self.name[t]] + [self.sym[x] for x in a] + [self.eq, self.sym[y], self.nl]

    def page(self, rng, prog, lines, ask=None, lies=.12, filler=True):
        """-> ids, positions of '=' that are scored, right answers."""
        s, where, want = [self.v.bos], [], []
        if filler and rng.random() < .8:
            for _ in range(rng.randint(1, 30)):
                s += self.v.enc(rng.choice(['SET', 'note', 'seen', 'GET']) + f' {rng.choice(["gap", "pad", "lane", "speed"])} = {rng.randint(-99, 220)}\n')
        few = rng.sample(ask or prog, min(len(ask or prog), max(4, lines * 2 // 3)))
        for _ in range(lines):
            t, a, y = rng.choice(few)
            if rng.random() < lies:
                s += self.line(t, a, rng.randrange(40 if 'both' in sys.argv else 20))
                continue
            where.append(len(s) + 1 + len(a))
            want.append(self.sym[y])
            s += self.line(t, a, y)
        return s, where, want

    def once(self, rng, tab, lines=40, wrong=False):
        """A scoring page: every question is asked once, so no answer can be copied. wrong: each was first shown with a wrong answer."""
        ask = rng.sample(tab, min(lines, len(tab)))
        s, _, _ = self.page(rng, tab, 0)
        if wrong:
            for t, a, y in rng.sample(ask, len(ask)):
                s += self.line(t, a, rng.choice([z for z in range(20) if z != y]))
        where, want = [], []
        for t, a, y in ask:
            where.append(len(s) + 1 + len(a))
            want.append(self.sym[y])
            s += self.line(t, a, y)
        return s, where, want

    def logits(self, programs, pages):
        ids, att, pos = self.v.batch([p[0] for p in pages])
        h, _ = self.v.dec.run(self.v.embed(ids, None), pos, self.prefix(programs), att)
        i = torch.tensor([[b, w] for b, p in enumerate(pages) for w in p[1]], device='cuda')
        return F.linear(h[i[:, 0], i[:, 1]], self.v.dec.head.weight).float(), torch.tensor([w for p in pages for w in p[2]], device='cuda')

    @torch.no_grad()
    def score(self, cases, bs=4):
        ok = []
        for i in range(0, len(cases), bs):
            g, w = self.logits([c[0] for c in cases[i:i + bs]], [c[1] for c in cases[i:i + bs]])
            ok += (g.argmax(-1) == w).tolist()
        return [round(100 * sum(ok) / len(ok), 1), len(ok)]


def evaluate(m, tag, n):
    rng, res = random.Random(25800), {}
    for size in sorted({64, 256, 512, 1024, n}):
        cases = [(p, m.once(rng, p)) for p in (random_tables(rng, size) for _ in range(12))]
        res[f'random_{size}'] = m.score(cases)
    prog = [random_tables(rng, n) for _ in range(12)]
    pages = [m.once(rng, p) for p in prog]
    res['entries_removed'] = m.score([([], g) for g in pages])
    # tokens of one program, page history written from other tables: does it follow the tokens?
    res['page_wrong_first'] = m.score([(p, m.once(rng, p, 20, True)) for p in prog])
    for game in ('pong-tables', 'lookout-tables'):
        real = real_tables(game)
        for name, tab in real.items():
            cases = []
            for _ in range(6):
                rest = [e for e in random_tables(rng, n) if e[0] != tab[0][0]]
                own = rng.sample(tab, min(len(tab), n))
                cases.append((rng.sample(own + rest[:n - len(own)], min(n, len(own) + len(rest))), m.once(rng, own)))
            res[f'{game}:{name}:{len(tab[0][1])}in:{len(tab)}'] = m.score(cases, 1)      # sizes differ a little, so no batching
        whole = [e for t in real.values() for e in t]
        res[f'{game}:all:{len(whole)}'] = m.score([(rng.sample(whole, len(whole)), m.once(rng, whole)) for _ in range(6)], 1)
    for k, v in res.items():
        print(k, *v)
    (OUT / f'{tag}.json').write_text(json.dumps(res, indent=1))


def main():
    tag, n, steps = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    t0 = time.time()
    m = Tables(tag)
    opt = torch.optim.Adam([m.p], lr=.01)
    i = 0
    if m.path.exists():
        ck = m.load(m.path)
        opt.load_state_dict(ck['opt'])
        i = ck['i']
    else:
        for a in sys.argv[4:]:
            if a.startswith('from='):
                m.load(KEEP / f"{a.split('=')[1]}.pt")
    losses = []
    while i < steps and time.time() - t0 < 400:
        rng = random.Random(258000000 + i)
        for g in opt.param_groups:
            g['lr'] = .01 * min(1, (i + 1) / 50) * (.05 + .95 * (1 + math.cos(math.pi * i / steps)) / 2)
        opt.zero_grad()
        size = min(n, int(32 * (n / 32) ** min(1, i / (.4 * steps)) * rng.uniform(.7, 1.3))) if len(sys.argv) < 5 else rng.randint(n // 4, n)
        big = n > 512
        progs = [random_tables(rng, max(16, size)) for _ in range(4 if big else 8)]
        g, w = m.logits(progs, [m.page(rng, p, rng.randint(24, 72) if big else rng.randint(12, 48), lies=.25 if big else .12) for p in progs])
        loss = F.cross_entropy(g, w)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([m.p], 1.)
        opt.step()
        losses.append((loss.item(), (g.argmax(-1) == w).float().mean().item()))
        i += 1
        if i % 50 == 0:
            a = losses[-50:]
            print(i, 'entries', size, 'loss', round(sum(x for x, _ in a) / len(a), 3), 'right', round(sum(x for _, x in a) / len(a), 3), 'seconds', round(time.time() - t0), flush=True)
    torch.save(dict(p=m.p.data, opt=opt.state_dict(), i=i), m.path)
    print('trained', i, 'of', steps, 'peak', torch.cuda.max_memory_allocated())
    if i < steps or time.time() - t0 > 250:      # scoring gets its own hold of the GPU lock
        print('RESUME')
        return
    evaluate(m, tag, n)
    print('scored in', round(time.time() - t0), 's, peak', torch.cuda.max_memory_allocated())
    print('DONE')


if __name__ == '__main__':
    main()
