"""exp260: the model writes a whole decision: which line comes next, its operands, their values, the answer, and when to stop.

Page:  the host writes the input cells ` gap = H`, then ` start`. The model writes one line per table and then ` end`:
           drift now G was C drift = D
Prefix: 12 drivers + one token per PROGRAM LINE + one token per TABLE ENTRY, all sums of parts, nothing tuned per program.
  line token   key = base + prev(name of the line before) + self(name)      value = base + name + operand 1, 2, 3
  entry token  key = base + table name + inputs                            value = base + answer
Pages of one program are packed in one row with a block mask, so they share the prefix.
Parts tuned on random programs with random names. pong-tables and lookout-tables are never trained on.

Round 2 after run `a` (lines right, lookups 21-53%): `restate` writes the inputs again in the exp258 form just before the lookup;
`grow` starts with small programs. Predictions: r (restate, grow) answers 97% or more on the real programs, whole decisions 75-90%;
c (old form, grow) better than run a, answers 70-90%.

Usage: exp260_machine.py <tag> <steps> [from=<tag>]; continues; scores in its own hold.
Predictions, 3,000 steps: single tokens 99% or more on fresh programs; whole decisions with every token right 85-95% on the two real
programs; line tokens removed: 0 whole decisions; swapped line order (same tables): follows the tokens.
"""
from exp258_tables import *
from collections import defaultdict

WORDS = ('red blue green black white gold north south east west river stone cloud fire tree star moon rain snow wind sand lake hill road '
         'door wall lamp book ship horse bird fish bread salt milk iron glass paper king queen child friend winter summer morning night city house').split()
RESTATE = 'restate' in sys.argv      # line form `drift now G was C drift G C = D`: the lookup sees the exp258 question
from pal_work import KEPT
NW, KEEP2, OUT2 = 48, KEPT / 'exp260', Path('results/exp260')
KEEP2.mkdir(parents=True, exist_ok=True)
OUT2.mkdir(parents=True, exist_ok=True)


def random_program(rng, cap):
    """-> dict(inputs {name: values}, lines [(name, operands, {key: answer})])"""
    names = rng.sample(range(NW), NW)
    dom, inputs, lines, total = {}, {}, [], 0
    shift = rng.random() < .5
    run = lambda d: (lambda o: list(range(o, o + d)))(rng.randint(0, 40 - d) if shift else 0)
    for _ in range(rng.randint(2, 9)):
        c = names.pop()
        dom[c] = inputs[c] = run(rng.choice([2, 10, 10, rng.randint(2, 40), rng.randint(2, 27)]))
    unused = list(dom)
    for _ in range(rng.randint(3, 12)):
        k = min(rng.choice([1, 2, 2, 2, 3, 3]), len(dom))
        for _ in range(20):
            ops = rng.sample(list(dom), k)
            if unused and rng.random() < .8:
                ops[0] = rng.choice(unused)
            size = math.prod(len(dom[o]) for o in ops)
            if len(set(ops)) == k and size <= 1200 and total + size <= cap:
                break
        else:
            continue
        rng.shuffle(ops)
        keys = [()]
        for o in ops:
            keys = [a + (v,) for a in keys for v in dom[o]]
        m = rng.choice([2, rng.randint(2, 12), rng.randint(2, 40)])
        vals = run(m)
        if rng.random() < .6:
            w = [rng.uniform(-1, 1) / len(dom[o]) for o in ops]
            z = [sum(p * q for p, q in zip(w, a)) for a in keys]
            lo, hi = min(z), max(z) + 1e-6
            ans = [vals[min(m - 1, int((x - lo) / (hi - lo) * m))] for x in z]
        else:
            ans = [rng.choice(vals) for _ in keys]
        c = names.pop()
        lines.append((c, tuple(ops), dict(zip(keys, ans))))
        unused = [u for u in unused if u not in ops] + [c]
        dom[c] = sorted(set(ans))
        total += size
    return dict(inputs=inputs, lines=lines) if len(lines) > 1 else random_program(rng, cap)


def real_program(game, rng):
    from exp254_lang import Program, MOVES
    p = Program(Path(f'writeup/one-machine/programs/{game}.pal').read_text(), lambda m: [MOVES.index(x) for x in m])
    pool, name = rng.sample(range(NW), NW), {}
    word = lambda c: name.setdefault(c, pool[len(name)])
    inputs, lines = {}, []
    for n, _, op, a in p.rows:
        if op != 'TABLE':
            continue
        tab = p.tables[n]
        dom = [sorted({k[j] for k in tab}) for j in range(len(a) - 1)]
        ans = sorted(set(tab.values()))
        for c, d in zip(a[1:], dom):
            if c not in [l[3] for l in lines]:
                inputs[word(c)] = list(range(len(d)))
        lines.append((word(a[0]), tuple(word(c) for c in a[1:]),
                      {tuple(d.index(x) for d, x in zip(dom, k)): ans.index(v) for k, v in tab.items()}, a[0]))
    return dict(inputs=inputs, lines=[l[:3] for l in lines], label={l[0]: l[3] for l in lines})


class Machine(Tables):
    """Parts: 0-11 drivers, 12 entry base, 13 line base, then named blocks."""

    def __init__(self, tag):
        super().__init__(tag)
        one = lambda s: self.v.enc(s)[0] if len(self.v.enc(s)) == 1 else 1 / 0
        self.word = [one(' ' + w) for w in WORDS]
        self.go, self.end = one(' start'), one(' end')
        self.at, n = {}, 14
        for k, size in dict(entry=NW, i0=40, i1=40, i2=40, ans=40, prev=NW + 1, self=NW + 1, name=NW + 1, o0=NW, o1=NW + 1, o2=NW + 1).items():
            self.at[k], n = n, n + size
        old = self.p.data
        self.old_shape = old.shape
        self.p = torch.nn.Parameter(torch.randn(2, old.shape[1], n, old.shape[3], device='cuda', generator=torch.Generator('cuda').manual_seed(260)) * .05)
        self.path = KEEP2 / f'{tag}.pt'

    def adopt(self, path):
        """Start from the exp258 parts. Table names are new words: they start from the mean old name part."""
        q, p, at = torch.load(path, weights_only=True, map_location='cuda')['p'], self.p.data, self.at
        p[:, :, :13], p[:, :, 13] = q[:, :, :13], q[:, :, 12]
        p[:, :, at['entry']:at['entry'] + NW] += q[:, :, 13:29].mean(2, keepdim=True)
        for j in range(3):
            p[:, :, at[f'i{j}']:at[f'i{j}'] + 40] = q[:, :, 29 + 40 * j:69 + 40 * j]
        p[:, :, at['ans']:at['ans'] + 40] = q[:, :, 149:189]

    def tokens(self, prog):
        """-> index lists into the parts: (key parts, value parts) per token, padded with -1."""
        at, out, before = self.at, [], NW
        for c, ops, tab in prog['lines']:
            o = [at[f'o{j}'] + (ops[j] if j < len(ops) else NW) for j in range(3)]
            out.append(([13, at['prev'] + before, at['self'] + c, -1, -1], [13, at['name'] + c] + o))
            before = c
            for k, y in tab.items():
                out.append(([12, at['entry'] + c] + [at[f'i{j}'] + x for j, x in enumerate(k)] + [-1] * (3 - len(k)), [12, at['ans'] + y, -1, -1, -1]))
        out.append(([13, at['prev'] + before, at['self'] + NW, -1, -1], [13, at['name'] + NW, -1, -1, -1]))
        return out

    def prefix(self, programs, rng=random):
        toks = [self.tokens(p) for p in programs]
        size = max(map(len, toks))
        p = torch.cat([self.p, torch.zeros_like(self.p[:, :, :1])], 2)
        out = []
        for t in toks:
            t = rng.sample(t, len(t))
            i = torch.tensor(t, device='cuda')                                  # [N, 2, 5]
            kv = torch.stack([p[s][:, i[:, s]].sum(2) for s in (0, 1)])         # base is among the summed parts
            out.append(F.pad(kv, (0, 0, 0, size - len(t))))
        kv = self.start[:, None, :, 12:] + self.scale[:, None] * torch.stack(out, 1)
        d = (self.start[:, :, :12] + self.scale * self.p[:, :, :12])[:, None].expand(-1, len(toks), -1, -1, -1)
        have = torch.tensor([[1] * (12 + len(t)) + [0] * (size - len(t)) for t in toks], dtype=torch.bool, device='cuda')
        return torch.cat([d, kv], 3), have                                       # [2, B, NL, P, W], [B, P]

    def page(self, rng, prog, values=None, filler=.3):
        """-> ids, first scored position, kinds of the scored tokens"""
        v, s = self.v, [self.v.bos]
        if rng.random() < filler:
            for _ in range(rng.randint(1, 10)):
                s += v.enc(rng.choice(['SET', 'note', 'seen', 'GET']) + f' {rng.choice(["gap", "pad", "lane", "speed"])} = {rng.randint(-99, 220)}\n')
        cell = values or {c: rng.choice(d) for c, d in prog['inputs'].items()}
        cell = dict(cell)
        for c in rng.sample(list(cell), len(cell)):
            s += [self.word[c], self.eq, self.sym[cell[c]], self.nl]
        s += [self.go, self.nl]
        first, kind = len(s), []
        for c, ops, tab in prog['lines']:
            s.append(self.word[c])
            kind.append('next line')
            for o in ops:
                s += [self.word[o], self.sym[cell[o]]]
                kind += ['operand', 'value']
            cell[c] = tab[tuple(cell[o] for o in ops)]
            again = [self.sym[cell[o]] for o in ops] if RESTATE else []
            s += [self.word[c]] + again + [self.eq, self.sym[cell[c]], self.nl]
            kind += ['name again'] + ['value again'] * len(again) + ['form', 'answer', 'form']
        return s + [self.end], first, kind + ['stop']

    def forward(self, programs, pages):
        """pages[b] = list of pages of program b, packed in one row. -> per page: logits at scored tokens, targets"""
        d, B = self.v.dec, len(programs)
        T = max(sum(len(p[0]) for p in row) for row in pages)
        ids, pos, owner = (torch.full((B, T), x, dtype=torch.long) for x in (self.v.pad, 0, -1))
        spots, want, tags = [], [], []
        for b, row in enumerate(pages):
            o = 0
            for j, (s, first, kind) in enumerate(row):
                n = len(s)
                ids[b, o:o + n], pos[b, o:o + n], owner[b, o:o + n] = torch.tensor(s), torch.arange(n), j
                assert len(s) - first == len(kind)
                spots += [(b, o + first - 1 + i) for i in range(len(kind))]
                want += s[first:]
                tags += [(b, j, k) for k in kind]
                o += n
        ids, pos, owner = ids.cuda(), pos.cuda(), owner.cuda()
        pre, have = self.prefix(programs)
        pre, P, n = pre.to(d.emb.weight.dtype), pre.shape[3], d.H // d.KH
        see = (owner[:, :, None] == owner[:, None]) & torch.ones(T, T, dtype=torch.bool, device='cuda').tril()
        see = torch.cat([have[:, None].expand(-1, T, -1), see], 2).repeat(1, n, 1)[:, None]
        x = d.emb(ids)
        for i, L in enumerate(d.layers):
            a, h = L.self_attn, L.input_layernorm(x)
            q = d.rot(a.q_proj(h).view(B, T, d.H, d.hd).transpose(1, 2), pos).reshape(B, d.KH, n * T, d.hd)
            k = d.rot(a.k_proj(h).view(B, T, d.KH, d.hd).transpose(1, 2), pos)
            w = a.v_proj(h).view(B, T, d.KH, d.hd).transpose(1, 2)
            pk, pw = (pre[s, :, i].view(B, P, d.KH, d.hd).transpose(1, 2) for s in (0, 1))
            o = F.scaled_dot_product_attention(q, torch.cat([pk, k], 2), torch.cat([pw, w], 2), attn_mask=see)
            x = x + a.o_proj(o.reshape(B, d.H, T, d.hd).transpose(1, 2).reshape(B, T, -1))
            x = x + L.mlp(L.post_attention_layernorm(x))
        s = torch.tensor(spots, device='cuda')
        return F.linear(d.norm(x[s[:, 0], s[:, 1]]), d.head.weight).float(), torch.tensor(want, device='cuda'), tags


@torch.no_grad()
def score(m, cases, bs=2):
    """cases: [(program whose tokens are loaded, pages)]. -> % of whole decisions with every token right, % per kind of token"""
    kinds, whole = defaultdict(list), {}
    for i in range(0, len(cases), bs):
        part = cases[i:i + bs]
        g, w, tags = m.forward([c[0] for c in part], [c[1] for c in part])
        for ok, (b, j, k) in zip((g.argmax(-1) == w).tolist(), tags):
            kinds[k].append(ok)
            whole[i + b, j] = whole.get((i + b, j), True) and ok
    pc = lambda x: round(100 * sum(x) / len(x), 2)
    return dict(whole=pc(list(whole.values())), decisions=len(whole), **{k: pc(x) for k, x in kinds.items()})


def evaluate(m, tag):
    rng, res = random.Random(26000), {}
    fresh = [random_program(rng, 2400) for _ in range(24)]
    res['fresh programs'] = score(m, [(p, [m.page(rng, p) for _ in range(8)]) for p in fresh])
    for game in ('pong-tables', 'lookout-tables'):
        cases = [(p, [m.page(rng, p, filler=0) for _ in range(8)]) for p in (real_program(game, rng) for _ in range(24))]
        res[game] = score(m, cases)
        res[game + ', line tokens removed'] = score(m, [(dict(p, lines=[]), g) for p, g in cases[:6]])
        # the same tables in another legal order: does it follow the line tokens?
        other = []
        for p, _ in cases[:12]:
            done, left, new = set(p['inputs']), list(p['lines']), []
            while left:
                c = rng.choice([l for l in left if all(o in done for o in l[1])])
                left.remove(c)
                new.append(c)
                done.add(c[0])
            q = dict(p, lines=new)
            other.append((q, [m.page(rng, q, filler=0) for _ in range(8)]))
        res[game + ', lines reordered'] = score(m, other)
    for k, v in res.items():
        print(k, json.dumps(v))
    (OUT2 / f'{tag}.json').write_text(json.dumps(res, indent=1))


def main():
    tag, steps, t0 = sys.argv[1], int(sys.argv[2]), time.time()
    m, i = Machine(tag), 0
    opt = torch.optim.Adam([m.p], lr=.01)
    if m.path.exists():
        ck = m.load(m.path)
        opt.load_state_dict(ck['opt'])
        i = ck['i']
    else:
        src = next((a[5:] for a in sys.argv if a.startswith('from=')), None)
        m.load(KEEP2 / f'{src}.pt') if src else m.adopt(KEEP / 'd2400.pt')
        lines = next((a[6:] for a in sys.argv if a.startswith('lines=')), None)
        if lines:                      # keep the line parts of another run, take the table parts from exp258
            q = torch.load(KEEP2 / f'{lines}.pt', weights_only=True, map_location='cuda')['p']
            m.p.data[:, :, 13] = q[:, :, 13]
            m.p.data[:, :, m.at['prev']:] = q[:, :, m.at['prev']:]
    log = []

    def cap(i):
        top = int(150 * 16 ** min(1, i / (.4 * steps))) if 'grow' in sys.argv else 2400
        return min(top, rng.choice([300, 1200, 2400]))
    while i < steps and time.time() - t0 < 400:
        rng = random.Random(260000000 + i)
        for g in opt.param_groups:
            g['lr'] = .01 * min(1, (i + 1) / 50) * (.05 + .95 * (1 + math.cos(math.pi * i / steps)) / 2)
        progs = [random_program(rng, cap(i)) for _ in range(4)]
        pages = [[m.page(rng, p) for _ in range(6)] for p in progs]
        total = sum(len(k) for row in pages for _, _, k in row)
        opt.zero_grad()
        ok, tags, loss = [], [], 0.
        for h in (0, 2):               # two halves, summed: the same gradient in half the memory
            g, w, t = m.forward(progs[h:h + 2], pages[h:h + 2])
            part = F.cross_entropy(g, w, reduction='sum') / total
            part.backward()
            loss += part.item()
            ok += (g.argmax(-1) == w).tolist()
            tags += t
            del g, w, part
        torch.nn.utils.clip_grad_norm_([m.p], 1.)
        opt.step()
        log.append((loss, {k: (sum(o for o, t in zip(ok, tags) if t[2] == k), sum(t[2] == k for t in tags)) for k in ('next line', 'operand', 'value', 'answer')}))
        i += 1
        if i % 50 == 0:
            a = log[-50:]
            print(i, 'loss', round(sum(x for x, _ in a) / len(a), 3), {k: round(sum(c[k][0] for _, c in a) / sum(c[k][1] for _, c in a), 3) for k in a[0][1]},
                  'seconds', round(time.time() - t0), flush=True)
    torch.save(dict(p=m.p.data, opt=opt.state_dict(), i=i), m.path)
    print('trained', i, 'of', steps, 'peak', torch.cuda.max_memory_allocated())
    if i < steps or time.time() - t0 > 250:
        print('RESUME')
        return
    evaluate(m, tag)
    print('scored in', round(time.time() - t0), 's, peak', torch.cuda.max_memory_allocated())
    print('DONE')


if __name__ == '__main__':
    main()
