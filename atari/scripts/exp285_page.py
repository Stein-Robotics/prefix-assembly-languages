"""exp285: reading pages with the picture and its question at many places. Pages, one pass over packed pages with chosen page numbers and heads that may lose sight of the prefix, greedy answers, and the measures of keys.
A page: cells, finished lines, notes and other pictures; before each picture stands a cell word, as on exp283's pages, and the question repeats it:
    river <picture>  ...  Place river:142390          old page: <picture>Place:142390
Place of a picture = page number of its first token; place of a question = page number of its first token. Nothing asked for and no question or answer stands at numbers 700 to 899 in practice."""
import random
from collections import Counter
from torch.utils.checkpoint import checkpoint
import exp283_look as Q
from exp283_look import G, J, E, R, S, KEEP, Joint, load, np, torch, F, Pool, A, D
FAR, GAP = 1500, (700, 900)
FORMS = [('Place', ':'), ('Where', ':'), ('Place of', ':'), ('', ' place:')]
NEVER = ('Find', ':')                                              # a wording kept for scoring


def enc(v, s):
    return v.enc(s) if s else []


def question(m, name, form):
    return enc(m.v, form[0]) + [m.word[name]] + m.v.enc(form[1])


def hidden(q, progs, rows, feats=None, cut=None, turn=None):
    """rows[b]: pages (ids, page numbers or None, places whose next token is asked for) with program b loaded. As exp264_run.forward, and besides:
    cut [layers, rows, heads]: True where a head does not see the prefix; turn: [prefix slots] page numbers by which prefix keys are turned. -> last hidden states, one a place asked for"""
    m, d, B = q.m, q.v.dec, len(progs)
    T = max(sum(len(p[0]) for p in row) for row in rows)
    ids, pos, owner = torch.full((B, T), q.v.pad), torch.zeros(B, T), torch.full((B, T), -1)
    spots = []
    for b, row in enumerate(rows):
        o = 0
        for j, (s, at, ask) in enumerate(row):
            n = len(s)
            ids[b, o:o + n], owner[b, o:o + n] = torch.tensor(s), j
            pos[b, o:o + n] = torch.arange(n).float() if at is None else torch.tensor(at, dtype=torch.float32)
            spots += [(b, o + i) for i in ask]
            o += n
    ids, pos, owner = ids.to(D), pos.to(D), owner.to(D)
    pre, have = m.prefix(progs)
    P, n = pre.shape[3], d.H // d.KH
    if turn is not None:
        k = pre[0].reshape(len(d.layers) * B, P, d.KH, d.hd).transpose(1, 2)
        k = d.rot(k.float(), turn.to(D).float()[None].expand(len(k), -1)).transpose(1, 2).reshape(pre[0].shape)
        pre = torch.stack([k, pre[1].float()])
    pre = pre.to(d.emb.weight.dtype)
    see = (owner[:, :, None] == owner[:, None]) & torch.ones(T, T, dtype=torch.bool, device=D).tril()
    see = torch.cat([have[:, None].expand(-1, T, -1), see], 2)

    def mask(i):
        if cut is None:
            return see.repeat(1, n, 1)[:, None]
        x = see[:, None].repeat(1, d.H, 1, 1)
        x[..., :P] &= ~cut[i].to(D)[:, :, None, None]
        return x.reshape(B, d.KH, n * T, P + T)                    # head h stands in group h // n, as the queries below
    whole = mask(0) if cut is None else None

    def block(x, i, L):
        a, h = L.self_attn, L.input_layernorm(x)
        u = d.rot(a.q_proj(h).view(B, T, d.H, d.hd).transpose(1, 2), pos).reshape(B, d.KH, n * T, d.hd)
        k = d.rot(a.k_proj(h).view(B, T, d.KH, d.hd).transpose(1, 2), pos)
        w = a.v_proj(h).view(B, T, d.KH, d.hd).transpose(1, 2)
        pk, pw = (pre[s, :, i].view(B, P, d.KH, d.hd).transpose(1, 2) for s in (0, 1))
        o = F.scaled_dot_product_attention(u, torch.cat([pk, k], 2), torch.cat([pw, w], 2), attn_mask=whole if cut is None else mask(i))
        x = x + a.o_proj(o.reshape(B, d.H, T, d.hd).transpose(1, 2).reshape(B, T, -1))
        return x + L.mlp(L.post_attention_layernorm(x))
    q.words.feats = feats
    try:
        x = d.emb(ids)
    finally:
        q.words.feats = None
    for i, L in enumerate(d.layers):
        x = checkpoint(block, x, i, L, use_reentrant=False) if torch.is_grad_enabled() else block(x, i, L)
    s = torch.tensor(spots, device=D)
    return d.norm(x[s[:, 0], s[:, 1]])


def cuts(q, chance, B, seed):
    d = q.v.dec
    return torch.rand(len(d.layers), B, d.H, generator=torch.Generator().manual_seed(seed)) < chance


@torch.no_grad()
def answers(q, prog, pages, feats, turn=None, room=16000):
    """pages: dict(s: ids up to the last token before the answer, pos or None, pics: which feats stand on it, in order, goal: digits, only a first guess that saves passes).
    -> the six digits each page gets token by token from the model's own answers; the first is 10 for `none`"""
    out, todo = [None] * len(pages), sorted(range(len(pages)), key=lambda i: len(pages[i]['s']))
    told = [list(p['goal'][:2 * A]) for p in pages]
    for t in told:
        t[:] = [0] * (2 * A) if t[0] > 9 else t
    while todo:
        left, c = [], 0
        while c < len(todo):
            k = max(1, room // (len(pages[todo[min(c + 7, len(todo) - 1)]]['s']) + 2 * A))
            some = todo[c:c + min(k, 64)]
            while len(some) > 1 and len(some) * (len(pages[some[-1]]['s']) + 2 * A) > room:
                some.pop()
            c += len(some)
            rows = []
            for i in some:
                p = pages[i]
                s, n = p['s'] + [q.say[t] for t in told[i][:-1]], len(p['s'])
                at = None if p.get('pos') is None else p['pos'] + [p['pos'][-1] + 1 + j for j in range(2 * A - 1)]
                rows.append([(s, at, range(n - 1, len(s)))])
            z = F.linear(hidden(q, [prog] * len(some), rows, feats[[f for i in some for f in pages[i]['pics']]], turn=turn).float(), q.head).view(len(some), 2 * A, 11)
            z[:, 1:, 10] = -1e9
            for i, y in zip(some, z.argmax(-1).tolist()):
                if y[0] == 10:
                    out[i] = y
                elif y == told[i]:
                    out[i] = y
                else:
                    told[i] = y if y[0] != told[i][0] else told[i][:next(j for j in range(2 * A) if y[j] != told[i][j])] + y[next(j for j in range(2 * A) if y[j] != told[i][j]):]
                    left.append(i)
        todo = left
    return out


def off(d, x, y, side):
    """pixels between the answer and the place, the larger of the two directions"""
    return 99. if d[0] == 10 else max(abs(E.value(d[:A]) - x) * side[1], abs(E.value(d[A:]) - y) * side[0])


def goal(x, y):
    return [10] * (2 * A) if x < 0 else [int(t) for t in E.spell(np.float64(x)) + E.spell(np.float64(y))]


# ---- pages
def note(m, rng):
    return m.v.enc(rng.choice(['SET', 'note', 'seen', 'GET']) + f' {rng.choice(["gap", "pad", "lane", "speed"])} = {rng.randint(-99, 220)}\n')


def lines(m, rng, prog):
    """one run of a program in pieces: a cell each, `start`, a line each"""
    s, first, kind, _ = m.page_run(rng, prog)
    out = [s[i:i + 3] for i in range(1, first - 2, 3)] + [s[first - 2:first]]
    at = [i for i, k in enumerate(kind) if k in ('next line', 'jump taken', 'jump not taken', 'stop')] + [len(kind)]
    return out + [s[first + a:first + b] for a, b in zip(at, at[1:])]


def stream(m, rng, prog, names):
    """pieces of text without end. Half the pages: a program's cells and then its lines, perhaps after clutter; the others: stretches of every kind in any order"""
    other = lambda: R.random_program(rng, rng.randint(3, 40))
    cell = lambda: [m.word[rng.choice([c for c in range(R.NC) if c not in names])], m.sym[rng.randrange(R.NN)], m.nl]
    if rng.random() < .5:
        if rng.random() < .3:
            for _ in range(rng.randint(1, 12)):
                yield note(m, rng) if rng.random() < .6 else cell()
        while True:
            yield from lines(m, rng, prog)
            prog = other()
    while True:
        k = rng.randrange(4)
        if k == 0:
            for _ in range(rng.randint(1, 25)):
                yield note(m, rng)
        elif k == 1:
            for _ in range(rng.randint(1, 15)):
                yield cell()
        else:
            x = lines(m, rng, prog if rng.random() < .6 else other())
            a = 0 if rng.random() < .3 else rng.randrange(len(x))
            yield from x[a:a + rng.randint(1, 30)]


def outside(a, n):
    return a + n <= GAP[0] or a >= GAP[1]


def places(rng, far=FAR, pic=None, ask=None, gap=True):
    """page numbers of a picture and its question, drawn separately. pic, ask: ranges, for scoring; then the other one keeps out of the gap"""
    for _ in range(100000):
        a, b = rng.uniform(*(pic or (0, far))), rng.uniform(*(ask or (0, far)))
        if b - a >= 72 and (pic or outside(a, 68)) and (ask or outside(b, 12)):
            return a, b
    raise RuntimeError('no places')


def page_names(rng, prog, k):
    """words for k pictures, not a cell of the loaded program where that is possible"""
    used = set(prog['inputs']) | {r[1] for r in prog['rows'] if r[1] is not None}
    free = [c for c in range(R.NC) if c not in used]
    return rng.sample(free, k) if len(free) >= k else rng.sample([c for c in range(R.NC) if c not in prog['inputs']], k)


def page(m, rng, prog, reads, extra=(), want=None, names=None, form=None, tight=True):
    """reads: [(number of its features, digits)], each asked once; extra: features of pictures nobody asks for; want: [(place of picture, place of question)] a read.
    -> dict(s, pics, asks: [(first place of the answer, digits, which read, place of picture, place of question)])"""
    names = names or page_names(rng, prog, len(reads) + len(extra))
    far = 500 if rng.random() < .25 else FAR
    want = want or [places(rng, far) for _ in reads]
    top = max(b for _, b in want)
    events = sorted([(a, 0, j) for j, (a, _) in enumerate(want)] + [(b, 1, j) for j, (_, b) in enumerate(want)] + [(rng.uniform(0, max(1, top - 72)), 0, len(reads) + j) for j in range(len(extra))])
    s, text, pics, asks, at, last = [m.v.bos], stream(m, rng, prog, names), [], [], {}, None
    for place, asked, j in events:
        q = question(m, names[j], form or (FORMS[0] if rng.random() < .55 else rng.choice(FORMS[1:]))) if asked else [m.word[names[j]]] + m.v.block + [m.nl]
        size = len(q) + 2 * A + 1 if asked else len(q)
        while len(s) < place or tight and not outside(len(s), size):
            s += next(text)
        if asked:
            asks.append((len(s) + len(q), reads[j][1], j, at[j], len(s)))
            s += q + [('say', t) for t in (reads[j][1] if reads[j][1][0] < 10 else [10])] + [m.nl]
        else:
            at[j] = len(s) + 1
            pics.append(reads[j][0] if j < len(reads) else extra[j - len(reads)])
            s += q
    return dict(s=s, pics=pics, asks=asks)


def opening(m, rng, prog, reads, extra=()):
    """the form of a page in use: a program's cells with the pictures among them, `start`, and the questions soon after, often at once. Places are as they fall, all before the gap"""
    names = page_names(rng, prog, len(reads) + len(extra))
    head = lines(m, rng, prog)
    n = next(i for i, x in enumerate(head) if x[0] == m.go and x[1:] == [m.nl])
    items = [(x, None) for x in head[:n]] + [([m.word[names[j]]] + m.v.block + [m.nl], j) for j in range(len(names))]
    rng.shuffle(items)
    s, at, pics, asks, more = [m.v.bos], {}, [], [], iter(head[n + 1:])
    if rng.random() < .3:
        for _ in range(rng.randint(1, 8)):
            s += note(m, rng)
    for x, j in items:
        if j is not None:
            at[j] = len(s) + 1
            pics.append(reads[j][0] if j < len(reads) else extra[j - len(reads)])
        s += x
    s += head[n]
    for j in rng.sample(range(len(reads)), len(reads)):
        for _ in range(rng.choice([0, 0, 0, 1, 2, 3])):
            s += next(more, [])
        q = question(m, names[j], FORMS[0] if rng.random() < .55 else rng.choice(FORMS[1:]))
        asks.append((len(s) + len(q), reads[j][1], j, at[j], len(s)))
        s += q + [('say', t) for t in (reads[j][1] if reads[j][1][0] < 10 else [10])] + [m.nl]
    return dict(s=s, pics=pics, asks=asks)


def finish(q, p):
    """the digits as tokens; the page ends with its last asked token"""
    p['s'] = [q.say[t[1]] if isinstance(t, tuple) else t for t in p['s']]
    return p


def test_page(q, rng, prog, read, extra, want, form=FORMS[0]):
    """one question, at the end, not answered; other pictures may stand anywhere before it"""
    p = page(q.m, rng, prog, [read], extra, want=[want], form=form, tight=False)
    n, d, _, a, b = p['asks'][0]
    return dict(s=finish(q, p)['s'][:n], pics=p['pics'], goal=d, pic=a, ask=b)


def old_page(q, f, d):
    s = list(q.ask)
    return dict(s=s, pics=[f], goal=d, pic=1, ask=len(s) - len(q.v.enc('Place:')))


# ---- keys
def slow_order(q):
    """rotary pairs, slowest first, and those that turn under one radian over 1,500 tokens"""
    inv = q.v.dec.inv
    o = inv.argsort().tolist()
    return o, [i for i in o if inv[i] * FAR < 1]


def key_groups(q):
    """keys that must be told apart, [layers, slots, 192]: line names, arithmetic, reader; as trained and at their start"""
    m, a = q.m, q.m.at['key']
    first = torch.randn(2, m.p.shape[1], q.n0, m.p.shape[3], device=D, generator=torch.Generator('cuda').manual_seed(264)) * .05
    sc = m.scale[0]
    return dict(names=(sc * m.p.data[0][:, a:a + R.NL], sc * first[0][:, a:a + R.NL]),
                book=((m.hstart + m.scale * m.head.data)[0][:, 12:], m.hstart[0][:, 12:]),
                reader=((q.ti + q.ts * q.lm.data)[0], q.ti[0]))


def shares(q):
    o, slow = slow_order(q)
    res = {}
    for g, (now, then) in key_groups(q).items():
        r = {}
        for what, x in (('trained', now), ('start', then), ('change', now - then)):
            x = (x - x.mean(1, keepdim=True)).float()
            e = x.view(*x.shape[:2], 3, 64).pow(2)
            e = (e[..., :32] + e[..., 32:]).sum((1, 2))            # layers, pairs
            e = 100 * (e / e.sum(1, keepdim=True)).mean(0)
            r[what] = dict(slow=round(float(e[slow].sum()), 1), quarters_slow_to_fast=[round(float(e[o[k:k + 8]].sum()), 1) for k in range(0, 32, 8)])
        res[g] = r
    return res


class without:
    """for a while: the part that tells the keys of a group apart is taken out of some rotary pairs (each key gets the group's mean there)"""
    def __init__(self, q, groups, pairs):
        self.q, self.groups, self.dims = q, groups, [k * 64 + p + h for k in range(3) for p in pairs for h in (0, 32)]

    def __enter__(self):
        q, m = self.q, self.q.m
        self.kept = [t.data.clone() for t in (m.p, m.head, q.lm)]
        a, i = m.at['key'], self.dims
        def level(x):
            x[..., i] = x.mean(1, keepdim=True)[..., i]
            return x
        if 'names' in self.groups:
            m.p.data[0][:, a:a + R.NL] = level(m.p.data[0][:, a:a + R.NL].clone())
        if 'book' in self.groups:
            k = level((m.hstart + m.scale * m.head.data)[0][:, 12:].clone())
            m.head.data[0][:, 12:] = (k - m.hstart[0][:, 12:]) / m.scale[0]
        if 'reader' in self.groups:
            q.lm.data[0] = (level((q.ti + q.ts * q.lm.data)[0].clone()) - q.ti[0]) / q.ts[0]

    def __exit__(self, *_):
        for t, x in zip((self.q.m.p, self.q.m.head, self.q.lm), self.kept):
            t.data.copy_(x)


# ---- one step of practice
OLD, SINGLE, SHARED = 5, 18, 2                                     # scenes a step: 5 on the old page, 13 with one description each, 2 with two to four


def practice(q, rng, single, shared, room=2600):
    """-> readings [(picture, parts, x, y)], rows [(program, pages)]. Each reading is asked once"""
    m, reads, sets = q.m, [s[:4] for s in single], []
    left = list(range(OLD, len(single)))
    while left:
        r = rng.random()
        k = min(len(left), 1 if r < .6 else 2 if r < .8 else 3)
        sets.append((left[:k], rng.choice([1, 2, 3]) if rng.random() < (.35 if k == 1 else .4) else 0))
        left = left[k:]
    for img, things in shared:
        some = rng.sample(things, rng.randint(2, 4))
        sets.append((list(range(len(reads), len(reads) + len(some))), int(rng.random() < .3)))
        reads += [(img, *t) for t in some]
    d = [goal(x, y) for _, _, x, y in reads]
    made = []
    for i in range(OLD):
        p = old_page(q, i, d[i])
        n = len(p['s'])
        made.append(dict(s=p['s'] + [('say', t) for t in (d[i] if d[i][0] < 10 else [10])], pics=[i], asks=[(n, d[i], i, 1, p['ask'])], old=True))
    rows, p, now, used = [], R.draw(rng, 90), [], 0
    for ids, more in sets:
        others = [i for i in range(len(reads)) if i not in ids]
        g = (opening if rng.random() < .3 else page)(m, rng, p, [(i, d[i]) for i in ids], extra=rng.sample(others, more))
        g['asks'] = [(n, e, ids[j], a, b) for n, e, j, a, b in g['asks']]
        if used + len(g['s']) > room and now:
            rows.append((p, now))
            p, now, used = R.draw(rng, 90), [], 0
        now.append(g); used += len(g['s'])
    rows.append((p, now))
    for i, g in enumerate(made):                                   # the short old pages go where there is room
        min(rows, key=lambda r: sum(len(x['s']) for x in r[1]))[1].append(g)
    for _, row in rows:
        for g in row:
            finish(q, g)
    return reads, sorted(rows, key=lambda r: sum(len(x['s']) for x in r[1]))
