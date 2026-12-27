"""exp288: the picture arrives at the look line itself. Pages, a second reading that works every label out again, one pass over packed pages with the slot rules, and answers written by the model.
A look line and its take lines, token by token (<label>, <thing>, <cell> are words; what stands in [ ] is inserted by Python, everything else the model writes):
    <label> look <thing> [picture: start, 64 tokens, end, `Place` `:`] 7 1 0 3 3 0 \n        thing not there: ... none \n
    <label> take 1 7 <cell> 7 \n             1 = tens across, 2 = units across, 3 = tens down, 4 = units down, of the newest reading; after `none` every take gives `none`
`take 1 7` stands where an ordinary line has its operand and value, so the line has the form of `set`. The place number is the ordinary part for the constant 1 to 4 (operand a). New parts: two operations, `look` and `take`.
Slot rules. The reader's 16 slots at the front of the prefix: `all` seen by everything, `apart` hidden from a picture and its answer (up to the last digit), `old` as exp286 `beside` (hidden on pages with a picture).
Its copy beside each picture, keys turned to that place: `after` seen by everything from the picture on, `own` only by the picture and its answer.
drop: a new picture replaces the last one: from the new picture on, the last one's tokens and slots are not seen. Numbers of the tokens stay as they were."""
import random
import exp286_page as N
from exp286_page import P, Q, G, E, R, S, J, KEEP, Arm, load, np, torch, F, Pool, A, D, checkpoint
RULES = [('all', 'after'), ('all', 'own'), ('apart', 'after'), ('apart', 'own')]          # simplest first: no mask, one, one, two
TOP, FIRST, PLACES = 96, 1 + 2 * (R.NL + 1) + R.NL + 2, (0, 1, 3, 4)     # labels; first operation part; the four digits that can be taken out of six
SECOND = [False]                                                  # exp288_order.py: a sum's constant stands second, `t + 7` for `7 + t`, as in every program practised
SAVES = [False]                                                  # exp290: a third new part, `<label> save <cell> 4 <cell for the next page> 4`; off for every older run
SEEN = [None] * 6                                                # `none`


def words(m):
    one = lambda s: m.v.enc(s)[0] if len(m.v.enc(s)) == 1 else 1 / 0
    m.look, m.take, m.none = one(' look'), one(' take'), one(' none')
    old = {*m.lab, *m.word, *m.sym, *m.op.values(), *m.sign.values(), *m.yes, m.go, m.stop, m.eq, m.nl}
    m.save = one(' save')
    assert not SAVES[0] or m.save not in old | {m.look, m.take, m.none}
    assert len({m.look, m.take, m.none}) == 3 and not old & {m.look, m.take, m.none}, 'a new word is already in use'
    assert m.at['op'] == FIRST
    n0, tokens = m.p.shape[2], m.tokens

    def more(prog):
        out = tokens(dict(prog, rows=[('set', 0 if r[1] is None else r[1], *r[2:]) if r[0] in ('look', 'take', 'save') else r for r in prog['rows']]))
        for i, (op, dst, *_) in enumerate(prog['rows']):
            if op in ('look', 'take', 'save'):
                k, val = out[i + 1]
                val = list(val)
                val[3] = n0 + ('look', 'take', 'save').index(op)
                if op == 'look':
                    val[4] = m.at['dst'] + R.NC
                out[i + 1] = k, val
        return out
    m.tokens = more
    return n0


class Look(Arm):
    """the joined model of exp286 `beside` with the two new parts"""
    def __init__(self, ck):
        G.words, G.NEW = words, 2 + SAVES[0]
        if 'look' not in ck:
            old = ck['p'].to(D)
            fresh = torch.randn(2, old.shape[1], 2, old.shape[3], device=D, generator=torch.Generator('cuda').manual_seed(288)) * .05
            ck = dict(ck, look=fresh + old[:, :, FIRST:FIRST + len(R.OPS)].mean(2, keepdim=True))
        if SAVES[0] and ck['look'].shape[2] == 2:                  # `save` starts between `take` and `set`, whose lines look like it
            old = ck['p'].to(D)
            fresh = torch.randn(2, old.shape[1], 1, old.shape[3], device=D, generator=torch.Generator('cuda').manual_seed(290)) * .05
            ck = dict(ck, look=torch.cat([ck['look'].to(D), fresh + (ck['look'].to(D)[:, :, 1:2] + old[:, :, FIRST + R.OPS.index('set')][:, :, None]) / 2], 2))
        super().__init__(ck, 'beside')
        self.place = self.v.enc('Place:')
        assert self.ask == [self.v.bos] + self.v.block + self.place
        self.full = self.v.dec.head.weight


# ---- one pass
def hidden(q, progs, rows, feats=None, rule=('apart', 'own'), drop=False):
    """rows[b]: pages dict(s, spots: places whose next token is asked for, pics: [(first token, last digit)]) with program b loaded. feats: a set for every picture, in page order. -> last hidden states"""
    d, B = q.v.dec, len(progs)
    T = max(sum(len(g['s']) for g in row) for row in rows)
    ids, pos, owner = torch.full((B, T), q.v.pad), torch.zeros(B, T), torch.full((B, T), -1)
    inside, has = torch.zeros(B, T, dtype=torch.bool), torch.zeros(B, T, dtype=torch.bool)
    spots, stand, gone = [], [[] for _ in rows], []
    for b, row in enumerate(rows):
        o = 0
        for j, g in enumerate(row):
            n, pics = len(g['s']), g['pics']
            ids[b, o:o + n], owner[b, o:o + n], pos[b, o:o + n] = torch.tensor(g['s']), j, torch.arange(n).float()
            spots += [(b, o + i) for i in g['spots']]
            has[b, o:o + n] = bool(pics)
            for k, (a, e) in enumerate(pics):
                inside[b, o + a:o + e + 1] = True
                until, after = o + (e + 1 if rule[1] == 'own' else n), pics[k + 1][0] if k + 1 < len(pics) else None
                if drop and after:
                    until = min(until, o + after)
                    gone.append((b, o + after, o + n, o + a, o + a + len(q.v.block)))
                stand[b].append((o + a, until, a - 1))
            o += n
    ids, pos, owner = ids.to(D), pos.to(D), owner.to(D)
    pre, have = q.together(progs)
    n, C, W, n0 = d.H // d.KH, max(map(len, stand)), pre.shape[4], q.lm.shape[2]
    see = (owner[:, :, None] == owner[:, None]) & torch.ones(T, T, dtype=torch.bool, device=D).tril()
    for b, x, y, lo, hi in gone:
        see[b, x:y, lo:hi] = False
    front = have[:, None].expand(-1, T, -1).clone()
    if rule[0] != 'all':
        front[:, :, :n0] &= ~(inside if rule[0] == 'apart' else has).to(D)[..., None]
    see = torch.cat([front, see], 2)
    if C:
        x = q.mine()[:, None, :, None].expand(-1, B, -1, C, -1, -1).reshape(2, B, len(d.layers), C * n0, W).transpose(1, 2)
        t = torch.tensor([r + [(1, 0, 0)] * (C - len(r)) for r in stand], device=D).repeat_interleave(n0, 1)          # rows, slots, (since, until, turn)
        k = x[0].reshape(len(d.layers) * B, C * n0, d.KH, d.hd).transpose(1, 2).float()
        k = d.rot(k, t[..., 2].float().repeat(len(d.layers), 1)).transpose(1, 2).reshape(x[0].shape)
        x, i = torch.stack([k, x[1].float()]).transpose(1, 2), torch.arange(T, device=D)[None, :, None]
        pre, see = torch.cat([x.to(pre.dtype), pre], 3), torch.cat([(i >= t[:, None, :, 0]) & (i < t[:, None, :, 1]), see], 2)
    K = pre.shape[3]
    pre, whole = pre.to(d.emb.weight.dtype), see.repeat(1, n, 1)[:, None]

    def block(x, i, L):
        a, h = L.self_attn, L.input_layernorm(x)
        u = d.rot(a.q_proj(h).view(B, T, d.H, d.hd).transpose(1, 2), pos).reshape(B, d.KH, n * T, d.hd)
        k = d.rot(a.k_proj(h).view(B, T, d.KH, d.hd).transpose(1, 2), pos)
        w = a.v_proj(h).view(B, T, d.KH, d.hd).transpose(1, 2)
        pk, pw = (pre[s, :, i].view(B, K, d.KH, d.hd).transpose(1, 2) for s in (0, 1))
        o = F.scaled_dot_product_attention(u, torch.cat([pk, k], 2), torch.cat([pw, w], 2), attn_mask=whole)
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


def plain(g):
    """a page of exp264 (ids, first written place, kinds, ...) in this file's form"""
    s, first, kind, *_ = g
    return dict(s=s, first=first, kind=kind, pics=[], spots=[first - 1 + a for a, k in enumerate(kind) if k])


def tops(q, h):
    """-> best token of the whole vocabulary, best of the ten digits and `none`, best of the ten digits"""
    a, b, c = [], [], []
    for x in h.split(1024):
        z = F.linear(x, q.full).float()
        a.append(z.argmax(-1))
        z = z[:, q.say]
        b.append(z.argmax(-1)); c.append(z[:, :10].argmax(-1))
    return tuple(torch.cat(x).tolist() for x in (a, b, c))


@torch.no_grad()
def settle(q, jobs, feats, rule, drop, room=9000):
    """jobs: dict(prog, build: {look: digits} -> page, goal: {look: digits, only first guesses}). A page: dict(s, first, kind, pics, spots, looks: [look], pix: [index in feats]).
    Every answer about a picture is the model's own, digit after digit; what follows on the page is worked out from it. Passes repeat until nothing changes.
    -> for each job (page, best token at every spot, {look: digits}, {look: digits that were not the best word of the whole vocabulary})"""
    out, left = [None] * len(jobs), list(range(len(jobs)))
    reads = [{r: list(x) for r, x in j['goal'].items()} for j in jobs]
    sure = [dict.fromkeys(j['goal'], 0) for j in jobs]             # digits already chosen after the right text: never asked again, as rounding can turn a near tie either way from pass to pass
    for turn in range(80):
        if not left:
            break
        made = {i: jobs[i]['build'](reads[i]) for i in left}
        left.sort(key=lambda i: len(made[i]['s']))
        c, again = 0, []
        while c < len(left):
            some = left[c:c + 48]
            while len(some) > 1 and len(some) * len(made[some[-1]]['s']) > room:
                some.pop()
            c += len(some)
            pix = [f for i in some for f in made[i]['pix']]
            best, eleven, ten = tops(q, hidden(q, [jobs[i]['prog'] for i in some], [[made[i]] for i in some], feats[pix] if pix else None, rule, drop))
            at = 0
            for i in some:
                g = made[i]
                n = len(g['spots'])
                b, e, t = best[at:at + n], eleven[at:at + n], ten[at:at + n]
                at += n
                spot, bad, forced = {x: k for k, x in enumerate(g['spots'])}, False, {}
                for r, (_, last) in zip(g['looks'], g.get('asked', g['pics'])):
                    told = reads[i][r]
                    size = 1 if told[0] is None else 6
                    ks = [spot[last - size + j] for j in range(size)]
                    got = [e[ks[0]]] + [t[k] for k in ks[1:]]
                    have = [10 if x is None else x for x in told[:size]]
                    got[:sure[i][r]] = have[:sure[i][r]]
                    forced[r] = sum(b[k] != q.say[y] for k, y in zip(ks, got))
                    if got != have:
                        j = next(j for j in range(size) if got[j] != have[j])
                        new = have[:j] + got[j:]
                        sure[i][r] = j + 1
                        reads[i][r] = SEEN if new[0] == 10 else (new + [0] * 6)[:6]
                        bad = True
                        break                                      # everything after this was written under a wrong reading
                    sure[i][r] = size
                if bad:
                    again.append(i)
                else:
                    out[i] = g, b, {r: reads[i][r] for r in g['looks']}, forced
        left = again
    assert not left, 'answers did not settle'
    return out


# ---- programs and pages
def program(rng, top=90, size=None):
    """exp264's random program over 45 cells, with one to three looks at one to three things of one screen, each followed by one to four takes into cells the program reads"""
    k = rng.randint(1, 3)
    tests = [rng.random() < .3 for _ in range(k)]
    want = []
    for _ in range(k):
        r = rng.random()
        want.append([1, 2, 3, 4] if r < .4 else rng.choice([[1, 2], [3, 4]]) if r < .7 else rng.sample([1, 2, 3, 4], rng.randint(1, 4)))
    between = [rng.randint(1, 3) if rng.random() < .3 else 0 for _ in range(k)]
    size = min(size or R.size_of(rng, top), TOP - k - sum(map(len, want)) - 3 * sum(tests) - sum(between))
    many = k if rng.random() < .8 else rng.randint(1, k)
    R.NC = 45
    try:
        for _ in range(300):
            p = R.random_program(rng, size)
            if len(p['inputs']) >= min(12, max(4, sum(map(len, want)))):
                break
    finally:
        R.NC = 48
    assert len(p['inputs']) >= 4
    name = rng.sample(range(48), 48)
    c = lambda x: ('c', name[x[1]]) if x is not None and x[0] == 'c' else x
    old = [(op, None if dst is None else name[dst], c(a), c(b), t) for op, dst, a, b, t in p['rows']]
    inputs, things = [name[x] for x in p['inputs']], name[45:45 + many]
    seen, pool, cells = things + [rng.choice(things) for _ in range(k - many)], [], []
    rng.shuffle(seen)
    for w in want:
        if len(pool) < len(w):
            pool = rng.sample(inputs, len(inputs))
        cells.append([pool.pop() for _ in w])
    hit = {x for q in cells for x in q}
    free = [x for x in name[:45] if x not in hit]
    blocks = []
    for x, w, to, test, gap in zip(seen, want, cells, tests, between):
        b = [('look', None, ('c', x), None, None)] + [('take', a, ('n', n), None, None) for n, a in zip(w, to)]
        for _ in range(gap):                                       # ordinary lines between a look and its takes, or among them
            b.insert(rng.randint(1, len(b)), ('set', rng.choice(free), ('n', rng.choice(R.NUM)), None, 'mine'))
        if test:                                                   # add 1, jump if that is not above 0, and a line that may always be skipped
            s = rng.choice(free)
            b += [('add', s, ('c', to[0]), ('n', 1), 'mine'), ('jnot', None, ('c', s), None, 'soon'), ('set', s, ('n', rng.choice([0, 1])), None, 'mine')]
        blocks.append(b)
    before, front = {}, rng.random() < .5
    for b in blocks:                                               # early, as in Pong, or anywhere
        before.setdefault(0 if front else rng.randrange(size), []).extend(b)
    if front:
        inputs = [x for x in inputs if x not in hit]
    rows, at = [], {}
    for j, r in enumerate(old):
        at[j] = len(rows)
        rows += before.get(j, []) + [r]
    at[size] = len(rows)
    sure, out = set(inputs) | hit, []
    for i, (op, dst, a, b, t) in enumerate(rows):
        if t == 'soon':
            most, t = i + 2 + rng.choice([0, 0, 0, 1, 1, 2, 3]), i + 2
            while t < min(most, len(rows)) and rows[t][0] not in ('look', 'take') and (rows[t][1] is None or rows[t][1] in sure):
                t += 1
        elif op in R.JUMPS:
            t = at[t]
        elif op not in ('look', 'take'):
            if t != 'mine':
                sure.add(dst)
            t = None
        out.append((op, dst, a, b, t))
    return dict(rows=out, labels=rng.sample(range(R.NL), len(out)), inputs=inputs, things=things, front=front)


def pong_look(rng):
    """pong-ask.pal under random names. Never practised"""
    from exp264_asm import assemble
    from pathlib import Path
    text = [l.split('#')[0].split() for l in Path('writeup/one-machine/programs/pong-ask.pal').read_text().splitlines()]
    top = [l for l in text if l and l[0] in ('LOOK', 'TAKE')]
    # the assembler checks that every cell is written before it is read, so the cells of the first lines stand as readings for it
    head = ''.join(f'DIGIT {l[1]} ball.x 2\n' for l in top if l[0] == 'TAKE')
    rest = '\n'.join(' '.join(l) for l in text if l and l[0] not in ('LOOK', 'TAKE'))
    prog, _ = assemble('VIEW 0 34 160 194\nFIND ball BRIGHT_SMALL\n' + head + rest)
    n, pool, name = len(top), rng.sample(range(48), 48), {}
    at = {l: i + n for i, r in enumerate(prog) for l in r[0]}

    def arg(x):
        try:
            return 'n', R.K.g(int(x))
        except ValueError:
            return 'c', name.setdefault(x, pool[len(name)])
    c = lambda x: arg(x)[1]
    rows = [('look', None, arg(l[1]), None, None) if l[0] == 'LOOK' else ('take', c(l[1]), arg(l[2]), None, None) for l in top]
    for _, op, *a in prog[:-1]:
        rows.append((op, None, arg(a[0]), None, at[a[1]]) if op in R.JUMPS else (op, c(a[0]), arg(a[1]), arg(a[2]) if len(a) > 2 else None, None))
    if SECOND[0]:
        rows = [(op, d, b, a, t) if op in R.TWOS and a[0] == 'n' and b[0] == 'c' else (op, d, a, b, t) for op, d, a, b, t in rows]
    return dict(rows=rows, labels=rng.sample(range(R.NL), len(rows)), inputs=[c(x) for x in ('was1', 'was2', 'pwas1', 'pwas2')], things=[c('ball'), c('pad')], slot=c('slot'), front=True)


def page(q, rng, prog, shot, values=None, busy=False, reads=None, pix=None, entire=False, ordered=False):
    """shot: thing -> six digits or SEEN; reads: look row -> digits the model gave (then shot is not used). pix: thing -> index of its picture's features.
    -> dict(s, first, kind, cell, rows, uses, pics, spots, looks, pix, told: look -> digits, saved: cell -> value)
    entire: never starts in mid-program. ordered: the opening cells stand in the order of `values`, as after a save"""
    m = q.m
    w, sy, v = m.word, m.sym, m.v
    rows, lab = prog['rows'], prog['labels']
    num = lambda x: m.none if x is None else sy[R.AT[x]]
    calc = lambda op, u: None if None in u else R.CALC[op](*u)
    above = lambda x: x is not None and x > 0
    if values is None:
        small = rng.random() < .6
        values = {c: rng.choice([x for x in R.NUM if abs(x) <= 12] if small or rng.random() < .3 else R.NUM) for c in prog['inputs']}
    cell, i, upto, clutter, now, taint = dict(values), 0, None, [], None, set()
    note = lambda: v.enc(rng.choice(['SET', 'note', 'seen', 'GET']) + f' {rng.choice(["gap", "pad", "lane", "speed"])} = {rng.randint(-99, 220)}\n')
    if busy:
        if not entire and rng.random() < .25 and len(rows) > 12:                  # start in mid-program, as in exp264, but never between a look and its takes
            stop, path = rng.randint(1, len(rows) - 4), []
            state, j, new = dict(cell), 0, None
            while j < len(rows) - 1 and len(path) < stop:
                op, dst, a, b, t = rows[j]
                if op == 'look':
                    new = shot[a[1]]
                    j += 1
                elif op == 'take':
                    state[dst] = new[PLACES[a[1] - 1]]
                    j += 1
                elif op == 'save':
                    j += 1
                else:
                    u = [state[x[1]] if x[0] == 'c' else x[1] for x in (a, b) if x is not None]
                    if op in R.JUMPS:
                        j = t if above(u[0]) == (op == 'jpos') else j + 1
                    else:
                        state[dst] = calc(op, u)
                        j += 1
                path.append((j, dict(state)))
            good = [(j, z) for j, z in path if j < len(rows) and next((r[0] for r in rows[j:] if r[0] in ('look', 'take')), 'look') == 'look' and any(r[0] == 'look' for r in rows[j:j + 14])]
            if good:                                               # as late as possible, and with a look among the 14 lines written
                i, cell = good[-1]
                upto = 14
                for x in {x[1] for r in rows[i:] if r[0] != 'look' for x in r[2:4] if x is not None and x[0] == 'c'} - set(cell):
                    cell[x] = rng.choice(R.NUM)
        if rng.random() < .6:
            for _ in range(rng.randint(1, 12)):
                clutter += note()
        if rng.random() < .5:
            clutter += m.page_run(rng, R.random_program(rng, rng.randint(3, 10)))[0][1:-1]
        for c in rng.sample(range(R.NC), rng.randint(0, 8)):
            if c not in cell and c not in prog['things']:
                clutter += [w[c], sy[rng.randrange(R.NN)], m.nl]
    s = [v.bos] + clutter
    for c in list(cell) if ordered else rng.sample(list(cell), len(cell)):
        s += [w[c], num(cell[c]), m.nl]
    if busy and rng.random() < .7:
        for _ in range(rng.randint(20, 130)):
            s += note()
    s += [m.go, m.nl]
    out = dict(s=s, first=len(s), kind=[], cell=cell, rows=[], uses=[], pics=[], looks=[], pix=[], told={}, saved={})

    def put(toks, kinds, row, use):
        assert len(toks) == len(kinds)
        s.extend(toks); out['kind'].extend(kinds)
        out['rows'].extend([row] * len(toks)); out['uses'].extend([use] * len(toks))

    def end():
        out['spots'] = [out['first'] - 1 + a for a, k in enumerate(out['kind']) if k]
        return out
    came, done = None if i else 'next line', 0
    while i < len(rows):
        if upto is not None and done == upto:
            return end()
        done += 1
        op, dst, a, b, t = rows[i]
        name = m.lab[lab[i]]
        if op == 'look':
            now = shot[a[1]] if reads is None else reads[i]
            put([name, m.look, w[a[1]]], [came, 'look', 'thing'], i, False)
            out['looks'].append(i); out['told'][i] = now
            at = len(s)
            put(v.block + q.place, [None] * (len(v.block) + len(q.place)), i, False)
            say = [m.none] if now[0] is None else [num(x) for x in now]
            put(say, ['digit'] * len(say), i, False)
            out['pics'].append((at, len(s) - 1))
            if pix is not None:
                out['pix'].append(pix[a[1]])
            put([m.nl], ['form'], i, False)
            i, came = i + 1, 'next line'
            continue
        if op == 'take':
            y = now[PLACES[a[1] - 1]]
            put([name, m.take, num(a[1]), num(y), w[dst], num(y), m.nl], [came, 'take', 'place', 'taken', 'into', 'taken again', 'form'], i, False)
            cell[dst] = y
            taint.add(dst)
            i, came = i + 1, 'next line'
            continue
        if op == 'save':                                           # the cell itself stays; no later line of this page reads the new name
            y = cell[a[1]]
            put([name, m.save, w[a[1]], num(y), w[dst], num(y), m.nl], [came, 'save', 'from', 'value', 'into', 'value again', 'form'], i, a[1] in taint)
            out['saved'][dst] = y
            i, came = i + 1, 'next line'
            continue
        ops = [x for x in (a, b) if x is not None]
        u = [cell[x[1]] if x[0] == 'c' else x[1] for x in ops]
        use = any(x[0] == 'c' and x[1] in taint for x in ops)
        put([name], [came], i, use)
        for x, y in zip(ops, u):
            put([w[x[1]] if x[0] == 'c' else sy[R.AT[x[1]]], num(y)], ['operand', 'value'], i, use)
        if op in R.JUMPS:
            go = above(u[0]) == (op == 'jpos')
            nm = lambda j: m.lab[lab[j]] if j < len(rows) else m.stop
            yes, no = (t, i + 1) if op == 'jpos' else (i + 1, t)
            put([m.yes[1], nm(yes), m.yes[0], nm(no), m.sign['jpos'], num(u[0]), m.eq, m.yes[above(u[0])]], ['form', 'target', 'form', 'target', 'op', 'value again', 'form', 'test'], i, use)
            i, came = (t, 'jump taken') if go else (i + 1, 'jump not taken')
            continue
        y = calc(op, u)
        if op != 'set':
            put([m.op[op]] + [num(x) for x in u] + [m.eq, num(y)], ['op'] + ['value again'] * len(u) + ['form', 'answer'], i, use)
        put([w[dst], num(y), m.nl], ['destination', 'value again', 'form'], i, use)
        cell[dst] = y
        (taint.add if use else taint.discard)(dst)
        i, came = i + 1, 'next line'
    put([m.stop], [came if came != 'next line' else 'stop'], len(rows), False)
    return end()


CHOSEN = ('look', 'thing', 'take', 'place', 'into', 'save', 'from')


def weight(kind):
    """exp264's weights; the chosen words of look and take lines, and the digit a take copies, weigh 3 like values and next lines"""
    return 3. if kind in CHOSEN + ('taken',) else J.weight(kind)


def check(q, prog, g, places):
    """Reads a finished page back from its tokens and the program only, and works everything out again. places: thing -> (x, y) in 0..1 or -1. -> number of labels checked"""
    m, s, p, n = q.m, g['s'], g['first'], 0
    word, num, line = {t: c for c, t in enumerate(m.word)}, {t: x for x, t in zip(R.NUM, m.sym)} | {m.none: None}, {m.lab[l]: i for i, l in enumerate(prog['labels'])}
    last, pics = {}, []
    for k in range(1, p - 2):
        if s[k] in word and s[k + 1] in num and s[k + 2] == m.nl:
            last[word[s[k]]] = num[s[k + 1]]
    assert m.v.IMG not in s[:p]
    say = {x: t for t, x in num.items()}

    def eat(want):
        nonlocal p, n
        assert s[p] == want, (p, m.v.tok.decode(s[max(0, p - 12):p]), 'has', m.v.tok.decode([s[p]]), 'should be', m.v.tok.decode([want]))
        p += 1; n += 1
    lab = lambda j: m.lab[prog['labels'][j]] if j < len(line) else m.stop
    here, read = line[s[p]] if g['kind'][0] is None else 0, 'nothing read yet'
    while p < len(s):
        eat(lab(here))
        if here == len(line):
            break
        op, dst, a, b, t = prog['rows'][here]
        if op == 'look':
            x, y = places[a[1]]
            eat(m.look); eat(m.word[a[1]])
            at = p
            for z in [m.v.FAKE, m.v.GLOB] + [m.v.IMG] * 64 + [m.v.FAKE] + m.v.enc('Place:'):
                eat(z)
            read = [None] * 4
            if x < 0:
                eat(m.none)
            else:
                d = [int(c) for z in (x, y) for c in (int(z * 80) // 10, int(z * 80) % 10)]
                six = P.goal(x, y)
                assert six[:2] + six[3:5] == d
                for z in six:
                    eat(say[z])
                read = d
            pics.append((at, p - 1))
            eat(m.nl)
            here += 1
            continue
        if op == 'take':
            for z in (m.take, say[a[1]], say[read[a[1] - 1]], m.word[dst], say[read[a[1] - 1]], m.nl):
                eat(z)
            last[dst] = read[a[1] - 1]
            here += 1
            continue
        if op == 'save':
            for z in (m.save, m.word[a[1]], say[last[a[1]]], m.word[dst], say[last[a[1]]], m.nl):
                eat(z)
            here += 1
            continue
        u = []
        for x in (a, b):
            if x is not None:
                eat(m.word[x[1]] if x[0] == 'c' else say[x[1]])
                u.append(last[x[1]] if x[0] == 'c' else x[1])
                eat(say[u[-1]])
        if op in ('jpos', 'jnot'):
            up = u[0] is not None and u[0] > 0
            yes, no = (t, here + 1) if op == 'jpos' else (here + 1, t)
            for x in (m.yes[1], lab(yes), m.yes[0], lab(no), m.sign['jpos'], say[u[0]], m.eq, m.yes[up]):
                eat(x)
            here = yes if up else no
            continue
        y = None if None in u else dict(add=lambda: R.K.g(u[0] + u[1]), times=lambda: R.K.g(u[0] * u[1]), flip=lambda: -u[0], size=lambda: abs(u[0]), set=lambda: u[0], quarter=lambda: R.CALC['quarter'](u[0]))[op]()
        if op != 'set':
            for x in (m.op[op], *(say[x] for x in u), m.eq, say[y]):
                eat(x)
        for x in (m.word[dst], say[y], m.nl):
            eat(x)
        last[dst] = y
        here += 1
    assert p == len(s) and pics == g['pics'] and len(g['kind']) == len(s) - g['first'] == len(g['rows']) == len(g['uses'])
    assert all((g['kind'][a - g['first']] is None) == (s[a] == m.v.IMG or any(x <= a < x + len(m.v.block) + len(q.place) for x, _ in pics)) for a in range(g['first'] + 1, len(s)))
    return n


def reading(q, rng, prog, scene, which, told, pix, before=10):
    """text by the piece, then look lines one after the other, the last one asked. which: descriptions of the scene, in the order they are looked at; told: digits of the last answer"""
    m = q.m
    used = P.page_names(rng, prog, len(which))
    text, s = P.stream(m, rng, prog, used), [q.v.bos]
    for _ in range(before):
        s += next(text)
    pics, labels = [], rng.sample([l for l in range(R.NL) if l not in prog['labels']], len(which))
    for j, (k, name) in enumerate(zip(which, used)):
        s += [m.lab[labels[j]], m.look, m.word[name]]
        at = len(s)
        d = told if j == len(which) - 1 else (P.goal(*scene[1][k][1:]) if scene[1][k][1] >= 0 else SEEN)
        s += q.v.block + q.place + ([m.none] if d[0] is None else [q.say[x] for x in d])
        pics.append((at, len(s) - 1))
        if j < len(which) - 1:
            s += [m.nl]
            for _ in range(rng.choice([0, 0, 0, 1, 2, 4])):
                s += next(text)
    last = pics[-1][1]
    size = 1 if told[0] is None else 6
    return dict(s=s, pics=pics, spots=[last - size + j for j in range(size)], looks=[0], pix=pix, kind=['digit'] * size)
