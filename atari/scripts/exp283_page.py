"""exp283: pages on which program lines look at a picture. Programs, scenes, pages, a second reading of finished pages that checks every label, and the reach of reads. No training here.
A look line is one more kind of program line (one slot, a sum of parts like the others):
    label look <thing> down 5 3 cell 5 cell 3        absent: label look <thing> down none none cell none cell none
<thing> is a word from the cell words, standing at the top of the page before that description's 64 image tokens. 5 3 = tens and units of a step, 80 steps across the picture.
`none` spreads: any sum with it is `none`, and `above none = no`. Tens can be 0, so the test for absence adds 1 first: `add t cell 1`, then an ordinary jump on t.
New parts: the operation, two directions, 48 second cells. Everything else is exp264's page form and its `mix` settings (exp284_joint sets the flags)."""
import inspect, random
import numpy as np
import exp284_joint as J
from exp284_joint import E, R
S = E.S
NEW = 1 + 2 + R.NC                                                 # look, across, down, second cell
TOP = 96                                                           # labels, so also the longest program
_src = inspect.getsource(S.scene)
assert _src.count('return img, bag, ok.reshape(-1)') == 1
_space = dict(vars(S))
exec(_src.replace('return img, bag, ok.reshape(-1)', 'return img, things, have, bag, ok.reshape(-1)'), _space)      # the same scenes, with the list of things


def bagged(want):
    b = np.zeros(len(S.PARTS), np.float32)
    b[list(want)] = 1
    return b


def shots(arg):
    """One made-up picture, three descriptions that fit one thing each, and one that fits nothing -> picture, [(parts, x, y in 0..1 or -1)] * 4"""
    seed, group = arg
    for t in range(300):
        img, things, have, *_ = _space['scene']((seed + t * 10 ** 13, group, False))
        r, out = np.random.default_rng(seed + t * 10 ** 13 + 7), []
        H, W = img.shape[:2]
        for k in r.permutation(len(things)):
            for _ in range(10):
                want = {p for p in have[k] if r.random() < .55} or {sorted(have[k])[int(r.integers(4))]}
                if sum(want <= z for z in have) == 1:
                    _, _, x, y, w, h, _, _ = things[k]
                    out.append((bagged(want), (x + w / 2) / W, (y + h / 2) / H))
                    break
            if len(out) == 3:
                break
        if len(out) < 3:
            continue
        for _ in range(100):                                       # one part away from something that is there, as in exp275
            near = set(have[int(r.integers(len(have)))])
            g = (S.C, S.S, S.Z, S.G)[int(r.integers(4))]
            near = {p for p in near if S.PARTS[p] not in g} | {S.AT[g[int(r.integers(len(g)))]]}
            near = {p for p in near if r.random() < .75}
            if near and not any(near <= z for z in have) and not any((c, s) in S.HELD for c in range(10) for s in range(6) if {S.AT[S.C[c]], S.AT[S.S[s]]} <= near):
                return img, out + [(bagged(near), -1., -1.)]
    raise RuntimeError('no such scene')


def ahead(pool, jobs, n=80):
    from collections import deque
    from itertools import islice
    jobs, wait = iter(jobs), deque()
    while True:
        while len(wait) < n // 8 and (part := list(islice(jobs, 8))):
            wait.append(pool.map_async(shots, part))
        if not wait:
            return
        yield from wait.popleft().get()


def digits(q):
    return [None, None] if q < 0 else [int(x) for x in E.spell(np.float64(q))[:2]]


def place(d):
    return (d[0] * 10 + d[1] + .5) / 80


def words(m):
    """Adds the new words and parts to exp264's machine. -> number of old parts"""
    one = lambda s: m.v.enc(s)[0] if len(m.v.enc(s)) == 1 else 1 / 0
    m.look, m.way, m.none = one(' look'), [one(' across'), one(' down')], one(' none')
    old = {*m.lab, *m.word, *m.sym, *m.op.values(), *m.sign.values(), *m.yes, m.go, m.stop, m.eq, m.nl}
    new = [m.look, *m.way, m.none]
    assert len(set(new)) == 4 and not old & set(new), 'a new word is already in use'
    n0, tokens = m.p.shape[2], m.tokens

    def more(prog):
        out = tokens(dict(prog, rows=[('set', r[1], r[2], None, None) if r[0] == 'look' else r for r in prog['rows']]))
        for i, (op, dst, a, b, second) in enumerate(prog['rows']):
            if op == 'look':
                k, val = out[i + 1]
                out[i + 1] = k, [0, val[1], n0 + 3 + second, n0, val[4], val[5], n0 + 1 + b]
        return out
    m.tokens = more
    return n0


def program(rng, top=90, size=None, looks=None):
    """exp264's random program over 45 cells, with one to six look lines whose cells it reads. row: ('look', first cell, ('c', thing), way, second cell)"""
    k = looks or rng.randint(1, 6)
    tests = [rng.random() < .3 for _ in range(k)]
    size, many = min(size or R.size_of(rng, top), TOP - k - 3 * sum(tests)), min(k, rng.randint(1, 3))
    R.NC = 45
    try:
        for _ in range(200):
            p = R.random_program(rng, size)
            if len(p['inputs']) >= min(2 * k, 8):
                break
    finally:
        R.NC = 48
    assert len(p['inputs']) >= 2
    name = rng.sample(range(48), 48)
    c = lambda x: ('c', name[x[1]]) if x is not None and x[0] == 'c' else x
    old = [(op, None if dst is None else name[dst], c(a), c(b), t) for op, dst, a, b, t in p['rows']]
    inputs, things = [name[x] for x in p['inputs']], name[45:45 + many]
    seen, pairs = things + [rng.choice(things) for _ in range(k - many)], []
    rng.shuffle(seen)
    pool = []
    for _ in range(k):
        if len(pool) < 2:
            pool = rng.sample(inputs, len(inputs))
        pairs.append((pool.pop(), pool.pop()))
    ways = [rng.randrange(2) for _ in range(k)]
    lines = [('look', a, ('c', x), w, b) for x, w, (a, b) in zip(seen, ways, pairs)]
    hit = {x for q in pairs for x in q}
    free = [x for x in name[:45] if x not in hit]
    # add 1, jump if that is not above 0, and a line that may always be skipped
    pair = lambda l: [('add', (s := rng.choice(free)), ('c', l[1]), ('n', 1), 'mine'), ('jnot', None, ('c', s), None, 'soon'), ('set', s, ('n', rng.choice([0, 1])), None, 'mine')]
    before = {}
    front = rng.random() < .5
    if front:                                                      # as in Pong: look first, then work
        before[0] = lines + [r for l, t in zip(lines, tests) if t for r in pair(l)]
        inputs = [x for x in inputs if x not in hit]
    else:
        for l, t in zip(lines, tests):
            before.setdefault(rng.randrange(size), []).extend([l] + (pair(l) if t else []))
    rows, at = [], {}
    for j, r in enumerate(old):
        at[j] = len(rows)
        rows += before.get(j, []) + [r]
    at[size] = len(rows)
    sure, out = {name[x] for x in p['inputs']}, []                # cells that have a value here whatever was skipped
    for i, (op, dst, a, b, t) in enumerate(rows):
        if t == 'soon':
            most, t = i + 2 + rng.choice([0, 0, 0, 1, 1, 2, 3]), i + 2
            while t < min(most, len(rows)) and (rows[t][1] is None or rows[t][1] in sure):
                t += 1
        elif op in R.JUMPS:
            t = at[t]
        elif op != 'look':
            if t != 'mine':
                sure.add(dst)
            t = None
        out.append((op, dst, a, b, t))
    rows = out
    return dict(rows=rows, labels=rng.sample(range(R.NL), len(rows)), inputs=inputs, things=things, front=front)


def pong_look(rng):
    """pong-look.pal with its FIND and DIGIT lines as three look lines, under random names. Never practised."""
    from exp264_asm import assemble
    from pathlib import Path
    prog, _ = assemble(Path('writeup/one-machine/programs/pong-look.pal').read_text())
    n, pool, name = 3, rng.sample(range(48), 48), {}
    at = {l: i + n for i, r in enumerate(prog) for l in r[0]}

    def arg(x):
        try:
            return 'n', R.K.g(int(x))
        except ValueError:
            return 'c', name.setdefault(x, pool[len(name)])
    c = lambda x: arg(x)[1]
    rows = [('look', c('py1'), arg('pad'), 1, c('py2')), ('look', c('bx1'), arg('ball'), 0, c('bx2')), ('look', c('by1'), arg('ball'), 1, c('by2'))]
    for _, op, *a in prog[:-1]:
        rows.append((op, None, arg(a[0]), None, at[a[1]]) if op in R.JUMPS else (op, c(a[0]), arg(a[1]), arg(a[2]) if len(a) > 2 else None, None))
    return dict(rows=rows, labels=rng.sample(range(R.NL), len(rows)), inputs=[c(x) for x in ('was1', 'was2', 'pwas1', 'pwas2')], things=[c('ball'), c('pad')], slot=c('slot'), front=True)


def page(m, rng, prog, shot, values=None, busy=False, reads=None):
    """shot: thing -> ([tens, units] across, [tens, units] down), None for `none`. reads: row -> digits the model gave; the page stops where one is missing, with one token to be asked.
    -> dict(s, first, kind, cell, rows, uses, order, ask). rows: program row of every written token; uses: does that line read something that came from a picture; order: things as their pictures stand"""
    w, sy, v = m.word, m.sym, m.v
    rows, lab = prog['rows'], prog['labels']
    num = lambda x: m.none if x is None else sy[R.AT[x]]
    calc = lambda op, u: None if None in u else R.CALC[op](*u)
    above = lambda x: x is not None and x > 0
    if values is None:
        small = rng.random() < .6
        values = {c: rng.choice([x for x in R.NUM if abs(x) <= 12] if small or rng.random() < .3 else R.NUM) for c in prog['inputs']}
    cell, i, upto, clutter = dict(values), 0, None, []
    taint = set()
    note = lambda: v.enc(rng.choice(['SET', 'note', 'seen', 'GET']) + f' {rng.choice(["gap", "pad", "lane", "speed"])} = {rng.randint(-99, 220)}\n')
    if busy:
        if rng.random() < .25 and len(rows) > 12:                  # start in mid-program, as in exp264
            for _ in range(rng.randint(1, len(rows) - 4)):
                op, dst, a, b, t = rows[i]
                if op == 'look':
                    cell[dst], cell[t] = shot[a[1]][b]
                    taint |= {dst, t}
                    i += 1
                else:
                    u = [cell[x[1]] if x[0] == 'c' else x[1] for x in (a, b) if x is not None]
                    if op in R.JUMPS:
                        i = t if above(u[0]) == (op == 'jpos') else i + 1
                    else:
                        cell[dst] = calc(op, u)
                        i += 1
                if i >= len(rows) - 1:
                    break
            i, upto = min(i, len(rows) - 1), 14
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
    s, order = [v.bos] + clutter, []
    for c in rng.sample(list(cell) + prog['things'], len(cell) + len(prog['things'])):
        if c in prog['things']:
            s += [w[c]] + v.block + [m.nl]
            order.append(c)
        else:
            s += [w[c], num(cell[c]), m.nl]
    if busy and rng.random() < .7:
        for _ in range(rng.randint(20, 130)):
            s += note()
    s += [m.go, m.nl]
    out = dict(s=s, first=len(s), kind=[], cell=cell, rows=[], uses=[], order=order, ask=None)

    def put(toks, kinds, row, use):
        s.extend(toks); out['kind'].extend(kinds)
        out['rows'].extend([row] * len(toks)); out['uses'].extend([use] * len(toks))
    came, done = None if i else 'next line', 0
    while i < len(rows):
        if upto is not None and done == upto:
            return out
        done += 1
        op, dst, a, b, t = rows[i]
        name = m.lab[lab[i]]
        if op == 'look':
            put([name, m.look, w[a[1]], m.way[b]], [came, 'op', 'operand', 'operand'], i, False)
            d = shot[a[1]][b] if reads is None else reads.get(i, [])
            if len(d) < 2:
                put([num(x) for x in d] + [m.nl], [None] * len(d) + ['ask'], i, False)
                out['ask'] = i
                return out
            put([num(d[0]), num(d[1])], ['digit', 'digit' if d[0] is not None else 'form'], i, False)
            put([w[dst], num(d[0]), w[t], num(d[1]), m.nl], ['destination', 'value again', 'destination', 'value again', 'form'], i, False)
            cell[dst], cell[t] = d
            taint |= {dst, t}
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
    return out


def check(m, prog, g, places):
    """Reads a finished page back, from its tokens and the program only, and works everything out again. places: thing -> (x, y) in 0..1 or -1. -> number of labels checked"""
    s, q, n = g['s'], g['first'], 0
    word, num, line = {t: c for c, t in enumerate(m.word)}, {t: x for x, t in zip(R.NUM, m.sym)} | {m.none: None}, {m.lab[l]: i for i, l in enumerate(prog['labels'])}
    last, things = {}, []
    for k in range(1, q - 2):
        if s[k] in word and s[k + 1] in num and s[k + 2] == m.nl:
            last[word[s[k]]] = num[s[k + 1]]
        if s[k] in word and s[k + 1] == m.v.FAKE and s[k + 2] == m.v.GLOB:
            assert s[k + 3:k + 67] == [m.v.IMG] * 64 and s[k + 67] == m.v.FAKE
            things.append(word[s[k]])
    assert things == g['order'] and sorted(things) == sorted(prog['things']) and s.count(m.v.IMG) == 64 * len(things)

    def eat(want):
        nonlocal q, n
        assert s[q] == want, (q, m.v.tok.decode(s[max(0, q - 12):q]), 'has', m.v.tok.decode([s[q]]), 'should be', m.v.tok.decode([want]))
        q += 1; n += 1
    say = {x: t for t, x in num.items()}
    lab = lambda j: m.lab[prog['labels'][j]] if j < len(line) else m.stop
    here = line[s[q]] if g['kind'][0] is None else 0
    while q < len(s):
        eat(lab(here))
        if here == len(line):
            break
        op, dst, a, b, t = prog['rows'][here]
        if op == 'look':
            z = places[a[1]][b]
            d = (None, None) if z < 0 else divmod(int(z * 80), 10)
            for x in (m.look, m.word[a[1]], m.way[b], say[d[0]], say[d[1]], m.word[dst], say[d[0]], m.word[t], say[d[1]], m.nl):
                eat(x)
            last[dst], last[t] = d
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
    assert q == len(s) and len(g['kind']) == len(s) - g['first'] == len(g['rows']) == len(g['uses'])
    return n


def reach(m, pages):
    """as exp264_reach.py, image tokens counted; and how far each look stands from the end of its picture"""
    cells, looks = [], []
    word = set(m.word)
    for g in pages:
        s, last, pic = g['s'], {}, {}
        for q in range(1, len(s) - 1):
            k = g['kind'][q - g['first']] if q >= g['first'] else None
            if s[q] in word:
                if s[q + 1] == m.v.FAKE:
                    pic[s[q]] = q + 67
                elif k == 'operand' and s[q - 1] == m.look:
                    looks.append(q - pic[s[q]])
                elif k == 'operand' and s[q] in last:
                    cells.append(q - last[s[q]])
                elif k in (None, 'destination'):
                    last[s[q]] = q
    n, ln = len(pages), sorted(len(g['s']) for g in pages)
    looks.sort()
    return dict(pages=n, length_median=ln[n // 2], length_90=ln[int(n * .9)], length_max=ln[-1], cell_reads=len(cells), **{f'cells_over_{d}_a_page': round(sum(x > d for x in cells) / n, 2) for d in (200, 400, 600, 800)},
                farthest_cell=max(cells), looks_a_page=round(len(looks) / n, 2), look_reach_median=looks[len(looks) // 2], look_reach_max=looks[-1], looks_over_400=round(sum(x > 400 for x in looks) / len(looks), 3))
