"""exp297, first half: pong-track.pal (a kept estimate of ball and paddle) run by plain Python with the book's rounding. Standard library only, no model.
  python3 scripts/exp297_track.py lint      the pages as lines for wsp/lint.py (results/exp297/lint-<page>.json), rows, cells and saves a page
  python3 scripts/exp297_track.py replay    the written lines over exp296's three games (open loop, recorded readings), beside rows 1, 5s and 7s of exp296
The text is lowered to the model's lines: ADD/SUB/MUL -> add, flip, times; DIV x 4 -> quarter; ABS -> size; NEG -> flip; IF x cmp c GOTO L -> an add of the constant and jpos / jnot;
GOTO L -> `jnot 0 L` (a jump on a constant: as far as I know not practised); a guarded line -> a jump over it. `m` and `j` are the cells those lowered lines use.
Python's fixed rules, blind to the game: every page opens with the newest saved value of every saved cell; after `look <thing>` the reading of that thing is the six digits (or none);
TAKE 1 2 5 = tens, units, half pixels across, 3 4 6 = down (5 and 6, the third digit, are places `take` has not practised)."""
import json, math, sys
from pathlib import Path
SOURCE = Path('writeup/one-machine/programs/pong-track.pal')
OUT = Path('results/exp297')
MAGS = list(range(11))
while MAGS[-1] < 160:
    MAGS.append(max(MAGS[-1] + 1, round(MAGS[-1] * 1.2)))
NEAR = [min(MAGS, key=lambda m: (abs(m - x), m)) for x in range(2000)]
g = lambda x: NEAR[min(abs(x), 1999)] * (1 if x >= 0 else -1)                       # the book of 53 numbers, as exp296_filter and exp264_run
CMP = {'>': ('jpos', 0), '>=': ('jpos', 1), '<=': ('jnot', 0), '<': ('jnot', 1)}
INV = {'>': '<=', '>=': '<', '<=': '>', '<': '>='}
PLACE = {1: 0, 2: 1, 5: 2, 3: 3, 4: 4, 6: 5}
TOKENS = dict(add=13, times=13, flip=10, size=10, quarter=10, set=6, jpos=11, jnot=11, take=6, save=7, look=75)     # languages/arcade53.json; take as set, save as exp290's line, look with its picture


def num(x):
    try:
        return int(x)
    except (TypeError, ValueError):
        return None


def assemble(text):
    """-> [page]: name, rows [(op, args...)] with numbers as int and jump targets as row numbers, slot, labels {row: [names]}"""
    blocks, pages, cur = {}, [], None
    for l in text.splitlines():
        w = l.split('#')[0].split()
        if not w:
            continue
        if w[0] in ('BLOCK', 'PAGE'):
            cur = []
            (blocks.__setitem__(w[1], cur) if w[0] == 'BLOCK' else pages.append((w[1], cur)))
        elif w[0] == 'USE':
            cur += [[w[2] + x[1:] if x[0] == '.' else x for x in b] for b in blocks[w[1]]]
        else:
            cur.append(w)
    return [lower(name, lines) for name, lines in pages]


def lower(name, lines):
    out, n, slot = [], [0], [None]
    emit = lambda *r: out.append(list(r))

    def jump(x, cmp, c, L):
        op, sh = CMP[cmp]
        k = int(c) - sh
        if k:
            emit('add', 'j', x, -k)
            x = 'j'
        emit(op, x, L)

    def one(w):
        op, a = w[0], [x if num(x) is None else num(x) for x in w[1:]]
        if op in ('ADD', 'MUL'):
            x, y = a[1:]
            if num(x) is not None:
                x, y = y, x
            emit('add' if op == 'ADD' else 'times', a[0], x, y)
        elif op == 'SUB':
            d, x, y = a
            if num(y) is not None:
                emit('add', d, x, -y)
            else:
                emit('flip', 'm', y)
                emit('add', d, 'm', x) if num(x) is not None else emit('add', d, x, 'm')
        elif op == 'DIV':
            assert a[2] == 4
            emit('quarter', a[0], a[1])
        elif op in ('NEG', 'ABS', 'SET', 'LOOK', 'TAKE'):
            emit(dict(NEG='flip', ABS='size', SET='set', LOOK='look', TAKE='take')[op], *(a * 2 if op == 'NEG' else a))
        elif op == 'GOTO':
            emit('jnot', 0, a[0])
        elif op == 'SAVE':
            for c in a:
                emit('save', c)
        elif op == 'ACT':
            slot[0] = a[0]
        else:
            raise ValueError(f'{name}: {w}')

    for w in lines:
        if len(w) == 1 and w[0].endswith(':'):
            emit('label', w[0][:-1])
        elif w[0] == 'IF' and w[4] == 'GOTO':
            jump(w[1], w[2], w[3], w[5])
        elif w[0] == 'IF':
            n[0] += 1
            jump(w[1], INV[w[2]], w[3], f'_{n[0]}')
            one(w[4:])
            emit('label', f'_{n[0]}')
        else:
            one(w)
    rows, at, labels = [], {}, {}
    for r in out:
        if r[0] == 'label':
            assert r[1] not in at, (name, r[1])
            at[r[1]] = len(rows)
            labels.setdefault(len(rows), []).append(r[1])
        else:
            rows.append(r)
    rows.append(['end'])
    rows = [tuple([r[0], r[1], at[r[2]]] if r[0] in ('jpos', 'jnot') else r) for r in rows]
    return dict(name=name, rows=rows, slot=slot[0], labels=labels)


def run(page, cell, seen, saved):
    """one page. cell: the opening cells, changed in place. seen: thing -> six digits or None. saved: what its save lines wrote. -> rows run, tokens written"""
    rows, i, n, tok, now = page['rows'], 0, 0, 0, None
    get = lambda x: x if type(x) is int else cell.get(x)
    while True:
        r = rows[i]
        op = r[0]
        if op == 'end':
            return n, tok
        n += 1
        tok += TOKENS[op]
        i += 1
        if op == 'add' or op == 'times':
            a, b = get(r[2]), get(r[3])
            cell[r[1]] = None if a is None or b is None else g(a + b if op == 'add' else a * b)
        elif op == 'set':
            cell[r[1]] = get(r[2])
        elif op == 'jpos' or op == 'jnot':
            a = get(r[1])
            if (a is not None and a > 0) == (op == 'jpos'):
                i = r[2]
        elif op == 'flip':
            a = get(r[2])
            cell[r[1]] = None if a is None else -a
        elif op == 'size':
            a = get(r[2])
            cell[r[1]] = None if a is None else abs(a)
        elif op == 'quarter':
            a = get(r[2])
            cell[r[1]] = None if a is None else g((2 * abs(a) + 4) // 8 * (1 if a >= 0 else -1))
        elif op == 'look':
            now = seen[r[1]]
        elif op == 'take':
            cell[r[1]] = None if now is None or now[0] is None else now[PLACE[r[2]]]
        elif op == 'save':
            saved[r[1]] = cell.get(r[1])


class Machine:
    """the whole program, a decision at a time. spoil(cell, value) -> value: a slip in a save line (the writing arm)"""
    def __init__(self, text=None, spoil=None):
        self.pages, self.store, self.spoil = assemble(text or SOURCE.read_text()), {}, spoil
        self.rows = self.tokens = self.saves = 0

    def decide(self, seen):
        slot = None
        for p in self.pages:
            cell, saved = dict(self.store), {}
            n, tok = run(p, cell, seen, saved)
            self.rows, self.tokens, self.saves = self.rows + n, self.tokens + tok + 3 + 3 * len(self.store), self.saves + len(saved)
            if self.spoil:
                saved = {c: self.spoil(c, v) for c, v in saved.items()}
            self.store.update(saved)
            if p['slot']:
                slot, self.last = cell.get(p['slot']), cell         # last: the cells of the deciding page, for exp297_lost.py
        return slot


def lint():
    OUT.mkdir(parents=True, exist_ok=True)
    pages, files = assemble(SOURCE.read_text()), []
    kept = {r[1] for p in pages for r in p['rows'] if r[0] == 'save'}
    print('page'.ljust(16), 'lines  cells  opening cells read  save lines')
    for p in pages:
        prog, wrote, inputs = [], set(), []
        for i, r in enumerate(p['rows']):
            op, a = r[0], list(r[1:])
            reads = dict(add=a[1:], times=a[1:], set=a[1:], flip=a[1:], size=a[1:], quarter=a[1:], jpos=a[:1], jnot=a[:1], save=a[:1]).get(op, [])
            inputs += [x for x in reads if x in kept and x not in inputs]      # every saved cell the page reads stands in its opening
            if op not in ('jpos', 'jnot', 'look', 'save', 'end'):
                wrote.add(a[0])
            L = p['labels'].get(i, [])
            if op == 'look':                                      # lint knows the book's lines only: look and take as `set`, save as a `set` that reads its cell
                prog.append([L, 'set', 'seen', '0'])
            elif op == 'take':
                prog.append([L, 'set', a[0], 'seen'])
            elif op == 'save':
                prog.append([L, 'set', 'kept', a[0]])
            elif op in ('jpos', 'jnot'):
                prog.append([L, op, str(a[0]), f'R{a[1]}'])
            else:
                prog.append([L, op, *map(str, a)])
        for i, r in enumerate(prog):
            r[0] = [f'R{i}']
        cells = {x for r in prog for x in r[2:] if num(x) is None and not x.startswith('R')}
        f = OUT / f'lint-{p["name"]}.json'
        f.write_text(json.dumps(dict(prog=prog, cells=[[dict.fromkeys(inputs + ['slot'], 0), 0, 0]])))
        files.append(str(f))
        print(p['name'].ljust(16), f'{len(prog) - 1:5d} {len(cells):6d} {len(inputs):10d} {sum(r[0] == "save" for r in p["rows"]):15d}')
    print('all pages:', sum(len(p['rows']) - 1 for p in pages), 'lines;', len({r[1] for p in pages for r in p['rows'] if r[0] == 'save'}), 'saved cells in the store')
    print('python3 wsp/lint.py languages/arcade53.json ' + ' '.join(files))


# ---------- the written lines on exp296's recorded games
RANGE = {1: lambda k: 5., 2: lambda k: 4 + k, 3: lambda k: 4 + k, 4: lambda k: 4 + 2 * k, 5: lambda k: 4 + 3 * k}      # exp296 row 5s: the unsure range in pixels, k decisions on


class Lines:
    """exp296_filter.replay builds two of these a game (across, then down) and steps the one for down first. Both show one Machine, which runs all seven pages at that step
    on the recorded digits of ball and paddle; the button it is told was pressed is the recorded one (open loop)."""
    games, now = None, None

    def __init__(self, turn):
        import exp296_filter as F
        self.down = turn is F.wall
        if not self.down:
            Lines.now = dict(m=Machine(), log=next(Lines.games), t=0, pad=[0, 0, 0])
        self.s, self.hit, self.p, self.v, self.u = Lines.now, False, None, None, 0

    def reset(self):
        pass

    open = reset

    def spread(self, k):
        return RANGE[self.u](k) if self.u in RANGE else None

    def step(self, z):
        s = self.s
        if self.down:
            e, m = s['log'][s['t']], s['m']
            m.decide(dict(ball=e['ball'] if e['ball'] and e['ball'][0] is not None else None, pad=e['pad'] if e['pad'] and e['pad'][0] is not None else None))
            m.store['pb'] = (e['slot'] or 2) - 2
            s['t'] += 1
            if e['p'] is not None and m.store.get('pt') is not None:
                s['pad'][0] += 1
                s['pad'][1] += abs(2 * (10 * m.store['pt'] + m.store['pu']) + 1 - e['p'][1]) <= 2
                s['pad'][2] += e['zp'] is not None and abs(e['zp'][1] - e['p'][1]) <= 2
        c = s['m'].store
        t, u, q, v, w = (c.get(('y' if self.down else 'x') + k) for k in 'tuqvw')
        self.u = w = w or 7
        self.p = None if w >= 7 or t is None else (40 * t + 4 * u + q) / 2        # as exp296's rows in half pixels: the half pixel's lower edge
        self.v = None if self.p is None or (w >= 6 and not v) else v / 2


def replay():
    import exp296_filter as F
    d = json.load(open('results/exp289/whole.json'))
    rule, games = F.Rule(d['program']), [(r['seed'], F.read(r)) for r in d['runs']][1:]
    Lines.games = iter([L for _ in range(1) for _, L in games])
    ref = [m for m in F.methods('rules') if m[0][:2] in ('5s',) or m[0] == '7s half px, cut at 2 px, rules 1 to 4 (2 of 2, K 3), turns from readings, whole speeds']
    M = [m for m in F.methods('all') if m[0][:2] == '1 '] + ref + [('pong-track.pal, the written lines', Lines, {}, F.fine, True)]
    pads = []
    orig = Lines.__init__

    def init(self, turn):
        orig(self, turn)
        if not self.down:
            pads.append(self.s['pad'])
    Lines.__init__ = init
    S, _ = F.replay(games, M, rule)
    print('games', [gi for gi, _ in games], '(the three exp296 did not set its settings on)')
    print('| | speed down exact | within 1 px, 2 decisions after a wall | 2 after a paddle | crossing within 2 | within 4 | button | has a range, 1 to 50 to go | truth inside it (promise 99) |\n|---|' + '---:|' * 8)
    for name, *_ in M:
        sc = S[name]
        wr = [(a, r) for b in F.EARLY[:-1] for a, r in sc.cross[b]]
        ok = [(a, r) for a, r in wr if r is not None]
        print(f'| {name} | ' + ' | '.join(sc.pc(k).strip() for k in (('down', 'all', 'exact'), ('down', 'lag', 'wall', 2), ('down', 'lag', 'paddle', 2), ('paddle', 'all', 2), ('paddle', 'all', 4), ('button', 'pad as today')))
              + f' | {F.pc(len(ok), len(wr)).strip()} | {F.pc(sum(a <= r for a, r in ok), len(ok)).strip()} |')
    n, a, b = (sum(p[i] for p in pads) for i in range(3))
    m = Lines.now['m']
    dec = sum(len(L) for _, L in games)
    print(f'our paddle within 2 pixels of the truth: kept estimate {100 * a / n:.1f}%, the reading alone {100 * b / n:.1f}% of {n}')
    print(f'last game: rows a decision {m.rows / Lines.now["t"]:.1f}, tokens a decision {m.tokens / Lines.now["t"]:.0f} (opening cells counted at 3 each), save lines a decision {m.saves / Lines.now["t"]:.1f}; decisions in the three games {dec}')


if __name__ == '__main__':
    sys.path.insert(0, 'scripts')
    if 'lite' in sys.argv:                                        # lint lite: the cut-down program
        SOURCE, OUT = SOURCE.with_name('pong-track-lite.pal'), OUT / 'lite'
    dict(lint=lint, replay=replay)[sys.argv[1]]()
