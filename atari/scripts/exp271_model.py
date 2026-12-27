"""exp271: the frozen model writes whole decisions from the small book and the program's line slots; Python only proposes.
A proposed page is checked in one pass: every written token must be the model's own first choice. At the first token where the model wants something else, its token is put in
and the page is proposed again from there, following what the model wrote. So the result is what the model would have written alone, token by token.
Choose a naming on recorded decisions (development):  exp271_model.py pick <checkpoint> <namings> <decisions each>"""
import sys
MINE = sys.argv[1:]
sys.argv = ['x', 'live', '1', 'table', 'say', 'heavy', 'busy', 'one', 'even']
import json, random, time
import torch
import exp264_run as R
ROOT = R.OUT.parent / 'exp271'


class Broken(Exception):
    pass


class Writer:
    def __init__(self, checkpoint):
        self.m = m = R.Machine('live')
        ck = torch.load(R.KEEP / f'{checkpoint}.pt', weights_only=True, map_location='cuda')
        m.p.data.copy_(ck['p'])
        m.head.data.copy_(ck['head'])
        self.cell_of, self.num_of, self.lab_of = ({t: i for i, t in enumerate(x)} for x in (m.word, m.sym, m.lab))
        self.op_of = {t: o for o, t in m.op.items()}
        self.shuffled = m.prefix
        self.passes = self.pages = 0
        self.kept = None                    # a dict here keeps every settled page

    def load(self, p):
        """One program, its slots in one fixed order, so that equal inputs always give the same page and the same answer."""
        self.p, self.line, self.memo = p, {self.m.lab[l]: i for i, l in enumerate(p['labels'])}, {}
        with torch.no_grad():
            pre, have = self.shuffled([p], random.Random(271))
        self.m.prefix = lambda programs, rng=None: (pre.expand(-1, len(programs), -1, -1, -1), have.expand(len(programs), -1))

    def follow(self, cell):
        """Proposes the next token, is told the token that really stands there, and goes on from that. cell changes in place."""
        m, rows, n = self.m, self.p['rows'], len(self.p['rows'])
        name = lambda j: m.lab[self.p['labels'][j]] if j < n else m.stop
        t = yield name(0)
        while t != m.stop:
            if t not in self.line:
                raise Broken('unknown line')
            i = self.line[t]
            op, dst, a, b, to = rows[i]
            u = []
            for x in (a, b):
                if x is None:
                    continue
                w = yield (m.word[x[1]] if x[0] == 'c' else m.sym[R.AT[x[1]]])
                if w in self.cell_of:
                    if self.cell_of[w] not in cell:
                        raise Broken('empty cell')
                    v = cell[self.cell_of[w]]
                elif w in self.num_of:
                    v = R.NUM[self.num_of[w]]
                else:
                    raise Broken('operand')
                v = yield m.sym[R.AT[v]]
                if v not in self.num_of:
                    raise Broken('value')
                u.append(v)
            if op in R.JUMPS:
                yes, no = (to, i + 1) if op == 'jpos' else (i + 1, to)
                there = {}
                w = yield m.yes[1]
                there[w] = yield name(yes)
                w = yield m.yes[0]
                there[w] = yield name(no)
                if (yield m.sign['jpos']) != m.sign['jpos']:
                    raise Broken('test')
                v = yield u[0]
                if (yield m.eq) != m.eq or v not in self.num_of:
                    raise Broken('test')
                said = yield m.yes[R.NUM[self.num_of[v]] > 0]
                if said not in there:
                    raise Broken('yes or no')
                t = yield there[said]
                continue
            if op != 'set':
                got = yield m.op[op]
                if got not in self.op_of or (self.op_of[got] in R.TWOS) != (op in R.TWOS):
                    raise Broken('operation')
                v = []
                for x in u:
                    v.append((yield x))
                if (yield m.eq) != m.eq or any(x not in self.num_of for x in v):
                    raise Broken('sum')
                y = yield m.sym[R.AT[R.CALC[self.op_of[got]](*(R.NUM[self.num_of[x]] for x in v))]]
            else:
                y = u[0]
            d = yield m.word[dst]
            y = yield y
            if d not in self.cell_of or y not in self.num_of or (yield m.nl) != m.nl:
                raise Broken('store')
            cell[self.cell_of[d]] = R.NUM[self.num_of[y]]
            t = yield name(i + 1)

    def propose(self, values, fixed):
        """-> page, first written position, slot the page ends with (None: it cannot be followed). fixed: place in the writing -> the model's own token there"""
        m, cell = self.m, dict(values)
        s = [m.v.bos]
        for c in random.Random(0).sample(sorted(cell), len(cell)):
            s += [m.word[c], m.sym[R.AT[cell[c]]], m.nl]
        s += [m.go, m.nl]
        first, f = len(s), self.follow(cell)
        try:
            t = next(f)
            while len(s) - first < 1400:
                t = fixed.get(len(s) - first, t)
                s.append(t)
                t = f.send(t)
            return s, first, None
        except StopIteration:
            return s, first, cell.get(self.p['slot'])
        except Broken:
            return s, first, None

    @torch.no_grad()
    def decide(self, asked, batch=16):
        """asked: list of {cell number: value}. -> [(slot or None, tokens where the model differed from the right page)]"""
        keys = [tuple(sorted(x.items())) for x in asked]
        todo = [k for k in dict.fromkeys(keys) if k not in self.memo]
        self.pages += len(todo)
        fixed, left, rounds = {k: {} for k in todo}, list(todo), 0
        while left:
            again, rounds = [], rounds + 1
            for c in range(0, len(left), batch):
                some = left[c:c + batch]
                pages = [self.propose(dict(k), fixed[k]) for k in some]
                g, w, tags = self.m.forward([self.p] * len(some), [[(s, first, ['x'] * (len(s) - first), None)] for s, first, _ in pages])
                self.passes += len(some)
                g, at = g.argmax(-1).tolist(), 0
                for k, (s, first, slot) in zip(some, pages):
                    n = len(s) - first
                    bad = next((q for q in range(n) if g[at + q] != s[first + q]), None)
                    if bad is None:
                        self.memo[k] = slot, len(fixed[k])
                        if self.kept is not None:
                            self.kept[k] = s, first
                    elif len(fixed[k]) >= 40 or rounds > 60:
                        self.memo[k] = None, 40
                    else:
                        fixed[k] = {q: t for q, t in fixed[k].items() if q < bad} | {bad: g[at + bad]}
                        again.append(k)
                    at += n
            left = again
        return [self.memo[k] for k in keys]


def pick(checkpoint, namings, each):
    w, t0 = Writer(checkpoint), time.time()
    ROOT.mkdir(parents=True, exist_ok=True)
    for game in ('pong', 'freeway'):
        rng, tried = random.Random(2710), []
        truth = json.loads((R.OUT / f'cells-{game}.json').read_text())['cells']
        for n in range(namings):
            p, cells = R.real_program(game, rng)
            some = random.Random(1).sample(range(len(cells)), each)
            w.load(p)
            got = w.decide([cells[i] for i in some])
            if n == 0:                                          # the proposed page must be the training page, token for token
                s, first, slot = w.propose(cells[some[0]], {})
                s2, first2, _, cell = w.m.page_run(random.Random(0), p, cells[some[0]])
                assert (s[first:], slot) == (s2[first2:], cell[p['slot']]), 'proposal and training page differ'
            tried.append((sum(e == 0 for _, e in got), sum(s == truth[i][1] for (s, _), i in zip(got, some)), n, p))
        tried.sort(key=lambda x: (-x[0], x[2]))
        print(game, 'whole decisions right by naming, best first', [round(100 * a / each) for a, *_ in tried][:12], 'mean', round(100 * sum(a for a, *_ in tried) / each / namings, 1),
              '| right move', round(100 * sum(b for _, b, *_ in tried) / each / namings, 2), 'seconds', round(time.time() - t0), flush=True)
        final = []
        for _, _, n, p in tried[:4]:
            w.load(p)
            got = w.decide(cells_of(game, p))
            final.append((sum(e == 0 for _, e in got), sum(s == t[1] for (s, _), t in zip(got, truth)), n, p, len(got)))
        final.sort(key=lambda x: (-x[1], -x[0], x[2]))
        a, b, n, p, k = final[0]
        (ROOT / f'naming-{game}.json').write_text(json.dumps(dict(checkpoint=checkpoint, naming=n, program=p, names=names_of(game, p), whole=a / k, move=b / k)))
        print(game, 'best four on all recorded decisions: whole', [round(100 * x[0] / x[4], 1) for x in final], 'move', [round(100 * x[1] / x[4], 2) for x in final], 'kept naming', n, 'seconds', round(time.time() - t0), flush=True)
    print('pages', w.pages, 'passes', w.passes, 'peak', torch.cuda.max_memory_allocated())
    print('DONE')


def names_of(game, p):
    """variable of the source program -> cell number"""
    out = {}
    for (_, op, *a), (o, dst, x, y, _) in zip(json.loads((R.OUT / f'cells-{game}.json').read_text())['prog'][:-1], p['rows']):
        for name, z in zip(a, [x] if o in R.JUMPS else [('c', dst), x, y]):
            if z is not None and z[0] == 'c':
                assert out.setdefault(name, z[1]) == z[1]
    return out


def cells_of(game, p):
    at = names_of(game, p)
    return [{at[x]: v for x, v in c.items() if x in at and x != 'slot'} for c, *_ in json.loads((R.OUT / f'cells-{game}.json').read_text())['cells']]


def fix(p):
    """rows as tuples again after JSON"""
    p['rows'] = [[r[0], *(tuple(x) if isinstance(x, list) else x for x in r[1:])] for r in p['rows']]
    return p


@torch.no_grad()
def look(game, run):
    """Every slip of a live run: the first token of the right page that the model would not write, with its line in source names, and how sure the model is."""
    from collections import Counter
    keep = json.loads((ROOT / f'naming-{game}.json').read_text())
    w, p, names = Writer(keep['checkpoint']), fix(keep['program']), keep['names']
    w.load(p)
    m, src = w.m, json.loads((R.OUT / f'cells-{game}.json').read_text())['prog']
    var = {m.word[c]: x for x, c in names.items()} | {m.lab[l]: f'<line {i + 1}: {" ".join(src[i][1:])}>' for i, l in enumerate(p['labels'])}
    say = lambda t: var.get(t) or (str(R.NUM[w.num_of[t]]) if t in w.num_of else m.v.tok.decode([t]).strip() or 'newline')
    seen, count = set(), Counter()
    for r in json.loads((ROOT / f'{run}.json').read_text())['runs']:
        for turn, n, slot, right, told in r['slips']:
            s, first, _ = w.propose({names[x]: v for x, v in told.items()}, {})
            if tuple(s) in seen:
                continue
            seen.add(tuple(s))
            g = m.forward([p], [[(s, first, ['x'] * (len(s) - first), None)]])[0]
            q = next((q for q in range(len(s) - first) if g[q].argmax() != s[first + q]), None)
            if q is None:
                count['right this time (near tie)'] += 1
                continue
            z = g[q].float().log_softmax(-1)
            got = int(z.argmax())
            what = f'{" ".join(say(t) for t in s[max(first, first + q - 5):first + q])} -> {say(got)}, not {say(s[first + q])}'
            count[what] += 1
            print(r['seed'], turn, 'move', 'same' if slot == right else 'CHANGED', 'token', q, 'of', len(s) - first, what, 'sure by', round(float(z[got] - z[s[first + q]]), 1))
    print('distinct pages', len(seen))
    for k, v in count.most_common():
        print(v, k)
    print('DONE')


if __name__ == '__main__':
    if MINE[0] == 'look':
        look(*MINE[1:])
    else:
        assert MINE[0] == 'pick'
        pick(MINE[1], int(MINE[2]), int(MINE[3]))
