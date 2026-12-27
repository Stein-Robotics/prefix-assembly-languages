"""exp264 step 2: the frozen model runs assembly lines, with the arithmetic book resident. Nothing is tuned per program.

Prefix: 12 drivers + 64 book tokens (from exp266 n53d) + ONE token a program line.
  line token  key = base + label      value = base + next label + jump target + op + destination + operand a + operand b
Page: input cells ` gap H`, ` start`, then one line each:
  add/times      lab a va b vb OP va vb = r dst r        flip/size/quarter  lab a va OP va = r dst r
  set            lab a va dst va                         jpos / jnot        lab a va above|under
The label opening the next line is the jump: the target if taken, the next line if not. A constant operand is its number symbol, written twice.
Drivers, book and parts are tuned jointly on RANDOM programs with random labels and cell names, plus book questions on every step.
Both games are held out. They are scored on 400 recorded decisions each (exp264_asm.py dump), teacher forced: a decision counts only if every token is right.

Round 2 (`say`), after run `a` stuck at 35-46% on both kinds of jump, a coin toss between the two right candidates: write the test, then jump.
Predictions, b (from a, 2,000 steps): jumps 98% or more, taken and not; test 99.5% or more; book add 97% or more; whole decisions Pong 40-70%, Freeway 30-65%.

Round 3 (`split`): in `c` the written test reached 100% while jumps stayed at 44%. Both names sat in ONE token's value, and attention cannot take half a
token. Now each outcome has its own token, addressed by label + yes / no, like a table entry. Predictions, d (from c, 2,000 steps): jumps 98% or more within
500 steps; book add 97% or more; whole decisions Pong 40-70%, Freeway 30-65%.

Round 4 (`ask`): `d` levelled off at 45 / 39% too, so separate tokens were not enough. Table lookups had failed the same way until the question was restated right
before `=` (exp260 `restate`). Predictions, e (from d, 2,000 steps): jumps 98% or more within 500 steps; book add 97% or more; whole Pong 40-70%, Freeway 30-65%.

Round 5 (`busy`): rounds 1-4 trained on clean pages from line one, with jumps 2% of the scored tokens. Now: notes, unread cells, another program's finished steps with the
same words, half the pages start in mid-program, both outcomes of every jump asked once per program and step, jumps weighted like arithmetic.
Predictions, f (from e): drill 98% or more by 500 steps, jumps in place within 2 points of the drill; whole Pong 40-70%, Freeway 30-65%.

Round 6 (`table`, after another look at exp141 and exp163): every jump that worked had its destinations written on the page before the choice, so choosing was copying. One slot a
line again. The line writes `yes <target> no <next>`, then the test; the name to go to is the one that followed the same word a moment earlier.
Predictions, g (from c, 2,000 steps, busy): targets written 97% or more, jumps 98% or more by 500 steps; whole Pong 40-70%, Freeway 30-65%.

Round 7 (`one even`): `g` jumps at 99.8-100% but writes above / under at chance (87-89% of all operation words). One jump only.
Predictions, h (from g, 3,000 steps): operation words 99.5% or more; whole decisions Pong 40-70%, Freeway 25-55%; book add 99% or more.

Round 8 (`far`): `h` gets 70 / 50% of whole decisions. Most wrong values are cells written once near the top and read 370 to 800 tokens later; training pages had 0.9 reads a page from over 400
back, Pong 2.7, Freeway 10.1 (`exp264_reach.py`).
Predictions, i (from h, 3,000 steps): whole decisions Pong 85-95%, Freeway 75-90%; worst naming above 60% in both; values 99.9% or more.

Round 9 (`mix`): `i` gets 90.5 / 74.8%, but 10-line programs fell from 92 to 45% because training kept only 45 to 90 lines. Left in Freeway: reads from about 800 back. Left in Pong: sums off by a step or two.
Predictions, j (from i, 3,000 steps): Pong 93-98%, Freeway 82-92%, 10-line programs above 85%.

Usage: exp264_run.py <tag> <steps> [split] [say] [ask] [busy] [table] [one] [even] [far] [mix] [heavy] [from=<tag>]      the same command continues; scoring takes its own GPU hold
       exp301 added [seed=<n>] to the recipe and [book=<folder/name>] [until=<step>]; without them nothing changes
Predictions, 3,000 steps: single tokens 99.5% or more; whole decisions Pong 50-80%, Freeway 40-75% (50 and 71 lines); book add stays 97% or more;
jumps right 99% or more both taken and not taken; line tokens removed: 0 whole decisions.
"""
import json, math, random, sys, time
from collections import Counter, defaultdict
from torch.utils.checkpoint import checkpoint
import exp266_book2 as B2
from exp266_book2 import Book2, Path, torch, F, WORDS
from exp261_prims import Prims, line

from pal_work import KEPT
KEEP, OUT = KEPT / 'exp264', Path('results/exp264')
AGAIN = 'again' in sys.argv       # exp272: the line's name is written once more just before the destination
SEED = next((int(a[5:]) for a in sys.argv if a.startswith('seed=')), 0)       # exp272: other training programs
BOOK = next((a[5:] for a in sys.argv if a.startswith('book=')), 'exp266/n53d')    # exp301: the resident book's file under work/kept, e.g. book=exp295/bd3 (exp295_book.py: n53d's practice, seeded)
UNTIL = next((int(a[6:]) for a in sys.argv if a.startswith('until=')), None)      # exp301: practice ends at this step and nothing is scored, as run `c` ended (963 of 2,000). <steps> still sets the rates
TRACK = 'track' in sys.argv       # exp270: a value written over 400 tokens back is its own kind, `far value`
PUSH = 'push' in sys.argv         # exp270: far values weigh 10
HOP = 'hop' in sys.argv           # exp270: a third of programs only copy opening values across long notes
FLAT = 'flat' in sys.argv         # exp269: every token weighs the same
MIX = 'mix' in sys.argv           # round 9: short programs come back (a third), longer notes, answers weigh 5 again
FAR = 'far' in sys.argv           # round 8: reads reach back at least as far as in the games; values and next lines weigh 3
ONE = 'one' in sys.argv           # round 7: a single jump, `above`. `jnot` is the same line with the two names swapped
EVEN = 'even' in sys.argv         # facts weigh 2 and get one page, now that the book is right
TABLE = 'table' in sys.argv       # December's form (exp141, exp163): both names go on the page first, `lab a va yes stone no river above va = yes` stone ...
BUSY = 'busy' in sys.argv         # round 5: training pages as the design guide says (clutter, other programs' steps, starts in mid-program), jump drills
ASK = 'ask' in sys.argv           # round 4: the whole question stands right before the answer: `lab a va above va = yes lab yes = target`
SPLIT = 'split' in sys.argv       # round 3: a jump line gets two more tokens, key = label + yes or label + no, value = the name to go to
HEAVY = 'heavy' in sys.argv       # more weight and practice for arithmetic, after run `a` lost 11 points of the book's add
SAY = 'say' in sys.argv           # round 2: a jump line writes its test first, `lab a va above va = yes`; yes always means jump
OPS = 'add times flip size quarter set jpos jnot'.split()
TWOS, ONES, JUMPS = ('add', 'times'), ('flip', 'size', 'quarter'), ('jpos', 'jnot')
NC, NL, NN, START = 48, 96, 53, 96            # cells, labels, numbers; label 96 is `start`, next label 96 is `end`
K = Prims(line(10, 1.2))
NUM = [-x for x in K.mags[:0:-1]] + K.mags
AT = {x: i for i, x in enumerate(NUM)}
CALC = dict(add=lambda a, b: K.g(a + b), times=lambda a, b: K.g(a * b), flip=lambda a: -a, size=abs, set=lambda a: a,
            quarter=lambda a: K.g((2 * abs(a) + 4) // 8 * (1 if a >= 0 else -1)))


def size_of(rng, top):
    if MIX and rng.random() < .35:
        return rng.randint(3, 45)
    return rng.randint(max(3, top // (2 if FAR else 4)), top)


def draw(rng, top):
    if not HOP or rng.random() > .35:
        return random_program(rng, size_of(rng, top))
    cells = rng.sample(range(NC), NC)
    inputs, rest, n = cells[:14], cells[14:], rng.randint(12, 36)
    return dict(rows=[('set', rng.choice(rest), ('c', rng.choice(inputs)), None, None) for _ in range(n)], labels=rng.sample(range(NL), n), inputs=inputs, hop=True)


def random_program(rng, size):
    """lines (op, dst, a, b, target): operands are ('c', cell) or ('n', number). target is a line index; size itself means end."""
    cells = rng.sample(range(NC), NC)
    inputs = [cells.pop() for _ in range(rng.randint(2, 14))]
    known, rows, busy, last, scratch = list(inputs), [], 0, None, cells.pop()
    const = lambda: ('n', rng.choice([x for x in NUM if x and abs(x) <= 10] if rng.random() < .7 else NUM))
    for i in range(size):
        op = rng.choices(OPS, (42, 6, 9, 7, 4, 10, 11, 11))[0]
        if op in JUMPS and i > size - 2:
            op = 'add'
        cell = lambda: ('c', rng.choice(inputs) if FAR and rng.random() < .4 else last if last is not None and rng.random() < .45 else rng.choice(known))
        a = b = dst = target = None
        a = cell()
        if op in JUMPS:
            a = ('c', last) if last is not None and rng.random() < .6 else a
            target = min(size, i + 2 + rng.choice([0, 0, 0, 1, 1, 2, 3]))
            busy = max(busy, target)
        else:
            if op == 'set' and rng.random() < .75:
                a = ('n', rng.choice([0, 1])) if rng.random() < .3 else const()
            if op in TWOS:
                b = const() if rng.random() < .5 else cell()
            r = rng.random()
            if i < busy or not cells or r < .35:        # a line that may be skipped never makes a new cell
                dst = rng.choice(known)
            elif r < .65:
                dst = scratch
            else:
                dst = cells.pop()
            if dst not in known:
                known.append(dst)
            last = dst
        rows.append((op, dst, a, b, target))
    return dict(rows=rows, labels=rng.sample(range(NL), size), inputs=inputs)


def real_program(game, rng):
    d = json.loads((OUT / f'cells-{game}.json').read_text())
    at, pool, name = {l: i for i, r in enumerate(d['prog']) for l in r[0]}, rng.sample(range(NC), NC), {}

    def arg(x):
        try:
            return 'n', K.g(int(x))
        except ValueError:
            return 'c', name.setdefault(x, pool[len(name)])
    rows = []
    for _, op, *a in d['prog'][:-1]:
        if op in JUMPS:
            rows.append((op, None, arg(a[0]), None, at[a[1]]))
        else:
            rows.append((op, arg(a[0])[1], arg(a[1]), arg(a[2]) if len(a) > 2 else None, None))
    p = dict(rows=rows, labels=rng.sample(range(NL), len(rows)))
    cases = [{name[x]: v for x, v in c.items() if x in name and x != 'slot'} for c, *_ in d['cells']]
    return dict(p, inputs=list(cases[0]), slot=name['slot']), cases


class Machine(Book2):
    def __init__(self, tag):
        super().__init__('n53d')
        v = self.v
        ck = torch.load(KEEP.parent / f'{BOOK}.pt', weights_only=True, map_location='cuda')      # by default exp266/n53d.pt, which is self.path here
        used = set(self.sym) | set(self.op.values())
        one = lambda s: v.enc(s)[0] if len(v.enc(s)) == 1 else 1 / 0
        self.word, self.go, self.stop = [one(' ' + w) for w in WORDS[:NC]], one(' start'), one(' end')
        self.sign = dict(jpos=one(' above'), jnot=one(' under'))
        self.yes = [one(' no'), one(' yes')]
        used |= {*self.word, self.go, self.stop, *self.sign.values()}
        self.lab = []
        for i in range(300, 40000):
            s = v.tok.decode([i])
            if s[:1] == ' ' and s[1:].isalpha() and s.isascii() and s[1:].islower() and 5 <= len(s) <= 9 and i not in used and v.enc(s) == [i]:
                self.lab.append(i)
            if len(self.lab) == NL:
                break
        self.lab.append(self.go)
        assert len(set(self.lab)) == NL + 1
        self.at, n = {}, 1
        for k, size in dict(key=NL + 1, next=NL + 1, jump=NL + 2, op=len(OPS) + 1, dst=NC + 1, a=NC + NN + 1, b=NC + NN + 1, **(dict(when=2, wbase=1) if SPLIT else {})).items():
            self.at[k], n = n, n + size
        nd = 12
        self.head = torch.nn.Parameter(torch.cat([torch.zeros_like(self.start[:, :, :nd]), ck['p']], 2))
        self.hstart = torch.cat([self.start[:, :, :nd], self.start], 2)
        self.lstart = self.start[:, :, 12:13]
        self.p = torch.nn.Parameter(torch.randn(2, self.start.shape[1], n, self.start.shape[3], device='cuda', generator=torch.Generator('cuda').manual_seed(264 + SEED)) * .05)
        start = next((a[6:] for a in sys.argv if a.startswith('start=')), None)
        if start:                                              # exp267: value parts begin as their own word, or as another part's word (same sizes, wrong pairing). Keys stay random
            g = torch.Generator().manual_seed(267)
            for kind, own in self.own_words().items():
                x = self.native([t for _, t in own])[1]
                x = (x - x.mean(1, keepdim=True)) / self.scale[1]
                x = .35 * x / x.pow(2).mean((0, 2), keepdim=True).sqrt()   # .35: the size trained parts end up at
                if start == 'shuffled':
                    x = x[:, (torch.arange(len(own)) + int(torch.randint(1, len(own), (1,), generator=g))) % len(own)]
                else:
                    assert start == 'word', start
                self.p.data[1][:, [self.at[kind] + i for i, _ in own]] = x
        KEEP.mkdir(exist_ok=True)
        self.path = KEEP / f'{tag}.pt'

    def tokens(self, prog):
        at, lab = self.at, prog['labels']
        name = lambda i: lab[i] if i < len(lab) else NL            # NL = the end
        arg = lambda k, x: at[k] + (NC + NN if x is None else x[1] if x[0] == 'c' else NC + AT[x[1]])
        out = [([0, at['key'] + START] + [-1] * 5, [0, at['next'] + name(0), at['jump'] + NL + 1, at['op'] + len(OPS), at['dst'] + NC, arg('a', None), arg('b', None)])]
        for i, (op, dst, a, b, t) in enumerate(prog['rows']):
            if SPLIT and op in JUMPS:
                out.append(([0, at['key'] + lab[i]] + [-1] * 5, [0, -1, at['jump'] + NL + 1, at['op'] + OPS.index(op), at['dst'] + NC, arg('a', a), arg('b', b)]))
                for yes, to in ((0, i + 1), (1, t)):
                    out.append(([at['wbase'], at['key'] + lab[i], at['when'] + yes] + [-1] * 4, [at['wbase'], at['next'] + name(to)] + [-1] * 5))
                continue
            if ONE and op in JUMPS:                             # yes-name in `jump`, no-name in `next`
                yes, no = (t, i + 1) if op == 'jpos' else (i + 1, t)
                out.append(([0, at['key'] + lab[i]] + [-1] * 5,
                            [0, at['next'] + name(no), at['jump'] + name(yes), at['op'] + OPS.index('jpos'), at['dst'] + NC, arg('a', a), arg('b', b)]))
                continue
            out.append(([0, at['key'] + lab[i]] + [-1] * 5,
                        [0, at['next'] + name(i + 1), at['jump'] + (NL + 1 if t is None else name(t)), at['op'] + OPS.index(op), at['dst'] + (NC if dst is None else dst),
                         arg('a', a), arg('b', b)]))
        return out

    def own_words(self):
        """kind of value part -> [(number within the kind, the word it stands for)]"""
        op = [(i, self.sign[o] if o in self.sign else self.op[o]) for i, o in enumerate(OPS) if o in self.sign or o in self.op]
        cells, nums = list(enumerate(self.word)), [(NC + i, t) for i, t in enumerate(self.sym)]
        return dict(next=list(enumerate(self.lab)), jump=list(enumerate(self.lab)), op=op, dst=cells, a=cells + nums, b=cells + nums)

    @torch.no_grad()
    def native(self, toks):
        """The frozen model's own keys (before rotation) and values for words, averaged over three short contexts -> [2, layers, words, width]"""
        d, got, out = self.v.dec, {}, 0
        hooks = [getattr(L.self_attn, n + '_proj').register_forward_hook(lambda _, a, y, i=i, s=s: got.__setitem__((s, i), y[:, -1].float()))
                 for i, L in enumerate(d.layers) for s, n in enumerate('kv')]
        for text in ('The next word is', 'Then it says', 'note'):
            ids = torch.tensor([[self.v.bos] + self.v.enc(text) + [t] for t in toks], device='cuda')
            d.run(d.emb(ids), torch.arange(ids.shape[1], device='cuda')[None].expand(len(toks), -1), None, torch.ones_like(ids, dtype=torch.bool))
            out = out + torch.stack([torch.stack([got[s, i] for i in range(len(d.layers))]) for s in (0, 1)]) / 3
        for h in hooks:
            h.remove()
        return out

    def prefix(self, programs, rng=random):
        toks = [self.tokens(p) if p else [] for p in programs]
        size, p = max(map(len, toks)), torch.cat([self.p, torch.zeros_like(self.p[:, :, :1])], 2)
        h = (self.hstart + self.scale * self.head)[:, None].expand(-1, len(toks), -1, -1, -1)
        have = torch.tensor([[1] * (h.shape[3] + len(t)) + [0] * (size - len(t)) for t in toks], dtype=torch.bool, device='cuda')
        if not size:
            return h, have
        out = []
        for t in toks:
            t = rng.sample(t, len(t)) + [([-1] * 7, [-1] * 7)] * (size - len(t))
            i = torch.tensor(t, device='cuda')
            out.append(torch.stack([p[s][:, i[:, s]].sum(2) for s in (0, 1)]))
        return torch.cat([h, self.lstart[:, None] + self.scale[:, None] * torch.stack(out, 1)], 3), have

    def page_run(self, rng, prog, values=None, busy=False):
        """The page of one decision -> (ids, first written position, kinds, cells at the end)"""
        s, w, sy = [self.v.bos], self.word, self.sym
        if values is None:
            small = rng.random() < .6
            values = {c: rng.choice([x for x in NUM if abs(x) <= 12] if small or rng.random() < .3 else NUM) for c in prog['inputs']}
        cell, lab, rows = dict(values), prog['labels'], prog['rows']
        i, upto, clutter = 0, None, []
        if busy:
            if rng.random() < (.25 if FAR else .5) and len(rows) > 12:           # start in mid-program: run silently to a line, write every cell, do up to 14 lines
                for _ in range(rng.randint(1, len(rows) - 4)):
                    op, dst, a, b, t = rows[i]
                    u = [cell[x[1]] if x[0] == 'c' else x[1] for x in (a, b) if x is not None]
                    if op in JUMPS:
                        i = t if (u[0] > 0) == (op == 'jpos') else i + 1
                    else:
                        cell[dst] = CALC[op](*u)
                        i += 1
                    if i >= len(rows) - 1:
                        break
                i, upto = min(i, len(rows) - 1), 14
                for x in {x[1] for row in rows[i:] for x in row[2:4] if x is not None and x[0] == 'c'} - set(cell):
                    cell[x] = rng.choice(NUM)
            if rng.random() < .6:                              # notes in other words
                for _ in range(rng.randint(1, 12)):
                    clutter += self.v.enc(rng.choice(['SET', 'note', 'seen', 'GET']) + f' {rng.choice(["gap", "pad", "lane", "speed"])} = {rng.randint(-99, 220)}\n')
            if rng.random() < .5:                              # finished steps of ANOTHER program with the same words
                q = random_program(rng, rng.randint(3, 10))
                clutter += self.page_run(rng, q)[0][1:-1]
            for c in rng.sample(range(NC), rng.randint(0, 8)): # cells nobody reads
                if c not in cell:
                    clutter += [w[c], sy[rng.randrange(NN)], self.nl]
            s += clutter
        for c in rng.sample(list(cell), len(cell)):
            s += [w[c], sy[AT[cell[c]]], self.nl]
        if busy and FAR and (rng.random() < .7 or 'hop' in prog):                 # notes AFTER the cells push the first writes further back
            for _ in range(rng.randint(60 if 'hop' in prog else 20, 130 if MIX else 90)):
                s += self.v.enc(rng.choice(['SET', 'note', 'seen', 'GET']) + f' {rng.choice(["gap", "pad", "lane", "speed"])} = {rng.randint(-99, 220)}\n')
        s += [self.go, self.nl]
        first, kind, came, done = len(s), [], 'next line', 0
        wrote = {s[q]: q for q in range(1, first - 2) if s[q] in w} if TRACK else {}
        if i:
            came = None                                        # the first line of a mid-program page is given
        while i < len(rows):
            if upto is not None and done == upto:
                return s, first, kind, cell
            done += 1
            op, dst, a, b, t = rows[i]
            read = lambda x: (w[x[1]], cell[x[1]]) if x[0] == 'c' else (sy[AT[x[1]]], x[1])
            s.append(self.lab[lab[i]])
            kind.append(came)
            u, came = [], 'next line'
            for x in (a, b):
                if x is not None:
                    tok, val = read(x)
                    s += [tok, sy[AT[val]]]
                    kind += ['operand', 'far value' if TRACK and x[0] == 'c' and len(s) - wrote.get(tok, len(s)) > 400 else 'value']
                    u.append(val)
            if op in JUMPS:
                go = (u[0] > 0) == (op == 'jpos')
                if TABLE:
                    nm = lambda j: self.lab[lab[j]] if j < len(rows) else self.stop
                    if ONE:
                        yes, no = (t, i + 1) if op == 'jpos' else (i + 1, t)
                        s += [self.yes[1], nm(yes), self.yes[0], nm(no), self.sign['jpos'], sy[AT[u[0]]], self.eq, self.yes[u[0] > 0]]
                    else:
                        s += [self.yes[1], nm(t), self.yes[0], nm(i + 1), self.sign[op], sy[AT[u[0]]], self.eq, self.yes[go]]
                    kind += ['form', 'target', 'form', 'target', 'op', 'value again', 'form', 'test']
                    i, came = (t, 'jump taken') if go else (i + 1, 'jump not taken')
                    continue
                if SAY:
                    s += [self.sign[op], sy[AT[u[0]]], self.eq, self.yes[go]]
                    kind += ['op', 'value again', 'form', 'test']
                    if ASK:
                        to = t if go else i + 1
                        s += [self.lab[lab[i]], self.yes[go], self.eq, self.lab[lab[to]] if to < len(rows) else self.stop]
                        kind += ['label again', 'value again', 'form', 'jump taken' if go else 'jump not taken']
                    s.append(self.nl)
                    kind.append('form')
                else:
                    s += [self.sign[op], self.nl]
                    kind += ['op', 'form']
                i, came = (t, 'jump taken') if go else (i + 1, 'jump not taken')
                came = 'next line' if ASK else came
                continue
            y = CALC[op](*u)
            if op != 'set':
                s += [self.op[op]] + [sy[AT[x]] for x in u] + [self.eq, sy[AT[y]]]
                kind += ['op'] + ['value again'] * len(u) + ['form', 'answer']
            if AGAIN:
                s.append(self.lab[lab[i]])
                kind.append('label again')
            s += [w[dst], sy[AT[y]], self.nl]
            kind += ['destination', 'value again', 'form']
            wrote[w[dst]] = len(s) - 3
            cell[dst] = y
            i += 1
        return s + [self.stop], first, kind + [came if came != 'next line' else 'stop'], cell

    def page_jumps(self, rng, prog):
        """Both outcomes of every jump of this program, asked once each in random order: `lab yes = target`"""
        s, kind, lab, n = [self.v.bos], [], prog['labels'], len(prog['rows'])
        ask = [(i, yes, t if yes else i + 1) for i, (op, *_, t) in enumerate(prog['rows']) if op in JUMPS for yes in (0, 1)]
        for i, yes, to in rng.sample(ask, len(ask)):
            s += [self.lab[lab[i]], self.yes[yes], self.eq, self.lab[lab[to]] if to < n else self.stop, self.nl]
            kind += [None, None, None, 'drill', None]
        return s, 1, kind

    def page_book(self, rng, facts):
        s, kind = [self.v.bos], []
        for o, a, y in facts:
            s += [self.op[o]] + [self.sym[x] for x in a] + [self.eq, self.sym[y], self.nl]
            kind += [None] * (len(a) + 2) + ['book'] + [None]
        return s, 1, kind

    def forward(self, programs, pages):
        """pages[b]: list of pages of program b, packed in one row with a block mask"""
        d, B = self.v.dec, len(programs)
        T = max(sum(len(p[0]) for p in row) for row in pages)
        ids, pos, owner = (torch.full((B, T), x, dtype=torch.long) for x in (self.v.pad, 0, -1))
        spots, want, tags = [], [], []
        for b, row in enumerate(pages):
            o = 0
            for j, (s, first, kind, *_) in enumerate(row):
                n = len(s)
                ids[b, o:o + n], pos[b, o:o + n], owner[b, o:o + n] = torch.tensor(s), torch.arange(n), j
                assert n - first == len(kind)
                for i, k in enumerate(kind):
                    if k:
                        spots.append((b, o + first - 1 + i))
                        want.append(s[first + i])
                        tags.append((b, j, k))
                o += n
        ids, pos, owner = ids.cuda(), pos.cuda(), owner.cuda()
        pre, have = self.prefix(programs)
        pre, P, n = pre.to(d.emb.weight.dtype), pre.shape[3], d.H // d.KH
        see = (owner[:, :, None] == owner[:, None]) & torch.ones(T, T, dtype=torch.bool, device='cuda').tril()
        see = torch.cat([have[:, None].expand(-1, T, -1), see], 2).repeat(1, n, 1)[:, None]
        def block(x, i, L):
            a, h = L.self_attn, L.input_layernorm(x)
            q = d.rot(a.q_proj(h).view(B, T, d.H, d.hd).transpose(1, 2), pos).reshape(B, d.KH, n * T, d.hd)
            k = d.rot(a.k_proj(h).view(B, T, d.KH, d.hd).transpose(1, 2), pos)
            w = a.v_proj(h).view(B, T, d.KH, d.hd).transpose(1, 2)
            pk, pw = (pre[s, :, i].view(B, P, d.KH, d.hd).transpose(1, 2) for s in (0, 1))
            o = F.scaled_dot_product_attention(q, torch.cat([pk, k], 2), torch.cat([pw, w], 2), attn_mask=see)
            x = x + a.o_proj(o.reshape(B, d.H, T, d.hd).transpose(1, 2).reshape(B, T, -1))
            return x + L.mlp(L.post_attention_layernorm(x))
        x = d.emb(ids)
        for i, L in enumerate(d.layers):       # layers are recomputed in the backward pass: a third of the memory
            x = checkpoint(block, x, i, L, use_reentrant=False) if torch.is_grad_enabled() else block(x, i, L)
        s = torch.tensor(spots, device='cuda')
        return F.linear(d.norm(x[s[:, 0], s[:, 1]]), d.head.weight).float(), torch.tensor(want, device='cuda'), tags


@torch.no_grad()
def score(m, cases):
    """cases: [(program loaded, pages)] -> % of whole decisions right, % for each kind of token, and the wrong tokens"""
    kinds, whole, wrong = defaultdict(list), {}, []
    for i, (p, pages) in enumerate(cases):
        g, w, tags = m.forward([p], [pages])
        seen = Counter()
        for x, y, (_, j, k) in zip(g.argmax(-1).tolist(), w.tolist(), tags):
            kinds[k].append(x == y)
            whole[i, j] = whole.get((i, j), 0) + (x != y)
            if x != y:
                ids, at0 = pages[j][0], pages[j][1] + seen[j]    # where on the page, what stood before it, and where the wrong answer could have come from
                assert ids[at0] == y, 'position and token disagree'
                before, why = ids[at0 - 1], ''
                if k == 'value':
                    past = [ids[q + 1] for q in range(at0 - 1) if ids[q] == before]
                    last = {ids[q]: ids[q + 1] for q in range(at0 - 1) if ids[q] in m.word}
                    why = 'constant' if before in m.sym else 'older value' if x in past else 'another cell' if x in last.values() else 'neither'
                    why += f', written {len(past)} times' if before not in m.sym else ''
                wrong.append([i, j, k, m.v.tok.decode([y]), m.v.tok.decode([x]), at0, m.v.tok.decode([before]), why, m.v.tok.decode(ids[max(0, at0 - 6):at0])])
            seen[j] += 1
    pc = lambda x: round(100 * sum(x) / max(1, len(x)), 2)
    every = [o for x in kinds.values() for o in x]
    return dict(whole=pc([v == 0 for v in whole.values()]), decisions=len(whole), tokens=pc(every), n_tokens=len(every), **{k: pc(x) for k, x in kinds.items()}), wrong


def evaluate(m, tag, small=False):
    rng, res, bad = random.Random(26400), {}, {}
    chunk = lambda x, n: [x[i:i + n] for i in range(0, len(x), n)]
    for size in (10, 30, 60, 90):
        res[f'random, {size} lines'], _ = score(m, [(p, [m.page_run(rng, p) for _ in range(4)]) for p in (random_program(rng, size) for _ in range(4 if small else 15))])
    for game in ('pong', 'freeway'):
        cases, gone = [], []
        for r in range(2 if small else 8):                 # eight random namings of the program, 50 decisions each
            p, cells = real_program(game, rng)
            for c in chunk(cells[r::8], 4)[:2 if small else None]:
                cases.append((p, [m.page_run(rng, p, x) for x in c]))
        res[game], bad[game] = score(m, cases)
        res[game + ', line tokens removed'], _ = score(m, [(None, g) for _, g in cases[:8]])
    facts = random.Random(26600).sample(m.facts, 600 if small else len(m.facts))
    p = random_program(rng, 60)
    pages = [m.page_book(rng, c) for c in chunk(facts, 40)]
    for o in B2.TWO + B2.ONE:
        res['book ' + o] = dict(n=0, right=0)
    with torch.no_grad():
        for c, row in zip(chunk(facts, 480), chunk(pages, 12)):
            g, w, _ = m.forward([p], [row])
            for (o, *_), ok in zip(c, (g.argmax(-1) == w).tolist()):
                res['book ' + o]['n'] += 1
                res['book ' + o]['right'] += ok
    for k, v in res.items():
        print(k, json.dumps(v))
    for g, x in bad.items():
        print(g, 'wrong tokens', len(x), x[:12])
    OUT.mkdir(exist_ok=True)
    (OUT / f'{tag}.json').write_text(json.dumps(dict(res=res, wrong=bad), indent=1))


def main():
    tag, steps, t0 = sys.argv[1], int(sys.argv[2]), time.time()
    m, i, log = Machine(tag), 0, []
    warm = next((a[5:] for a in sys.argv if a.startswith('from=')), None)
    opt = torch.optim.Adam([dict(params=[m.p], lr=.01, top=.006 if warm else .01), dict(params=[m.head], lr=.003, top=.003)])
    if m.path.exists():
        ck = torch.load(m.path, weights_only=True, map_location='cuda')
        m.p.data.copy_(ck['p'])
        m.head.data.copy_(ck['head'])
        opt.load_state_dict(ck['opt'])
        i = ck['i']
    elif warm:
        ck = torch.load(KEEP / f'{warm}.pt', weights_only=True, map_location='cuda')
        m.p.data[:, :, :ck['p'].shape[2]] = ck['p']          # split adds parts at the end
        m.head.data.copy_(ck['head'])
    low = [f for f in m.facts if abs(NUM[f[2]]) <= 10]
    end = steps if UNTIL is None else min(steps, UNTIL)
    while i < end and time.time() - t0 < 400:
        rng = random.Random(264000000 + i + 1000000 * SEED)
        for q in opt.param_groups:
            q['lr'] = q['top'] * min(1, (i + 1) / 50) * (.05 + .95 * (1 + math.cos(math.pi * i / steps)) / 2)
        top = 90 if warm else int(5 * 18 ** min(1, i / (.4 * steps)))
        opt.zero_grad()
        ok, tags, loss = [], [], 0.
        for _ in range(2):                                     # two half batches
            progs, rows = [], []
            for _ in range(2):
                p, room, row = draw(rng, top), 2400, []
                row.append(m.page_book(rng, rng.sample(rng.sample(m.facts, 25) + rng.sample(low, 25), 50)))
                if HEAVY and not EVEN:                         # and three times as many book questions
                    row += [m.page_book(rng, rng.sample(m.facts, 50)) for _ in range(2)]
                    room -= 550
                if BUSY and not TABLE and any(x[0] in JUMPS for x in p['rows']):
                    row.append(m.page_jumps(rng, p))
                    room -= len(row[-1][0])
                runs = 0
                while len(row) < 14:
                    g = m.page_run(rng, p, busy=BUSY)
                    room -= len(g[0])
                    if room < 0 and runs:
                        break
                    row.append(g)
                    runs += 1
                progs.append(p)
                rows.append(row)
            g, w, t = m.forward(progs, rows)
            if HEAVY:                                          # facts and tests count five times
                k = torch.tensor([10. if PUSH and x[2] == 'far value' else 1. if FLAT else 5. if MIX and x[2] == 'answer' else (2. if EVEN else 5.) if x[2] in ('book', 'answer', 'test') or BUSY and x[2][:4] in ('jump', 'dril', 'targ') else 3. if FAR and x[2] in ('value', 'far value', 'next line') else 1. for x in t], device='cuda')
                part = (F.cross_entropy(g, w, reduction='none') * k).sum() / k.sum() / 2
            else:
                part = F.cross_entropy(g, w) / 2
            part.backward()
            loss += part.item()
            ok += (g.argmax(-1) == w).tolist()
            tags += t
            del g, w, part
        torch.nn.utils.clip_grad_norm_([m.p, m.head], 1.)
        opt.step()
        c = defaultdict(lambda: [0, 0])
        for o, (_, _, k) in zip(ok, tags):
            c[k][0] += o
            c[k][1] += 1
        log.append((loss, c))
        i += 1
        if i % 50 == 0 or i == steps:
            a = log[-50:]
            tot = lambda k: round(sum(c[k][0] for _, c in a) / max(1, sum(c[k][1] for _, c in a)), 3)
            print(i, 'lines to', top, 'loss', round(sum(x for x, _ in a) / len(a), 4), {k: tot(k) for k in ('next line', 'jump taken', 'jump not taken', 'test', 'target', 'drill', 'operand', 'value', *(['far value'] if TRACK else []), 'answer', 'destination', 'book')},
                  'seconds', round(time.time() - t0), flush=True)
    torch.save(dict(p=m.p.data, head=m.head.data, opt=opt.state_dict(), i=i), m.path)
    print('trained', i, 'of', steps, 'peak', torch.cuda.max_memory_allocated())
    if UNTIL is not None and i >= end:
        print('ended at step', i, 'as asked (until=); not scored')
        print('DONE')
        return
    if i < steps or time.time() - t0 > 250:
        print('RESUME')
        return
    evaluate(m, tag, steps < 100)
    print('scored in', round(time.time() - t0), 's, peak', torch.cuda.max_memory_allocated())
    print('DONE')


if __name__ == '__main__':
    main()
