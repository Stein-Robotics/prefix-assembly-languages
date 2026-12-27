"""exp289: pong-short.pal as lines of the model, and whole pages written by the model itself, looks included.
Guard (NEED a b c d ELSE WAIT), in the form practised in exp288 (add 1, then an ordinary jump):
    set slot 2 | add there by1 py1 | add there there was1 | add there there pwas1 | add there there 1 | jnot there end        `none` in any of them makes `there` none, which is not above 0
Writer: Python proposes a page, one pass gives the model's own word at every place; at the first difference the model's word stands and the page is proposed again from there, following what the model wrote.
So the result is what the model would have written alone (exp271). Words before that place are never asked again.
Fixed rules of Python: after `look <thing>` it inserts the picture and `Place:`; the answer is six digits, the first may be `none`. LIMIT: Python chooses among these eleven words, the best word of the whole vocabulary is noted."""
import random
from pathlib import Path
import exp288_page as H
from exp288_page import P, Q, G, E, R, S, J, KEEP, load, np, torch, F, D
SOURCE, WAIT = Path('writeup/one-machine/programs/pong-short.pal'), 2
SEEN = H.SEEN
BAGS = {k: G.bagged({S.AT[x] for x in s.split()}) for k, s in dict(ball='white tiny', pad='green tall').items()}


def program(rng):
    """pong-short.pal under random names, constants second in sums -> as exp288_page.pong_look, with old: {cell at the top: cell of the page before it is copied from}"""
    from exp264_asm import assemble
    text = [l.split('#')[0].split() for l in SOURCE.read_text().splitlines()]
    top = [l for l in text if l and l[0] in ('LOOK', 'TAKE')]
    need, = [l[1:-2] for l in text if l and l[0] == 'NEED']
    head = ''.join(f'DIGIT {l[1]} ball.x 2\n' for l in top if l[0] == 'TAKE')
    prog, _ = assemble('VIEW 0 34 160 194\nFIND ball BRIGHT_SMALL\n' + head + ''.join(f'OLD {l[2]} {l[1]}\n' for l in text if l and l[0] == 'SAVE') + '\n'.join(' '.join(l) for l in text if l and l[0] not in ('LOOK', 'TAKE', 'NEED', 'SAVE')))
    pool, name = rng.sample(range(48), 48), {}

    def arg(x):
        try:
            return 'n', R.K.g(int(x))
        except ValueError:
            return 'c', name.setdefault(x, pool[len(name)])
    c = lambda x: arg(x)[1]
    rows = [('look', None, arg(l[1]), None, None) if l[0] == 'LOOK' else ('take', c(l[1]), arg(l[2]), None, None) for l in top]
    rows += [('set', c('slot'), ('n', WAIT), None, None), ('add', c('there'), arg(need[0]), arg(need[1]), None)]
    rows += [('add', c('there'), arg('there'), arg(x), None) for x in need[2:] + ['1']] + [('jnot', None, arg('there'), None, 'end')]
    n = len(rows)
    at = {l: i + n for i, r in enumerate(prog) for l in r[0]}
    for _, op, *a in prog[:-1]:
        rows.append((op, None, arg(a[0]), None, at[a[1]]) if op in R.JUMPS else (op, c(a[0]), arg(a[1]), arg(a[2]) if len(a) > 2 else None, None))
    rows = [(op, d, b, a, t) if op in R.TWOS and a[0] == 'n' and b[0] == 'c' else (op, d, a, b, t) for op, d, a, b, t in rows]
    rows = [(op, d, a, b, len(rows) if t == 'end' else t) for op, d, a, b, t in rows]
    old = {c(l[1]): c(l[2]) for l in text if l and l[0] == 'OLD'} | {c(l[2]): c(l[1]) for l in text if l and l[0] == 'SAVE'}
    rows += [('save', c(l[2]), arg(l[1]), None, None) for l in text if l and l[0] == 'SAVE']      # exp290: jumps to the end go to the first of them
    return dict(rows=rows, labels=rng.sample(range(R.NL), len(rows)), inputs=list(old), things=[c('ball'), c('pad')], slot=c('slot'), old=old, names=name, guard=len(top))


def right(p, cells, digits):
    """The program run by Python. digits: thing -> six digits or SEEN. -> slot, cells at the end, rows run"""
    cell, i, now, path = dict(cells), 0, None, []
    while i < len(p['rows']):
        op, dst, a, b, t = p['rows'][i]
        path.append(i)
        if op == 'look':
            now = digits[a[1]]
        elif op == 'take':
            cell[dst] = now[H.PLACES[a[1] - 1]]
        elif op == 'save':
            pass
        else:
            u = [cell[x[1]] if x[0] == 'c' else x[1] for x in (a, b) if x is not None]
            if op in R.JUMPS:
                if (u[0] is not None and u[0] > 0) == (op == 'jpos'):
                    i = t
                    continue
            else:
                cell[dst] = None if None in u else R.CALC[op](*u)
        i += 1
    return cell[p['slot']], cell, path


class Broken(Exception):
    pass


class Writer:
    def __init__(self, q, rule=('apart', 'own'), drop=True):
        self.q, self.m, self.rule, self.drop = q, q.m, rule, drop
        m = q.m
        self.cell_of, self.num_of = ({t: i for i, t in enumerate(x)} for x in (m.word, m.sym))
        self.op_of = {t: o for o, t in m.op.items()}
        self.value = {t: R.NUM[i] for t, i in self.num_of.items()} | {m.none: None}
        self.all = q.together
        self.passes = 0

    @torch.no_grad()
    def load(self, p):
        self.p, self.line = p, {self.m.lab[l]: i for i, l in enumerate(p['labels'])}
        pre, have = self.all([p], random.Random(289))
        self.q.together = lambda programs, rng=None: (pre.expand(-1, len(programs), -1, -1, -1), have.expand(len(programs), -1))

    def num(self, x):
        return self.m.none if x is None else self.m.sym[R.AT[x]]

    def opening(self, cells):
        s = [self.m.v.bos]
        for c in list(cells) if any(r[0] == 'save' for r in self.p['rows']) else random.Random(0).sample(sorted(cells), len(cells)):      # saved cells stand in the order written
            s += [self.m.word[c], self.num(cells[c]), self.m.nl]
        return s + [self.m.go, self.m.nl]

    def follow(self, cell, reads, saved=None):
        """Proposes the next word, is told the word that really stands there, and goes on from that. ('picture', thing) and ('digit', number) are for `propose`. cell changes in place; reads: row -> digits the model gave"""
        m, p, V = self.m, self.p, self.value
        rows, n = p['rows'], len(p['rows'])
        name, now = lambda j: m.lab[p['labels'][j]] if j < n else m.stop, None
        self.here = 0
        t = yield name(0)
        while t != m.stop:
            if t not in self.line:
                raise Broken('unknown line')
            self.here = i = self.line[t]
            op, dst, a, b, to = rows[i]
            if op == 'look':
                if (yield m.look) != m.look:
                    raise Broken('no look')
                th = self.cell_of.get((yield m.word[a[1]]))
                if th not in p['things']:
                    raise Broken('thing without a description')
                yield 'picture', th
                now = []
                while len(now) < 6:
                    now.append(self.q.say.index((yield 'digit', len(now))))
                    if now[-1] == 10:
                        now = SEEN
                        break
                reads[i] = list(now)
                if (yield m.nl) != m.nl:
                    raise Broken('end of a look line')
                t = yield name(i + 1)
                continue
            if op == 'take':
                if (yield m.take) != m.take:
                    raise Broken('no take')
                k = V.get((yield self.num(a[1])))
                if now is None or k not in (1, 2, 3, 4):
                    raise Broken('place of a digit')
                y = yield self.num(now[H.PLACES[k - 1]])
                d = yield m.word[dst]
                y = yield y
                if d not in self.cell_of or y not in V or (yield m.nl) != m.nl:
                    raise Broken('store')
                cell[self.cell_of[d]] = V[y]
                t = yield name(i + 1)
                continue
            if op == 'save':
                if (yield m.save) != m.save:
                    raise Broken('no save')
                w = self.cell_of.get((yield m.word[a[1]]))
                if w is None:
                    raise Broken('save of nothing')
                v = yield self.num(cell.get(w))
                d = yield m.word[dst]
                v = yield v
                if d not in self.cell_of or v not in V or (yield m.nl) != m.nl:
                    raise Broken('store')
                saved[self.cell_of[d]] = V[v]
                t = yield name(i + 1)
                continue
            u = []
            for x in (a, b):
                if x is None:
                    continue
                w = yield (m.word[x[1]] if x[0] == 'c' else m.sym[R.AT[x[1]]])
                if w in self.cell_of:
                    if self.cell_of[w] not in cell and saved is None:
                        raise Broken('empty cell')
                    v = cell.get(self.cell_of[w])                  # exp290: a cell nobody saved is not on the page; the model writes what it likes there
                elif w in V:
                    v = V[w]
                else:
                    raise Broken('operand')
                v = yield self.num(v)
                if v not in V:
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
                if (yield m.eq) != m.eq or v not in V:
                    raise Broken('test')
                said = yield m.yes[V[v] is not None and V[v] > 0]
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
                if (yield m.eq) != m.eq or any(x not in V for x in v):
                    raise Broken('sum')
                v = [V[x] for x in v]
                y = yield self.num(None if None in v else R.CALC[self.op_of[got]](*v))
            else:
                y = u[0]
            d = yield m.word[dst]
            y = yield y
            if d not in self.cell_of or y not in V or (yield m.nl) != m.nl:
                raise Broken('store')
            cell[self.cell_of[d]] = V[y]
            t = yield name(i + 1)

    def propose(self, job, fixed, upto, most=1500):
        """fixed: place on the page -> the word settled there. The page stops after answer number `upto`. -> dict(s, first, pics, asked: places the model writes, digit: {place: which digit}, rows, end: None while unfinished, else ('done' or why it is broken))"""
        cell, reads, s = dict(job['cells']), {}, self.opening(job['cells'])
        g = dict(s=s, first=len(s), pics=[], pix=[], asked=[], digit={}, rows=[], want=[], cell=cell, reads=reads, end=None, saved={})
        f = self.follow(cell, reads, g['saved'] if any(r[0] == 'save' for r in self.p['rows']) else None)
        try:
            x = next(f)
            while len(s) < most:
                if type(x) is tuple and x[0] == 'picture':
                    g['pics'].append((len(s), None)); g['pix'].append(job['pix'][x[1]])
                    s += self.q.v.block + self.q.place
                    x = next(f)
                    continue
                at = len(s)
                if type(x) is tuple:
                    g['digit'][at] = x[1]
                    guess = job['guess'].get(self.here, SEEN)[x[1]]
                    x = self.q.say[(10 if x[1] == 0 else 0) if guess is None else guess]
                    g['pics'][-1] = g['pics'][-1][0], at
                elif at - 1 in g['digit'] and len(g['pics']) == upto:
                    return g                                       # this answer first; the rest once it is settled
                s.append(fixed.get(at, x))
                g['asked'].append(at); g['rows'].append(self.here); g['want'].append(x)
                x = f.send(s[at])
            g['end'] = 'too long'
        except StopIteration:
            g['end'] = 'done'
        except Broken as e:
            g['end'] = str(e)
        return g

    @torch.no_grad()
    def write(self, jobs, feats, room=12000, most=48):
        """jobs: dict(cells, pix: thing -> index in feats, guess: row of a look -> digits, only to save passes)
        -> dict(slot or None, cells, reads, slips: [row, wanted, written] where the model left the right page, lost: [(which digit, the word of the whole vocabulary that was ahead)], end, s, first)"""
        out, left, say = [None] * len(jobs), list(range(len(jobs))), lambda t: self.q.v.tok.decode([t])
        st = [dict(fixed={}, sure=0, upto=1, slips=[], lost=[]) for _ in jobs]
        while left:
            made = {i: self.propose(jobs[i], st[i]['fixed'], st[i]['upto']) for i in left}
            left.sort(key=lambda i: len(made[i]['s']))
            again, c = [], 0
            while c < len(left):
                some = left[c:c + most]
                while len(some) > 1 and len(some) * len(made[some[-1]]['s']) > room:
                    some.pop()
                c += len(some)
                self.passes += 1
                ask = {i: [x for x in made[i]['asked'] if x >= st[i]['sure']] for i in some}
                for i in some:
                    made[i]['spots'] = [x - 1 for x in ask[i]]
                pix = [x for i in some for x in made[i]['pix']]
                tops = H.tops(self.q, H.hidden(self.q, [self.p] * len(some), [[made[i]] for i in some], feats[pix] if pix else None, self.rule, self.drop)) if any(ask.values()) else ([],) * 3
                at = 0
                for i in some:
                    g, z, bad = made[i], st[i], None
                    for n, x in enumerate(ask[i]):
                        best, eleven, ten = (t[at + n] for t in tops)
                        got = best
                        if x in g['digit']:
                            got = self.q.say[eleven if g['digit'][x] == 0 else ten]
                            if got != best:
                                z['lost'].append([g['digit'][x], say(best)])
                        if got != g['s'][x]:
                            bad = x
                            if x not in g['digit']:
                                z['slips'].append([g['rows'][g['asked'].index(x)], say(g['s'][x]), say(got)])
                            break
                    at += len(ask[i])
                    keep = bad if bad is not None else len(g['s'])
                    z['fixed'] = {x: g['s'][x] for x in g['asked'] if x < keep} | ({bad: got} if bad is not None else {})
                    z['sure'] = keep + (bad is not None)
                    if bad is None and g['end'] is None:
                        z['upto'] += 1
                    if bad is None and g['end'] is not None or len(z['slips']) >= 40:
                        end = g['end'] if len(z['slips']) < 40 else 'too many slips'
                        out[i] = dict(slot=g['cell'].get(self.p['slot']) if end == 'done' else None, cells=g['cell'], saved=g['saved'], reads=g['reads'], slips=z['slips'], lost=z['lost'], end=end, s=g['s'], first=g['first'])
                    else:
                        again.append(i)
            left = again
        return out

    @torch.no_grad()
    def alone(self, jobs, feats, most=1500):
        """The same pages written word by word: the model gets the opening cells, then only its own words. Python knows nothing of the program here: `look <thing>` brings the picture, the answer ends after `none` or six digits, `end` as a next line ends the page"""
        m, q = self.m, self.q
        pages = [dict(s=self.opening(j['cells']), pics=[], pix=[], n=None) for j in jobs]
        live = list(range(len(jobs)))
        while live:
            for i in live:
                pages[i]['spots'] = [len(pages[i]['s']) - 1]
            pix = [x for i in live for x in pages[i]['pix']]
            for i, best, eleven, ten in zip(list(live), *H.tops(q, H.hidden(q, [self.p] * len(live), [[dict(pages[i], pics=[(a, len(pages[i]['s']) if e is None else e) for a, e in pages[i]['pics']])] for i in live], feats[pix] if pix else None, self.rule, self.drop))):
                g = pages[i]
                s = g['s']
                if g['n'] is not None:
                    d = eleven if g['n'] == 0 else ten
                    s.append(q.say[d]); g['n'] += 1
                    if d == 10 or g['n'] == 6:
                        g['n'], g['pics'][-1] = None, (g['pics'][-1][0], len(s) - 1)
                    continue
                s.append(best)
                th = self.cell_of.get(best)
                if s[-2] == m.look and th in self.p['things']:
                    g['pics'].append((len(s), None)); g['pix'].append(jobs[i]['pix'][th]); g['n'] = 0
                    s += q.v.block + q.place
                elif best == m.stop and (s[-2] == m.nl or s[-2] in m.yes and s[-3] == m.eq) or len(s) >= most:
                    live.remove(i)
        return [g['s'] for g in pages]


def spot(a):
    """the game's own colours, for grading and for making recorded decisions: anything of ball and paddle that is in the picture -> centre of what is seen (pixels) or None, and how many pixels"""
    y, x = np.nonzero(a[:, :, 0] == 236)
    bar = np.flatnonzero(a[:, 141, 0] == 92)
    return dict(ball=(x.mean() + .5, y.mean() + .5) if len(y) else None, pad=(142., bar.mean() + .5) if len(bar) else None), dict(ball=len(y), pad=len(bar))


def digits(xy):
    return SEEN if xy is None else P.goal(xy[0] / 160, xy[1] / 160)


def scene(a):
    """a picture as exp283 wants it: ball is description 0, paddle 1"""
    return a, [(BAGS['ball'], 0., 0.), (BAGS['pad'], 0., 0.)]


def off(d, xy):
    """pixels, the larger of the two directions; None where there is nothing or nothing was said"""
    return None if xy is None or d[0] is None else max(abs(E.value(d[:3]) * 160 - xy[0]), abs(E.value(d[3:]) * 160 - xy[1]))
