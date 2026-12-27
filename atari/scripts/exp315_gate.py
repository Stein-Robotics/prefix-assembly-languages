"""exp315: Freeway's program played by plain Python with erring eyes drawn from the 24,335 decisions the model itself played in exp310. CPU only, no model. A LABELLED HARNESS CHECK, NEVER A SCORE.
Python does everything here: emulator, answers, rows, buttons. A page's rows are run as written (exp310_page.run, the book's rounding).
Args: <run> play <file> <first> <count> <arm+arm+...>    GPU -> results/exp315/<file>.json, only the games not yet in it
      cases                                              on the Mac: the played answers by case
      played                                             on the Mac: the same figures of the model's own games
      table <file> <first> <count> <base arm>            on the Mac: every arm, and its paired difference from the base
Arms: <program>:<cure>,<cure>    program = old (freeway-lanecut-lines.pal) or lines put into it, joined by `-`: find, early, low, and those in LINES; `up` = UP all the time
Cures, the looks set right by hand, the rest erring:   chicken (the true place always)   chicken-box (right when it stands in the box asked)   chicken-steps (small errors gone, misses stay)   c (the saved lane row from the true row)
      ahead (the lowest car in the field asked, or none)   ahead-missed   ahead-steps   lane4   beside   all = chicken,ahead,beside
#2, #3 ... after the cures: the same starts with another draw of the answers; `table` puts the draws of an arm together.
Answers: a look's case is worked out from the true places; its answer is drawn from the played ones in the same case, with what the same look answered one decision before as a part of the case, so that misses repeat as they did in play. A case under 20 answers gives way to a coarser one."""
import json, random, sys, time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path
sys.path[:0] = ['scripts', 'wsp']
ARGS, clock = sys.argv[1:], time.time()
import exp310_page as T
from exp310_edge import on, sx, sy, mid, lane_of
OUT, PLAYED = Path('results/exp315'), Path('results/exp310/e310free.json')
KINDS, LEAST = ('hen', 'ahead', 'beside'), 20
FAR = 12                                                           # no played answer of the chicken's look named a car further than this from column 23 (3,349 answers); the forecast draws again then

# ---------------------------------------------------------------- lines
FIND = """digit hc 1 right 1
digit hd 1 right 2
# my column is 2 3 and never changes: 3 steps or more from it is another yellow thing. Row 0 = not found: the next decision asks all rows
add a hc -2
times a a 10
add b hd -3
add a a b
size a a
add a a -2
jnot a MINE
set ht 0
"""
C_NOTE = '# c, the row of the lane ahead, two digits kept'
LINES = dict(find=[('digit hu 1 down 2\n', 'digit hu 1 down 2\n' + FIND), ('jnot kt BOTTOM\n', 'MINE: jnot kt BOTTOM\n')],
             early=[('add j a -1\njpos j DOWN\n', 'jpos a DOWN\n')],
             low=[('add bu ku 3\n', 'add bu ku 1\n')])
# the one further round (the proposal's step 1, point 5)
KEEP = FIND.replace('Row 0 = not found: the next decision asks all rows', 'My last row stands for this decision, and the next one asks all rows').replace('add a a -2\njnot a MINE\nset ht 0\n', 'add f a -2\njnot f MINE\nset ht wt\nset hu wu\n')
MISS, NEAR = ('move\nsize miss miss\nadd t miss -8\n',), ('L13: add t near -8\n',)
LINES |= dict(
    keep=[('opens wt wu kt ku\n#', 'opens wt wu kt ku fl\n#'), ('jnot wt ALL\n', 'jnot wt ALL\njpos fl ALL\n'), ('digit hu 1 down 2\n', 'digit hu 1 down 2\n' + KEEP), ('jnot kt BOTTOM\n', 'MINE: jnot kt BOTTOM\n'), ('save bu bu\n', 'save bu bu\nsave f fl\n')],
    wait=LINES['find'] + [('opens dx1 dy1 dr1 dx2 dr2\n', 'opens dx1 dy1 dr1 dx2 dr2 wt\n# my row is not known: stand still\nset slot 0\njnot wt L24\n')],
    two=[('opens wt wu kt ku bt bu was1 was2\n', 'opens wt wu kt ku bt bu was1 was2 old1\n'), ('flip m was1\nadd dr1 cu m\ntimes dr1 dr1 2\n', 'flip m old1\nadd dr1 cu m\n'), ('save cu was1\n', 'save was1 old1\nsave cu was1\n'),
         ('set drift dr1\nadd t drift -10\n', 'set drift dr1\nadd t drift -5\n'), ('add drift drift -20\nL3: add t drift 12\n', 'add drift drift -10\nL3: add t drift 6\n'), ('add drift drift 20\nL4:', 'add drift drift 10\nL4:')],
    way=[('opens dx1 dy1 dr1 dx2 dr2\n', 'opens dx1 dy1 dr1 dx2 dr2 kt\n'), ('L6: flip rise dy1\n', '# the cars above row 40 go left, the ones below it right\nL6: add t kt -3\njpos t W1\njnot drift W3\nset drift 0\njnot drift W3\nW1: jpos drift W3\nset drift 0\nW3: flip rise dy1\n')])
for n in (9, 10, 12):                                              # the car ahead is `near` or `meets me` within n pixels instead of 8
    LINES[f'm{n}'] = [(MISS[0], MISS[0].replace('-8', f'-{n}'), 2), (NEAR[0], NEAR[0].replace('-8', f'-{n}'))]


def text(name):
    s = T.FILE.read_text()
    for l in name.split('-'):
        for a, b, *n in LINES[l] if l != 'old' else []:
            assert s.count(a) == (n or [1])[0], (l, a, s.count(a))
            s = s.replace(a, b)
    return s


# ---------------------------------------------------------------- cases. things: [kind, lane, across, down, box, colour words]
clip = lambda v: min(79, max(0, v))
gold = lambda c: 'yellow' in c[5] or 'orange' in c[5]            # what the chicken's look takes for it: the yellow cars and lane 5's orange one
cars = lambda things: [t for t in things if t[0] == 'car']
hen_of = lambda things: next((t for t in things if t[0] == 'chicken'), None)


def order(kind, box, things):
    """the cars in the order a wrong answer is named by, the one meant first"""
    t, b, l, r = box
    away = lambda c: max(0, t - c[3], c[3] - b)
    if kind == 'hen':
        return sorted(cars(things), key=lambda c: (away(c), not gold(c), abs(c[2] - 23)))
    if kind == 'ahead':
        return sorted(cars(things), key=lambda c: (away(c), -c[3]))
    side = lambda c: max(0, l - c[2], c[2] - r)
    return sorted(cars(things), key=lambda c: (away(c) + side(c), abs(c[2] - 23)))


def meant(kind, box, things):
    t, b, l, r = box
    if kind == 'hen':
        return hen_of(things)
    o = order(kind, box, things)
    return o[0] if o and t <= o[0][3] <= b and l <= o[0][2] <= r else None


def bucket(d, *ends):
    return sum(d > e for e in ends)


def case(kind, box, things, prev):
    """from the finest to the coarsest. prev = what the same look answered one decision before: None (not asked) or [kind, rank, dx, dy]"""
    t, b, l, r = box
    was, step = (prev[0], prev[2:]) if prev else ('-', [0, 0])
    was = was if was in ('on', '-', 'none', 'car') else 'other'
    hen, it, o = hen_of(things), meant(kind, box, things), order(kind, box, things)
    if kind == 'hen':
        whole = (t, b) == (0, 79)
        there = bool(hen) and t <= hen[3] <= b
        ny = [c for c in o if t <= c[3] <= b and gold(c)]
        if not there:
            near = bucket(abs(ny[0][2] - 23), 3, 6, 10, 20) if ny else 9
            lane = ny[0][1] if ny else -1
            return ('away', whole, near, lane, was, bool(o) and t <= o[0][3] <= b), ('away', whole, near, was), ('away', whole, bool(ny), was), ('away', whole), ('away',)
        touch = min((max(abs(c[2] - hen[2]) - 1, abs(c[3] - hen[3])) for c in cars(things)), default=9)
        ty = min((max(abs(c[2] - hen[2]) - 1, abs(c[3] - hen[3])) for c in cars(things) if gold(c)), default=9)
        if whole:
            return ('whole', bucket(touch, 3), bucket(hen[3], 40, 65), was), ('whole', bucket(hen[3], 40, 65)), ('whole',)
        end = min(2, b - hen[3])
        dy = max(-1, min(1, step[1])) if was == 'on' else 0
        line = 36 <= hen[3] <= 41
        rel = next((max(-2, min(2, c[3] - hen[3])) for c in cars(things) if gold(c) and max(abs(c[2] - hen[2]) - 1, abs(c[3] - hen[3])) == ty), 9) if ty <= 4 else 9
        fine = next(((c[3] - hen[3], c[2] - hen[2]) for c in cars(things) if gold(c) and max(abs(c[2] - hen[2]) - 1, abs(c[3] - hen[3])) == ty), None) if ty <= 6 else None
        by = next((c[1] for c in cars(things) if gold(c) and max(abs(c[2] - hen[2]) - 1, abs(c[3] - hen[3])) == ty), -1) if ty <= 12 else -1
        if fine:
            return ('near', bucket(ty, 1, 2, 4, 5), fine[0], fine[1] // 2, by, was, 'x'), ('near', bucket(ty, 1, 2, 4, 5), fine[0], bucket(abs(fine[1]), 1, 3), was, 'x'), ('near', bucket(ty, 1, 2, 4, 5), fine[0], was, 'x'), ('near', bucket(ty, 1, 2, 4, 5), was, "x"), ('near', was, 'x'), ('near', 'x')
        return ('near', bucket(ty, 1, 2, 4, 7, 11), rel, by, end, was, dy, line), ('near', bucket(ty, 1, 2, 4, 7, 11), rel, by, end, was), ('near', bucket(ty, 1, 2, 4, 7, 11), by, was), ('near', bucket(ty, 1, 2, 4, 7, 11), rel, end, was), ('near', bucket(ty, 2, 4, 7), bucket(touch, 3), end, was), ('near', bucket(ty, 2, 4), end, was), ('near', bucket(ty, 4), was), ('near',)
    if kind == 'ahead':
        if it is None:
            return ('empty', was, bool(o) and t <= o[0][3] <= b), ('empty',)
        end, top, lane, x = min(3, b - it[3]), it[3] - t < 2, it[1], it[2]
        near, edge = bucket(abs(x - 23), 3, 7, 14), x < 5 or x > 74
        inhen = bool(hen) and t <= hen[3] <= b
        dx = max(-1, min(1, step[0])) if was == 'on' else 0
        return ((lane, end, top, near, edge, was, dx, inhen), (lane, end, top, near, edge, was, inhen), (lane, end, top, near, edge, was), (lane == 4, end, top, near, edge, was), (lane == 4, end, top, edge, was), (lane == 4, end, was), (lane == 4, end), (lane == 4,), ())
    inhen = bool(hen) and t <= hen[3] <= b and l <= hen[2] <= r
    if it is None:
        rows = [c for c in o if t <= c[3] <= b]
        d = min((max(l - c[2], c[2] - r) for c in rows), default=99)
        return ('empty', r == 79, bucket(d, 2, 5, 10, 30, 90), inhen, was, b - t < 4), ('empty', bucket(d, 2, 5, 10, 30, 90), was), ('empty', was), ('empty',)
    d, end = it[2] - l if r == 79 else r - it[2], min(it[3] - t, b - it[3])
    return (r == 79, bucket(d, 0, 2, 5, 10, 25), end, inhen, was), (bucket(d, 0, 2, 5, 10, 25), end, was), (bucket(d, 0, 2, 5, 10, 25), end), (bucket(d, 0, 2, 5),), ()


def sort_answer(kind, box, things, digits):
    """a played answer -> [on | car | hen | other | none | place, rank, steps across, steps down] from the thing it stands on"""
    if digits is None or digits[0] is None:
        return ['none', 0, 0, 0]
    x, y = digits[0] * 10 + digits[1], digits[3] * 10 + digits[4]
    st = (x + (digits[2] + .5) / 4) * 2, (y + (digits[5] + .5) / 4) / 80 * 210
    it, hen = meant(kind, box, things), hen_of(things)
    if it and on(st, it[4]):
        return ['on', 0, x - it[2], y - it[3]]
    for i, c in enumerate(order(kind, box, things)):
        if on(st, c[4]):
            return ['car', i, x - c[2], y - c[3]]
    if hen and on(st, hen[4]):
        return ['hen', 0, x - hen[2], y - hen[3]]
    o = next((t for t in things if t[0] == 'other chicken'), None)
    if o and on(st, o[4]):
        return ['other', 0, x - o[2], y - o[3]]
    return ['place', 0, x - 23, y - box[0]]


def pools():
    games, true = json.loads(PLAYED.read_text())['runs'], json.loads((OUT / 'replay.json').read_text())
    out = {k: {} for k in KINDS}
    for g, r in zip(games, true):
        prev = {}
        for d, things in zip(g['log'], r['things']):
            now = {}
            for kind, box, digits in d['reads']:
                a = now[kind] = sort_answer(kind, box, things, digits)
                for i, k in enumerate(case(kind, box, things, prev.get(kind))):
                    out[kind].setdefault((i, k), []).append(a)
            prev = now
    return out


POOLS = None


class Eyes:
    """erring eyes; every answer is kept in `now` for the counts"""
    def __init__(self, seed, cures=()):
        self.draw, self.prev, self.now, self.cures, self.level = random.Random(f'315 {seed}'), {}, {}, set(cures), Counter()
        if 'all' in self.cures:
            self.cures |= {'chicken', 'ahead', 'beside'}

    def frame(self, things):
        self.things, self.prev, self.now, self.right = things, self.now, {}, {}

    def __call__(self, words, box):
        if None in box:
            return None
        kind = 'hen' if 'yellow' in words else 'ahead' if tuple(box[2:]) == (0, 79) else 'beside'
        things, it, cures = self.things, meant(kind, box, self.things), self.cures
        name = 'chicken' if kind == 'hen' else kind
        true = (it[2], it[3]) if it else None
        if name in cures or kind == 'hen' and 'chicken-box' in cures and it and box[0] <= it[3] <= box[1] or kind == 'ahead' and 'lane4' in cures and it and it[1] == 4:
            self.now[kind] = ['on' if it else 'none', 0, 0, 0]
            return true
        for i, k in enumerate(case(kind, box, things, self.prev.get(kind))):
            p = POOLS[kind].get((i, k), [])
            if len(p) >= (12 if kind == 'hen' else LEAST):
                break
        else:
            assert p, (kind, box)
        self.level[kind, i] += 1
        for _ in range(40):
            what, rank, dx, dy = a = self.draw.choice(p)
            o = order(kind, box, things)
            if not (kind == 'hen' and what == 'car' and rank < len(o) and abs(o[rank][2] - 23) > FAR):
                break
        else:                                                      # only cars the model never named from here
            a = ['none', 0, 0, 0]
            what = 'none'
        if what == 'on' and it is None:
            a = ['none', 0, 0, 0]
        elif what == 'car':
            o = order(kind, box, things)
            if rank < len(o):
                c = o[rank]
            else:
                a = ['none', 0, 0, 0]
        elif what == 'hen' and not hen_of(things) or what == 'other' and not any(t[0] == 'other chicken' for t in things):
            a = ['none', 0, 0, 0]
        what = a[0]
        if name + '-missed' in cures and what != 'on' and it:
            a, what = ['on', 0, 0, 0], 'on'
            dx = dy = 0
        if name + '-steps' in cures and what == 'on':
            dx = dy = 0
            a = ['on', 0, 0, 0]
        self.now[kind] = a
        if kind == 'hen':
            k = case(kind, box, things, self.prev.get(kind))[0]
            if k[0] == 'near':
                self.level['close', k[1], k[2], k[4], k[5], a[0]] += 1
            state = k[0] + '-' + a[0]
            self.level['move', getattr(self, 'state', '-'), state] += 1
            self.state = state
            self.level['hen', k[0], *(k[2:5] if k[0] == 'away' else ()), a[0]] += 1
        if what == 'none':
            return None
        base = dict(on=lambda: it[2:4], car=lambda: c[2:4], hen=lambda: hen_of(things)[2:4], other=lambda: next(t for t in things if t[0] == 'other chicken')[2:4], place=lambda: (23, box[0]))[what]()
        return clip(base[0] + dx), clip(base[1] + dy)


def hits(h):
    """the reviewer's count: the chicken's true row goes down 3 or more over consecutive decisions -> the decisions at which it begins"""
    out, i = [], 1
    while i < len(h):
        if None not in (h[i], h[i - 1]) and 0 < h[i] - h[i - 1] <= 20:
            j = i
            while j + 1 < len(h) and h[j + 1] is not None and 0 <= h[j + 1] - h[j] <= 20:
                j += 1
            if h[j] - h[i - 1] >= 3:
                out.append(i)
            i = j + 1
        else:
            i += 1
    return out


def true_c(cell_or_saved, hy, hu_t, hu_u):
    """the saved lane row and the field's last row from the chicken's true row"""
    c = lane_of(hy)
    cell_or_saved['kt'], cell_or_saved['ku'] = c // 10, c % 10
    return c


def play(job):
    arm, seed = job
    import exp298_free as C
    from exp246_env import start
    random.seed(seed)
    began, e = time.time(), start('freeway', seed)
    prog, _, cures = arm.partition(':')
    pages = T.parse(text(prog)) if prog != 'up' else None
    low = 1 if 'low' in prog.split('-') else 3
    cures, _, draw = cures.partition('#')                          # `#2`: the same start, another draw of the answers
    eyes, held, turn, n = Eyes(f'{seed} {draw}' if draw else seed, [c for c in cures.split(',') if c]), {}, 0, Counter()
    r, rows, said, over = dict(arm=arm, seed=seed, score=0), [], [], False
    while not over:
        slot = 4
        if pages:
            things = [[t['kind'], t.get('lane'), sx(mid(t['box'])[0]), sy(mid(t['box'])[1]), t['box'], '+'.join(t['near'])] for t in C.label(e.getScreenRGB().copy())]
            eyes.frame(things)
            hen = hen_of(things)
            for p in pages:
                turn += 1
                seen = []
                ask = lambda w, b: seen.append((b, eyes(w, b))) or seen[-1][1]
                cell, saved, asked, path = T.run(p, {c: v for c, (v, t) in held.items() if turn - t <= 3}, ask)
                n['rows'] += len(path)
                if p['name'] == 'hen':
                    z = seen[0][1]
                    n['fires'] += z is not None and abs(z[0] - 23) >= 3
                    n['whole'] += seen[0][0][:2] == (0, 79)
                    if 'c' in eyes.cures and hen:
                        c = lane_of(hen[3])
                        saved['kt'], saved['ku'] = c // 10, c % 10
                        end = c + low
                        if saved['wt'] is not None:
                            end = min(end, saved['wt'] * 10 + saved['wu'] - 2)
                        saved['bt'], saved['bu'] = max(0, end) // 10, max(0, end) % 10
                    if hen and saved.get('kt') is not None:
                        n['c asked'] += 1
                        n['c off'] += saved['kt'] * 10 + saved['ku'] != lane_of(hen[3])
                held |= {c: (v, turn) for c, v in saved.items()}
            slot = cell['slot']
            for k, a in eyes.now.items():
                n[k, a[0]] += 1
            rows.append(hen[3] if hen else None)
            said.append(eyes.now['hen'][0][0] if 'hen' in eyes.now else '-')
        n['up'] += slot == 4
        n['turns'] += 1
        for _ in range(4):
            r['score'] += e.act(2 if slot == 4 else 0)
            if e.game_over():
                over = True
                break
    return dict(r, hits=len(hits(rows)), said=''.join(said), hit_at=hits(rows), hit_rows=[rows[i - 1] for i in hits(rows)], n={' '.join(k) if isinstance(k, tuple) else k: v for k, v in n.items()}, level={' '.join(map(str, k)): v for k, v in eyes.level.items()}, seconds=round(time.time() - began, 1))


def ms(x):
    m = sum(x) / len(x)
    return m, (sum((v - m) ** 2 for v in x) / max(1, len(x) - 1) / len(x)) ** .5


def table(file, first, count, base):
    """draws of one arm on one start are averaged first, so the error is between starts"""
    runs = {}
    for r in json.loads((OUT / f'{file}.json').read_text()):
        runs.setdefault((r['arm'].partition('#')[0], r['seed']), []).append(r)
    seeds = range(int(first), int(first) + int(count))
    at = lambda a, x: sum(r['score'] for r in runs[a, x]) / len(runs[a, x])
    print(f'{file}: starts {seeds[0]} to {seeds[-1]}; crossings (standard error) | less {base}, paired | hits a game | chicken wrong % | test fires a game | lane row wrong % | ahead not on a car % | beside not on a car % | UP %')
    for a in dict.fromkeys(a for a, _ in runs):
        if any((a, s) not in runs for s in seeds):
            continue
        z = [r for s in seeds for r in runs[a, s]]
        s = lambda k: sum(r['n'].get(k, 0) for r in z)
        t = lambda k: sum(v for r in z for x, v in r['n'].items() if x.startswith(k + ' ')) or 1
        d = ms([at(a, x) - at(base, x) for x in seeds]) if all((base, x) in runs for x in seeds) else (0, 0)
        m = ms([at(a, x) for x in seeds])
        print(f"  {a:34s} x{len(z) // len(seeds)} {m[0]:.2f} ({m[1]:.2f}) | {d[0]:+.2f} ({d[1]:.2f}) | {sum(r['hits'] for r in z) / len(z):.1f} | {100 - 100 * s('hen on') / t('hen'):.1f} | {s('fires') / len(z):.0f} | {100 * s('c off') / max(1, s('c asked')):.1f} | {100 - 100 * s('ahead on') / t('ahead'):.1f} | {100 - 100 * s('beside on') / t('beside'):.1f} | {100 * s('up') / s('turns'):.0f}")


def played():
    """the same figures of the model's own 12 games"""
    games, true = json.loads(PLAYED.read_text())['runs'], json.loads((OUT / 'replay.json').read_text())
    n, h = Counter(), 0
    for g, r in zip(games, true):
        h += len(hits([d['hen'] for d in g['log']]))
        for d, things in zip(g['log'], r['things']):
            n['turns'] += 1; n['up'] += d['slot'] == 4
            if d['c'] is not None and d['asked'] is not None:
                n['c asked'] += 1; n['c off'] += d['c'] != d['asked']
            for kind, box, digits in d['reads']:
                a = sort_answer(kind, box, things, digits)
                n[kind, 'all'] += 1; n[kind, 'on'] += a[0] == 'on'
                n['fires'] += kind == 'hen' and digits[0] is not None and abs(digits[0] * 10 + digits[1] - 23) >= 3
    if ARGS[1:]:                                                   # the chicken's looks by case beside a forecast's
        real, sim = Counter(), Counter()
        for g, r in zip(games, true):
            prev, was = {}, '-'
            for d, things in zip(g['log'], r['things']):
                kind, box, digits = d['reads'][0]
                k, a = case(kind, box, things, prev.get(kind))[0], sort_answer(kind, box, things, digits)
                real[' '.join(map(str, ('hen', k[0], *(k[2:5] if k[0] == 'away' else ()), a[0])))] += 1 / 12
                prev = {kind: a}
                real['move ' + was + ' ' + k[0] + '-' + a[0]] += 1 / 12
                was = k[0] + '-' + a[0]
        z = [r for r in json.loads((OUT / f'{ARGS[1]}.json').read_text()) if r['arm'].partition('#')[0] == 'old:']
        for r in z:
            for k, v in r['level'].items():
                if len(k.split()) > 2 or k.startswith('move'):
                    sim[k] += v / len(z)
        real_rows, sim_rows = Counter(), Counter()
        for g in games:
            down = [d['hen'] for d in g['log']]
            real_rows.update(down[i - 1] // 6 * 6 for i in hits(down))
        for r in z:
            sim_rows.update(h // 6 * 6 for h in r['hit_rows'])
        print('  hits a game by the row before', {k: (round(real_rows[k] / 12, 1), round(sim_rows[k] / len(z), 1)) for k in sorted(real_rows | sim_rows)}, '(played, forecast)')
        for k in sorted(real | sim, key=lambda k: -abs(real[k] - sim[k]))[:30]:
            print(f'  {k:34s} played {real[k]:7.1f} forecast {sim[k]:7.1f} a game')
    w = lambda k: round(100 - 100 * n[k, 'on'] / n[k, 'all'], 1)
    print('PLAYED by the model: crossings', sum(g['score'] for g in games) / 12, '| hits a game', round(h / 12, 1), '| chicken wrong %', w('hen'), '| test fires a game', round(n['fires'] / 12), '| lane row wrong %', round(100 * n['c off'] / n['c asked'], 1), '| ahead not on a car %', w('ahead'), '| beside not on a car %', w('beside'), '| UP %', round(100 * n['up'] / n['turns']))


if __name__ == '__main__':
    if ARGS[0] == 'cases':
        p = pools()
        for kind in KINDS:
            coarse = max(i for i, _ in p[kind])
            for lvl in range(0, coarse + 1):
                z = {k: v for (i, k), v in p[kind].items() if i == lvl}
                print(kind, 'level', lvl, 'cases', len(z), 'looks', sum(map(len, z.values())), 'in cases of', LEAST, 'or more', sum(len(v) for v in z.values() if len(v) >= LEAST))
    elif ARGS[0] == 'table':
        table(*ARGS[1:])
    elif ARGS[0] == 'played':
        played()
    else:
        name, _, file, first, count, arms = ARGS
        sys.argv = ['exp298_free.py', 'x', '1', '1', 'record']      # its game's colours; `record` = no model
        POOLS = pools()
        path = OUT / f'{file}.json'
        runs = json.loads(path.read_text()) if path.exists() else []
        have = {(r['arm'], r['seed']) for r in runs}
        todo = [(a, s) for s in range(int(first), int(first) + int(count)) for a in arms.split('+') if (a, s) not in have]
        print('to play', len(todo), 'pools ready, seconds', round(time.time() - clock), flush=True)
        with Pool(3) as pool:
            for k, r in enumerate(pool.imap(play, todo, chunksize=1)):
                runs.append(r)
                if k % 30 == 0:
                    path.write_text(json.dumps(runs)); print(k, 'seconds', round(time.time() - clock), flush=True)
        path.write_text(json.dumps(runs))
        print('played', len(todo), 'seconds', round(time.time() - clock))
        print('DONE')
