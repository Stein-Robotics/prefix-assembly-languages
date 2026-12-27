"""exp309: Freeway's program with fields of view, freeway-field.pal, played by plain Python. CPU only, no model. A labelled harness check: every row of the page is taken as written right.
Args: <run> play <file> <first> <count> <arm,arm,...>     results/exp309/<file>.json; the same command goes on (RESUME / DONE)
Arms: up                              UP all the time
      field[/right,left,down[,guard]]:<eyes>  the program; right = first column of the field beside me on the upper lanes, left = last column on the lower ones, down = pixels a step down (as in the file: 26,20,3); guard = an answer within 5 pixels of my own column, so outside the field beside me, counts as nothing listed (three rows more, two for dy2 less)
Eyes: exact     the true middle on the reader's steps; one thing a look (the first in image-token order when several fit); the words `small` fit the chicken too, so it is an answer wherever it stands inside a car's field
      errors    answers drawn from recorded ones of exp307/step3000: the chicken from chick-step3000.json (`program` with a last place, `digit` without), the cars from results/exp309/edge.json (e309edge) by the car's distance from the field's border
      errors-hen, errors-ahead, errors-beside: only that look errs, the others are exact
A saved cell opens the next three pages and then is `none`."""
import json, random, sys, time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path
ARGS, clock = sys.argv[1:], time.time()
sys.argv = [sys.argv[0]]
import exp304_play as A
from exp304_play import start, sx, sy, mid, PRESS
from exp297_track import g
from exp309_edge import BINS, bin_of, distance
OUT, PAL = Path('results/exp309'), Path('writeup/one-machine/programs/freeway-field.pal')
CALC = dict(add=lambda a, b: g(a + b), times=lambda a, b: g(a * b), flip=lambda a: -a, size=abs, quarter=lambda a: g((2 * abs(a) + 4) // 8 * (1 if a >= 0 else -1)))


def program(change=''):
    """-> pages: dict(name, opens, rows=[(label or None, op, args)], at)"""
    text, pages = PAL.read_text(), []
    if change:
        r, l, d, *guard = change.split(',')
        if guard:
            GUARD = (('jpos j S2\nset dx2 99', 'jpos j S2\nN2: set dx2 99'), ('times dx2 a 2\n', 'times dx2 a 2\nsize m dx2\nadd m m -5\njnot m N2\n'), ('E2: set dy2 0\nsave dx2 dx2\nsave dy2 dy2\n', 'E2: save dx2 dx2\n'))
            for a, b in GUARD:
                assert text.count(a) == 1, a
                text = text.replace(a, b)
        for a, b in (('set lt 2\nset lu 6', f'set lt {int(r) // 10}\nset lu {int(r) % 10}'), ('set rt 2\nset ru 0', f'set rt {int(l) // 10}\nset ru {int(l) % 10}'), ('times dy1 a 3', f'times dy1 a {d}')):
            assert text.count(a) == 1, a
            text = text.replace(a, b)
    for l in text.splitlines():
        w = l.split('#')[0].split()
        if not w or w[0] == 'every':
            continue
        if w[0] == 'page':
            pages.append(dict(name=w[1], opens=[], rows=[], at={}))
        elif w[0] == 'opens':
            pages[-1]['opens'] = w[1:]
        else:
            p = pages[-1]
            if w[0][-1] == ':':
                p['at'][w.pop(0)[:-1]] = len(p['rows'])
            p['rows'].append((w[0], w[1:]))
    return pages


def run(page, cells, eyes):
    """-> cells at the end, saved, rows run"""
    cell, saved, i, n, now = {c: cells.get(c) for c in page['opens']}, {}, 0, 0, None
    val = lambda x: int(x) if x.lstrip('-').isdigit() else cell[x]
    while i < len(page['rows']):
        op, a = page['rows'][i]
        if op == 'end':
            break
        n += 1
        i += 1
        if op == 'look':
            r, c = a.index('rows'), a.index('cols')
            b = [val(x) for x in a[r + 1:c] + a[c + 1:]]
            assert None not in b and all(0 <= x <= 9 for x in b), (page['name'], a, b)
            z = eyes(a[:r], *(b[k] * 10 + b[k + 1] for k in (0, 2, 4, 6)))
            now = dict(zip(('right1', 'right2', 'down1', 'down2'), (z[0] // 10, z[0] % 10, z[1] // 10, z[1] % 10))) if z else {}
        elif op == 'digit':
            cell[a[0]] = now.get(a[2] + a[3])
        elif op == 'save':
            saved[a[1]] = cell[a[0]]
        elif op in ('jpos', 'jnot'):
            v = val(a[0])
            if (v is not None and v > 0) == (op == 'jpos'):
                i = page['at'][a[1]]
        elif op == 'set':
            cell[a[0]] = val(a[1])
        else:
            v = [val(x) for x in a[1:]]
            cell[a[0]] = None if None in v else CALC[op](*v)
    return cell, saved, n


class Exact(A.Eyes):
    def __init__(self, seed):
        super().__init__(seed, 'exact', 'list')

    def fits(self, words, t, b, l, r):
        return sorted((z for z in self.things if set(words) <= set(z[0]) and t <= z[3] <= b and l <= z[2] <= r), key=lambda z: (z[3] // 10, z[2] // 10, z[3], z[2]))

    def __call__(self, words, t, b, l, r):
        z = self.fits(words, t, b, l, r)
        k = 'hen' if 'yellow' in words else 'ahead' if (l, r) == (0, 79) else 'beside'
        self.n[k] += 1
        self.n[k + ' empty'] += not z
        self.n[k + ' several'] += len(z) > 1
        self.n[k + ' the chicken itself'] += k != 'hen' and bool(z) and z[0][1] == 'chicken'
        return z[0][2:4] if z else None


class Errors(Exact):
    """answers drawn from the recorded ones; only: the one kind of look that errs (hen, ahead, beside), the others exact"""
    only = None
    def __init__(self, seed):
        super().__init__(seed)
        self.draw = random.Random(f'309 {seed}')

    def __call__(self, words, t, b, l, r):
        if self.only and self.only != ('hen' if 'yellow' in words else 'ahead' if (l, r) == (0, 79) else 'beside'):
            return super().__call__(words, t, b, l, r)
        hen = next((z for z in self.things if z[1] == 'chicken'), None)
        cars = [z for z in self.things if z[1] == 'car']
        clip = lambda x, y: (min(79, max(0, x)), min(79, max(0, y)))
        if 'yellow' in words:
            kind, inside = 'hen all' if (t, b) == (0, 79) else 'hen near', hen and t <= hen[3] <= b
            key = (kind, 'there' if inside else 'away')
            it = hen
        else:
            kind = 'ahead' if (l, r) == (0, 79) else 'beside'
            mine = [z for z in cars if (kind == 'ahead' or t <= z[3] <= b)]
            it = max(mine, key=lambda z: distance(kind, *z[2:4], t, b, l, r), default=None)
            key = (kind, bin_of(it and distance(kind, *it[2:4], t, b, l, r)))
        self.n[str(key)] += 1
        what, x, y = self.draw.choice(REC[key])
        self.n[f'{key} {what}'] += 1
        if what == 'on':
            return clip(it[2] + x, it[3] + y)
        if what == 'none' or what == 'hen' and not hen:
            return None
        if what == 'hen':
            return clip(hen[2] + x, hen[3] + y)
        if what == 'car' and cars:                                   # another car: the one nearest to the field
            z = min((c for c in cars if c is not it), key=lambda c: max(0, t - c[3], c[3] - b) + max(0, l - c[2], c[2] - r), default=None)
            return z and z[2:4]
        return clip(self.draw.randint(l, r), self.draw.randint(t, b))


def recorded():
    """(field, case) -> [(on | none | hen | car | place, steps across, steps down)]"""
    out = json.loads((OUT / 'edge.json').read_text())['draws']
    return {tuple(json.loads(k)): v for k, v in out.items()}


def fill(rec):
    """a bin with fewer than 20 answers borrows its neighbour's"""
    for kind in ('ahead', 'beside'):
        for i, b in enumerate(BINS):
            if len(rec.get((kind, b), [])) < 20:
                near = [c for c in BINS if (c < 0) == (b < 0) and len(rec.get((kind, c), [])) >= 20]
                rec[kind, b] = rec[kind, min(near, key=lambda c: abs(BINS.index(c) - i))] if near else rec[kind, 'no car']
    return rec


REC = fill(recorded()) if (OUT / 'edge.json').exists() else None


def play(job):
    arm, seed = job
    random.seed(seed)
    began, e, r = time.time(), start('freeway', seed), dict(arm=arm, seed=seed, score=0, frames=0, done=False, turns=0, rows=0, lost=0, press=Counter())
    prog, _, how = arm.partition(':')
    pages, eyes = prog != 'up' and program(prog.partition('/')[2]), dict(exact=Exact, errors=Errors).get(how.partition('-')[0], Exact)(seed)
    eyes.only = how.partition('-')[2] or None
    cells, age, turn = {}, {}, 0
    while not r['done']:
        button = 'UP'
        if pages:
            eyes.frame(e.getScreenRGB().copy())
            for p in pages:
                turn += 1
                cell, saved, n = run(p, {c: v for c, v in cells.items() if turn - age[c] <= 3}, eyes)
                r['rows'] += n
                for c, v in saved.items():
                    cells[c], age[c] = v, turn
                r['lost'] += p['name'] == 'hen' and saved['wt'] is None
            button = 'UP' if cell['slot'] == 4 else 'WAIT'
        r['press'][button] += 1
        r['turns'] += 1
        for _ in range(4):
            r['score'] += e.act(PRESS[button])
            r['frames'] += 1
            if e.game_over():
                r['done'] = True
                break
    r['eyes'], r['seconds'] = dict(eyes.n), round(time.time() - began, 1)
    return r


if __name__ == '__main__':
    name, _, file, first, count, arms = ARGS
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f'{file}.json'
    runs = json.loads(path.read_text()) if path.exists() else []
    arms, have = arms.split('+'), {(r['arm'], r['seed']) for r in runs}
    todo, slow = [(a, s) for s in range(int(first), int(first) + int(count)) for a in arms if (a, s) not in have], 0
    with Pool(3) as pool:
        while todo and time.time() - clock + 1.6 * slow < 480:
            for r in pool.map(play, todo[:3], chunksize=1):
                runs.append(r)
                slow = max(slow, r['seconds'])
            todo = todo[3:]
            path.write_text(json.dumps(runs, default=int))
    if not todo:
        for a in arms:
            z = [r for r in runs if r['arm'] == a]
            x = [r['score'] for r in z]
            m = sum(x) / len(x)
            n = sum((Counter(r['eyes']) for r in z), Counter())
            print('FREEWAY', a, 'games', len(x), 'crossings', round(m, 2), 'se', round((sum((v - m) ** 2 for v in x) / max(1, len(x) - 1) / len(x)) ** .5, 2), 'least, most', min(x), max(x), 'rows a decision', round(sum(r['rows'] for r in z) / sum(r['turns'] for r in z), 1),
                  'UP', round(100 * sum(r['press'].get('UP', 0) for r in z) / sum(r['turns'] for r in z)), '% lost', sum(r['lost'] for r in z), 'of', sum(r['turns'] for r in z), {k: v for k, v in sorted(n.items()) if ' ' in k and '(' not in k} if ':exact' in a else '')
    print('played', len(runs), 'slowest', slow, 'seconds', round(time.time() - clock))
    print('RESUME' if todo else 'DONE')
