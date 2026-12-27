"""exp317, step 3: the forecast. Skiing's page played by plain Python with answers DRAWN from the model's own looks on this game's frames (looks.json, asked alone). A LABELLED HARNESS CHECK, NEVER THE MODEL'S SCORE. CPU only.
Args: <run> table                                          (Mac) step 2's tables
      <run> play <file> <first> <starts> <arm+arm+...>     arms as exp317_count.py: nothing, exact, drawn[:options] (never err: the drawn eyes stand in its place); a game past CUT decisions counts as -30,000
A case: the look; how many fits (0, one gate, two gates); the flag's row at the field's border (22, 60) or not; the skier over a tree or not; the place at the edge of an image token (step 0 or 9 of ten) across, down.
A case with under FEW answers gives way to a wider one (the last named goes first). The same picture gets the same answer. Not in it: answers inside a page, errors that last over time, pages that break, states only the model reaches."""
import json, random, sys
from collections import Counter, defaultdict
sys.path[:0] = ['scripts', 'wsp']
import exp317_count as C
OUT, CUT, FEW, LOOKS = C.OUT, 800, 20, next((a[6:] for a in sys.argv if a.startswith('looks=')), 'looks.json')


def gates_of(fits):
    """fits as steps -> gates, the higher first, each from the left"""
    out = []
    for z in sorted(fits, key=lambda z: (z[1], z[0])):
        if out and z[1] - out[-1][0][1] <= 3:
            out[-1].append(z)
        else:
            out.append([z])
    return [sorted(g) for g in out]


def border(row):
    d = min(row - 22, 60 - row)
    return 0 if d <= 1 else 1 if d <= 3 else 2


edge = lambda v: v % 10 in (0, 9)


def case(look, fits, tree):
    if look == 'skier':
        return (look, bool(fits), tree, *((edge(fits[0][0]), edge(fits[0][1])) if fits else ()))
    g = gates_of(fits)
    if not g:
        return look, 0
    x, y = g[0][0]
    return look, min(len(g), 2), border(y), edge(x), edge(y)


def answer(r):
    """one asked look as something that can be said again about another picture"""
    j, box = r['judge'], r['box']
    fits, at = [tuple(z) for z in j['fits']], j.get('at')
    if j['kind'] == 'none':
        return 'none',
    if j['kind'] in ('near', 'by'):
        z, g = fits[j['which']], gates_of(fits)
        k = next(i for i, a in enumerate(g) if z in a)
        return 'fit', k, g[k].index(z), len(g[k]), *j['err']
    if j['kind'] == 'between':
        g = min((a for a in gates_of(fits) if len(a) > 1), key=lambda a: abs(a[0][1] - at[1]))
        return 'between', at[0] - g[0][0], at[1] - g[0][1]
    if j['kind'] == 'out':
        flags = [step(b) for b in r['th']['flags']]
        z = min(flags, key=lambda z: max(abs(z[0] - at[0]), abs(z[1] - at[1])))
        return 'out', outside(flags, box).index(z) if z in outside(flags, box) else 0, at[0] - z[0], at[1] - z[1]
    return 'place', *at


step = lambda b: (min(79, int((b[0] + b[2]) / 4)), min(79, int((b[1] + b[3]) / 2 / 2.625)))
gap = lambda z, b: max(b[0] - z[1], z[1] - b[1], 0) + max(b[2] - z[0], z[0] - b[3], 0)
outside = lambda flags, b: sorted((z for z in flags if gap(z, b)), key=lambda z: gap(z, b))
clip = lambda x, y: (min(79, max(0, x)), min(79, max(0, y)))


def pools():
    by = defaultdict(list)
    for r in json.loads((OUT / LOOKS).read_text()):
        c, a = case(r['look'], [tuple(z) for z in r['judge']['fits']], r['judge']['tree']), answer(r)
        for n in range(1, len(c) + 1):
            by[c[:n]].append(a)
    return by


class Drawn(C.Eyes):
    POOL, over = None, False

    def __call__(self, words, b):
        if not self.err:
            return super().__call__(words, b)
        r = random.Random(f'{self.rng} {self.frame} {words} {b}')
        look = 'skier' if 'red' in words else 'flag' if b[2] == 0 else 'second'
        ski, flags = self.now
        fits = [z for z in ([ski] if look == 'skier' and ski else flags if look != 'skier' else []) if not gap(z, b)]
        c = case(look, fits, self.tree)
        while len(c) > 1 and len(self.POOL.get(c, ())) < FEW and not (len(c) == 2 and self.POOL.get(c)):
            c = c[:-1]
        a = r.choice(self.POOL[c])
        self.count[c] += 1
        if a[0] == 'none':
            return None
        g = gates_of(fits)
        if a[0] == 'fit' and g:
            k = g[min(a[1], len(g) - 1)]
            z = k[-1] if a[2] == a[3] - 1 and a[3] > 1 else k[min(a[2], len(k) - 1)]
            return clip(z[0] + a[4], z[1] + a[5])
        if a[0] == 'between' and g:
            return clip(g[0][0][0] + a[1], g[0][0][1] + a[2])
        if a[0] == 'out':
            o = outside(flags, b)
            return clip(o[min(a[1], len(o) - 1)][0] + a[2], o[min(a[1], len(o) - 1)][1] + a[3]) if o else None
        return a[1:] if a[0] == 'place' else None


def play(name, first, count, arms):
    import numpy as np
    import exp317_play as Q
    Drawn.POOL, Drawn.count = pools(), Counter()
    true = C.things

    def things(f):
        Drawn.tree = Q.boxes(f)['tree']
        return true(f)
    C.things, C.Eyes = things, Drawn
    C.OUT.mkdir(parents=True, exist_ok=True)
    runs, bar = [], {}
    for arm in arms.split('+'):
        mine = [C.one(arm.replace('drawn', 'err'), s) for s in range(first, first + count)]
        for r in mine:
            r.update(arm=arm, stuck=r['decisions'] > CUT, raw=r['score'], score=-30000 if r['decisions'] > CUT else r['score'])
        runs += mine
        C.table(mine)
        z = [r['score'] for r in mine]
        if arm == 'nothing':
            bar = {r['seed']: r['score'] for r in mine}
        d = np.array([r['score'] - bar.get(r['seed'], -9013) for r in mine], float)
        print('   median', float(np.median(z)), 'stuck', [(r['seed'], r['raw'], r['decisions']) for r in mine if r['stuck']], 'above nothing pressed', round(d.mean()), 'se', round(d.std(ddof=1) / len(d) ** .5), 'over 750 and 3 se:', bool(d.mean() >= 750 and d.mean() >= 3 * d.std(ddof=1) / len(d) ** .5), flush=True)
        (OUT / f'{name}.json').write_text(json.dumps(runs))
    print('cases drawn', Drawn.count.most_common(12)); print('DONE')


def table(rows=None):
    rows = rows or json.loads((OUT / LOOKS).read_text())
    share = lambda z, f: round(100 * sum(map(f, z)) / max(1, len(z)), 1)
    n = Counter(len(r['judge']['fits']) for r in rows if r['look'] == 'flag')
    print('flags in the field, share of decisions', {k: round(100 * v / sum(n.values()), 1) for k, v in sorted(n.items())})
    groups = [('skier', lambda r: r['look'] == 'skier'), ('  over a tree', lambda r: r['look'] == 'skier' and r['judge']['tree']), ('flag, some in the field', lambda r: r['look'] == 'flag' and r['judge']['fits'])]
    groups += [(f'  {k} in the field', lambda r, k=k: r['look'] == 'flag' and len(r['judge']['fits']) == k) for k in sorted(n)]
    groups += [(f'  row at the border, {t}', lambda r, k=k: r['look'] == 'flag' and r['judge']['fits'] and border(gates_of([tuple(z) for z in r['judge']['fits']])[0][0][1]) == k) for k, t in enumerate(('0 to 1 step', '2 to 3', 'further in'))]
    groups += [(x, lambda r, x=x: r['name'] == x) for x in ('second, there', 'second, not there')]
    for name, f in groups:
        z = [r for r in rows if f(r)]
        k = Counter(r['judge']['kind'] for r in z)
        print(name.ljust(30), 'n', len(z), {a: share(z, lambda r: r['judge']['kind'] == a) for a in ('near', 'by', 'none', 'between', 'out', 'far') if k[a]}, 'none and far together', share(z, lambda r: r['judge']['kind'] not in ('near', 'by')))
    two = [answer(r) for r in rows if r['look'] == 'flag' and len(r['judge']['fits']) == 2]
    print('which of the two', Counter('left' if a[2] == 0 else 'right' for a in two if a[0] == 'fit'))
    for name in ('skier', 'flag', 'second'):
        e = [r['judge']['err'] for r in rows if r['look'] == name and 'err' in r['judge']]
        print('steps off', name, 'across', sorted(Counter(a for a, _ in e).items()), 'down', sorted(Counter(b for _, b in e).items()))
    fake = [r for r in rows if r['name'] == 'second, not there' and r['judge']['kind'] != 'none']
    print('second, not there: a place the page takes for a partner', share([r for r in rows if r['name'] == 'second, not there'], lambda r: r in fake and abs(r['judge']['at'][0] - max(step(b)[0] for b in r['th']['flags'] if not gap(step(b), [r['box'][0], r['box'][1], 0, 79]) and step(b)[0] <= r['box'][2]) - 17) < 4))


if __name__ == '__main__':
    if sys.argv[2] == 'table':
        table()
    else:
        play(sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), sys.argv[6])
