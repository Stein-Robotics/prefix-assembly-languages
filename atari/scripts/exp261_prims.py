"""exp261: both games over one shared set of primitives. Every ADD/SUB/MUL/DIV reads its inputs and writes its result on one short number line.
How few numbers are enough? CPU, recorded readings, action agreement with the full programs.
Lines: small numbers exact up to `flat`, then steps growing by `ratio` up to about 160, with signs.
Predictions: about 50 numbers give 95% or more in Freeway and 90% or more in Pong; unrounded primitives 97% or more in both."""
import sys
from collections import Counter
from exp257_agree import Program, here, index, pong, freeway, json, Path, MOVES


def line(flat, ratio):
    v = list(range(flat + 1))
    while v[-1] < 160:
        v.append(max(v[-1] + 1, round(v[-1] * ratio)))
    return v


class Prims:
    def __init__(self, mags):
        self.mags, self.used = mags, dict(add=set(), mul=set())
        self.near = {x: min(mags, key=lambda m: (abs(m - x), m)) for x in range(0, 2000)} if mags else None

    def g(self, x):
        return x if self.near is None else self.near[min(abs(x), 1999)] * (1 if x >= 0 else -1)

    def plus(self, a, b):
        a, b = self.g(a), self.g(b)
        self.used['add'].add((a, b))
        return self.g(a + b)

    def times(self, a, b):
        a, b = self.g(a), self.g(b)
        self.used['mul'].add((a, b))
        return self.g(a * b)


def drive(p, st, see, tr=None):
    g = p.step(st, tr)
    try:
        q = next(g)
        while True:
            q = g.send(see(q))
    except StopIteration as e:
        return e.value[0]


if __name__ == '__main__':
    runs = json.loads(Path('results/exp254/testlook.json').read_text())['runs'][:4]
    for full, small, feeds in (('pong', 'pong-prims', [pong('timed')]), ('lookout', 'lookout-prims', [freeway(r) for r in runs])):
        feeds = [list(f) for f in feeds]
        ref = Program((here / f'{full}.pal').read_text(), index)
        want = []
        for f in feeds:
            st = {}
            want.append([drive(ref, st, s) for s in f])
        for name, mags in [('unrounded', None)] + [(f'flat {f} ratio {r}', line(f, r)) for f, r in ((20, 1.1), (12, 1.15), (10, 1.2), (8, 1.3), (6, 1.5))]:
            k = Prims(mags)
            p = Program((here / f'{small}.pal').read_text(), index, k.plus, k.times)
            ok = n = ran = 0
            mix = Counter()
            for f, w in zip(feeds, want):
                st = {}
                for s, y in zip(f, w):
                    tr = [] if n < 500 else None
                    x = drive(p, st, s, tr)
                    ran += len(tr or [])
                    ok += x == y
                    n += 1
                    mix[MOVES[y] + '>' + MOVES[x]] += x != y
            flip = sum(v for m, v in mix.items() if m in ('UP>DOWN', 'DOWN>UP'))
            print(small, name, 'opposite move', round(100 * flip / n, 2), 'numbers', 2 * len(mags) - 1 if mags else '-', 'agree', round(100 * ok / n, 2), 'lines run', ran / 500,
                  'pairs met add/mul', len(k.used['add']), len(k.used['mul']), dict(mix.most_common(3)))
    print('DONE')
