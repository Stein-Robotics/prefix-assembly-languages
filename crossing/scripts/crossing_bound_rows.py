"""cross-bound-rows, arm 1: how often a row is written wrong, from RANDOM PROGRAMS of the practice generator alone, and the bound it gives a program. CPU, numpy.
Args: limits    results/crossing-pal/err3/text/fresh.npz (18,234 pages with seed 77, never practised; right pages read once by the model) -> results/crossing-pal/bound/rows/limits.json
      bound     limits.json and bound/h/<x>-<how>.json -> rows/bound.json: Crossing A, B, C, E. No play is opened
      score     (after both are committed) the four Atari programs and Crossing against what play showed -> rows/score.json
CLASS of a row visit: its kind (jpos and jnot: jump; take: digit; save and look stand alone), its numbers (none among them; one beyond 10; else small), its place on the page in crossing_slips.py's bands (tokens 0, 150, 350, 600, 1000).
A visit is WRONG if any word of the row is (gap below 0). PROGRAM: neighbouring pages whose rows carry the same line names. A class with under 200 visits is NOT COVERED: listed, never given a figure.
LIMIT of a class, 95%, the program as the unit: the higher of (a) the 95th in a hundred of 2,000 resamplings of whole programs and (b) the Poisson limit on wrong / d out of visits / d, d = how many times wider the programs' counts spread than chance (at least 1; from the class with 10 wrong rows or more,
else from its kind, else from all rows). It bounds the AVERAGE over programs and names drawn at random, not one program.
QUANTILE over programs (the rate 95% of random programs stay under): one factor for a whole program, gamma with mean 1, its shape by maximum likelihood on the programs' totals against what their classes expect; and, apart from it, a factor for each row by itself, shape by the same means on (program, row). The higher of
the two resulting 95th places of a program's sum, by 100,000 draws, on the limits.
BOUND in red steps a game = sum over rows of visits x limit x h. h worst: every wrong row takes its most harmful form. h weighed: by the sorts of slip seen on the random pages for that kind (a wrong value or yes/no, a wrong name, else the worst), half a slip added to each."""
import json, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from math import lgamma
from places import ROOT
OUT, TEXT = ROOT / 'results/crossing-pal/bound', ROOT / 'results/crossing-pal/err3/text'
OPS = 'set add times flip size quarter jpos jnot take save look'.split()
KIND = dict(jpos='jump', jnot='jump', take='digit')
BINS, SORT = (0, 150, 350, 600, 1000), {0: 'name', 2: 'name', 3: 'value', 4: 'value', 5: 'value', 6: 'value', 1: 'worst', 7: 'worst'}
load = lambda p: json.loads(Path(p).read_text())


gammaln = lambda x: np.array([lgamma(v) for v in np.atleast_1d(x)])


def limit95(k):
    """the mean at which k (whole or not) or fewer is seen with chance .05: the 95th place of a gamma of shape k + 1"""
    x = np.linspace(0, k + 12 * (k + 1) ** .5 + 12, 200001)[1:]
    f = np.exp(k * np.log(x) - x - lgamma(k + 1)); c = np.cumsum(f)
    return float(x[np.searchsorted(c / c[-1], .95)])


def data(which='fresh'):
    from crossing_rates import NUM
    assert len(NUM) == 53
    size = np.array([int(v is not None and abs(v) > 10) for v in NUM] + [2, 0])           # book, none, not there
    z = dict(np.load(TEXT / f'{which}.npz'))
    num = np.where((np.stack([size[z[k]] for k in ('u0', 'u1', 'y')]) == 2).any(0), 2, np.stack([size[z[k]] for k in ('u0', 'u1', 'y')]).max(0))
    kinds = sorted({KIND.get(o, o) for o in OPS})
    kind = np.array([kinds.index(KIND.get(o, o)) for o in OPS])[z['op']]
    band = np.searchsorted(BINS, z['at'], 'right') - 1
    cls = kind * 15 + num * 5 + band
    # programs
    prog, now, n = np.zeros(len(z['lines']), int), {}, -1
    cut = np.searchsorted(z['page'], np.arange(len(z['lines']) + 1))
    for p in range(len(z['lines'])):
        a = dict(zip(z['row'][cut[p]:cut[p + 1]].tolist(), z['w_line'][cut[p]:cut[p + 1]].tolist()))
        both = [r for r in a if r in now]
        if p == 0 or z['lines'][p] != z['lines'][p - 1] or not both or any(a[r] != now[r] for r in both): n += 1; now = {}
        now |= a; prog[p] = n
    names = [(kinds[c // 15], ('small', 'large', 'none')[c // 5 % 3], int(c % 5)) for c in range(15 * len(kinds))]
    return dict(cls=cls, bad=z['gap'] < 0, prog=prog[z['page']], row=z['row'].astype(int), names=names, sort=z['kind'], pages=len(z['lines']))


def spread(n, k):
    p = k.sum() / n.sum(); keep = n > 0; n, k = n[keep], k[keep]
    return max(1., float(((k - p * n) ** 2).sum() / (n.sum() * p * (1 - p)) * len(n) / (len(n) - 1)))


def shape(e, k):
    """k ~ Poisson(e x factor), factor gamma with mean 1 -> its shape"""
    e, k = e[e > 0], k[e > 0]
    kk, inv = np.unique(k, return_inverse=True)
    f = lambda la: -(gammaln(kk + np.exp(la))[inv] - gammaln(np.exp(la)) + np.exp(la) * (la - np.log(np.exp(la) + e)) + k * (np.log(e) - np.log(np.exp(la) + e))).sum()
    grid = np.linspace(-9, 5, 141); best = grid[np.argmin([f(x) for x in grid])]
    fine = np.linspace(best - .1, best + .1, 41)
    return float(np.exp(fine[np.argmin([f(x) for x in fine])]))


def limits():
    d = data(); C, J = len(d['names']), d['prog'].max() + 1
    n, k = (np.bincount(d['prog'] * C + d['cls'], w, J * C).reshape(J, C) for w in (None, d['bad'].astype(float)))
    kind = np.array([x[0] for x in d['names']]); all_d = spread(n.sum(1), k.sum(1))
    byk = {}
    for q in sorted(set(kind)):
        a, b = n[:, kind == q].sum(1), k[:, kind == q].sum(1)
        byk[q] = spread(a, b) if b.sum() >= 10 else all_d
    r = np.random.default_rng(117); tot, wrong = np.zeros((2000, C)), np.zeros((2000, C))
    for t in range(2000):
        w = np.bincount(r.integers(0, J, J), minlength=J).astype(float); tot[t], wrong[t] = w @ n, w @ k
    rows = {}
    for c, name in enumerate(d['names']):
        N, K = n[:, c].sum(), k[:, c].sum()
        if not N: continue
        s = spread(n[:, c], k[:, c]) if K >= 10 else byk[name[0]]
        pois = limit95(K / s) * s / N
        boot = float(np.percentile(wrong[:, c] / np.maximum(tot[:, c], 1), 95))
        rows['|'.join(map(str, name))] = dict(visits=int(N), programs=int((n[:, c] > 0).sum()), wrong=int(K), rate=K / N, spread=s, limit=max(pois, boot), covered=bool(N >= 200))
    p = k.sum(0) / np.maximum(n.sum(0), 1)
    a_prog = shape(n @ p, k.sum(1))
    u, at = np.unique(d['prog'] * 100 + d['row'], return_inverse=True)
    a_row = shape(np.bincount(at, p[d['cls']]), np.bincount(at, d['bad'].astype(float)))
    sorts = {q: dict(Counter(SORT[int(s)] for s in d['sort'][d['bad'] & (kind[d['cls']] == q)])) for q in sorted(set(kind))}
    draw = r.gamma(a_prog, 1 / a_prog, 10 ** 6)
    by = k.sum(1)[np.argsort(-k.sum(1))]
    res = dict(pages=d['pages'], programs=int(J), visits=int(n.sum()), wrong=int(k.sum()), spread_all=all_d, spread_by_kind=byk, shape_program=a_prog, shape_row=a_row, classes=rows, sorts=sorts,
               lottery=dict(over_10_times=float((draw > 10).mean()), over_3_times=float((draw > 3).mean()), factor_95=float(np.percentile(draw, 95)), programs_with_a_wrong_row=float((k.sum(1) > 0).mean()), programs_that_hold_half=float((np.cumsum(by) < by.sum() / 2).sum() + 1) / J))
    z = data('practised'); res['practised_pages'] = dict(visits=len(z['bad']), wrong=int(z['bad'].sum()))
    (OUT / 'rows').mkdir(parents=True, exist_ok=True); (OUT / 'rows/limits.json').write_text(json.dumps(res, indent=1))
    print({q: v for q, v in res.items() if q != 'classes'})
    for q, v in rows.items(): print(q, v['visits'], v['wrong'], f"{1e6 * v['rate']:.0f} limit {1e6 * v['limit']:.0f} a million, spread {v['spread']:.1f}", '' if v['covered'] else 'NOT COVERED')


def one(rows, L, h):
    """rows of an h file -> mean and limit of its sum a game, 95th place over programs, what is not covered"""
    r, mean, top, part, out = np.random.default_rng(118), 0., 0., defaultdict(float), Counter()
    for q in rows:
        c = L['classes'].get(f"{q['kind']}|{q['numbers']}|{q['place']}")
        if c is None or not c['covered']: out[f"row {q['row'] + 1} {q['text']} ({q['numbers']}, place {q['place']})"] += q['visits']; continue
        s = L['sorts'][q['kind']]; w = {k: s.get(k, 0) + .5 for k in ('value', 'name', 'worst')}
        hh = dict(rows=1., worst=q['worst'], weighed=sum(w[k] * q[k] for k in w) / sum(w.values()))[h]
        mean += q['visits'] * c['rate'] * hh; top += q['visits'] * c['limit'] * hh; part[q['row']] += q['visits'] * c['limit'] * hh
    v = np.array(list(part.values()))
    a = np.percentile(r.gamma(L['shape_program'], 1 / L['shape_program'], 10 ** 5), 95) * top
    b = np.percentile(r.gamma(L['shape_row'], 1 / L['shape_row'], (10 ** 5, len(v))) @ v, 95)
    big = sorted(part.items(), key=lambda x: -x[1])[:5]
    return dict(central=mean, bound=top, quantile=float(max(a, b)), quantile_program_factor=float(a), quantile_row_factor=float(b), largest_rows=[[i + 1, x] for i, x in big], not_covered={k: round(x, 2) for k, x in out.items()})


def bound():
    L, res = load(OUT / 'rows/limits.json'), {}
    for f in sorted((OUT / 'h').glob('*.json')):
        z = load(f); res[f.stem] = {h: one(z['rows'], L, h) for h in ('rows', 'worst', 'weighed')}
        for h, v in res[f.stem].items(): print(f.stem, h, 'in 3,000 games: central', round(3000 * v['central'], 1), 'bound', round(3000 * v['bound'], 1), 'quantile', round(3000 * v['quantile'], 1), 'largest', [(i, round(3000 * x, 1)) for i, x in v['largest_rows']][:4], 'not covered', v['not_covered'])
    (OUT / 'rows/bound.json').write_text(json.dumps(res, indent=1))


def score():
    import crossing_slips as S
    d, *_ = S.load(); L, res = load(OUT / 'rows/limits.json'), {}
    for src in sorted({s for s, *_ in d['bands']}):
        rows = [dict(row=0, text='', kind=KIND.get(op, op), numbers=c, place=b, visits=k) for s, op, c, b, k in d['bands'] if s == src]
        mean = top = miss = 0.; by, out = defaultdict(lambda: [0., 0.]), Counter()
        for q in rows:
            c = L['classes'].get(f"{q['kind']}|{q['numbers']}|{q['place']}")
            if c is None or not c['covered']: miss += q['visits']; out[f"{q['kind']}|{q['numbers']}|{q['place']}"] += q['visits']; continue
            mean += q['visits'] * c['rate']; top += q['visits'] * c['limit']; by[q['kind']][0] += q['visits'] * c['limit']
        slips = [s for s in d['slips'] if s['src'] == src]
        for s in slips: by[KIND.get(s['op'], s['op'])][1] += 1
        res[src] = dict(rows_run=sum(q['visits'] for q in rows), seen=len(slips), central=mean, bound=top, quantile=top * L['lottery']['factor_95'], holds=len(slips) <= top, times=top / max(len(slips), 3), not_covered=miss, not_covered_classes=out, by_kind={k: [round(a, 1), int(b)] for k, (a, b) in by.items()})
        print(src, {k: v for k, v in res[src].items()})
    (OUT / 'rows/score.json').write_text(json.dumps(res, indent=1))


if __name__ == '__main__': dict(limits=limits, bound=bound, score=score)[sys.argv[1]](); print('DONE')
