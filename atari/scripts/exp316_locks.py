"""exp316: the losing streaks at the end of the model's long Pong games, from its log, on the Mac. Args: <run>. A lock: the paddle has not moved for 100 decisions or more"""
import gzip, json, sys
from collections import Counter
from pathlib import Path
O = Path('results/exp316'); run = sys.argv[1]
d = json.loads((O / f'{run}.json').read_text()); K = {k: i for i, k in enumerate(d['keys'])}; R = d['runs']
cur, locks, base = {}, [], Counter()
top = Counter()
score = lambda g, f, s: sum((x > 0) == s for t, x in R[g]['events'] if t < f)
for p in sorted((O / f'{run}-log').glob('*.gz')):
    for l in map(json.loads, gzip.open(p, 'rt')):
        g, f, xy = l[1], l[2], l[K['pad_xy']]
        a = l[K['pad']]
        a = 'none' if not a or a[0] is None else ''.join(map(str, a))
        c = cur.get(g)
        if not (c and xy and c['y'] == xy[1]):
            if c and c['n'] >= 100: locks.append(c)
            cur[g] = c = dict(g=g, y=xy and xy[1], f0=f, n=0, read=Counter(), slot=Counter(), whole=l[K['seen']][1], ball=0, row=Counter())
        c['n'] += 1; c['f1'] = f; c['read'][a] += 1; c['slot'][l[3]] += 1; c['ball'] += l[K['ball_xy']] is not None
        if xy and l[K['seen']][1] < 16 and xy[1] < 45:             # at the top wall: what is read, by my own score
            m = score(g, f, True)
            top[m, 'n'] += 1; top[m, 'none'] += a == 'none'
locks += [c for c in cur.values() if c['n'] >= 100]
ends = Counter()
for c in sorted(locks, key=lambda c: (c['g'], c['f0'])):
    ev = [x for t, x in R[c['g']]['events'] if c['f0'] <= t <= c['f1'] + 2]
    print(R[c['g']]['seed'], 'frames', c['f0'], c['f1'], 'decisions', c['n'], 'paddle row', c['y'], 'pixels seen', c['whole'], 'score at start', score(c['g'], c['f0'], True), score(c['g'], c['f0'], False), 'points in it', sum(x > 0 for x in ev), sum(x < 0 for x in ev), 'read', c['read'].most_common(2), 'button', dict(c['slot']), 'ball there', c['ball'])
    ends['for'] += sum(x > 0 for x in ev); ends['against'] += sum(x < 0 for x in ev); ends['decisions'] += c['n']
print('all locks', len(locks), dict(ends))
F, A = sum(x > 0 for r in R for _, x in r['events']), sum(x < 0 for r in R for _, x in r['events'])
print('points outside the locks', F - ends['for'], A - ends['against'], 'share', round(100 * (F - ends['for']) / (F + A - ends['for'] - ends['against']), 1))
print('paddle half hidden at the top wall, by own score: looks, none %', {m: (top[m, 'n'], round(100 * top[m, 'none'] / top[m, 'n'], 1)) for m in sorted({m for m, _ in top})})
