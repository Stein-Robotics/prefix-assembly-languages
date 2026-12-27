"""exp316: the model's long Pong games in numbers, on the Mac, no model. Args: <run> [check <other run or file of exp309>]
Reads results/exp316/<run>.json and <run>-log/*.jsonl.gz one line at a time. `check`: no decision lost or doubled; with exp309's play file, the first turns' buttons beside its own."""
import gzip, json, sys
from collections import Counter, defaultdict
from pathlib import Path
OUT, run = Path('results/exp316'), sys.argv[1]
d = json.loads((OUT / f'{run}.json').read_text())
p, runs, K = d['program'], d['runs'], {k: i for i, k in enumerate(d['keys'])}
pc = lambda a, b: round(100 * a / max(1, b), 2)
own = {c: x for x, c in p['names'].items()}
show = lambda i: 'end' if i >= len(p['rows']) else ' '.join([p['rows'][i][0], *(str(own[x[1]] if x[0] == 'c' else x[1]) if type(x) is list else str(own[x]) for x in p['rows'][i][1:4] if x is not None)])


def lines():
    for f in sorted((OUT / f'{run}-log').glob('*.jsonl.gz')):
        with gzip.open(f, 'rt') as z:
            for l in z:
                yield json.loads(l)


def share(points):
    f, g = [a for a, _ in points], [b for _, b in points]
    s, n = sum(f) / max(1, sum(f) + sum(g)), len(points)
    return round(100 * s, 1), round(100 * (sum((a - s * (a + b)) ** 2 for a, b in points) * n / max(1, n - 1)) ** .5 / max(1, sum(f) + sum(g)), 1)


points = [(sum(x > 0 for _, x in r['events']), sum(x < 0 for _, x in r['events'])) for r in runs]
print('games', len(runs), 'turns', d['turns'], 'points', *map(sum, zip(*points)), 'share, error over games', *share(points), 'over', sum(r['done'] for r in runs), 'ahead', sum(a > b for a, b in points), 'saves', len(runs[0]['saves']))
z = [r['score'] for r in runs if r['done']]
print('finished games', len(z), 'won', sum(x > 0 for x in z), 'mean score', round(sum(z) / max(1, len(z)), 2), '(favours lopsided games: they end first)')
print('by game', [(r['seed'], *q, r['frames'], 'over' if r['done'] else 'cut') for r, q in zip(runs, points)])
if 'check' in sys.argv:
    have, slot = Counter(), {}
    for l in lines():
        have[l[0], l[1]] += 1; slot[l[0], l[1]] = l[3]
    want = {(t, i) for i, r in enumerate(runs) for t in range(r['n']['decisions'])}
    print('CHECK decisions', len(have), 'doubled', sum(v > 1 for v in have.values()), 'lost', len(want - set(have)), 'too many', len(set(have) - want), 'counters', sum(r['n']['decisions'] for r in runs))
    other = json.loads(Path(sys.argv[3]).read_text())['runs']
    at = {r['seed']: r['log'] for r in other}
    a = [(t, slot[t, i] == at[r['seed']][t]['slot']) for i, r in enumerate(runs) if r['seed'] in at for t in range(d['turns']) if (t, i) in slot]
    print('buttons as in', sys.argv[3], sum(x for _, x in a), 'of', len(a), '| first 60 turns', sum(x for t, x in a if t < 60), 'of', sum(t < 60 for t, _ in a), '| first unlike turn', min([t for t, x in a if not x], default=None))
    sys.exit()
val = lambda q: ((q[0] * 10 + q[1] + (q[2] + .5) / 4) * 2, (q[3] * 10 + q[4] + (q[5] + .5) / 4) * 2.625)
step = lambda xy: (min(79, int(xy[0] / 2)), min(79, int(xy[1] / 2.625)))
ev = [sorted(r['events']) for r in runs]
S, rows, wrongrow, eg, why, prev, far = defaultdict(Counter), Counter(), Counter(), defaultdict(Counter), Counter(), {}, Counter()
for l in lines():
    g = l[K['game']]
    n = runs[g]['n']['decisions']
    mine = sum(x > 0 and f < l[K['frame']] for f, x in ev[g])
    seen = l[K['seen']]
    same, right = l[K['slot']] == l[K['own']], l[K['slot']] == l[K['colours']]
    off = {}
    for t, w in (('ball', None), ('pad', seen[1])):
        xy, a = l[K[t + '_xy']], l[K[t]]
        if xy:
            off[t] = 99 if not a or a[0] is None else max(abs(val(a)[0] - xy[0]), abs(val(a)[1] - xy[1]))
    for k in ('all', f'quarter {4 * l[0] // n + 1}', f'own score {"0-9" if mine < 10 else "10-19" if mine < 20 else "20"}'):
        c = S[k]
        c['n'] += 1; c['same'] += same; c['whole'] += l[K['whole']]; c['true'] += right; c['illegal'] += l[K['slot']] not in (1, 2, 3); c['saved'] += l[K['as_program']]
        if 'ball' in off:
            c['ball'] += 1; c['ball2'] += off['ball'] <= 2
        else:
            c['no ball'] += 1; c['none said'] += bool(l[K['ball']]) and l[K['ball']][0] is None
        if 'pad' in off:
            w = 'pad' if seen[1] == 16 else 'hid'
            c[w] += 1; c[w + '2'] += off['pad'] <= 2
    rowoff = tuple(None if t not in off or off[t] == 99 else l[K[t]][3] * 10 + l[K[t]][4] - step(l[K[t + '_xy']])[1] for t in ('ball', 'pad'))
    if not right:                                                  # why the button is not the one of the true digits
        was = prev.get(g, (None, None))
        why['program row (not from its own digits)' if not same else 'ball or paddle none or over 8 pixels off, now or before' if any(o is None or abs(o) > 3 for t, o in zip(off, rowoff)) or None in was else 'all four rows exact' if not any(rowoff) and not any(was) else
            'only the rows of the decision before off' if not any(rowoff) else 'a row off now'] += 1
        why['  of these the ball row off now or before'] += bool(rowoff[0] or was[0])
    prev[g] = rowoff
    if l[K['slips']]:
        s = l[K['slips']][0]
        rows[s[0]] += 1; wrongrow[s[0]] += not same; eg[s[0]][s[1], s[2]] += 1
for k in sorted(S):
    c = S[k]
    print(f'{k}: decisions {c["n"]} | own digits {pc(c["same"], c["n"])} | true digits {pc(c["true"], c["n"])} | page whole {pc(c["whole"], c["n"])} | no legal {c["illegal"]} | saved right {pc(c["saved"], c["n"])} | ball {pc(c["ball2"], c["ball"])} | paddle whole {pc(c["pad2"], c["pad"])} | hidden {pc(c["hid2"], c["hid"])} of {c["hid"]} | none when no ball {pc(c["none said"], c["no ball"])}')
print('why not the button of the true digits:', why.most_common())
print('wrong buttons by first slip')
for i, n in rows.most_common(8):
    print('  row', i, show(i), '| pages', n, 'wrong buttons', wrongrow[i], '|', eg[i].most_common(2))
for q in range(4):                                                 # points by quarter of each game's frames
    print('quarter', q + 1, 'points', *map(sum, zip(*[(sum(x > 0 for f, x in e if 4 * f // (r['frames'] + 1) == q), sum(x < 0 for f, x in e if 4 * f // (r['frames'] + 1) == q)) for r, e in zip(runs, ev)])))
