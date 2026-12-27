"""exp309: a finished play file in numbers, on the Mac, no model. Args: <result file> [cut]   cut: the screen was cut to rows 34 to 194 (arms A and B)
Beside every score, what Python still does: scripts/exp309_play.py, first lines."""
import json, sys
from collections import Counter
from pathlib import Path
d, H = json.loads(Path(sys.argv[1]).read_text()), 160 if 'cut' in sys.argv else 210
p, runs = d['program'], d['runs']
z = [l for r in runs for l in r['log']]
mean = lambda x: 100 * sum(x) / max(1, len(x))
se = lambda x: (sum((a - sum(x) / len(x)) ** 2 for a in x) / (len(x) - 1) / len(x)) ** .5
own = {c: x for x, c in p['names'].items()}
show = lambda i: 'end' if i >= len(p['rows']) else ' '.join([p['rows'][i][0], *(str(own[x[1]] if x[0] == 'c' else x[1]) if type(x) is list else str(own[x]) for x in p['rows'][i][1:4] if x is not None)])
at = lambda d, k: (((d[3 * k] * 10 + d[3 * k + 1]) + (d[3 * k + 2] + .5) / 4) / 80)
off = lambda d, xy: max(abs(at(d, 0) * 160 - xy[0]), abs(at(d, 1) * H - xy[1]))
points = [(sum(e[1] > 0 for e in r['events']), sum(e[1] < 0 for e in r['events'])) for r in runs]
f, a = map(sum, zip(*points))
print('games', len(runs), 'decisions', len(z), 'points for / against', f, a, 'share', round(100 * f / (f + a), 1), 'of all points (no verdict)')
good = lambda l: not l['slips'] and l['end'] == 'done'
for what, g in (('all', z), ('ball there', [l for l in z if l['xy'][0]]), ('no ball', [l for l in z if not l['xy'][0]])):
    print(f'{what}: {len(g)} button as from its own digits {mean([l["slot"] == l["own"] for l in g]):.2f}, page whole {mean([good(l) for l in g]):.1f}, button as from the true digits {mean([l["slot"] == l["colours"] for l in g]):.1f}, no legal button {sum(l["slot"] not in (1, 2, 3) for l in g)}, saved cells right {mean([l["as_program"] for l in g]):.2f}')
b = [mean([l['slot'] == l['own'] for l in r['log']]) for r in runs]
print('button by game', [round(x, 1) for x in b], 'mean', round(sum(b) / len(b), 2), 'se', round(se(b), 2))
full = lambda l: l['seen'][1] == 16 if type(l['seen']) is list else True
for k, t in enumerate(('ball', 'pad')):
    for what, g in (('', [l for l in z if l['xy'][k]]),) + ((('whole', [l for l in z if l['xy'][k] and full(l)]), ('partly hidden', [l for l in z if l['xy'][k] and not full(l)])) if k and H == 210 else ()):
        o = [None if not l[t] or l[t][0] is None else off(l[t], l['xy'][k]) for l in g]
        print(t, what, len(g), 'within 2 pixels', round(mean([x is not None and x <= 2 for x in o]), 1), 'none', round(mean([x is None for x in o]), 2), '2 to 8', round(mean([x is not None and 2 < x <= 8 for x in o]), 1), 'farther than 8', round(mean([x is not None and x > 8 for x in o]), 2))
        n = [mean([l[t] and l[t][0] is not None and off(l[t], l['xy'][k]) <= 2 for l in r['log'] if l['xy'][k]]) for r in runs]
        print('   by game se', round(se(n), 2)) if not what else None
g = [l for l in z if not l['xy'][0]]
print('no ball:', len(g), 'answered none', round(mean([bool(l['ball']) and l['ball'][0] is None for l in g]), 1))
c, w = Counter(l['slips'][0][0] for l in z if l['slips']), Counter(l['slips'][0][0] for l in z if l['slips'] and l['slot'] != l['own'])
eg, pl = {}, {}
for l in z:
    if l['slips']:
        s = l['slips'][0]
        eg.setdefault(s[0], Counter())[(s[1], s[2])] += 1
        pl.setdefault(s[0], []).append(s[3] if len(s) > 3 else None)
print('pages with a slip', sum(c.values()), 'wrong buttons', sum(l['slot'] != l['own'] for l in z), 'tokens a page, median and most', sorted(l['length'] for l in z)[len(z) // 2], max(l['length'] for l in z))
for i, n in c.most_common(12):
    x = sorted(v for v in pl[i] if v is not None)
    print('  row', i, show(i), '| pages', n, 'wrong buttons', w[i], '| place, median', x[len(x) // 2] if x else '-', '|', eg[i].most_common(2))
x = Counter(l['slips'][0][3] // 200 * 200 for l in z if l['slips'] and len(l['slips'][0]) > 3)
print('first slips by place on the page', sorted(x.items()))
print('digits lost to other words of the vocabulary', sum(len(l['lost']) for l in z), 'looks answered', sum(bool(l[t]) for l in z for t in ('ball', 'pad')))
