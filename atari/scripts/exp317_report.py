"""exp317: which look makes the wrong buttons, from the games' log (Mac or server, standard library). True places from the log's boxes. Args: x [file]
For every decision the page is run by Python on the cells it opened with and (a) the model's answers, (b) the true ones (the left flag of the next gate), (c) the true ones for one look only. Speed: how far the flags went up the screen in a decision."""
import json, sys
from collections import Counter, defaultdict
sys.path[:0] = ['scripts', 'wsp']
import exp310_page as T
from exp317_gate import step, gap
P = T.parse((T.HERE / 'skiing.pal').read_text())[0]
G = json.load(open(sys.argv[2] if len(sys.argv) > 2 else 'results/exp317/e317play.json'))['runs']
n, fix, kinds, speed, total = Counter(), Counter(), Counter(), defaultdict(list), 0
for g in G:
    held, L = {}, g['log']
    for i, r in enumerate(L):
        said = [(x[0], None if x[2][0] is None else (x[2][0] * 10 + x[2][1], x[2][3] * 10 + x[2][4])) for x in r['reads']]
        ski, flags = r['ski'], [step(b) for b in r['flags']]

        def eyes(true):
            def look(words, b):
                k = 'skier' if 'red' in words else 'flag' if b[2] == 0 else 'second'
                d = dict(said)
                if k in true or k not in d:
                    z = [step(ski)] if k == 'skier' and ski else sorted((z for z in flags if not gap(z, b)), key=lambda z: (z[1], z[0])) if k != 'skier' else []
                    return z[0] if z else None
                return d[k]
            return look
        run = lambda *t: T.run(P, held, eyes(t))
        mine, right = run(), run('skier', 'flag', 'second')
        total += 1
        n['as the log'] += mine[0]['slot'] == r['slot']
        if mine[0]['slot'] != right[0]['slot']:
            n['button unlike true eyes'] += 1
            cure = [k for k in ('skier', 'flag', 'second') if run(k)[0]['slot'] == right[0]['slot']]
            fix['+'.join(cure) or 'only together'] += 1
            for k, j in r['looks']:
                if k in cure:
                    kinds[k, j['kind']] += 1
        held = dict(mine[1])
        if i + 1 < len(L):
            up = [a[1] - b[1] for a in r['flags'] for b in L[i + 1]['flags'] if abs(a[0] - b[0]) <= 3 and 0 <= a[1] - b[1] <= 14 and a[1] > 70]
            if up:
                speed[g['seed']].append(min(up))
                j = dict((k, v) for k, v in r['looks'])
                speed['lost' if len(r['looks']) < 3 and ('flag' not in j or j['flag']['kind'] == 'none' or right[0]['slot'] != mine[0]['slot']) else 'steering'].append(min(up))
print('decisions', total, dict(n)); print('cured by the true answer of', fix.most_common()); print('its kinds', kinds.most_common(12))
m = lambda v: round(sum(v) / len(v), 2)
print('pixels a decision by seed', {g['seed']: (round(g['score']), m(speed[g['seed']]), round(sum(x <= 3 for x in speed[g['seed']]) / len(speed[g['seed']]), 2)) for g in G})
