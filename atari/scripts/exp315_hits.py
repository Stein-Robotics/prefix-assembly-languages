"""exp315: every hit of the model's 12 games of exp310 (or of another run) with the car that hit, from the replay's true places. JSON only, on the Mac.
Args: [games json] [replay json]
The car that hit = the car nearest to the chicken at the last decision before it goes down. Looked at: the 6 decisions before the hit, from the one 6 earlier to the one just before."""
import json, sys
from collections import Counter
from pathlib import Path
mine, sys.argv = sys.argv[1:], ['x', 'none']
sys.path[:0] = ['scripts', 'wsp']
import exp315_gate as G
games = json.loads(Path(mine[0] if mine else G.PLAYED).read_text())['runs']
true = json.loads(Path(mine[1] if mine else 'results/exp315/replay.json').read_text())
why, lanes, total, rep = Counter(), Counter(), 0, Counter()
for g, r in zip(games, true):
    log, prev, ans = g['log'], {}, []
    for d, things in zip(log, r['things']):
        ans.append({k: (box, G.sort_answer(k, box, things, dg)) for k, box, dg in d['reads']})
    for a, b in zip(ans, ans[1:]):                                 # how often a wrong look is wrong again at the next decision, beside how often any look is wrong
        for k in G.KINDS[:2]:
            if k in a and k in b:
                rep[k, a[k][1][0] != 'on', b[k][1][0] != 'on'] += 1
    for i in G.hits([d['hen'] for d in log]):
        total += 1
        things = r['things'][i - 1]
        hen = G.hen_of(things)
        car = min(G.cars(things), key=lambda c: max(0, abs(c[2] - hen[2]) - 3) + 2 * max(0, abs(c[3] - hen[3]) - 3) + .01 * abs(c[3] - hen[3]))
        lane = car[1]
        lanes[lane] += 1
        span = range(max(0, i - 6), i)
        lost = sum(ans[j]['hen'][1][0] != 'on' for j in span)
        asked = seen = 0
        first_wrong = [j - i for j in span if ans[j]['hen'][1][0] != 'on']
        for j in span:
            c = next((t for t in G.cars(r['things'][j]) if t[1] == lane), None)
            here = False
            for k in ('ahead', 'beside'):
                if c and k in ans[j]:
                    box, a = ans[j][k]
                    if box[0] <= c[3] <= box[1] and box[2] <= c[2] <= box[3]:
                        asked += 1 if not here else 0
                        here = True
                        o = G.order(k, box, r['things'][j])
                        hit = a[0] == 'on' and G.meant(k, box, r['things'][j]) is c or a[0] == 'car' and a[1] < len(o) and o[a[1]] is c
                        seen += bool(hit)
        c_off = sum(log[j]['c'] is not None and log[j]['asked'] is not None and log[j]['c'] != log[j]['asked'] for j in span)
        n = len(span)
        if lost >= 4: k = 'the chicken not read in 4 or more of the 6 decisions before'
        elif lost >= 1 and first_wrong[0] >= -3 and asked >= n - 1: k = 'the chicken lost only in the last 3, the car asked for all the time'
        elif asked <= n // 2: k = 'the car that hit was in no field asked in half of them or more, lane row wrong' if c_off >= 2 else 'the car that hit was in no field asked in half of them or more, lane row right'
        elif seen <= asked // 2: k = 'asked for, but misread in half of the looks or more'
        else: k = 'the car that hit was asked for and read'
        why[k] += 1
print('hits', total, 'by the lane of the car that hit', dict(sorted(lanes.items())))
for k, v in why.most_common():
    print(f'  {v:4d}  {100 * v / total:4.0f}%  {k}')
for k in G.KINDS[:2]:
    a, b = rep[k, True, True], rep[k, True, False]
    c, d = rep[k, False, True], rep[k, False, False]
    print(k, 'wrong again after a wrong look %', round(100 * a / (a + b), 1), '; wrong after a right one %', round(100 * c / (c + d), 1))
