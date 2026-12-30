"""Compares games the model has just played with recorded ones, decision by decision. Standard library.
Args: <new run> <recorded run>     names in results/crossing-pal/, for example: my-off cross-pal-off"""
import json, sys
from places import ROOT, load
new, old = (load(ROOT / f'results/crossing-pal/{n}.json') for n in sys.argv[1:3])
assert new is not old and sys.argv[1] != sys.argv[2], 'two different runs'
print('permit', new['permit'], old['permit'], '| same names and instructions:', new['program'] == old['program'])
recorded, bad = {g['seed']: g for g in old['runs']}, new['program'] != old['program'] or new['permit'] != old['permit']
KEYS = dict(readings='reads', button='slot', saved='saved', instructions='rows', state='true', all=None)
count, total = dict.fromkeys(KEYS, 0), 0
for g in new['runs']:
    a, b = g['log'], recorded[g['seed']]['log']
    bad |= len(a) != len(b) or g['summary'] != recorded[g['seed']]['summary'] or g['events'] != recorded[g['seed']]['events']
    for x, y in zip(a, b):
        total += 1
        for k, v in KEYS.items(): count[k] += x == y if v is None else x[v] == y[v]
print('games', len(new['runs']), '| decisions', total, '| equal:', ', '.join(f'{k} {v}' for k, v in count.items()))
print('scores', [g['summary']['score'] for g in new['runs']], 'recorded', [recorded[g['seed']]['summary']['score'] for g in new['runs']])
bad |= any(v != total for v in count.values())
print('DIFFERENT' if bad else 'EQUAL')
sys.exit(bad)
