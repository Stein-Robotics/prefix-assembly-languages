"""Freeway's first 900 frames, Claude models beside the program (the paper's Table 1a), from the kept files. Standard library only: python3 scripts/freeway_by_hand_table.py
The crossings of the Claude models and of always UP are read from results/freeway-by-hand/scores.json. With the emulator installed, `freeway_by_hand.py score <run>` counts them again from the kept buttons."""
import json
from pathlib import Path
from statistics import mean, stdev
load = lambda f: json.loads(Path('results', f).read_text())
s, seeds, FRAMES = load('freeway-by-hand/scores.json'), range(32100, 32112), 900
by = lambda rows, f: [f(next(r for r in rows if r['seed'] == k)) for k in seeds]
early = lambda r: sum(x > 0 and t < FRAMES for t, x in r['events'])
bare = [r for r in load('exp316/e316bareplay-freeway-one.json')['runs'] if r['arm'] == 'one-B-free']
assert all(r['score'] == 0 for r in bare)                          # none in the whole game, so none in its first frames
z = {'Claude Opus 5.6': by(s['opus'], lambda r: r['crossings']), 'Claude Sonnet 5.6': by(s['sonnet'], lambda r: r['crossings']),
     'PAL + SmolVLM-256M': by(load('exp315/e315play.json')['runs'], early), 'Claude Sonnet 5.5': by(s['sonnet55'], lambda r: r['crossings']),
     'Claude Sonnet 5': by(s['sonnet5'], lambda r: r['crossings']), 'Always UP': by(s['opus'], lambda r: r['always_up']), 'SmolVLM-256M, prompted': by(bare, lambda r: r['score'])}
show = lambda x, plus='': f'{mean(x):{plus}.2f} ({stdev(x) / len(x) ** .5:.2f})'
print(f'{"first 900 frames, 12 starts":26s} total  mean (s.e.)   less PAL, paired')
for name, x in z.items():
    d = [a - b for a, b in zip(x, z['PAL + SmolVLM-256M'])]
    print(f'{name:26s} {sum(x):5d}  {show(x):12s}  {show(d, "+") if any(d) else "-":14s} {x}')
print('turns', {k: sum(r['turns'] for r in s[k]) for k in s})
