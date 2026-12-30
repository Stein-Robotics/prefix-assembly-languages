"""The lamp in generated scenes against the lamp in play (the night's looks, results/crossing-pal/err2/visits-crossing-<a|b|e>.json `eye`; answers before the night, results/crossing-pal/error-model-2.json `looks`).
And the lamp's part of each program's bound: limit a look x looks at a red lamp from the kerb a game (bound/h). -> results/crossing-pal/bound/scenes/score.json"""
import json
from collections import Counter
from places import ROOT, load
B = ROOT / 'results/crossing-pal/bound'
t, out = load(B / 'scenes/table.json'), {}
night = Counter()
for x in 'abe':
    for is_night, colour, car, hut, _, _, bad, k in load(ROOT / f'results/crossing-pal/err2/visits-crossing-{x}.json')['eye']:
        if is_night: night[colour, car, hut, bad] += k
n = lambda colour, bad=None, **w: sum(k for (c, a, h, b), k in night.items() if c == colour and (bad is None or b == bad) and all(dict(car=a, hut=h)[q] == v for q, v in w.items()))
play = {f'{c}, {a}': [n(c, True, car=a), n(c, car=a)] for c in ('green', 'red') for a in ('car', 'no car')}
gen = {}
for what, sets in (('varied', 'main'), ('exact', 'xpilot')):
    for side in ('green', 'red'):
        for b, car in ((1, 'car'), (0, 'no car')):
            q = [t['sets'][f'{sets}-b{b}l{l}d0-{side}'] for l in (0, 1)]
            gen[f'{what}, {side}, {car}'] = [sum(z['wrong'] for z in q), sum(z['scenes'] for z in q)]
answers = Counter()
L = load(ROOT / 'results/crossing-pal/error-model-2.json')['looks']['lamp']
play_rows = {ph: Counter() for ph in L}
for ph, z in L.items():
    for a, b, k in z: play_rows[ph]['none' if a is None else str(a[0] * 10 + a[1])] += k
print('night by car', play); print('generated', gen); print('play, rows answered before the night', {k: v.most_common(7) for k, v in play_rows.items()})
for what in ('varied', 'exact'):
    for x in 'abce':
        h = load(B / f'h/{x}-{what}.json')['looks_a_game']
        k = h['red, at the kerb']; out[f'{x}, {what}'] = dict(looks=k, lamp=k * t[what]['limit'], in_3000_games=3000 * k * t[what]['limit'], at_highest_limit=3000 * k * t[what]['highest_limit_of_four'])
        print(x, what, out[f'{x}, {what}'])
(B / 'scenes/score.json').write_text(json.dumps(dict(night=play, generated=gen, play_rows=play_rows, lamp_part=out), indent=1))
