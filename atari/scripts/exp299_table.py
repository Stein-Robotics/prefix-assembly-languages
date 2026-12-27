"""exp299: every table, from the result files (plain Python, on the Mac). python3 scripts/exp299_table.py > results/exp299/table.txt"""
import json
from pathlib import Path
OUT = Path('results/exp299')
load = lambda n: json.loads((OUT / f'{n}.json').read_text()) if (OUT / f'{n}.json').exists() else None
pc = lambda x: '   -' if not x else f'{100 * sum(map(bool, x)) / len(x):5.1f}'
mid = lambda b: [(b[0] + b[2]) / 2, (b[1] + b[3]) / 2]
on = lambda p, m, s, pad=1: p is not None and abs(p[0] - m[0]) <= s[0] / 2 + pad and abs(p[1] - m[1]) <= s[1] / 2 + pad
on_box = lambda p, b, pad=1: on(p, mid(b), [b[2] - b[0], b[3] - b[1]], pad)
near = lambda p, m, d=2: p is not None and max(abs(p[0] - m[0]), abs(p[1] - m[1])) <= d
import sys
NAMES = sys.argv[1:] or ['e299probe', 'enc', 'lm']                      # a trial: exp299_table.py e299tryprobe-few e299tryenc
probe, arms = load(NAMES[0]), {a: load(a) for a in NAMES[1:]}
arms = {a: r for a, r in arms.items() if r}


def line(rows):
    """rows: cases joined with answers -> the figures of one line"""
    tw = [r for r in rows if r['group'] == 'field' and r['t'] and r['twins']]
    al = [r for r in rows if r['group'] == 'field' and r['t'] and not r['twins']]
    em = [r for r in rows if r['group'] == 'field' and not r['t']]
    hit = lambda r: on(r['st'], r['t'], r['ts'])
    out = [f'{len(tw):5d}', pc([hit(r) for r in tw]), pc([near(r['st'], r['t']) for r in tw]), pc([not hit(r) and any(on_box(r['st'], b) for b in r['twins']) for r in tw]), pc([r['st'] is None for r in tw]),
           pc([hit(r) for r in al]), pc([r['st'] is None for r in em])]
    for g in ('plain wide', 'plain old'):
        z = [r for r in rows if r['group'] == g and r['t']]
        out += [pc([hit(r) for r in z]), pc([near(r['st'], r['t']) for r in z])]
    return ' '.join(out)


HEAD = 'twinned  on it  in 2px  a twin   none | alone on | empty: none | plain wide: on, 2px | plain old: on, 2px'
print('exp299: a field of view by number. Made-up scenes, 2,000 fixed cases; per cent. One training seed an arm.')
print('twinned = the target is there and at least one twin with its words stands outside the field. alone = no twin. empty = nothing with the words inside the field (`none` is right).\n')
print('1. By step (practised pairs, then unseen pairs)')
print(f'{"":28s}{HEAD}')
if probe:
    for s in ('practised', 'unseen'):
        print(f'{"look3000, own page, no field":22s} {s[:5]:5s} ' + line([dict(c, **r) for c, r in zip(probe['cases'], probe['own']) if c['set'] == s]))
for a, res in arms.items():
    for step in sorted(res['at'], key=int):
        for s in ('practised', 'unseen'):
            print(f'{a:4s} step {step:>5s}           {s[:5]:5s} ' + line([dict(c, **r) for c, r in zip(res['cases'], res['at'][step]) if c['set'] == s]))
    if 'rule' in res:
        print(f'   {a}: the stop rule at 2,000: on the thing meant {res["rule"]["on_target"]}, ' + ('stopped' if res['rule']['stopped'] else 'goes on'))
    for step, w in sorted(res.get('watch', {}).items(), key=lambda x: int(x[0])):
        print(f'   {a} watch {step}: on it {w["on_target"]}, a twin {w["on_a_twin"]}, none when empty {w["none_when_empty"]} (300 practised field cases)')

print('\n2. The last scored step, twinned cases of both sets, by what varies (n, on it, within 2 pixels, a twin taken, none)')
cuts = [('twins 1 to 2', lambda r: len(r['twins']) <= 2), ('twins 3 to 6', lambda r: 3 <= len(r['twins']) <= 6), ('twins 7 to 10', lambda r: 7 <= len(r['twins']) <= 10), ('twins 11 or more', lambda r: len(r['twins']) >= 11),
        ('a twin in the target\'s image token', lambda r: r['twin_token']), ('no twin in its token', lambda r: not r['twin_token']),
        ('nearest twin under 6 pixels outside', lambda r: r['twin_off'] < 6), ('nearest twin 6 to 20 outside', lambda r: 6 <= r['twin_off'] < 20), ('nearest twin 20 or more outside', lambda r: r['twin_off'] >= 20),
        ('band 3 to 5 eightieths', lambda r: r['width'] < 6), ('band 6 to 9', lambda r: 6 <= r['width'] < 10), ('band 10 to 24', lambda r: 10 <= r['width'] < 25), ('band 25 or more', lambda r: r['width'] >= 25),
        ('rows only', lambda r: r['kind'] == 'rows'), ('columns only', lambda r: r['kind'] == 'cols'), ('rows and columns', lambda r: r['kind'] == 'box'),
        ('a line crosses the target', lambda r: r['crossed']), ('no line crosses it', lambda r: not r['crossed']), ('target under 3 pixels inside', lambda r: r['depth'] < 3),
        ('wide colours', lambda r: r['wide']), ('old colours', lambda r: not r['wide']), ('a twin is clutter or a digit', lambda r: r['clutter_twin']), ('target cut by the edge', lambda r: r['cut_target']),
        ('one word in the line', lambda r: len(r['words']) == 1), ('two or more words', lambda r: len(r['words']) > 1)]
for a, res in arms.items():
    step = max(res['at'], key=int)
    rows = [dict(c, **r) for c, r in zip(res['cases'], res['at'][step]) if c['group'] == 'field' and c['t'] and c['twins']]
    print(f'{a}, step {step}')
    for label, f in cuts:
        z = [r for r in rows if f(r)]
        hit = lambda r: on(r['st'], r['t'], r['ts'])
        print(f'   {label:38s}{len(z):5d} {pc([hit(r) for r in z])} {pc([near(r["st"], r["t"]) for r in z])} {pc([not hit(r) and any(on_box(r["st"], b) for b in r["twins"]) for r in z])} {pc([r["st"] is None for r in z])}')
    wrong = [r for r in rows if not on(r['st'], r['t'], r['ts'])]
    kinds = dict(none=sum(r['st'] is None for r in wrong), twin=sum(r['st'] is not None and any(on_box(r['st'], b) for b in r['twins']) for r in wrong))
    inside = lambda r: r['st'] is not None and r['rows'][0] <= int(r['st'][1] * 80 / r['H']) <= r['rows'][1] and r['cols'][0] <= int(r['st'][0] * 80 / r['W']) <= r['cols'][1]
    print(f'   not on it: {len(wrong)} of {len(rows)}: none {kinds["none"]}, on a twin {kinds["twin"]}, elsewhere {len(wrong) - kinds["none"] - kinds["twin"]}; of the answers not on it, {sum(inside(r) for r in wrong)} lie inside the field asked')
    empty = [dict(c, **r) for c, r in zip(res['cases'], res['at'][step]) if c['group'] == 'field' and not c['t']]
    took = [r for r in empty if r['st'] is not None]
    print(f'   empty field: {len(empty)}; answered a place in {len(took)}, on a twin outside in {sum(any(on_box(r["st"], b) for b in r["twins"]) for r in took)}')
    for k, rows in sorted(res.get('text', {}).items(), key=lambda x: int(x[0])):
        cs = [c for c in res['cases'] if c['group'] == 'field' and c['set'] == 'practised'][:len(rows)]
        print(f'   {k:>2s} pieces of text before the look (first {len(rows)} practised field cases): ' + line([dict(c, **r) for c, r in zip(cs, rows)]))
    if 'bare' in res:
        cs = [c for c in res['cases'] if c['group'] != 'field']
        for s in ('practised', 'unseen'):
            print(f'   the old line, no numbers anywhere, plain cases, {s}: ' + line([dict(c, **r) for c, r in zip(cs, res['bare']) if c['set'] == s]))

def car_table(car, bands):
    print('   Freeway, `look small rows <lane> cols 00 79`, by lane: car whole in view n | on its car | within 2 px | within 1 px | across within 2 | down within 2 || instead: none, the chicken in the lane, another thing, nowhere || no car in view: none')
    tot = dict(n=0, on=0, n2=0)
    for lane in range(10):
        there, gone, stat = [], [], dict(none=0, chicken=0, other=0, nowhere=0)
        for x in car:
            if x['lane'] != lane:
                continue
            things = by_frame[x['frame']]['things']
            me = [t for t in things if t['kind'] == 'car' and t.get('lane') == lane]
            if not me:
                gone.append(x['st'] is None)
                continue
            if me[0]['cut'] or me[0]['hid'] or me[0]['split']:
                continue
            p, m = x['st'], mid(me[0]['box'])
            hit = on_box(p, me[0]['box'])
            there.append(dict(hit=hit, n2=near(p, m), n1=near(p, m, 1), x2=p is not None and abs(p[0] - m[0]) <= 2, y2=p is not None and abs(p[1] - m[1]) <= 2, dy=None if p is None or not hit else p[1] - m[1]))
            if not hit:
                what = 'none' if p is None else next(('chicken' if 'chicken' in t['kind'] else 'other' for t in things if t is not me[0] and on_box(p, t['box'], 3)), 'nowhere')
                stat[what] += 1
        dy = sorted(t['dy'] for t in there if t['dy'] is not None)
        tot['n'] += len(there); tot['on'] += sum(t['hit'] for t in there); tot['n2'] += sum(t['n2'] for t in there)
        print(f'   lane {lane} rows {bands[lane]}: {len(there):4d} | {pc([t["hit"] for t in there])} | {pc([t["n2"] for t in there])} | {pc([t["n1"] for t in there])} | {pc([t["x2"] for t in there])} | {pc([t["y2"] for t in there])} || '
              f'{stat["none"]}, {stat["chicken"]}, {stat["other"]}, {stat["nowhere"]} || {len(gone)}: {pc(gone)}   middle error down {dy[len(dy) // 2]:+.1f}' if dy else f'   lane {lane}: {len(there)} whole cars, none read on its car; instead {stat}')
    print(f'   all lanes: {tot["n"]} cars whole in view, on the car {100 * tot["on"] / max(tot["n"], 1):.1f}, within 2 pixels {100 * tot["n2"] / max(tot["n"], 1):.1f}')


print('\n3. Whole game frames, no practice on them, the whole frame and the band\'s numbers (fixed constants). 600 frames a game.')
free = json.loads(Path('results/exp298/free-record.json').read_text())['rows']
pong = json.loads(Path('results/exp291/whole-record.json').read_text())
by_frame = {r['frame']: r for r in free}
for a, res in arms.items():
    g = res.get('games', {})
    if not g:
        continue
    print(f'{a}: bands {res["bands"]}')
    if g.get('freeway car'):
        car_table(g['freeway car'], res['bands']['lanes'])
    ch = g.get('freeway chicken', [])
    if ch:
        rows, stat = [], dict(none=0, other_chicken=0, car=0, other=0, nowhere=0)
        for x in ch:
            things = by_frame[x['frame']]['things']
            me = [t for t in things if t['kind'] == 'chicken']
            if not me:
                continue
            p, m = x['st'], mid(me[0]['box'])
            hit = on_box(p, me[0]['box'])
            rows.append(dict(hit=hit, n2=near(p, m), n1=near(p, m, 1)))
            if not hit:
                stat['none' if p is None else next(('other_chicken' if t['kind'] == 'other chicken' else 'car' if t['kind'] == 'car' else 'other' for t in things if t is not me[0] and on_box(p, t['box'], 3)), 'nowhere')] += 1
        print(f'   Freeway, the chicken, `look yellow small rows 00 79 cols {res["bands"]["chicken"]}`: {len(rows)} frames, on it {pc([r["hit"] for r in rows])}, within 2 px {pc([r["n2"] for r in rows])}, within 1 px {pc([r["n1"] for r in rows])}; instead {stat}')
    pd = g.get('pong paddle', [])
    if pd:
        by = {r['frame']: r for r in pong}
        there = [(x['st'], [by[x['frame']]['now']['pad'][0], by[x['frame']]['now']['pad'][1] + 34]) for x in pd if by[x['frame']]['now']['pad'] is not None]
        gone = [x['st'] is None for x in pd if by[x['frame']]['now']['pad'] is None]
        print(f'   Pong, the paddle, `look green tall rows 00 79 cols {res["bands"]["paddle"]}`: {len(there)} frames with it, within 2 px {pc([near(p, m) for p, m in there])}, on it (4 by 16) {pc([on(p, m, [4, 16]) for p, m in there])}, '
              f'none {pc([p is None for p, m in there])}, across within 2 {pc([p is not None and abs(p[0] - m[0]) <= 2 for p, m in there])}, down within 2 {pc([p is not None and abs(p[1] - m[1]) <= 2 for p, m in there])}; no paddle: {len(gone)}, none {pc(gone)}')

for a in arms:
    z = load(f'lanes-{a}')
    if z and z.get('done'):
        print(f'\n3b. A check for diagnosis, {a}, step {z["step"]}: Freeway\'s cars asked again with narrower bands (fixed constants, the same rule for every lane; the whole frame as always)')
        for what, note in (('car', 'the car\'s own ten rows'), ('mid', 'the car\'s middle row and one step either side')):
            print(f'   band = {note}:')
            car_table(z['games'][what], z['bands'][what])

if probe and 'marks' in probe:
    print('\n4. What look3000\'s encoder marks, no practice: a plain line fitted per image token to "a thing with the words has its middle here" (practised field cases; fitted on fresh ones).')
    print('   cells = image tokens holding such a thing (target or twin). found = share of them among the k best-marked tokens; best is one = the best-marked token holds one; chance = k / 64.')
    for what, m in probe['marks'].items():
        for k, s in m['by_cells'].items():
            print(f'   {what:18s} cells {k:10s} n {s["n"]:4d}: found {s["cells_found"]}, best is one {s["best_cell_is_one"]}, target among the k {s["target_among"]}, target is the best {s["target_is_best"]}, chance {s["chance"]}')
