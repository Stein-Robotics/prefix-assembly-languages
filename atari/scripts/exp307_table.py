"""exp307's tables, on the Mac, plain Python: python3 scripts/exp307_table.py step0 step1500 step3000 > results/exp307/table.txt
Every score of a field look: Python swaps the thing's name for the field's words and numbers. Marks 1 to 4 and 6 are looks inside programs; 9, 10, 12 to 14 and `edge` as said beside them."""
import json, random, sys
from collections import Counter
from pathlib import Path
OUT = Path('results/exp307')
load = lambda w, m: json.loads(p.read_text()) if (p := OUT / f'score-{w}-{m}.json').exists() else {}
pc = lambda x: round(100 * sum(x) / len(x), 1) if len(x := list(x)) else None
near = lambda p, m, n=2: p is not None and abs(p[0] - m[0]) <= n and abs(p[1] - m[1]) <= n
on_box = lambda p, b, m=1: p is not None and b[0] - m <= p[0] <= b[2] + m and b[1] - m <= p[1] <= b[3] + m
mid = lambda b: [(b[0] + b[2]) / 2, (b[1] + b[3]) / 2]
hit = lambda l: l['st'] is not None and abs(l['st'][0] - l['t'][0]) <= l['ts'][0] / 2 + 1 and abs(l['st'][1] - l['t'][1]) <= l['ts'][1] / 2 + 1
free = {r['frame']: r for r in json.loads(Path('results/exp298/free-record.json').read_text())['rows']}
pong = {r['frame']: r for r in json.loads(Path('results/exp291/whole-record.json').read_text())}


def why(l):
    p = l['st']
    if p is None:
        return 'none'
    if any(on_box(p, b) for b in l['twins']):
        return 'a twin'
    if any(on_box(p, b) for b in l.get('others') or ()):
        return 'another thing'
    if l['t'] and abs(p[0] - l['t'][0]) <= l['ts'][0] / 2 + 6 and abs(p[1] - l['t'][1]) <= l['ts'][1] / 2 + 6:
        return 'beside it'
    return 'nothing'


def line(z):
    tw, em, th = [l for l in z if l['t'] and l['twins']], [l for l in z if not l['t']], [l for l in z if l['t']]
    s = f"twinned {len(tw):4d}: on it {pc(hit(l) for l in tw)}, within 2 {pc(near(l['st'], l['t']) for l in tw)}, a twin {pc(not hit(l) and why(l) == 'a twin' for l in tw)} | there {len(th):4d}: false none {pc(l['st'] is None for l in th)} | empty {len(em):3d}: none {pc(l['st'] is None for l in em)}"
    if z and 'next_ok' in z[0]:
        s += f" | next name wrong {pc(not l['next_ok'] for l in z)}, new line wrong {pc(not l['line_ok'] for l in z)}, model's own word is the thing's name {pc(l['name_ok'] for l in z)}"
    return s


CUTS = [(f'band {a} to {b}', lambda l, a=a, b=b: a <= l['width'] <= b) for a, b in ((3, 5), (6, 9), (10, 24), (25, 80))] + [(f'{n} word{"s" if n > 1 else ""}', lambda l, n=n: len(l['words']) == n) for n in (1, 2, 3, 4)] + \
    [('picture past token 900', lambda l: l['at'] >= 900), ('picture before 900', lambda l: l['at'] < 900)]


def lanes(rows):
    ok, n2, n, gone = 0, 0, 0, []
    for x in rows:
        me = [t for t in free[x['frame']]['things'] if t['kind'] == 'car' and t.get('lane') == x['lane']]
        if not me:
            gone.append(x['st'] is None)
        elif not (me[0]['cut'] or me[0]['hid'] or me[0]['split']):
            n += 1; ok += on_box(x['st'], me[0]['box']); n2 += near(x['st'], mid(me[0]['box']))
    return f'{n} cars: on it {100 * ok / max(1, n):.1f}, within 2 {100 * n2 / max(1, n):.1f} | no car: none {pc(gone)} of {len(gone)}'


def chicken(rows):
    z = [(x['st'], me[0]['box']) for x in rows if (me := [t for t in free[x['frame']]['things'] if t['kind'] == 'chicken'])]
    return f'{len(z)} frames: on it {pc(on_box(p, b) for p, b in z)}, within 2 {pc(near(p, mid(b)) for p, b in z)}'


def ball(rows, k):
    z = [(x['st'], pong[x['frame']]['now'][k]) for x in rows]
    there, gone = [(p, [m[0], m[1] + 34]) for p, m in z if m], [p is None for p, m in z if not m]
    return f'{len(there)} there: within 2 {pc(near(p, m) for p, m in there)}, false none {pc(p is None for p, _ in there)} | away {len(gone)}: none {pc(gone)}'


for w in sys.argv[1:]:
    a, g, s = (load(w, m) for m in ('looks', 'games', 'save'))
    print(f'\n######## {w}')
    print('card', a.get('card brief'))
    for key, note in (('old', "exp308's 300 programs (marks 1, 3, 4, 6)"), ('new', 'new cases, three in ten empty (mark 2)'), ('late', '900 tokens of extra text')):
        if key not in a:
            continue
        z = [dict(a[key]['cases'][l['case']], **l) for l in a[key]['looks']]
        P = a[key]['pages']
        print(f'-- {key}: {note}; {len(z)} looks, {len(P)} pages, tokens {a[key]["brief"]["tokens"]}, pages without a wrong word {pc(not p["wrong"] for p in P)}')
        print('   all                     ', line(z))
        for label, f in CUTS + ([(x, lambda l, x=x: l['group'] == x) for x in ('line', 'held line', 'dark', 'neither')] if key == 'new' else []) + ([(f'extra text {x}', lambda l, x=x: P[l['page']]['where'] == x) for x in ('before', 'between', 'other')] if key == 'late' else []):
            if v := [l for l in z if f(l)]:
                print(f'   {label:25s}', line(v))
        if key == 'late':
            print('   pages without a wrong word by extra text:', {x: pc(not p['wrong'] for p in P if p['where'] == x) for x in ('before', 'between', 'other')})
        print('   wrong places:', dict(Counter(why(l) for l in z if l['t'] and not hit(l))), '| a place on an empty field:', dict(Counter(why(l) for l in z if not l['t'] and l['st'] is not None)))
        kinds = Counter(f'{x[2]}: {x[0]}' if x[2] in ('look', 'take') else x[0] for p in P for x in p['wrong'])
        print('   wrong words:', sum(kinds.values()), 'of', sum(p['asked'] for p in P), dict(kinds.most_common(8)))
    if 'edge' in a:
        print('-- edge, the thing meant 0 to 1 pixel inside its band, reader alone:', line(a['edge']['rows']))
    for k, v in a.get('pages', {}).items():
        print(f'-- decisions whole, {k:18s} {v["whole"]} of {len(v["rows"])} | tokens {min(r["tokens"] for r in v["rows"])} to {max(r["tokens"] for r in v["rows"])} | wrong words {dict(Counter(x[0] for r in v["rows"] for x in r["wrong"]).most_common(4))}')
    for k, v in g.items():
        if k.startswith('freeway car'):
            print(f'-- {k}, alone: {lanes(v)}')
        elif k == 'freeway chicken':
            print(f'-- {k}, alone: {chicken(v)}')
        elif k.startswith('pong'):
            print(f'-- {k}, alone: {ball(v, "pad" if "paddle" in k else "ball")}')
        elif k == 'freeway inside':
            print(f'-- Freeway inside programs, one frame a page: lanes {lanes([l for l in v["looks"] if l["lane"] is not None])} | chicken {chicken([l for l in v["looks"] if l["lane"] is None])} | next name wrong {pc(not l["next_ok"] for l in v["looks"])} | pages without a wrong word {pc(not p["wrong"] for p in v["pages"])}')
    if s:
        print('-- save lines', s.get('saves'))
        for k, v in s.items():
            if k.startswith('pong-save'):
                print(f'-- {k}: whole {v["brief"].get("whole")}, slips {sum(map(len, v["slips"]))}, tokens to {max(v["tokens"])}')
