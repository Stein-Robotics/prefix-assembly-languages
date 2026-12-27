"""exp310 `e310edge`: three new fields for the car ahead, asked on exp298's 600 recorded whole frames, beside 100 of exp309's own as an anchor. No practice; the reader alone (exp309_edge.ask with other fields).
Args: <run> ask step3000 [few]   GPU -> results/exp310/edge-raw.json
      ask step3000 whole         the anchor alone, all 600 of exp309's fields in one call as exp309 asked them -> results/exp310/edge-anchor.json
      table                      on the Mac: the anchor against exp309, the answers sorted -> results/exp310/edge.json, which exp310_free.py draws from
  anchor   exp309's `ahead`, the first 100 frames: rows hy-7 to hy-2
  tall     rows hy-9 to hy-2, all columns
  lane     rows c-3 to c+3; c = the row the program holds for the lane ahead on a climb: 67, 61, ... 13, the first with hy - c at least 2 (13 at the top)
  lanecut  the same, the bottom never below hy-2
Asked only where the program asks: the chicken at row 14 or below. The fields are worked out from the record (the chicken's true row now). Python swaps the thing's name for the field's words and numbers and inserts the picture."""
import json, sys
from collections import Counter
from pathlib import Path
from exp309_edge import sx, sy, mid, clip, on, fields as old_fields
OUT = Path('results/exp310')
LANES = range(67, 12, -6)
lane_of = lambda hy: next((c for c in LANES if hy - c >= 2), 13)
box_of = dict(tall=lambda hy, c: (clip(hy - 9), clip(hy - 2)), lane=lambda hy, c: (c - 3, c + 3), lanecut=lambda hy, c: (c - 3, min(c + 3, hy - 2)))
FRAMES = Path('results/exp298/free-record.json')


def fields():
    out = dict(anchor=old_fields()['ahead'][:100], tall=[], lane=[], lanecut=[])
    for r in json.loads(FRAMES.read_text())['rows']:
        hy = sy(mid(next(t for t in r['things'] if t['kind'] == 'chicken')['box'])[1])
        if hy >= 14:
            for form, box in box_of.items():
                out[form].append(dict(frame=r['frame'], rows=box(hy, lane_of(hy)), cols=(0, 79)))
    return out


def ask(few, whole=False):
    import exp307_score as X
    F6, M = X.F6, X.M
    path = OUT / ('edge-anchor.json' if whole else f'edge-raw{"-few" if few else ""}.json')
    OUT.mkdir(parents=True, exist_ok=True)
    base = {c['frame']: c for c in F6.games()['freeway car'][::10]}
    q, res = M.machine('step3000'), {}
    with X.torch.no_grad():
        for arm, z in (dict(anchor=old_fields()['ahead']) if whole else fields()).items():
            z = z[:24] if few else z
            cs = [dict(base[a['frame']], rows=a['rows'], cols=a['cols'], bf=F6.fbag(a['rows'], a['cols'])) for a in z]
            res[arm] = [dict(a, st=b['st']) for a, b in zip(z, F6.answers(q, q.e, cs, X.GAME, X.RULE[0]))]
            print('EDGE', arm, len(z), 'none', sum(a['st'] is None for a in res[arm]), 'seconds', X.took(), flush=True)
    path.write_text(json.dumps(res))
    print('peak GPU', round(X.torch.cuda.max_memory_allocated() / 1e9, 1)); print('DONE')


def cell(rows, cars, hy):
    """the case a field makes: (cars in the field: 0, 1, 2; the chicken in it: 0, 1; rows inside of the car meant, 3 = 3 and more; rows outside of the nearest car outside, -4 = 4 and more), and the car meant, the other one inside
    cars: rows of the cars, any order. The car meant is the lowest one in the field"""
    t, b = rows
    deep = sorted(((min(y - t, b - y), y, i) for i, y in enumerate(cars)), key=lambda z: -z[1])
    inside = [z for z in deep if z[0] >= 0]
    out = max((z[0] for z in deep if z[0] < 0), default=-4)
    return (min(2, len(inside)), int(t <= hy <= b), min(3, inside[0][0]) if inside else 0, max(-4, out)), inside[0][2] if inside else None, inside[1][2] if len(inside) > 1 else None


def table():
    raw, old = (json.loads(Path(p).read_text()) for p in (OUT / 'edge-raw.json', 'results/exp309/edge-raw.json'))
    before = {a['frame']: a for a in old['ahead']}
    same = [a['st'] == before[a['frame']]['st'] and list(a['rows']) == list(before[a['frame']]['rows']) for a in raw['anchor']]
    print('ANCHOR the same answer again', sum(same), 'of', len(same))
    if (OUT / 'edge-anchor.json').exists():
        z = json.loads((OUT / 'edge-anchor.json').read_text())['anchor']
        print('ANCHOR, all 600 in one call as exp309 asked them: the same answer again', sum(a['st'] == before[a['frame']]['st'] for a in z), 'of', len(z))
    frames = {r['frame']: r['things'] for r in json.loads(FRAMES.read_text())['rows']}
    draws, seen = {}, {}
    for form in ('tall', 'lane', 'lanecut'):
        for a in raw[form]:
            things = frames[a['frame']]
            hen, cars = next(t for t in things if t['kind'] == 'chicken'), [t for t in things if t['kind'] == 'car']
            rel = lambda t: (sx(a['st'][0]) - sx(mid(t['box'])[0]), sy(a['st'][1]) - sy(mid(t['box'])[1]))
            hy = sy(mid(hen['box'])[1])
            key, it, two = cell(a['rows'], [sy(mid(t['box'])[1]) for t in cars], hy)
            st = a['st']
            if st is None:
                z = ('none', 0, 0)
            elif it is not None and on(st, cars[it]['box']):
                z = ('on', *rel(cars[it]))
            elif two is not None and on(st, cars[two]['box']):
                z = ('upper', *rel(cars[two]))
            elif on(st, hen['box']):
                z = ('hen', *rel(hen))
            else:
                z = ('car' if any(on(st, t['box']) for t in cars) else 'place', 0, 0)
            draws.setdefault((form, *key), []).append(z)
            lane = cars[it]['lane'] if it is not None else None
            for k in (('all',), ('cars in the field', key[0]), ('chicken in the field', key[1]), ('cars, rows inside', key[0], key[2]), ('cars, rows inside, next outside', key[0], key[2], key[3]),
                      ('hy - c', hy - lane_of(hy)) if form != 'tall' else ('car rows ahead', hy - sy(mid(cars[it]['box'])[1]) if it is not None else None), ('lane', lane)):
                seen.setdefault((form, *k), Counter())[z[0]] += 1
    for k, c in sorted(seen.items(), key=lambda k: [(type(x).__name__, x) if x is not None else ('', 0) for x in k[0]]):
        n = sum(c.values())
        print(f'{" ".join(map(str, k)):52s} {n:4d}  ' + '  '.join(f'{w} {100 * c[w] / n:.0f}%' for w in ('on', 'upper', 'none', 'hen', 'car', 'place') if c[w]))
    print('CELLS the forecast draws from, under 20 looks:', {' '.join(map(str, k)): len(v) for k, v in sorted(draws.items()) if len(v) < 20})
    (OUT / 'edge.json').write_text(json.dumps(dict(draws={json.dumps(k): v for k, v in draws.items()})))


if __name__ == '__main__':
    table() if sys.argv[1:] == ['table'] else ask('few' in sys.argv, 'whole' in sys.argv)
