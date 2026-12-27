"""exp309 `e309edge`: the two car fields of freeway-field.pal asked on exp298's 600 recorded whole frames. No practice; the reader alone, as exp307_chick.py. The fields are worked out from the record (the chicken's true row now).
Args: <run> ask step3000 [few]      GPU -> results/exp309/edge-raw.json        table      on the Mac: sorted by the car's distance from the field's border -> results/exp309/edge.json, which exp309_free.py draws from
  ahead    rows hy-7 to hy-2, all columns
  beside   rows hy-1 to hy+3, columns 26 to 79 down to row 39, 0 to 20 from row 40 on
  slid     beside, its border moved so that the car in those rows stands -4 to 4 steps inside it (drawn), the chicken still at least 2 steps outside: more cases at the border
Python swaps the thing's name for the field's words and numbers and inserts the picture."""
import json, random, sys
from collections import Counter
from pathlib import Path
OUT = Path('results/exp309')
BINS = (-99, -6, -4, -3, -2, -1, 0, 1, 2, 3, 5, 9)                   # a distance falls into the last of these it reaches
bin_of = lambda d: max(b for b in BINS if b <= d) if d is not None else 'no car'
sx, sy = lambda px: min(79, max(0, int(px / 2))), lambda py: min(79, max(0, int(py / 210 * 80)))
mid = lambda b: ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
clip = lambda v: min(79, max(0, v))


def distance(kind, x, y, t, b, l, r):
    """steps from the car's middle to the border that decides, below 0 outside: for the field beside, the side that ends next to me; for the field ahead, the nearer of the two row bounds"""
    return min(y - t, b - y) if kind == 'ahead' else (x - l if r == 79 else r - x)


def fields():
    out = dict(ahead=[], beside=[], slid=[])
    for r in json.loads(Path('results/exp298/free-record.json').read_text())['rows']:
        hx, hy = mid(next(t for t in r['things'] if t['kind'] == 'chicken')['box'])
        hx, hy = sx(hx), sy(hy)
        out['ahead'].append(dict(frame=r['frame'], rows=(clip(hy - 7), clip(hy - 2)), cols=(0, 79)))
        rows, up = (clip(hy - 1), clip(hy + 3)), hy <= 39
        out['beside'].append(dict(frame=r['frame'], rows=rows, cols=(26, 79) if up else (0, 20)))
        rng = random.Random(f'309 slid {r["frame"]}')
        for t in r['things']:
            x, y = mid(t['box'])
            if t['kind'] == 'car' and rows[0] <= sy(y) <= rows[1]:
                ways = [d for d in range(-4, 5) if (hx + 2 <= sx(x) - d <= 74 if up else 5 <= sx(x) + d <= hx - 2)]
                if ways:
                    d = rng.choice(ways)
                    out['slid'].append(dict(frame=r['frame'], rows=rows, cols=(sx(x) - d, 79) if up else (0, sx(x) + d)))
    return out


def ask(few):
    import exp307_score as X
    F6, M = X.F6, X.M
    path = OUT / f'edge-raw{"-few" if few else ""}.json'
    OUT.mkdir(parents=True, exist_ok=True)
    base = {c['frame']: c for c in F6.games()['freeway car'][::10]}
    q, res = M.machine('step3000'), {}
    with X.torch.no_grad():
        for arm, z in fields().items():
            z = z[:24] if few else z
            cs = [dict(base[a['frame']], rows=a['rows'], cols=a['cols'], bf=F6.fbag(a['rows'], a['cols'])) for a in z]
            res[arm] = [dict(a, st=b['st']) for a, b in zip(z, F6.answers(q, q.e, cs, X.GAME, X.RULE[0]))]
            print('EDGE', arm, len(z), 'none', sum(a['st'] is None for a in res[arm]), 'seconds', X.took(), flush=True)
    path.write_text(json.dumps(res))
    print('peak GPU', round(X.torch.cuda.max_memory_allocated() / 1e9, 1)); print('DONE')


on = lambda p, b, m=1: b[0] - m <= p[0] <= b[2] + m and b[1] - m <= p[1] <= b[3] + m


def table():
    raw, draws, seen = json.loads((OUT / 'edge-raw.json').read_text()), {}, {}
    frames = {r['frame']: r['things'] for r in json.loads(Path('results/exp298/free-record.json').read_text())['rows']}

    def put(key, things, it, st):
        hen = next((t for t in things if t['kind'] == 'chicken'), None)
        if st is None:
            z = ('none', 0, 0)
        elif it and on(st, it['box']):
            z = ('on', sx(st[0]) - sx(mid(it['box'])[0]), sy(st[1]) - sy(mid(it['box'])[1]))
        elif hen and on(st, hen['box']):
            z = ('hen', sx(st[0]) - sx(mid(hen['box'])[0]), sy(st[1]) - sy(mid(hen['box'])[1]))
        else:
            z = ('car' if any(t['kind'] == 'car' and on(st, t['box']) for t in things) else 'place', 0, 0)
        draws.setdefault(key, []).append(z)
        return z[0]
    for arm, z in raw.items():
        kind = 'ahead' if arm == 'ahead' else 'beside'
        for a in z:
            things = frames[a['frame']]
            box = (*a['rows'], *a['cols'])
            mine = [t for t in things if t['kind'] == 'car' and (kind == 'ahead' or a['rows'][0] <= sy(mid(t['box'])[1]) <= a['rows'][1])]
            d = lambda t: distance(kind, sx(mid(t['box'])[0]), sy(mid(t['box'])[1]), *box)
            it = max(mine, key=d, default=None)
            b = bin_of(it and d(it))
            seen.setdefault((arm, b), Counter())[put((kind, b), things, it, a['st'])] += 1
    chick = json.loads(Path('results/exp307/chick-step3000.json').read_text())['arms']
    for kind, arm in (('hen near', 'program'), ('hen all', 'digit')):
        for a in chick[arm]:
            hen = next(t for t in frames[a['frame']] if t['kind'] == 'chicken')
            there = a['rows'][0] <= sy(mid(hen['box'])[1]) <= a['rows'][1]
            key = (kind, 'there' if there else 'away')
            seen.setdefault(key, Counter())[put(key, [t for t in frames[a['frame']]], hen, a['st'])] += 1
    draws.setdefault(('hen all', 'away'), []).append(('none', 0, 0))
    for (a, b), c in sorted(seen.items(), key=lambda k: (k[0][0], str(type(k[0][1])), k[0][1])):
        n = sum(c.values())
        print(f'{a:9s} {str(b):7s} {n:4d}  ' + '  '.join(f'{k} {100 * c[k] / n:.0f}%' for k in ('on', 'none', 'hen', 'car', 'place') if c[k]))
    (OUT / 'edge.json').write_text(json.dumps(dict(draws={json.dumps(k): v for k, v in draws.items()})))


if __name__ == '__main__':
    table() if sys.argv[1:] == ['table'] else ask('few' in sys.argv)
