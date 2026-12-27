"""Every figure of notes/wrap-up-results.md worked out again from its result file. Standard library only, on the Mac, no model, no emulator.
Args: none, or the blocks wanted (freeway pong pong_long bare skiing rest). Prints one block a file. pong_long reads the log files of exp316, about 10 seconds. Errors: standard error over games; paired = the same start in both; Pong shares = ratio of summed points, error over games, paired differences by bootstrap over starts."""
import gzip, json, random, sys
from collections import Counter, defaultdict
from pathlib import Path
R = Path('results')
J = lambda f: json.loads((R / f).read_text())
mean = lambda x: sum(x) / len(x)
se = lambda x: (sum((a - mean(x)) ** 2 for a in x) / (len(x) - 1) / len(x)) ** .5
pct = lambda x: 100 * mean([bool(a) for a in x])
two = lambda x: f'{mean(x):.2f} ({se(x):.2f})'


def by_start(runs, value='score'):
    """arm -> start -> mean over draws"""
    out = {}
    for r in runs:
        out.setdefault(r['arm'].partition('#')[0], {}).setdefault(r['seed'], []).append(r[value])
    return {a: {s: mean(v) for s, v in x.items()} for a, x in out.items()}


def less(a, b, starts=None):
    return two([a[s] - b[s] for s in sorted(starts or set(a) & set(b))])


def freeway():
    new, old = ({r['seed']: r for r in J(f)['runs']} for f in ('exp315/e315play.json', 'exp310/e310free.json'))
    m, o = ({s: r['score'] for s, r in x.items()} for x in (new, old))
    gate, f310 = by_start(J('exp315/gate.json')), by_start(J('exp310/forecast-gate.json'))
    up, exact, erring = (f310[k] for k in ('up', 'lanecut-guard:exact', 'lanecut-guard:errors'))
    tw = sorted(m)
    print('FREEWAY starts', tw[0], tw[-1], 'done', all(r['done'] for r in new.values()))
    print('  model, freeway-way.pal', list(m.values()), two(list(m.values())), '| old program', list(o.values()), two(list(o.values())), '| paired', less(m, o))
    for k, x in dict(up=up, exact=exact, forecast=gate['way-m9:'], forecast_old=erring).items():
        print('  12 starts', k, two([x[s] for s in tw]), '| new less it', less(m, x, tw), '| old less it', less(o, x, tw))
    print('  exp310 gate, 48 starts: up', two(list(up.values())), 'exact', two(list(exact.values())), 'errors', two(list(erring.values())), 'errors less up', less(erring, up), 'exact less up', less(exact, up))
    hits = by_start(J('exp315/gate.json'), 'hits')
    for what, a, b in (('144', 32100, 32243), ('48', 32100, 32147), ('132', 32112, 32243), ('12', 32100, 32111)):
        s = range(a, b + 1)
        print('  exp315 gate', what, 'old', two([gate['old:'][x] for x in s]), 'way-m9', two([gate['way-m9:'][x] for x in s]), 'paired', less(gate['way-m9:'], gate['old:'], s), 'hits', [round(mean([hits[k][x] for x in s]), 1) for k in ('old:', 'way-m9:')])
    cal = by_start(J('exp315/calibration.json'))
    print('  calibration', {k: two(list(x.values())) for k, x in cal.items()}, 'draws', len(J('exp315/calibration.json')) / 12)
    dev, dh = by_start(J('exp315/dev.json')), by_start(J('exp315/dev.json'), 'hits')
    for k, x in dev.items():
        print('  dev', k, len(x), 'starts', two(list(x.values())), 'less old', less(x, dev['old:']), 'hits', round(mean(list(dh[k].values())), 1))
    for name, runs in (('new', new), ('old', old)):
        z = [l for r in runs.values() for l in r['log']]
        none = [l for l in z if not any(k == 'ahead' for k, *_ in l['reads'])]
        look = lambda k, there: [l[1] for d in z for l in d['looks'] if l[0] == k and l[2] == there]
        print(f'  {name}: decisions', len(z), 'whole', round(pct([l['whole'] for l in z]), 2), 'button not as from own digits', sum(not l['same'] for l in z), 'slot', Counter(l['slot'] for l in z), 'no legal', sum(l['slot'] not in (0, 4) for l in z),
              '| page see asks nothing', len(none), Counter(l['slot'] for l in none), 'chicken at row 13 or above by its true place', sum(l['hen'] is not None and l['hen'] <= 13 for l in none), 'frames a game', sorted({r['frames'] for r in runs.values()}))
        print('   ends', Counter(v for l in z for v in l['ends'].values()), 'longest pages', {k: max(l['pages'][k]['length'] for l in z) for k in z[0]['pages']}, 'chicken look not on it', round(100 - pct([l['looks'][0][1] == 'on' for l in z]), 1))
        for k in ('hen', 'ahead', 'beside'):
            a, b = look(k, True), look(k, False)
            print('   look', k, 'there', len(a), 'on it', round(pct([x == 'on' for x in a]), 1), '| not there', len(b), 'none', round(pct([x == 'none' for x in b]), 1))


def share(z):
    f, g = [r['plus'] for r in z], [r['minus'] for r in z]
    s = sum(f) / max(1, sum(f) + sum(g))
    e = (sum((a - s * (a + b)) ** 2 for a, b in zip(f, g)) * len(z) / (len(z) - 1)) ** .5 / max(1, sum(f) + sum(g))
    return 100 * s, 100 * e


def pong():
    d = J('exp309/e309pongc.json')
    z = [l for r in d['runs'] for l in r['log']]
    pts = [dict(plus=sum(x > 0 for _, x in r['events']), minus=sum(x < 0 for _, x in r['events'])) for r in d['runs']]
    own = [pct([l['slot'] == l['own'] for l in r['log']]) for r in d['runs']]
    print('PONG exp309 games', len(pts), 'finished', sum(r['done'] for r in d['runs']), 'points', sum(p['plus'] for p in pts), sum(p['minus'] for p in pts), 'share', [round(x, 1) for x in share(pts)], 'decisions', len(z),
          'as own', two(own), 'as true', round(pct([l['slot'] == l['colours'] for l in z]), 1), 'whole', round(pct([not l['slips'] and l['end'] == 'done' for l in z]), 1), 'no legal', sum(l['slot'] not in (1, 2, 3) for l in z), 'saved right', round(pct([l['as_program'] for l in z]), 2))
    at = lambda d, k: ((d[3 * k] * 10 + d[3 * k + 1]) + (d[3 * k + 2] + .5) / 4) / 80
    off = lambda d, xy: None if not d or d[0] is None else max(abs(at(d, 0) * 160 - xy[0]), abs(at(d, 1) * 210 - xy[1]))
    for k, t in enumerate(('ball', 'pad')):
        for what, g in (('all', [l for l in z if l['xy'][k]]), ('whole', [l for l in z if l['xy'][k] and l['seen'][1] == 16])):
            print('  ', t, what, len(g), 'within 2 pixels', round(pct([(x := off(l[t], l['xy'][k])) is not None and x <= 2 for l in g]), 1))
    b, arms = J('exp316/base.json'), {}
    for r in b:
        arms.setdefault(r['arm'], {})[r['seed']] = r
    rng, starts = random.Random(316), sorted(arms['log'])
    print('PONG exp316 base starts', starts[0], starts[-1])
    for a, x in arms.items():
        v = list(x.values())
        s, e = share(v)
        n = sum((Counter(r['n']) for r in v), Counter())
        line = f"  {a:13s} games {len(v)} over {sum(r['done'] for r in v)} points {sum(r['plus'] for r in v)} / {sum(r['minus'] for r in v)} share {s:.1f} ({e:.1f}) games ahead {sum(r['plus'] > r['minus'] for r in v)} mean score {mean([r['plus'] - r['minus'] for r in v]):.1f}"
        if n['decisions']:
            line += f" button as from the true digits {100 * n['as true'] / n['decisions']:.1f} ball {100 * n['ball near'] / max(1, n['ball']):.1f} paddle {100 * n['pad near'] / max(1, n['pad']):.1f}"
        if len(v) == 48:
            boot = []
            for _ in range(4000):
                k = [rng.choice(starts) for _ in starts]
                boot.append(share([x[i] for i in k])[0] - share([arms['follow0'][i] for i in k])[0])
            line += f" less follow0 {s - share(list(arms['follow0'].values()))[0]:+.1f} ({(sum((q - mean(boot)) ** 2 for q in boot) / len(boot)) ** .5:.1f})"
        print(line)
    old = {}
    for r in J('exp309/forecast-pong.json'):
        if r['cap'] > 4000:
            old.setdefault(r['arm'], []).append(100 * r['plus'] / max(1, r['plus'] + r['minus']))
    print('  exp309 forecast, mean of the games', {k: f'{two(v)} n={len(v)}' for k, v in old.items()})
    c = [r for r in J('exp316/cal3.json') if r['arm'] == 'log']
    draw = {}
    for r in c:
        draw.setdefault(r['draw'], []).append(r)
    s = sorted(share(v)[0] for v in draw.values())
    print('  cal3 log: draws', len(s), 'points', sum(r['plus'] for r in c), sum(r['minus'] for r in c), 'share', round(share(c)[0], 1), 'lowest, quarter, three quarters, highest', [round(s[i], 1) for i in (0, len(s) // 4, 3 * len(s) // 4, -1)], 'as low as 51.7:', sum(x <= 51.8 for x in s),
          'lead by one or less', sum(sum(r['plus'] - r['minus'] for r in v) <= 1 for v in draw.values()))
    print('  human shares', {k: round(100 * 21 / (42 - k), 1) for k in (14.6, 9.3)})


def score(v):
    return dict(games=len(v), mean=round(mean(v)), error=round(se(v)) if len(v) > 1 else None, median=round((sorted(v)[(len(v) - 1) // 2] + sorted(v)[len(v) // 2]) / 2), worst=round(min(v)), best=round(max(v)))


def pong_long():
    """exp316's 24 games of the model: the points, the baselines beside them, the rates by quarter, the paddle's stands"""
    d = J('exp316/e316pong.json')
    runs, K = d['runs'], {k: i for i, k in enumerate(d['keys'])}
    pts = [dict(seed=r['seed'], plus=sum(x > 0 for _, x in r['events']), minus=sum(x < 0 for _, x in r['events'])) for r in runs]
    s, e = share(pts)
    over = [(r, p) for r, p in zip(runs, pts) if r['done']]
    cut = [(r, p) for r, p in zip(runs, pts) if not r['done']]
    print('PONG exp316, the model: games', len(runs), runs[0]['seed'], runs[-1]['seed'], 'points', sum(p['plus'] for p in pts), sum(p['minus'] for p in pts), f'share {s:.1f} ({e:.1f})', 'finished', len(over), 'won', sum(r['score'] > 0 for r, _ in over), 'mean score', mean([r['score'] for r, _ in over]),
          'cut', len(cut), 'at frames', {r['frames'] for r, _ in cut}, 'ahead', sum(p['plus'] > p['minus'] for _, p in cut), 'all games: mean points for less against', round(mean([p['plus'] - p['minus'] for p in pts]), 2))
    arms, rng = defaultdict(dict), random.Random(316)
    for r in J('exp316/base.json'):
        arms[r['arm']][r['seed']] = r
    mine = {p['seed']: p for p in pts}
    for a, x in arms.items():
        if len(x) < 48:
            continue
        b, f = share(list(x.values()))
        t, boot = sorted(mine), []
        for _ in range(4000):
            k = [rng.choice(t) for _ in t]
            boot.append(share([mine[i] for i in k])[0] - share([x[i] for i in k])[0])
        same = share([x[i] for i in t])[0]
        print(f'  the model less {a:13s} {s - b:+.1f} ({(e * e + f * f) ** .5:.1f}), 48 starts, errors added in squares | on its own 24 starts {same:.1f}: {s - same:+.1f} ({(sum((q - mean(boot)) ** 2 for q in boot) / len(boot)) ** .5:.1f}) paired')
    val = lambda q: ((q[0] * 10 + q[1] + (q[2] + .5) / 4) * 2, (q[3] * 10 + q[4] + (q[5] + .5) / 4) * 2.625)
    off = lambda a, xy: 99 if not a or a[0] is None else max(abs(val(a)[0] - xy[0]), abs(val(a)[1] - xy[1]))
    n, cur, stands, said = defaultdict(Counter), {}, [], Counter()
    for f in sorted((R / 'exp316/e316pong-log').glob('*.jsonl.gz')):
        for l in map(json.loads, gzip.open(f, 'rt')):
            g = l[K['game']]
            a, xy, slot, seen = l[K['pad']], l[K['pad_xy']], l[K['slot']], l[K['seen']][1]
            none = not a or a[0] is None
            for q in ('all', f"quarter {4 * l[0] // runs[g]['n']['decisions'] + 1}"):
                c = n[q]
                c['n'] += 1; c['own'] += slot == l[K['own']]; c['true'] += slot == l[K['colours']]; c['whole'] += l[K['whole']]; c['illegal'] += slot not in (1, 2, 3)
                if l[K['ball_xy']]:
                    c['ball'] += 1; c['ball2'] += off(l[K['ball']], l[K['ball_xy']]) <= 2
                if xy:
                    w = 'pad' if seen == 16 else 'hid'
                    c[w] += 1; c[w + '2'] += off(a, xy) <= 2; c[w + 'none'] += none
            if none and xy:
                said['none'] += 1; said['none, WAIT pressed'] += slot == 2
            c = cur.get(g)
            if c and xy and c['y'] == xy[1]:
                if c['last']:
                    said['none before, paddle unmoved'] += 1; said['  none again'] += none
            else:
                if c:
                    stands.append(c)
                c = cur[g] = dict(g=g, y=xy and xy[1], first=l[2], n=0, none=0, wait=0, nonewait=0, seen=seen)
            c['n'] += 1; c['end'] = l[2]; c['last'] = none; c['none'] += none; c['wait'] += slot == 2; c['nonewait'] += none and slot == 2
    stands = [c for c in stands + list(cur.values()) if c['n'] >= 100]
    p1 = lambda a, b: round(100 * a / max(1, b), 2)
    for q in sorted(n):
        c, k = n[q], q[-1]
        ev = [sum((x > 0) == w for r in runs for t, x in r['events'] if q == 'all' or 4 * t // (r['frames'] + 1) + 1 == int(k)) for w in (True, False)]
        print(f"  {q}: decisions {c['n']} as own {p1(c['own'], c['n'])} as true {p1(c['true'], c['n'])} whole {p1(c['whole'], c['n'])} no legal {c['illegal']} | ball {p1(c['ball2'], c['ball'])} of {c['ball']} | paddle whole {p1(c['pad2'], c['pad'])} of {c['pad']} | half hidden {p1(c['hid2'], c['hid'])} of {c['hid']}, none {p1(c['hidnone'], c['hid'])} | points {ev}")
    at = lambda g, t, w: sum((x > 0) == w for f, x in runs[g]['events'] if f < t)
    for c in stands:
        c['own'], c['other'] = at(c['g'], c['first'], True), at(c['g'], c['first'], False)
        z = [x for t, x in runs[c['g']]['events'] if c['first'] <= t <= c['end'] + 2]
        c['for'], c['against'] = sum(x > 0 for x in z), sum(x < 0 for x in z)
    top = [c for c in stands if c['seen'] < 16]
    for what, z in (('stands of 100 decisions and more', stands), ('of them at the top wall', top)):
        t = {k: sum(c[k] for c in z) for k in ('n', 'none', 'wait', 'nonewait', 'for', 'against')}
        print(' ', what, len(z), t, 'share of all decisions', p1(t['n'], n['all']['n']), 'games', len({c['g'] for c in z}), 'rows', Counter((c['y'], c['seen']) for c in z), 'own score at the start', sorted(Counter(c['own'] for c in z).items()), 'shortest, longest', min(c['n'] for c in z), max(c['n'] for c in z))
    w, a = sum(p['plus'] for p in pts) - sum(c['for'] for c in stands), sum(p['minus'] for p in pts) - sum(c['against'] for c in stands)
    print('  points outside the stands', w, a, round(100 * w / (w + a), 1), '|', dict(said))
    for g, r in enumerate(runs):
        if r['done']:
            ev = r['events']
            k = next((i for i, (_, x) in enumerate(reversed(ev)) if x > 0), len(ev))
            tail = {t for t, _ in ev[len(ev) - k:]}
            print('  finished', r['seed'], 'last points against in a row', k, 'of them in a top-wall stand', sum(any(c['g'] == g and c['first'] <= t <= c['end'] + 2 for c in top) for t in tail), 'all its points against in stands', sum(c['against'] for c in top if c['g'] == g), 'of', pts[g]['minus'])


def bare():
    """exp316, step 3: SmolVLM-256M-Instruct only prompted: the words on 200 recorded frames a game, the whole games, standing still and UP on the same starts"""
    d, words = J('exp316/e316bare.json'), ('UP', 'DOWN', 'WAIT')
    print('BARE MODEL, 200 recorded frames a game; right = the button of our program with exact places; no button counts as WAIT')
    for game in ('pong', 'freeway'):
        right = [r['button'] for r in J(f'exp316/bare-{game}.json')]
        print(' ', game, 'frames', len(right), 'our program', dict(Counter(right)))
        for k, x in d.items():
            if k.startswith(game):
                free, forced = x['buttons']['free'], x['buttons']['forced']
                agree = lambda z, none: round(pct([(none if a == 'nothing' else a) == b for a, b in zip(z, right)]), 1)
                print('   ', k, '| free: legal', pct([a in words for a in free]), 'right', agree(free, 'WAIT'), dict(Counter(free)), '| forced: right', agree(forced, 'WAIT'), dict(Counter(forced)), '| no button', x['other'], 'right if these are read as UP', agree(free, 'UP'))
    for f in ('pong-one', 'pong-tiles', 'freeway-one', 'freeway-tiles'):
        arms = defaultdict(list)
        for r in J(f'exp316/e316bareplay-{f}.json')['runs']:
            arms[r['arm']].append(r)
        for a, z in arms.items():
            n = sum((Counter(r['n']) for r in z), Counter())
            print('  played', f, a, 'games', len(z), z[0]['seed'], z[-1]['seed'], 'finished', sum(r['done'] for r in z), 'scores', dict(Counter(r['score'] for r in z)), 'points', sum(r['plus'] for r in z), sum(r['minus'] for r in z), 'decisions', sum(n.values()), {k: round(100 * v / sum(n.values()), 2) for k, v in n.most_common()}, 'no button', [r['other'] for r in z if r['other']])
    base = J('exp316/base.json')
    for a in ('still', 'up'):
        z = [r for r in base if r['arm'] == a]
        t = [r for r in z if r['seed'] <= 34011]
        print('  Python, Pong', a, len(z), 'starts', [round(x, 1) for x in share(z)], '| the first', len(t), 'points', sum(r['plus'] for r in t), sum(r['minus'] for r in t), 'by game', [r['plus'] for r in sorted(t, key=lambda r: r['seed'])])


def skiing():
    """exp317: the model's games, Python's, the bare model's, the looks and names on recorded frames"""
    runs = J('exp317/e317play.json')['runs']
    v = [r['score'] for r in runs]
    s, e = mean(v), se(v)
    print('SKIING the model: starts', runs[0]['seed'], runs[-1]['seed'], score(v), 'finished', sum(r['over'] for r in runs), 'above nothing pressed', sum(x > -9013 for x in v), 'gates missed', round(mean([r['left'] for r in runs]), 2), Counter(r['left'] for r in runs), 'without the two worst', round(mean(sorted(v)[2:])))
    print('  by game', [round(x) for x in v])
    py = defaultdict(list)
    for f, arms in (('gate', None), ('tryh', ('nothing', 'random', 'left', 'right', 'exact'))):
        for r in J(f'exp317/{f}.json'):
            if not arms or r['arm'] in arms:
                py[f, r['arm']].append(r)
    for (f, a), z in py.items():
        x = [r['score'] for r in z]
        print('  Python,', f, a, z[0]['seed'], z[-1]['seed'], score(x), 'over', sum(r['over'] for r in z), 'gates missed', round(mean([r['missed'] or 0 for r in z]), 2), 'longest', max(r['decisions'] for r in z), f'| the model less it {s - mean(x):+.0f} ({(e * e + se(x) ** 2) ** .5:.0f})', '| above nothing pressed', round(mean(x) + 9013), sum(q > -9013 for q in x))
    print('  human -4336.9: the model less it', round(s + 4336.9))
    by = defaultdict(list)
    b = J('exp317/e317bareplay.json')['runs']
    for r in b:
        by[r['arm']].append(r)
    print('  bare model: games', len(b), 'finished', sum(r['done'] for r in b), 'decisions', {r['decisions'] for r in b}, 'counted', {r['counted'] for r in b}, 'score at the cut', score([r['score'] for r in b]))
    for a, z in by.items():
        print('   ', a, len(z), z[0]['seed'], z[-1]['seed'], 'at the cut', score([r['score'] for r in z]), 'buttons', dict(sum((Counter(r['n']) for r in z), Counter())))
    for a, x in J('exp317/e317bare.json').items():
        print('    200 frames', a, 'free', x['free'], 'forced', x['forced'])
    log = [l for r in runs for l in r['log']]
    print('  decisions', len(log), 'as own', round(pct([l['same'] for l in log]), 2), 'not as own', sum(not l['same'] for l in log), Counter(tuple(l['slips'][0][1:]) if l['slips'] else None for l in log if not l['same']).most_common(3), 'whole', round(pct([l['whole'] for l in log]), 2), 'ends', Counter(l['end'] for l in log), 'no legal', sum(l['slot'] not in (1, 2, 3) for l in log),
          'longest page', max(l['length'] for l in log), 'saves', [len(r.get('saves', [])) for r in runs][:3], 'longest game', max(len(r['log']) for r in runs))

    def kinds(z):
        k = Counter(j['kind'] for j in z)
        return len(z), {a: round(100 * k[a] / max(1, len(z)), 1) for a in ('near', 'by', 'none', 'between', 'out', 'far') if k[a]}
    looks = J('exp317/looks.json')
    say = lambda x: [j for l in log for k, j in l['looks'] if k == x]
    for x in ('skier', 'flag', 'second'):
        for there in (True, False):
            a = [r['judge'] for r in looks if r['look'] == x and bool(r['judge']['have']) == there]
            print('  look', x, 'there' if there else 'not there', '| asked alone', kinds(a), '| in play', kinds([j for j in say(x) if bool(j['have']) == there]))
    a = [r['judge']['kind'] for r in looks if r['look'] == 'flag' and r['judge']['have']]
    print('  flag, none and far together', sum(k not in ('near', 'by') for k in a), 'of', len(a), round(pct([k not in ('near', 'by') for k in a]), 1), 'without between', round(pct([k not in ('near', 'by', 'between') for k in a]), 1))
    still, runs_of, cost, answers = 0, [], [], Counter()
    for r in runs:
        k, first = 0, None
        for i, l in enumerate(r['log']):
            if i and (l['ski'], l['flags']) == (r['log'][i - 1]['ski'], r['log'][i - 1]['flags']) and l['ski'] and l['flags']:
                still += 1; k += 1
                f = [dict((x[0], x[2]) for x in m['reads']).get('flag') for m in (l, r['log'][i - 1])]
                answers['flag answer the same'] += f[0] == f[1]; answers['all'] += 1
            else:
                if k:
                    runs_of.append((k + 1, r['seed'], i - k - 1))
                k = 0
        if k:
            runs_of.append((k + 1, r['seed'], len(r['log']) - k - 1))
    print('  skier and flags, one at least on the screen, where they stood a decision before:', still, round(100 * still / len(log), 1), '% | points a game at 8 frames of 1/60 s', round(still / len(runs) * 800 / 60), '| longest stands (decisions, start, at)', sorted(runs_of, reverse=True)[:6], '| lengths', sorted(Counter(k for k, *_ in runs_of).items()), dict(answers))
    k, seed, i = max(runs_of)
    z = next(r for r in runs if r['seed'] == seed)['log'][i:i + k]
    print('  the longest: buttons', Counter(l['slot'] for l in z), 'frames', z[0]['frame'], z[-1]['frame'], 'flag rows and columns read', Counter(tuple(j['at']) if 'at' in j else j['kind'] for l in z for x, j in l['looks'] if x == 'flag').most_common(6), 'true flags', z[0]['looks'][1][1]['fits'])
    screen, c = J('exp317/screen.json'), J('exp317/choose.json')
    w = [t['brief']['whole'] for t in screen]
    print('  names: sets', len(screen), 'whole, mean', round(mean(w), 1), 'under 15%', sum(x < 15 for x in w), 'lowest, highest', min(w), max(w), '| set', c['best'], 'on 300: whole, button', [c['wide'][str(c['best'])][k] for k in ('whole', 'same')], '| fresh', len(c['fresh']), 'whole', pct([r['whole'] for r in c['fresh']]), 'button', pct([r['same'] for r in c['fresh']]))
    a, b = (J(f'exp317/{f}.json')['runs'] for f in ('e317tryplay', 'e317tryplayb'))
    z = [(i, x['slot'] == y['slot'], x['reads'] == y['reads']) for p, q in zip(a, b) for i, (x, y) in enumerate(zip(p['log'], q['log']))]
    print('  stopped and restored: decisions', len(z), 'buttons unlike', sum(not x for _, x, _ in z), 'readings unlike', sum(not x for *_, x in z), 'first unlike decision', min(i for i, x, y in z if not (x and y)), 'restores', b[0].get('saves'))


def rest():
    for e in ('exp309', 'exp315'):
        f = J(f'{e}/choose.json')['fresh']
        print('NAMES', e, 'set', J(f'{e}/choose.json')['best'], 'decisions', len(f), 'whole', round(pct([r['whole'] for r in f]), 1), 'button', round(pct([r['same'] for r in f]), 1))
    print('NAMES exp315 apart', {k: (len(v), round(pct([r['whole'] for r in v]), 1), round(pct([r['same'] for r in v]), 1)) for k, v in J('exp315/fired.json').items()})
    z = J('exp316/e316trylate2.json')['groups']
    print('LATE SCORES exp316', {k: {x: v[x] for x in ('pages', 'whole', 'same', 'ball_2', 'pad_2', 'paddle')} for k, v in z.items()})


for name in sys.argv[1:] or ('freeway', 'pong', 'pong_long', 'bare', 'skiing', 'rest'):
    globals()[name]()
