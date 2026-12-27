"""exp311 part B: `exp307/step3000.pt` asked for things of nine games on whole recorded frames. No practice, no program, the reader alone (exp310_edge.py's way).
Args: <run> ask step3000 [few]    GPU -> results/exp311/look-<game>.json, saved after each game, RESUME / DONE. First the anchor: exp309's 600 fields ahead, the same answers or stop
      margins step3000   a check on part B's own dip at 4 steps: draw `leaves`, the things alone in the 8-step field, asked again at 2, 3, 4, 5, 6 and 8 steps in a drawn order -> look-margins.json
      card               CPU: how wide practice's fields are (wsp.looks.field as exp306 called it, 4,000 cases): how often both ways are limited, and to what -> look-card.json
      table              on the Mac -> results/exp311/look-table.txt is what it prints
Python finds the true places by exp311_count's rule, chooses the thing, lays the box round it, writes words (colour, size, form) and numbers, inserts the picture, grades. The encoder gets the whole frame.
Two draws of things a game, up to 160 each, half with a second fit in the field 8 steps out: `rule` from all things that move by the rule (score digits that change and lives are among them), `leaves` from those that also leave their place."""
import json, random, sys, time
from collections import Counter, defaultdict
from pathlib import Path
import exp311_count as A
OUT, GAMES, FORMS = A.OUT, A.OLD + A.GAMES, ('1', '4', '8', '8 off')
sx, sy = lambda px: min(79, max(0, int(px / 2))), lambda py: min(79, max(0, int(py / 210 * 80)))      # exp309_edge
on = lambda p, b, m=1: b[0] - m <= p[0] <= b[2] + m and b[1] - m <= p[1] <= b[3] + m
tag_of = lambda g: 'old' if g in A.OLD else 'c'
inside = lambda f, p: f[0][0] <= sy(p[1]) <= f[0][1] and f[1][0] <= sx(p[0]) <= f[1][1]


def scene(game):
    """-> rows of things, and for each thing that moves: its words, its four fields, which fits stand in each"""
    seeds, rows = A.things(tag_of(game), game)
    zs = A.measure(rows, seeds, game, 3, lambda t: not t['fixed'])
    cache = {}
    for z in zs:
        r, i = rows[z['frame']], z['frame']
        key = (i, z['kind'])
        if key not in cache:
            say = tuple(z['kind'].split())
            cache[key] = [k for k, u in enumerate(r) if A.fits(say, u)]
        z['others'] = [k for k in cache[key] if k != z['j']]
        z['fields'] = {f: A.field(r[z['j']]['box'], int(f[0]), z['off'] if 'off' in f else (0, 0)) for f in FORMS}
        z['in'] = {f: [k for k in z['others'] if inside(z['fields'][f], A.mid(r[k]['box']))] for f in FORMS}
    return rows, zs


def draw(game, zs, half=80):
    """indices into zs, with the draw(s) each belongs to; round and round over (kind, start), in a drawn order"""
    pick = defaultdict(list)
    for what in ('rule', 'leaves'):
        for several in (True, False):
            rng, by = random.Random(f'311 {game} {what} {several}'), defaultdict(list)
            for i, z in enumerate(zs):
                if bool(z['in']['8']) == several and (what == 'rule' or not z['keeps']):
                    by[z['kind'], z['start']].append(i)
            for v in by.values():
                rng.shuffle(v)
            keys, got = sorted(by), []
            rng.shuffle(keys)
            while len(got) < half and any(by.values()):
                for k in keys:
                    if by[k] and len(got) < half:
                        got.append(by[k].pop())
            for i in got:
                pick[i].append(what)
    return sorted(pick.items())


def ask(few):
    import exp307_score as X
    import exp310_edge as E
    F6, M, np = X.F6, X.M, X.np
    q = M.machine('step3000')
    end = '-few' if few else ''
    with X.torch.no_grad():
        path = OUT / f'look-anchor{end}.json'
        if not path.exists():
            base = {c['frame']: c for c in F6.games()['freeway car'][::10]}
            z = E.old_fields()['ahead'][:24 if few else None]
            z = [a for a in z if a['frame'] in base]
            got = F6.answers(q, q.e, [dict(base[a['frame']], rows=a['rows'], cols=a['cols'], bf=F6.fbag(a['rows'], a['cols'])) for a in z], X.GAME, X.RULE[0])
            before = {a['frame']: a for a in json.loads(Path('results/exp309/edge-raw.json').read_text())['ahead']}
            same = sum(json.loads(json.dumps(a['st'], default=float)) == before[b['frame']]['st'] for a, b in zip(got, z))
            print('ANCHOR the same answer again', same, 'of', len(z), 'seconds', X.took(), flush=True)
            if not few and same != 600:
                print('the anchor does not repeat: stop'); print('FAILED'); return
            path.write_text(json.dumps(dict(same=same, of=len(z))))
        for game in GAMES:
            path = OUT / f'look-{game}{end}.json'
            if path.exists():
                continue
            if X.took() > 400:
                return print('RESUME')
            rows, zs = scene(game)
            frames, _ = A.frames_of(tag_of(game), game)
            some = draw(game, zs, 2 if few else 80)
            cs, meta = [], []
            for i, what in some:
                z = zs[i]
                say = z['kind'].split()
                for f in FORMS:
                    r, c = z['fields'][f]
                    cs.append(dict(img=frames[z['frame']], bt=F6.bag(say), bf=F6.fbag(r, c), H=210, W=160, words=say, rows=r, cols=c))
                    meta.append(dict(i=i, form=f, draws=what))
            got = F6.answers(q, q.e, cs, X.GAME, X.RULE[0])
            path.write_text(json.dumps([dict(m, st=g['st'], forced=g['forced']) for m, g in zip(meta, got)], default=float))
            print('LOOK', game, 'things', len(some), 'looks', len(cs), 'none', sum(g['st'] is None for g in got), 'seconds', X.took(), 'peak GPU', round(X.torch.cuda.max_memory_allocated() / 1e9, 1), flush=True)
    print('DONE')


def margins():
    import exp307_score as X
    F6, q = X.F6, X.M.machine('step3000')
    cs, meta = [], []
    for game in GAMES:
        rows, zs = scene(game)
        frames, _ = A.frames_of(tag_of(game), game)
        for i, what in draw(game, zs):
            z = zs[i]
            if 'leaves' in what and not z['in']['8']:
                for k in (2, 3, 4, 5, 6, 8):
                    say, me = z['kind'].split(), rows[z['frame']][z['j']]['box']
                    r, c = A.field(me, k)
                    cs.append(dict(img=frames[z['frame']], bt=F6.bag(say), bf=F6.fbag(r, c), H=210, W=160, words=say, rows=r, cols=c))
                    meta.append(dict(game=game, i=i, k=k, box=me, thin=z['thin']))
    order = list(range(len(cs)))
    random.Random('311 margins').shuffle(order)
    print('MARGINS looks', len(cs), 'seconds', X.took(), flush=True)
    with X.torch.no_grad():
        got = F6.answers(q, q.e, [cs[o] for o in order], X.GAME, X.RULE[0])
    (OUT / 'look-margins.json').write_text(json.dumps([dict(meta[o], st=g['st']) for o, g in zip(order, got)], default=float))
    print('seconds', X.took()); print('DONE')


def card():
    sys.path.insert(0, '.')
    import wsp.looks as K
    out = []
    for seed in range(311000000, 311004000):
        c = K.field(seed, pairs='practised', none=.3)
        q, tr = c['q'], c['truth']
        t = next((t for t in c['things'] if t['id'] == tr['target']), None)
        out.append(dict(rows=[int(v) for v in q['rows']], cols=[int(v) for v in q['cols']], none=t is None, twins=len(tr['twins']), box=t and [float(v) for v in t['box']], H=int(c['info']['H']), W=int(c['info']['W'])))
    (OUT / 'look-card.json').write_text(json.dumps(out))
    print('DONE')


def graded():
    out = []
    for game in GAMES:
        rows, zs = scene(game)
        share = {}
        for what in ('rule', 'leaves'):
            some = [z for z in zs if what == 'rule' or not z['keeps']]
            n = Counter((z['frame'], z['kind']) for z in some)
            w = lambda z: 1 / n[z['frame'], z['kind']]
            share[what] = sum(w(z) for z in some if z['in']['8']) / sum(map(w, some))
        for a in json.loads((OUT / f'look-{game}.json').read_text()):
            z, r, st = zs[a['i']], rows[zs[a['i']]['frame']], a['st']
            ins, me = z['in'][a['form']], r[z['j']]['box']
            hit = 'none' if st is None else 'on' if on(st, me) else 'fit in' if any(on(st, r[k]['box']) for k in ins) else 'fit out' if any(on(st, r[k]['box']) for k in z['others']) else \
                'other' if any(on(st, t['box']) for t in r) else 'nothing'
            outer = [k for k in z['others'] if k not in ins]
            f = z['fields'][a['form']]
            px = (f[1][0] * 2, f[0][0] * 2.625, f[1][1] * 2 + 2, f[0][1] * 2.625 + 2.625)
            gap = min((A.far(px, A.mid(r[k]['box'])) for k in outer), default=99)
            g = dict(game=game, form=a['form'], draws=a['draws'], several=bool(z['in']['8']), hit=hit, n=len(ins), gap='<2.6' if gap < 2.6 else '2.6-9' if gap < 9 else '9+', thin=z['thin'], line=z['line'], out=z['out'], mixed=z['mixed'],
                     keeps=z['keeps'], kind=z['kind'], start=z['start'], share=share, ground=game, i=a['i'], st=st)
            if ins and hit in ('on', 'fit in'):
                them = [z['j']] + ins
                named = min((k for k in them if on(st, r[k]['box'])), key=lambda k: max(abs(u - v) for u, v in zip(st, A.mid(r[k]['box']))))
                area = lambda k: r[k]['pixels']
                c = ((px[0] + px[2]) / 2, (px[1] + px[3]) / 2)
                dist = lambda k: sum(((u - v) ** 2 for u, v in zip(A.mid(r[k]['box']), c)))
                P = lambda k: A.mid(r[k]['box'])
                g['fav'] = {'largest': area(named) == max(map(area, them)), 'largest, if one is larger': None if len({area(k) for k in them}) == 1 else area(named) == max(map(area, them)), 'nearest the middle': dist(named) == min(map(dist, them)),
                            'first in reading order': named == min(them, key=lambda k: (sy(P(k)[1]), P(k)[0])), 'topmost': P(named)[1] == min(P(k)[1] for k in them), 'lowest': P(named)[1] == max(P(k)[1] for k in them),
                            'leftmost': P(named)[0] == min(P(k)[0] for k in them), 'rightmost': P(named)[0] == max(P(k)[0] for k in them)}
                g['chance'] = 1 / len(them)
            out.append(g)
    return out


HITS = ('on', 'fit in', 'fit out', 'other', 'nothing', 'none')


def line(name, z, what=None):
    """share of each answer; what: weigh the two halves of a draw back to their shares among a game's kinds, games counting alike"""
    if not z:
        return
    w = [1.] * len(z)
    if what:
        n = Counter((x['game'], x['several']) for x in z)
        both = Counter(x['game'] for x in {(x['game'], x['several']): x for x in z}.values())
        w = [(x['share'][what] if x['several'] else 1 - x['share'][what]) / n[x['game'], x['several']] if both[x['game']] == 2 else 1 / sum(y['game'] == x['game'] for y in z) for x in z]
    t = sum(w)
    print(f'{name:54s} {len(z):5d}  ' + '  '.join(f'{h} {100 * sum(a for a, x in zip(w, z) if x["hit"] == h) / t:.1f}' for h in HITS) + ('   (under 20: not read)' if len(z) < 20 else ''))


def table():
    all_ = graded()
    passed = ('seaquest', 'space_invaders', 'asteroids', 'riverraid', 'skiing')
    print('Python: found the true places by one rule, chose the thing, laid the box round its TRUE place, wrote words and numbers, inserted the picture, graded. Whole frames. The boxes come from the truth: the best case, not play. Late levels are not in the frames.')
    for what in ('rule', 'leaves'):
        g = [x for x in all_ if what in x['draws']]
        print(f'\n======== draw `{what}`; second fit in the 8-step field, share of kinds:', {k: round(100 * next(x['share'][what] for x in g if x['game'] == k), 1) for k in GAMES if any(x['game'] == k for x in g)})
        for f in FORMS:
            print(f'---- field {f}, weighted back to the shares of kinds')
            for game in GAMES:
                line(game, [x for x in g if x['form'] == f and x['game'] == game], what)
            line('five games that passed', [x for x in g if x['form'] == f and x['game'] in passed], what)
        print('---- as asked (not weighted)')
        for where, some in [('five passed', [x for x in g if x['game'] in passed]), ('Freeway and Pong', [x for x in g if x['game'] in A.OLD])] + [(k, [x for x in g if x['game'] == k]) for k in GAMES]:
            for f in FORMS:
                z = [x for x in some if x['form'] == f]
                line(f'{where}, {f}, one fit', [x for x in z if not x['n']])
                line(f'{where}, {f}, one fit, next 9+ outside', [x for x in z if not x['n'] and x['gap'] == '9+'])
                line(f'{where}, {f}, several fits', [x for x in z if x['n']])
        new = [x for x in g if x['game'] in passed]
        print('---- the five, one fit in the field, next look-alike by distance')
        for f in FORMS:
            for d in ('<2.6', '2.6-9', '9+'):
                line(f'{f}, next {d}', [x for x in new if x['form'] == f and not x['n'] and x['gap'] == d])
        print('---- the five, one fit, next 9+ outside, 4 and 8 steps, by look')
        z = [x for x in new if x['form'] in ('4', '8') and not x['n'] and x['gap'] == '9+']
        for key, label in (('thin', 'thin'), ('line', '1 pixel thick'), ('out', 'colour outside'), ('mixed', 'mixed')):
            for v in (True, False):
                line(f'{label} {v}', [x for x in z if x[key] == v])
        line('none of these', [x for x in z if not (x['thin'] or x['out'] or x['mixed'])])
        by = defaultdict(list)
        for x in z:
            by[x['game'], x['kind']].append(x)
        for k, v in sorted(by.items(), key=lambda q: sum(x['hit'] == 'on' for x in q[1]) / len(q[1])):
            if len(v) >= 20:
                line(' '.join(k), v)
        print('---- several fits: the one named, % having the property (chance = 1 / fits)')
        for where, some in (('five passed', new), ('all nine', g)):
            for f in ('4', '8', '8 off'):
                z = [x for x in some if x['form'] == f and 'fav' in x]
                if z:
                    keys = list(z[0]['fav'])
                    print(f'{where}, {f}'.ljust(24), len(z), 'chance', round(100 * sum(x['chance'] for x in z) / len(z)), {k: (round(100 * sum(bool(x['fav'][k]) for x in z if x['fav'][k] is not None) / max(1, sum(x['fav'][k] is not None for x in z)))) for k in keys})


if __name__ == '__main__':
    table() if sys.argv[1:] == ['table'] else card() if sys.argv[2:] == ['card'] else margins() if 'margins' in sys.argv else ask('few' in sys.argv)
