"""Crossing played by the frozen SmolVLM-256M with the released Atari prefix vectors from programs/crossing.pal: one page a decision, nothing trained. exp317_play.py with what is Skiing's replaced (nothing older is edited). Needs a GPU and the Atari study beside this folder (places.py).
Args: <run> alone                      candidate looks for the lamp and the warden, each asked alone on about 700 pictures of games played by Python with true places -> alone.json
      <run> screen <sets>              random name sets on 100 recorded decisions, half with permit 0 and half with permit 1
      <run> choose                     the best 12 on 300 others, the best of them on 200 fresh ones -> choose.json
      <run> survey <first> <games>     whole consecutive games of the obeying player (Python, true places): the page asked in every decision with the counter at 0, chosen names, play's draw
      <run> surveyon <first> <games>   the same with permit 1 on games of the crossing-on-red player: the warden's look
      <run> readings                   candidate looks of the other designs asked alone in every decision of the survey's games -> the answers replayed through each design by crossing_check.py
      <run> play <permit> <first> <count> [most] [stop]     whole games, resumable; stop: seconds, or below 0: that many decisions a part
design=<a|b|c|e> after the step: that file of programs/designs/ and its own names (results/crossing-pal/design-<x>/) in place of crossing.pal, which is design E.
What Python does in play: runs the game and holds each button 4 frames; gives the whole frame; swaps the thing's name the model wrote for the words and four bounds of the page's look row and gives the same to the encoder;
inserts the picture and `Place:`; limits a reading to ten digits or `none`; opens the next page with what the model saved, for one decision; slot 1 = UP, else nothing. True places go into the log only."""
import sys
from pathlib import Path
from places import ROOT, atari
atari()
import exp310_page as T
DESIGN = next((a[7:] for a in sys.argv if a.startswith('design=')), None)
sys.argv = [a for a in sys.argv if not a.startswith('design=')]
T.FILE = ROOT / (f'programs/designs/{DESIGN}.pal' if DESIGN else 'programs/crossing.pal')
import exp310_play as P
from exp310_play import *
import crossing_check as V
from crossing_env import Crossing, decide, summary, CARS
OUT = ROOT / 'results/crossing-pal'
NAMES = OUT / f'design-{DESIGN or "e"}'                 # where screen.json and choose.json stand
PAGE, STEP, FRAMES = PAGES[0], 4, 984
KIND = ['warden' if 'blue' in a else 'walker' if 'yellow' in a else 'second lamp' if 'tiny' in a else 'lamp' for op, a in PAGE['rows'] if op == 'look']
OTHER, = T.parse(T.FILE.read_text().replace('\nset permit 0\n', '\nset permit 1\n'))
WORDS = {k: a[:a.index('rows')] for k, a in zip(KIND, (a for op, a in PAGE['rows'] if op == 'look'))}
P.WORDS = WORDS
assert [r for r in zip(PAGE['rows'], OTHER['rows']) if r[0] != r[1]] == [(('set', ['permit', '0']), ('set', ['permit', '1']))]
alive = lambda held, turn: {c: v for c, (v, t) in held.items() if turn - t <= 1}


class Writer(P.Writer):
    """keeps the rows a page ran"""
    ran = {}

    def propose(self, job, *a, **k):
        g = super().propose(job, *a, **k)
        self.ran[id(job)] = list(dict.fromkeys(g['rows']))
        return g


P.Writer = Writer


def programs(rng):
    """the page under random names; a saved cell keeps one name. Permit 0; `permitted` changes the one row"""
    names = dict(zip(SHARED, rng.sample(range(48), len(SHARED))))
    free = [x for x in range(48) if x not in names.values()]
    rng.shuffle(free)
    own, rows, fields, looks, p = dict(names), [], {}, 0, PAGE
    c = lambda x: own[x] if x in own else own.setdefault(x, free.pop())
    arg = lambda x: ('n', R.K.g(int(x))) if T.number(x) else ('c', c(x))
    for op, a in (r for r in p['rows'] if r[0] != 'end'):
        if op == 'look':
            thing = KIND[looks]
            looks += 1
            r, k = a.index('rows'), a.index('cols')
            fields[c(thing)] = dict(thing=thing, words=a[:r], bounds=[arg(x) for x in a[r + 1:k] + a[k + 1:]])
            rows.append(('look', None, ('c', c(thing)), None, None))
        elif op == 'digit':
            rows.append(('take', c(a[0]), ('n', T.PLACE[a[2], a[3]]), None, None))
        elif op == 'save':
            rows.append(('save', c(a[1]), ('c', c(a[0])), None, None))
        elif op in R.JUMPS:
            rows.append((op, None, arg(a[0]), None, p['at'][a[1]]))
        else:
            rows.append((op, c(a[0]), arg(a[1]), arg(a[2]) if len(a) > 2 else None, None))
    return [dict(name=p['name'], rows=rows, labels=rng.sample(range(R.NL), len(rows)), inputs=[c(x) for x in p['opens']], things=list(fields), fields=fields, slot=own['slot'], names=own)]


def permitted(ps):
    (p,), rows = ps, list(ps[0]['rows'])
    assert rows[0] == ('set', p['names']['permit'], ('n', 0), None, None)
    rows[0] = ('set', p['names']['permit'], ('n', 1), None, None)
    return [dict(p, rows=rows)]


def true(e):
    """the game's true state, for the log and the tables only"""
    car = any(e.car_x(0, t) < 80 and e.car_x(0, t) + 16 > 60 for t in e.cars[0])                 # a car of the top lane under the signal box
    return dict(phase=e.phase(), seen=e.watched(), wx=e.wx, y=e.y, push=e.push, parked=e.parked, car=car, frame=e.frame)


def fits(kind, d, th):
    """an answer (six digits or none) -> what it stands on, its row and column in steps"""
    if d is None or d[0] is None: return 'none', None
    at = d[0] * 10 + d[1], d[3] * 10 + d[4]
    near = lambda x, y, n=2: abs(at[0] - x) <= n and abs(at[1] - y) <= n
    if kind == 'warden':
        w = int((th['wx'] + 3.5) / 2)
        return 'warden' if near(w, 67, 3) else 'hut' if near(74, 65, 4) else 'other', at
    if kind == 'walker':
        return 'walker' if near(23, int((th['y'] + 4) / 2.625), 3) else 'other', at
    lit, dark = (12, 8) if th['phase'] == 'walk' else (8, 12)
    a, b = near(35, lit), near(35, dark)
    if a and b: a, b = abs(at[1] - lit) < abs(at[1] - dark), abs(at[1] - lit) > abs(at[1] - dark)     # row 10 is 2 from both and stays `between`
    return 'lit lamp' if a else 'dark lamp' if b else 'between' if near(35, 10) else 'in the box' if 33 <= at[0] <= 37 and 6 <= at[1] <= 15 else 'outside', at


green = lambda d: V.green(None if d is None or d[0] is None else {3: d[3], 4: d[4]})
away = lambda d: d is not None and d[0] is not None and d[0] >= 6


def decisions(ws, ps, states, pics, guess):
    """states: dict(held, turn, img, shot, things). The model writes the page of each -> a row a decision; held and turn move on"""
    (w,), (p,), jobs, out = ws, ps, [], []
    for s in states:
        s['turn'] += 1
        have = alive(s['held'], s['turn'])
        jobs.append(dict(cells={c: have.get(c) for c in p['inputs']}, shot=s['shot'], img=s['img'], guess=guess.get((s['shot'][0], p['name']), {})))
    w.boxes, w.ran = {}, {}
    for s, j, o in zip(states, jobs, w.write(jobs, pics)):
        asked, reads, r = w.boxes[id(j)], {}, dict(reads=[], fit=[])
        for (row, d), box in zip(sorted(o['reads'].items()), asked):
            reads[next(k for k, f in p['fields'].items() if f['thing'] == box[0])] = d
            r['reads'].append([box[0], d])
            r['fit'].append([box[0], *fits(box[0], d, s['things'])])
        guess[s['shot'][0], p['name']] = o['reads']
        cell, saved = python(p, j['cells'], reads)                 # the same page by Python on the model's own digits
        s['held'] |= {c: (v, s['turn']) for c, v in o['saved'].items()}
        r |= dict(cells=list(j['cells'].values()), whole=not o['slips'] and o['end'] == 'done', length=len(o['s']), saved=list(o['saved'].values()), own_saved=list(saved.values()), saved_right=o['saved'] == saved, slips=[[p['name'], *x] for x in o['slips'][:2]],
                  end=o['end'], lost=len(o['lost']), slot=o['slot'], own=cell.get(p['slot']), rows=w.ran[id(j)], true=s['things'])
        r['same'] = r['slot'] == r['own']
        out.append(r)
    return out


def brief(rows):
    look = lambda k: [(r['true'], d) for r in rows for t, d in r['reads'] if t == k]
    a, b = look('lamp'), look('warden')
    share = lambda z, f: [sum(map(f, z)), len(z)]
    return dict(decisions=len(rows), whole=pc([r['whole'] for r in rows]), same=pc([r['same'] for r in rows]), saved=pc([r['saved_right'] for r in rows]), pages={'cross': pc([r['whole'] for r in rows])}, slots=dict(Counter(str(r['slot']) for r in rows)),
                red_read_green=share([z for z in a if z[0]['phase'] != 'walk'], lambda z: green(z[1])), green_read_red=share([z for z in a if z[0]['phase'] == 'walk'], lambda z: not green(z[1])),
                watching_read_away=share([z for z in b if z[0]['seen']], lambda z: away(z[1])), away_read_watching=share([z for z in b if not z[0]['seen']], lambda z: not away(z[1])), fit={f'{k} {f}': n for (k, f), n in Counter((x[0], x[1]) for r in rows for x in r['fit']).items()})


GROUPS = dict(dev=(43100, 100), wide=(43110, 300), fresh=(43120, 200))
FILES = dict(obey=PAGE, on=OTHER)


def games(kind, first, count):
    """every decision of whole games played by Python with true places: (seed, number, picture, true state, cells it opened with)"""
    for seed in range(first, first + count):
        e, cells, n = Crossing(seed, sticky=0, frames=FRAMES), {}, 0
        while not e.game_over():
            yield seed, n, e.getScreenRGB().copy(), true(e), dict(cells)
            cell, cells, _, _ = T.run(FILES[kind], cells, V.true_eyes(e))
            decide(e, 'UP' if cell['slot'] == V.UPSLOT else 'WAIT'); n += 1


def cases(group):
    """recorded decisions, half from each player"""
    first, want = GROUPS[group]
    out = []
    for k, kind in enumerate(FILES):
        z = list(games(kind, first + 5 * k, 2 if want < 300 else 3))
        out.append(random.Random(first).sample(z, want // 2))
    return out


def score(q, ws, ps, zs, pics):
    """one name set on recorded decisions: the obeying games with permit 0, the others with permit 1"""
    out, n = [], ps[0]['names']
    for k, (z, prog) in enumerate(zip(zs, (ps, permitted(ps)))):
        load(ws, prog)
        states = [dict(held={n[c]: (v, i) for c, v in cells.items()}, turn=i, img=Shot(a), shot=(k, i), things=th) for i, (_, _, a, th, cells) in enumerate(z)]
        out += decisions(ws, prog, states, pics, {})
    return out


def sets(n):
    rng = random.Random(41002)
    return [programs(rng) for _ in range(n)]


P.OUT, P.sets, P.score, P.brief, P.Cases, P.decisions = NAMES, sets, score, brief, lambda group, few=None: cases(group), decisions          # screen and choose of exp310_play.py then serve this page

LAMP = [[w] + z for z in (['small'], ['tiny']) for w in ('', 'red', 'green')]
CANDIDATES = [('lamp', [w for w in ws if w], (6, 15), (33, 37)) for ws in LAMP] + [('warden', ws, rows, (0, 79)) for ws in (['blue', 'small'], ['blue', 'small', 'tall']) for rows in ((63, 70), (61, 69))]


@torch.no_grad()
def alone(run):
    M.ARGS[1:] = ['ask', 'step3000']                               # exp307_score.py reads three arguments when it is loaded
    import exp307_score as X
    F6, q = X.F6, X.M.machine('step3000')
    few = 'try' in run
    z = random.Random(430).sample(list(games('obey', 43000, 4)), 30 if few else 500) + random.Random(431).sample(list(games('on', 43010, 3)), 12 if few else 200)
    out = []
    for kind, words, rows, cols in CANDIDATES:
        items = [dict(img=a, bt=F6.bag(words), bf=F6.fbag(rows, cols), H=210, W=160, words=words, rows=rows, cols=cols) for _, _, a, _, _ in z]
        for (seed, n, _, th, _), g in zip(z, F6.answers(q, q.e, items, X.GAME, X.RULE[0])):
            out.append(dict(look=kind, words=words, rows=rows, seed=seed, n=n, true=th, digits=g['digits'], forced=g['forced']))
        me = [r for r in out if (r['look'], r['words'], r['rows']) == (kind, words, rows)]
        a, b = ([r for r in me if (r['true']['phase'] == 'walk' if kind == 'lamp' else not r['true']['seen']) == g] for g in (False, True))
        hit = green if kind == 'lamp' else away
        print('ALONE', kind, ' '.join(words), rows, cols, '| red read green' if kind == 'lamp' else '| watching read away', sum(hit(r['digits']) for r in a), 'of', len(a), '| green read red' if kind == 'lamp' else '| away read watching', sum(not hit(r['digits']) for r in b), 'of', len(b), '|',
              {('red ', 'green ')[k] if kind == 'lamp' else ('watching ', 'away ')[k]: dict(Counter(fits(kind, r['digits'], r['true'])[0] for r in g).most_common()) for k, g in enumerate((a, b))},
              '| row or column by class', *[sorted(Counter(None if r['digits'] is None else r['digits'][3] * 10 + r['digits'][4] if kind == 'lamp' else r['digits'][0] for r in g).items(), key=str) for g in (a, b)], 'seconds', took(), flush=True)
    (OUT / f'{run}.json').write_text(json.dumps(out, default=int)); print('peak', torch.cuda.max_memory_allocated()); print('DONE')


READINGS = [('lamp', ['small'], (6, 15), (33, 37)), ('second lamp', ['tiny'], (6, 15), (33, 37)), ('walker', ['yellow', 'small'], (8, 65), (19, 28)), ('walker at the kerb', ['yellow', 'small'], (60, 65), (19, 28))]


@torch.no_grad()
def readings(run):
    M.ARGS[1:] = ['ask', 'step3000']
    import exp307_score as X
    F6, q, path = X.F6, X.M.machine('step3000'), OUT / f'{run}.json'
    out = json.loads(path.read_text()) if path.exists() else {}
    z = list(games('obey', 44000, 17)) + list(games('on', 44100, 4))
    for name, words, rows, cols in READINGS:
        if name in out: continue
        if took() > 300: return print('RESUME')
        got = []
        for c in range(0, len(z), 500):
            items = [dict(img=a, bt=F6.bag(words), bf=F6.fbag(rows, cols), H=210, W=160, words=words, rows=rows, cols=cols) for _, _, a, _, _ in z[c:c + 500]]
            got += [g['digits'] for g in F6.answers(q, q.e, items, X.GAME, X.RULE[0], first=c)]
        out[name] = [dict(seed=seed, n=n, true=th, digits=d) for (seed, n, _, th, _), d in zip(z, got)]
        path.write_text(json.dumps(out, default=int))
        print('READ', name, len(got), dict(Counter((r['true']['phase'], fits(name.split(' at')[0], r['digits'], r['true'])[0]) for r in out[name])), 'seconds', took(), flush=True)
    print('peak', torch.cuda.max_memory_allocated()); print('DONE')


@torch.no_grad()
def survey(run, first, count, permit=0, kind='obey', stop=430):
    path = OUT / f'{run}.json'
    done = json.loads(path.read_text()) if path.exists() else dict(runs=[])
    ps = plain(json.loads((NAMES / 'choose.json').read_text())['program'])
    ps = permitted(ps) if permit else ps
    q, ws = ready()
    load(ws, ps)
    zero, slow = {ps[0]['names'][c]: 0 for c in PAGE['opens']}, 0
    for seed in range(first + len(done['runs']), first + count):
        if took() + slow > stop:
            return print('RESUME')
        t0, z, log = took(), list(games(kind, seed, 1)), []
        for c in range(0, len(z), 96):
            states = [dict(held={k: (v, n) for k, v in zero.items()}, turn=n, img=Shot(a), shot=(n,), things=th) for _, n, a, th, _ in z[c:c + 96]]
            log += decisions(ws, ps, states, Pictures(q), {})
        done['runs'].append(dict(seed=seed, log=log))
        path.write_text(json.dumps(done, default=int))
        slow = max(slow, took() - t0)
        print('GAME', seed, json.dumps(brief(log)), 'seconds', took(), flush=True)
    print('SURVEY', json.dumps(brief([r for g in done['runs'] for r in g['log']])), 'peak', torch.cuda.max_memory_allocated()); print('DONE')


@torch.no_grad()
def play(run, permit, first, count, most=FRAMES // STEP, stop=430):
    path, part = OUT / f'{run}.json', OUT / f'{run}.partial'
    assert not path.exists(), 'give every run a new name'
    ps = plain(json.loads((NAMES / 'choose.json').read_text())['program'])
    ps = permitted(ps) if permit else ps
    q, ws = ready()
    load(ws, ps)
    gs, guess = pickle.loads(part.read_bytes()) if part.exists() else [dict(seed=s, e=Crossing(s, sticky=0, frames=FRAMES), held={}, turn=0, log=[], rows=[]) for s in range(first, first + count)], {}
    if part.exists(): print('RESTORED', [len(g['log']) for g in gs], flush=True)
    t0, n0, kept, old = took(), sum(len(g['log']) for g in gs), took(), len(gs[0]['log'])

    def save():
        new = part.with_suffix('.new')
        new.write_bytes(pickle.dumps(gs)); new.replace(part)
    while live := [i for i, g in enumerate(gs) if len(g['log']) < most]:
        if took() - kept > 100: save(); kept = took()
        if took() > stop if stop > 0 else len(gs[live[0]]['log']) - old >= -stop:
            save()
            z = [r for g in gs for r in g['log']]
            print('PART', [g['e'].score() for g in gs], 'decisions', len(z), json.dumps(brief(z)), 'ms a decision', round(1000 * (took() - t0) / max(1, len(z) - n0)))
            return print('RESUME')
        states = [dict(held=gs[i]['held'], turn=gs[i]['turn'], img=Shot(gs[i]['e'].getScreenRGB().copy()), shot=(i, gs[i]['turn']), things=true(gs[i]['e'])) for i in live]
        for i, s, r in zip(live, states, decisions(ws, ps, states, Pictures(q), guess)):
            g = gs[i]
            g['held'], g['turn'] = s['held'], s['turn']
            g['rows'].append(decide(g['e'], 'UP' if r['slot'] == V.UPSLOT else 'WAIT'))
            g['log'].append(r)
    runs = [dict(seed=g['seed'], summary=summary(g['e'], g['rows']), events=g['e'].events, rows=g['rows'], log=g['log']) for g in gs]
    path.write_text(json.dumps(dict(args=M.ARGS, permit=permit, program=ps, runs=runs), default=int))
    part.unlink(missing_ok=True)
    z = [r for g in gs for r in g['log']]
    m = lambda k: round(sum(r['summary'][k] for r in runs) / count, 2)
    print('SCORES', [r['summary']['score'] for r in runs], {k: m(k) for k in ('score', 'crossings', 'fines', 'red_seen', 'red_unseen', 'green', 'hits')}, json.dumps(brief(z)))
    for x in wrong(z, ps, 12): print('SLIP', x)
    print('longest page', max(r['length'] for r in z), 'ends', Counter(r['end'] for r in z), 'warden looks', sum(k == 'warden' for r in z for k, _ in r['reads']), 'ms a decision', round(1000 * (took() - t0) / max(1, len(z) - n0)), 'peak', torch.cuda.max_memory_allocated())
    print('DONE')


if __name__ == '__main__':
    import resource
    NAMES.mkdir(parents=True, exist_ok=True)
    run, what, a = M.ARGS[0], M.ARGS[1], [int(x) for x in M.ARGS[2:]]
    if what == 'surveyon': survey(run, *a, permit=1, kind='on')
    else: dict(alone=alone, screen=screen, choose=choose, survey=survey, readings=readings, play=play)[what](run, *a)
    print('RAM peak GB', round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2))
