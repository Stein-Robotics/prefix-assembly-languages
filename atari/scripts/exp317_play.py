"""exp317: Skiing played by the model, exp307/step3000.pt, from skiing.pal: one page of 91 rows a decision, three looks, nothing trained. exp310_play.py with what is Freeway's replaced (nothing older is edited). Needs a GPU.
Args: <run> record             frames and held cells, the page played by Python with step 1's ERRING eyes (exp317_count.Eyes), a third of the time random buttons (CPU; no model)
      <run> looks              step 2: the page's looks with their true fields on group `eyes`, asked alone -> looks.json (table: `python3 scripts/exp317_gate.py x table`)
      <run> screen <sets>      random name sets on 100 recorded decisions
      <run> choose             the best 12 on 300 others, the best of them on 200 fresh ones
      <run> tryplay <first> <count> <decisions> <stop>     the first decisions of games with name set 0, stopped and restored after <stop> seconds; the same without a stop must give the same buttons
      <run> play <first> <count>   whole games to CUT decisions, resumable
What Python does in play: gives the whole frame; swaps the thing's name the model wrote for the words and four bounds of the page's look row (the third look's bounds from the cells AS THE MODEL WROTE THEM) and gives the same to the encoder;
inserts the picture and `Place:`; limits a reading to ten digits or `none`; ends a page whose bound is `none`; opens the next page with what the model saved, for ONE decision; slot 1 = LEFT, 3 = RIGHT, else nothing, held for 8 frames. True places by the game's colours go into the log only."""
import sys
from pathlib import Path
sys.path[:0] = ['scripts', 'wsp']
import exp310_page as T
T.FILE = T.HERE / 'skiing.pal'
import exp310_play as P
from exp310_play import *
import exp317_count as C
P.OUT = OUT = Path('results/exp317')
C.OUT = OUT
PAGE, KIND, CUT, EVERY = PAGES[0], ('skier', 'flag', 'second'), 800, 8
WORDS = {k: a[:a.index('rows')] for k, a in zip(KIND, (a for op, a in PAGE['rows'] if op == 'look'))}      # the encoder's words stand in the page's look rows
P.WORDS = WORDS
GROUPS = dict(dev=(43000, 2, 100), wide=(43010, 6, 300), fresh=(43020, 4, 200), eyes=(43030, 8, 560))
BUTTON = {1: 4, 3: 3}
button = lambda slot: slot if slot in (1, 3) else 2
P.alive = alive = lambda held, turn: {c: v for c, (v, t) in held.items() if turn - t <= 1}


def boxes(f):
    """true places in pixels by the game's colours: the skier's box (None), whether a tree touches it, the blue flags' boxes. Scoring only"""
    y, x = np.where((f[30:72] == C.RED).all(-1))
    ski = [int(x.min()), int(y.min()) + 30, int(x.max()) + 1, int(y.max()) + 31] if len(x) else None
    tree = False
    if ski:
        a = f[max(0, ski[1] - 2):ski[3] + 2, max(0, ski[0] - 2):ski[2] + 2].astype(int)
        tree = bool(((a[..., 1] > a[..., 0] + 20) & (a[..., 1] > a[..., 2] + 20)).sum() > 3)
    m, out = (f == C.BLUE).all(-1), []
    ys = np.where(m.any(1))[0]
    for g in np.split(ys, np.where(np.diff(ys) > 6)[0] + 1) if len(ys) else []:
        xs = np.where(m[g[0]:g[-1] + 1].any(0))[0]
        out += [[int(h[0]), int(g[0]), int(h[-1]) + 1, int(g[-1]) + 1] for h in np.split(xs, np.where(np.diff(xs) > 3)[0] + 1)]
    return dict(ski=ski, tree=tree, flags=out)


step = lambda b: (min(79, int((b[0] + b[2]) / 4)), min(79, int((b[1] + b[3]) / 2 / 2.625)))
inside = lambda z, f: f[0] <= z[1] <= f[1] and f[2] <= z[0] <= f[3]
px = lambda d: None if d is None or d[0] is None else [(d[0] * 10 + d[1] + (d[2] + .5) / 4) * 2, (d[3] * 10 + d[4] + (d[5] + .5) / 4) * 2.625]


def judge(kind, box, st, th):
    """an answer in pixels against the frame: dict(have: fits in the field, kind: near (within 2 pixels of a fit in the field), by (within 3 steps of one), none, between (the two flags of a gate), out (within 3 steps of a flag outside the field), far; err: steps across and down from the nearest fit; which: its number from the left; at: its place)"""
    fits = sorted(b for b in ([th['ski']] if th['ski'] else []) if inside(step(b), box)) if kind == 'skier' else sorted(b for b in th['flags'] if inside(step(b), box))
    out = dict(have=len(fits), fits=[step(b) for b in fits], tree=th['tree'])
    if st is None:
        return dict(out, kind='none')
    at = (min(79, int(st[0] / 2)), min(79, int(st[1] / 2.625)))
    far = lambda b: max(abs(st[0] - (b[0] + b[2]) / 2), abs(st[1] - (b[1] + b[3]) / 2))
    away = lambda b: max(abs(at[0] - step(b)[0]), abs(at[1] - step(b)[1]))
    out['at'] = at
    if fits:
        k = min(range(len(fits)), key=lambda k: far(fits[k]))
        if far(fits[k]) <= 2 or away(fits[k]) <= 3:
            return dict(out, kind='near' if far(fits[k]) <= 2 else 'by', which=k, err=[at[0] - step(fits[k])[0], at[1] - step(fits[k])[1]])
        s = [step(b) for b in fits]
        if any(a[1] == b[1] and a[0] < at[0] < b[0] <= a[0] + 18 and abs(at[1] - a[1]) <= 3 for a in s for b in s):
            return dict(out, kind='between')
    if kind != 'skier' and any(away(b) <= 3 for b in th['flags']):
        return dict(out, kind='out')
    return dict(out, kind='far')


good = lambda j: j['kind'] in ('near', 'by')


def programs(rng):
    """the page under random names; a saved cell keeps one name"""
    names = dict(zip(SHARED, rng.sample(range(48), 48)))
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


def decisions(ws, ps, states, pics, guess):
    """states: dict(held, turn, img, shot, things). The model writes the page of each -> a row a decision; held and turn move on"""
    (w,), (p,), jobs, out = ws, ps, [], []
    for s in states:
        s['turn'] += 1
        have = alive(s['held'], s['turn'])
        jobs.append(dict(cells={c: have.get(c) for c in p['inputs']}, shot=s['shot'], img=s['img'], guess=guess.get((s['shot'][0], p['name']), {})))
    w.boxes = {}
    for s, j, o in zip(states, jobs, w.write(jobs, pics)):
        asked, reads, r = w.boxes[id(j)], {}, dict(reads=[], looks=[])
        for (row, d), box in zip(sorted(o['reads'].items()), asked):
            reads[next(k for k, f in p['fields'].items() if f['thing'] == box[0])] = d
            r['reads'].append([box[0], box[1:], d])
            r['looks'].append([box[0], judge(box[0], box[1:], px(d), s['things'])])
        guess[s['shot'][0], p['name']] = o['reads']
        cell, saved = python(p, j['cells'], reads)                 # the same page by Python on the model's own digits
        s['held'] |= {c: (v, s['turn']) for c, v in o['saved'].items()}
        r |= dict(whole=not o['slips'] and o['end'] == 'done', length=len(o['s']), saved_right=o['saved'] == saved, slips=[[p['name'], *x] for x in o['slips'][:2]], end=o['end'], lost=len(o['lost']), slot=o['slot'], own=cell.get(p['slot']))
        r['same'] = r['slot'] in (1, 2, 3) and r['slot'] == r['own']
        out.append(r)
    return out


def brief(rows):
    def look(k):
        z = [x[1] for r in rows for x in r['looks'] if x[0] == k]
        a, b = [j for j in z if j['have']], [j for j in z if not j['have']]
        share = lambda c, *w: round(100 * sum(j['kind'] in w for j in c) / max(1, len(c)), 1)
        return dict(there=len(a), near=share(a, 'near'), by=share(a, 'by'), none=share(a, 'none'), far=share(a, 'far', 'out', 'between'), empty=len(b), empty_none=share(b, 'none'))
    return dict(decisions=len(rows), whole=pc([r['whole'] for r in rows]), same=pc([r['same'] for r in rows]), pages={'ski': pc([r['whole'] for r in rows])}, saved=pc([r['saved_right'] for r in rows]),
                no_legal=sum(r['slot'] not in (1, 2, 3) for r in rows), slots=dict(Counter(str(r['slot']) for r in rows)), looks={k: look(k) for k in KIND})


def begin(seed):
    """the count's start: sticky buttons .25, then 0 to 30 frames without a button -> emulator, score, frames"""
    e, s, t = C.new(seed), 0, 0
    for _ in range(random.Random(seed).randrange(31)):
        s += e.act(0); t += 1
    return e, s, t


def record(run):
    import zlib
    frames, rows = [], []
    for g, (first, count, want) in GROUPS.items():
        for seed in range(first, first + count):
            (e, _, _), rng, held, wild, bag, d, eyes = begin(seed), random.Random(seed), {}, False, [], 0, C.Eyes(C.options(''), True, f'record {seed}')
            while not e.game_over() and d < CUT:
                if d % 15 == 0:
                    wild = rng.random() < 1 / 3
                a = e.getScreenRGB().copy()
                eyes.now, eyes.frame = C.things(a), zlib.crc32(a[30:180].tobytes())
                bag.append((a, dict(group=g, seed=seed, t=d, held={c: list(v) for c, v in held.items()}, turn=d)))
                d += 1
                cell, saved, _, _ = T.run(PAGE, alive(held, d), eyes)
                held |= {c: (v, d) for c, v in saved.items()}
                slot = rng.choice((1, 2, 3)) if wild else cell['slot']
                for _ in range(EVERY):
                    e.act(BUTTON.get(slot, 0))
                    if e.game_over():
                        break
            for a, r in random.Random(seed).sample(bag, min(len(bag), want // count)):
                rows.append(dict(r, frame=len(frames)))
                frames.append(a)
            print('RECORD', g, seed, 'decisions', len(bag), 'seconds', took(), flush=True)
    np.savez_compressed(OUT / 'record.npz', frames=np.stack(frames))
    (OUT / 'record.json').write_text(json.dumps(rows))
    print('kept', Counter(r['group'] for r in rows)); print('DONE')


class Cases:
    def __init__(self, group, few=None):
        self.rows = [r for r in json.loads((OUT / 'record.json').read_text()) if r['group'] == group][:few]
        f = np.load(OUT / 'record.npz')['frames']
        self.img = [f[r['frame']] for r in self.rows]
        self.things = [boxes(a) for a in self.img]

    def states(self, ps):
        name = ps[0]['names']
        return [dict(held={name[c]: tuple(v) for c, v in r['held'].items()}, turn=r['turn'], img=Shot(a), shot=(i,), things=t) for i, (r, a, t) in enumerate(zip(self.rows, self.img, self.things))]


for k, v in dict(programs=programs, decisions=decisions, brief=brief, Cases=Cases).items():
    setattr(P, k, v)                                               # screen, choose, sets and score of exp310_play.py then serve this page


def second(x):
    """the page's own field for the second flag, from a flag at x"""
    return min(7, (x + 8) // 10) * 10 + (x + 8) % 10


def look_cases(few=None):
    c, out = Cases('eyes', few), []
    for i, (r, a, t) in enumerate(zip(c.rows, c.img, c.things)):
        ask = lambda kind, box, name: out.append(dict(i=i, seed=r['seed'], t=r['t'], look=kind, name=name, box=box, th=t, img=a))
        ask('skier', [12, 26, 0, 79], 'skier')
        f = [22, 60, 0, 79]
        fits = sorted((step(b)[1], step(b)[0]) for b in t['flags'] if inside(step(b), f))
        ask('flag', f, f'flag, {len(fits)} in the field')
        if len(fits) >= 2:
            y, x = fits[0]
            pair = sorted(b for a_, b in fits if a_ == y)
            if len(pair) == 2:
                ask('second', [22, 60, second(pair[0]), 79], 'second, there')
                ask('second', [22, 60, second(pair[1]), 79], 'second, not there')
    return out


@torch.no_grad()
def looks(run):
    M.ARGS[1:] = ['ask', 'step3000']                               # exp307_score.py reads three arguments when it is loaded, as exp311_look.py gave them
    import exp307_score as X
    F6, few = X.F6, 12 if 'try' in run else None
    q, cs = X.M.machine('step3000'), look_cases(few)
    order = list(range(len(cs)))
    random.Random(317).shuffle(order)
    items = [dict(img=cs[o]['img'], bt=F6.bag(WORDS[cs[o]['look']]), bf=F6.fbag(cs[o]['box'][:2], cs[o]['box'][2:]), H=210, W=160, words=WORDS[cs[o]['look']], rows=cs[o]['box'][:2], cols=cs[o]['box'][2:]) for o in order]
    got = F6.answers(q, q.e, items, X.GAME, X.RULE[0])
    out = []
    for o, g in zip(order, got):
        c = {k: v for k, v in cs[o].items() if k != 'img'}
        out.append(dict(c, st=g['st'], forced=g['forced'], judge=judge(c['look'], c['box'], g['st'], c['th'])))
    (OUT / f'{"looks" if not few else run}.json').write_text(json.dumps(out, default=float))
    print('LOOKS', len(out), Counter((r['name'], r['judge']['kind']) for r in out).most_common(40), 'forced', sum(r['forced'] > 0 for r in out), 'seconds', took(), 'peak', torch.cuda.max_memory_allocated()); print('DONE')


def fakelooks(run):
    """looks.json's form with exp317_count's assumed errors in place of the model: a test of the tables and the draw (CPU)"""
    out, e = [], C.Eyes(C.options(''), True, 'fake')
    for k, c in enumerate(look_cases()):
        a = c.pop('img')
        e.now, e.frame = C.things(a), k
        z = e(WORDS[c['look']], c['box'])
        st = z and [z[0] * 2 + 1, z[1] * 2.625 + 1.3]
        out.append(dict(c, st=st, judge=judge(c['look'], c['box'], st, c['th'])))
    (OUT / 'tryfake.json').write_text(json.dumps(out, default=float)); print('DONE')


gates = lambda e: (lambda b: b // 16 * 10 + b % 16)(int(e.getRAM()[107]))      # gates still to come, as the game counts them


@torch.no_grad()
def play(run, first, count, ps, most=None, stop=430):
    """exp310_play.play for this game. most: stop after that many decisions a game"""
    path, part = OUT / f'{run}.json', OUT / f'{run}.partial'
    assert not path.exists(), 'give every run a new name'
    q, ws = ready()
    load(ws, ps)
    env = [begin(first + i) for i in range(count)]
    games, guess, held, end = [dict(seed=first + i, score=s, frames=t, done=False, over=False, log=[], state=dict(held={}, turn=0)) for i, (_, s, t) in enumerate(env)], {}, {}, most or CUT
    env = [e for e, _, _ in env]
    if part.exists():
        games = pickle.loads(part.read_bytes())
        for i, (e, g) in enumerate(zip(env, games)):
            if not g['done']:
                e.restoreState(g['emulator'])
                g.setdefault('saves', []).append(len(g['log']))
                held[i] = g['shot']                                # after a restore the emulator shows an old picture until the next button
        print('RESTORED', [len(g['log']) for g in games], flush=True)
    t0, n0, kept, turn = took(), sum(len(g['log']) for g in games), took(), 0

    def save():
        for e, g in zip(env, games):
            if not g['done']:
                g['emulator'], g['shot'] = e.cloneState(include_rng=True), e.getScreenRGB().copy()
        new = part.with_suffix('.new')
        new.write_bytes(pickle.dumps(games))
        new.replace(part)
    while live := [i for i, g in enumerate(games) if not g['done'] and len(g['log']) < end]:
        if turn and turn % 50 == 0:
            z = [r for g in games for r in g['log']]
            print('PLAY decision', max(len(g['log']) for g in games), 'live', len(live), 'scores', [round(g['score']) for g in games], 'whole', pc([r['whole'] for r in z]), 'same', pc([r['same'] for r in z]), 'ms a decision', round(1000 * (took() - t0) / max(1, len(z) - n0)), 'seconds', took(), flush=True)
        if took() - kept > 100 and turn:
            save(); kept = took()
        if took() > stop:
            save()
            return print('RESUME')
        shots = {i: held.pop(i) if i in held else env[i].getScreenRGB().copy() for i in live}
        states = [dict(games[i]['state'], img=Shot(shots[i]), shot=(i, turn), things=boxes(shots[i])) for i in live]
        for i, s, r in zip(live, states, decisions(ws, ps, states, Pictures(q), guess)):
            g = games[i]
            g['state'] = dict(held=s['held'], turn=s['turn'])
            g['log'].append(dict(r, frame=g['frames'], ski=s['things']['ski'], flags=s['things']['flags'], left=gates(env[i])))
            for _ in range(EVERY):
                g['score'] += env[i].act(BUTTON.get(r['slot'], 0))
                g['frames'] += 1
                if env[i].game_over():
                    g['done'] = g['over'] = True
                    break
            g['left'] = gates(env[i])
        turn += 1
    for g in games:
        for k in ('emulator', 'shot', 'state'):
            g.pop(k, None)
    path.write_text(json.dumps(dict(args=M.ARGS, program=ps, runs=games), default=int))
    part.unlink(missing_ok=True)
    z = [r for g in games for r in g['log']]
    print('SCORES', [round(g['score']) for g in games], 'over', sum(g['over'] for g in games), 'gates left', [g['left'] for g in games], json.dumps(brief(z)))
    for x in wrong(z, ps, 12):
        print('SLIP', x)
    print('longest page', max(r['length'] for r in z), 'ends', Counter(r['end'] for r in z).most_common(8), 'ms a decision', round(1000 * (took() - t0) / max(1, len(z) - n0)), 'peak', torch.cuda.max_memory_allocated())
    print('DONE')


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    run, what, a = M.ARGS[0], M.ARGS[1], [int(x) for x in M.ARGS[2:]]
    if what == 'play':
        play(run, *a, plain(json.loads((OUT / 'choose.json').read_text())['program']))
    elif what == 'tryplay':
        play(run, a[0], a[1], sets(1)[0], a[2], a[3])
    else:
        dict(record=record, looks=looks, fakelooks=fakelooks, screen=screen, choose=choose)[what](run, *a)
