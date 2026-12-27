"""exp310: Freeway played by the model, exp307/step3000.pt, from freeway-lanecut-lines.pal: three pages a decision, the field of every look worked out on the page. No training. Needs a GPU.
Args: <run> trial              one random name set: 24 recorded decisions, then 12 games for 15 decisions: seconds a decision, tokens a page
      <run> record             recorded decisions, the program played by Python with the game's colours, a third of the time random buttons (CPU; no model)
      <run> screen <sets>      random name sets on 100 recorded decisions
      <run> choose             the best 12 on 300 others, the best of them on 200 fresh ones (as exp290_play.py choose)
      <run> play <first> <count>   whole games, resumable; results/exp310/<run>.json
What Python does: gives the whole frame; opens a page with what stands in the save lines (a saved cell opens the next three pages, then it is `none`), in the page's order;
swaps the thing's name the model wrote for the field's words and its four bounds, two digits each, which it takes from the cells as the model wrote them ON THE PAGE (a bound that is `none` or no digit ends the page), and gives the same numbers to the encoder;
inserts the picture and `Place:`; limits a reading to ten digits or `none`; turns the slot into a button (4 = UP, 0 or no legal slot = nothing). True places come from the game's colours and score, nothing else."""
import exp309_play as Z
from exp309_play import M, X, W, F6, H, np, torch
import json, pickle, random, sys, time
from collections import Counter
from pathlib import Path
import exp310_page as T
from exp310_edge import on, sx, sy, mid, lane_of
sys.argv = ['exp298_free.py', 'x', '1', '1', 'record']              # its game's colours; `record` = no model
import exp298_free as C
from exp246_env import start
sys.argv = ['exp310_play.py', *M.ARGS]
OUT, R, pc, took = Path('results/exp310'), W.R, X.pc, M.took
PAGES = T.parse(T.FILE.read_text())
SHARED = list(dict.fromkeys(c for p in PAGES for c in p['opens']))
WORDS = dict(hen=['yellow', 'small'], ahead=['small'], beside=['small'])
GROUPS = dict(dev=(32200, 2, 100), wide=(32210, 6, 300), fresh=(32220, 4, 200))
ACT = {4: 2}                                                      # slot -> the emulator's button; anything else: nothing


def programs(rng):
    """the three pages under random names; a saved cell has one name on all pages"""
    names = dict(zip(SHARED, rng.sample(range(48), 48)))
    out = []
    for p in PAGES:
        free = [x for x in range(48) if x not in names.values()]
        rng.shuffle(free)
        own, rows, fields, looks = dict(names), [], {}, 0
        c = lambda x: own[x] if x in own else own.setdefault(x, free.pop())
        arg = lambda x: ('n', R.K.g(int(x))) if T.number(x) else ('c', c(x))
        body = [r for r in p['rows'] if r[0] != 'end']
        for op, a in body:
            if op == 'look':
                thing = 'hen' if p['name'] == 'hen' else ('ahead', 'beside')[looks]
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
        out.append(dict(name=p['name'], rows=rows, labels=rng.sample(range(R.NL), len(rows)), inputs=[c(x) for x in p['opens']], things=list(fields), fields=fields, slot=own.get('slot'), names=own))
    return out


def plain(ps):
    """programs again after JSON"""
    pair = lambda x: tuple(x) if isinstance(x, list) else x
    for p in ps:
        p['rows'] = [tuple(pair(x) for x in r) for r in p['rows']]
        p['fields'] = {int(k): dict(v, bounds=[tuple(b) for b in v['bounds']]) for k, v in p['fields'].items()}
    return ps


class Pictures:
    """stands where the ready-made image tokens stood: looks at a picture with words and field when a page first asks for it"""
    def __init__(self, q):
        self.q, self.have, self.looks = q, {}, 0

    def __getitem__(self, keys):
        new = [k for k in dict.fromkeys(k[:-1] for k in keys) if k not in self.have]
        if new:
            img = {k[:-1]: k[-1].a for k in keys}
            z = torch.cat(M.features(self.q, [(img[k], np.concatenate([F6.bag(WORDS[k[1]]), F6.fbag(k[2], k[3])])) for k in new], 16))
            self.looks += len(new)
            self.have.update(zip(new, z))
        return torch.stack([self.have[k[:-1]] for k in keys])


class Shot:
    def __init__(self, a):
        self.a = a


class Writer(Z.Writer):
    """exp309_play.Writer whose field comes from the page"""
    def load(self, p):
        W.Writer.load(self, p)
        self.mine = self.q.together

    def write(self, jobs, feats):
        self.q.together = self.mine
        return super().write(jobs, feats)

    def propose(self, job, fixed, upto, most=1500):
        cell, reads, s = dict(job['cells']), {}, self.opening(job['cells'])
        g = dict(s=s, first=len(s), pics=[], pix=[], asked=[], digit={}, rows=[], want=[], cell=cell, reads=reads, end=None, saved={}, told={}, boxes=[])
        f, two = self.follow(cell, reads, g['saved']), lambda n: [self.q.say[n // 10], self.q.say[n % 10]]
        try:
            x = next(f)
            while len(s) < most:
                if type(x) is tuple and x[0] == 'picture':
                    l = self.p['fields'][x[1]]
                    b = [v if k == 'n' else cell.get(v) for k, v in l['bounds']]
                    if any(v is None or not 0 <= v <= 9 for v in b) or max(b[::2]) > 7:
                        raise W.Broken('no bound')
                    n = [b[k] * 10 + b[k + 1] for k in (0, 2, 4, 6)]
                    name = s.pop()
                    g['told'][len(s)] = name
                    s += M.words(self.q, dict(words=l['words'], rows=n[:2], cols=n[2:]))
                    g['pics'].append((len(s), None)); g['pix'].append((job['shot'], l['thing'], tuple(n[:2]), tuple(n[2:]), job['img'])); g['boxes'].append([l['thing'], *n])
                    s += self.q.v.block + self.q.place
                    x = next(f)
                    continue
                at = len(s)
                if type(x) is tuple:
                    g['digit'][at] = x[1]
                    guess = job['guess'].get(self.here, W.SEEN)[x[1]]
                    x = self.q.say[(10 if x[1] == 0 else 0) if guess is None else guess]
                    g['pics'][-1] = g['pics'][-1][0], at
                elif at - 1 in g['digit'] and len(g['pics']) == upto:
                    break
                s.append(fixed.get(at, x))
                g['asked'].append(at); g['rows'].append(self.here); g['want'].append(x)
                x = f.send(s[at])
            else:
                g['end'] = 'too long'
        except StopIteration:
            g['end'] = 'done'
        except W.Broken as e:
            g['end'] = str(e)
        self.boxes[id(job)] = g['boxes']
        return dict(g, pics=[(a, e if e is None else e - 1) for a, e in g['pics']])
    boxes = {}


def python(p, cells, digits):
    """one page run by Python on the model's own digits (thing -> six digits) -> cells, saved"""
    cell, saved, i, now = {c: cells.get(c) for c in p['inputs']}, {}, 0, W.SEEN
    while i < len(p['rows']):
        op, dst, a, b, t = p['rows'][i]
        i += 1
        if op == 'look':
            now = digits.get(a[1]) or W.SEEN
        elif op == 'take':
            cell[dst] = now[H.PLACES[a[1] - 1]]
        elif op == 'save':
            saved[dst] = cell[a[1]]
        else:
            u = [cell[x[1]] if x[0] == 'c' else x[1] for x in (a, b) if x is not None]
            if op in R.JUMPS:
                if (u[0] is not None and u[0] > 0) == (op == 'jpos'):
                    i = t
            else:
                cell[dst] = None if None in u else R.CALC[op](*u)
    return cell, saved


def alive(held, turn):
    return {c: v for c, (v, t) in held.items() if turn - t <= 3}


def judge(thing, box, d, things):
    """what the answer stands on: on (the thing asked for), none, hen, car (another one), place; and whether anything asked for stood in the field"""
    kind = 'chicken' if thing == 'hen' else 'car'
    t, b, l, r = box
    st = None if d is None or d[0] is None else [((d[0] * 10 + d[1] + (d[2] + .5) / 4) / 80) * 160, ((d[3] * 10 + d[4] + (d[5] + .5) / 4) / 80) * 210]
    mine = [z for z in things if z['kind'] == kind and t <= sy(mid(z['box'])[1]) <= b and l <= sx(mid(z['box'])[0]) <= r]
    if st is None:
        return 'none', bool(mine)
    if any(on(st, z['box']) for z in mine):
        return 'on', True
    return next((dict(chicken='hen', car='car')[z['kind']] for z in things if z['kind'] in ('chicken', 'car') and on(st, z['box'])), 'place'), bool(mine)


def decisions(ws, ps, states, pics, guess):
    """states: dict(held, turn, img, shot). The model writes the three pages of each. -> a row a decision; held and turn move on"""
    out = [dict(pages={}, reads=[], slips=[], ends={}, lost=0) for _ in states]
    mine = [dict(held=dict(s['held']), turn=s['turn']) for s in states]                              # the same decision by Python on the model's own digits
    for w, p in zip(ws, ps):
        jobs = []
        for s, m in zip(states, mine):
            s['turn'] += 1; m['turn'] += 1
            have = alive(s['held'], s['turn'])
            jobs.append(dict(cells={c: have.get(c) for c in p['inputs']}, shot=s['shot'], img=s['img'], guess=guess.get((s['shot'][0], p['name']), {})))
        w.boxes = {}
        for s, m, j, o, r in zip(states, mine, jobs, w.write(jobs, pics), out):
            boxes, reads = w.boxes[id(j)], {}
            for (row, d), box in zip(sorted(o['reads'].items()), boxes):
                reads[next(k for k, f in p['fields'].items() if f['thing'] == box[0])] = d
                r['reads'].append([box[0], box[1:], d])
            guess[s['shot'][0], p['name']] = o['reads']
            page, saved = python(p, j['cells'], reads)
            r['pages'][p['name']] = dict(whole=not o['slips'] and o['end'] == 'done', length=len(o['s']), saved_right=o['saved'] == saved)
            r['slips'] += [[p['name'], *x] for x in o['slips'][:2]]
            r['ends'][p['name']], r['lost'] = o['end'], r['lost'] + len(o['lost'])
            cell, saved = python(p, alive(m['held'], m['turn']), reads)
            m['held'] |= {c: (v, m['turn']) for c, v in saved.items()}
            s['held'] |= {c: (v, s['turn']) for c, v in o['saved'].items()}
            if p['name'] == 'decide':
                r['slot'], r['own'] = o['slot'], cell[p['slot']]
    for s, r in zip(states, out):
        r['whole'] = all(x['whole'] for x in r['pages'].values())
        r['same'] = (r['slot'] == 4) == (r['own'] == 4) and r['slot'] in (0, 4)
        r['looks'] = [[k, *judge(k, b, d, s['things'])] for k, b, d in r['reads']]
    return out


def brief(rows):
    n = lambda k: Counter(x[1] for r in rows for x in r['looks'] if x[0] == k and x[2])
    e = lambda k: Counter(x[1] for r in rows for x in r['looks'] if x[0] == k and not x[2])
    share = lambda c, w: round(100 * c[w] / max(1, sum(c.values())), 1)
    return dict(decisions=len(rows), whole=pc([r['whole'] for r in rows]), same=pc([r['same'] for r in rows]), pages={k: pc([r['pages'][k]['whole'] for r in rows]) for k in ('hen', 'see', 'decide')},
                no_legal=sum(r['slot'] not in (0, 4) for r in rows), up=pc([r['slot'] == 4 for r in rows]), on={k: [share(n(k), 'on'), sum(n(k).values())] for k in WORDS},
                none_when_there={k: share(n(k), 'none') for k in WORDS}, none_when_empty={k: [share(e(k), 'none'), sum(e(k).values())] for k in WORDS})


def wrong(rows, ps, most=8):
    """first slip of a decision -> how often, how many wrong buttons"""
    c, b = Counter(), Counter()
    show = lambda k, i: 'end' if i >= len(ps[k]['rows']) else ' '.join([PAGES[k]['rows'][i][0], *PAGES[k]['rows'][i][1]])
    at = {p['name']: k for k, p in enumerate(ps)}
    for r in rows:
        if r['slips']:
            page, row, want, got, *_ = r['slips'][0]
            key = f'{page} row {row} `{show(at[page], row)}` {want!r} -> {got!r}'
            c[key] += 1
            b[key] += not r['same']
    return [(n, b[k], k) for k, n in c.most_common(most)]


def writers(q, ps):
    out = [Writer(q, *M.RULE) for _ in ps]                         # all made before the first is loaded: each keeps q's own `together`
    return out


def load(ws, ps):
    for w, p in zip(ws, ps):
        w.load(p)


def begin(seed):
    random.seed(seed)
    return start('freeway', seed)


def record(run):
    frames, rows = [], []
    for g, (first, count, want) in GROUPS.items():
        for seed in range(first, first + count):
            e, rng, held, turn, wild, bag = begin(seed), random.Random(seed), {}, 0, False, []
            while not e.game_over():
                n = len(bag)
                if n % 15 == 0:
                    wild = rng.random() < 1 / 3
                a = e.getScreenRGB().copy()
                things = C.label(a)

                def eyes(words, box):
                    t, b, l, r = box
                    z = sorted((sy(mid(x['box'])[1]) // 10, sx(mid(x['box'])[0]) // 10, sy(mid(x['box'])[1]), sx(mid(x['box'])[0])) for x in things if set(words) <= {*x['near'], x['size'], x['form']} and t <= sy(mid(x['box'])[1]) <= b and l <= sx(mid(x['box'])[0]) <= r)
                    return (z[0][3], z[0][2]) if z else None
                bag.append((a, dict(group=g, seed=seed, t=n, held={c: list(v) for c, v in held.items()}, turn=turn)))
                slot, _, turn = T.decide(PAGES, held, turn, eyes)
                button = rng.choice((0, 2, 5)) if wild else ACT.get(slot, 0)
                for _ in range(4):
                    e.act(button)
                    if e.game_over():
                        break
            for a, r in random.Random(seed).sample(bag, want // count):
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
        self.things = [C.label(a) for a in self.img]

    def states(self, ps):
        name = ps[0]['names'] | ps[1]['names'] | {c: ps[2]['names'][c] for c in PAGES[2]['opens']}
        return [dict(held={name[c]: tuple(v) for c, v in r['held'].items()}, turn=r['turn'], img=Shot(a), shot=(i,), things=t) for i, (r, a, t) in enumerate(zip(self.rows, self.img, self.things))]


def score(q, ws, ps, cases, pics):
    load(ws, ps)
    return decisions(ws, ps, cases.states(ps), pics, {})


def sets(n):
    rng = random.Random(31002)
    return [programs(rng) for _ in range(n)]


def ready():
    q = M.machine('step3000')
    return q, writers(q, PAGES)


@torch.no_grad()
def screen(run, many):
    part = OUT / 'screen.json'
    tried = json.loads(part.read_text()) if part.exists() else []
    q, ws = ready()
    c, ps, pics, slow = Cases('dev'), sets(many), Pictures(q), 0
    for k in range(len(tried), many):
        t0, rows = took(), score(q, ws, ps[k], c, pics)
        tried.append(dict(set=k, brief=brief(rows), slips=wrong(rows, ps[k], 5)))
        part.write_text(json.dumps(tried))
        slow = max(slow, took() - t0)
        print('SET', k, 'whole', tried[-1]['brief']['whole'], 'button', tried[-1]['brief']['same'], tried[-1]['brief']['pages'], 'seconds', took(), flush=True)
        if took() > 440 - slow and k + 1 < many:
            return print('RESUME')
    x = sorted((t['brief']['whole'] for t in tried), reverse=True)
    print('SCREEN whole: mean', round(sum(x) / len(x), 1), 'sorted', x, 'peak', torch.cuda.max_memory_allocated()); print('DONE')


@torch.no_grad()
def choose(run):
    part, tried = OUT / 'choose-part.json', json.loads((OUT / 'screen.json').read_text())
    best = [t['set'] for t in sorted(tried, key=lambda t: (-t['brief']['same'], -t['brief']['whole'], t['set']))[:12]]
    out = {int(k): v for k, v in json.loads(part.read_text()).items()} if part.exists() else {}
    q, ws = ready()
    ps, pics, c, slow = sets(len(tried)), Pictures(q), Cases('wide'), 0
    for k in best:
        if k in out:
            continue
        if took() > 440 - slow:
            return print('RESUME')
        t0, rows = took(), score(q, ws, ps[k], c, pics)
        out[k] = brief(rows)
        slow = max(slow, took() - t0)
        part.write_text(json.dumps(out))
        print('WIDE', k, out[k]['whole'], out[k]['same'], out[k]['pages'], wrong(rows, ps[k], 2), 'seconds', took(), flush=True)
    if took() > 440 - slow:
        return print('RESUME')
    k = max(out, key=lambda k: (out[k]['same'], out[k]['whole'], -k))
    rows = score(q, ws, ps[k], Cases('fresh'), Pictures(q))
    print('FRESH set', k, json.dumps(brief(rows)))
    for x in wrong(rows, ps[k]):
        print('SLIP', x)
    (OUT / 'choose.json').write_text(json.dumps(dict(wide=out, best=k, program=ps[k], fresh=rows, brief=brief(rows)), default=int))
    print('peak', torch.cuda.max_memory_allocated()); print('DONE')


@torch.no_grad()
def play(run, first, count, ps, most=None, stop=430):
    path, part = OUT / f'{run}.json', OUT / f'{run}.partial'
    assert not path.exists(), 'give every run a new name'
    q, ws = ready()
    load(ws, ps)
    env = [begin(first + i) for i in range(count)]
    games, guess, held = [dict(seed=first + i, score=0, frames=0, done=False, log=[], events=[], state=dict(held={}, turn=0)) for i in range(count)], {}, {}
    if part.exists():
        games = pickle.loads(part.read_bytes())
        for i, (e, g) in enumerate(zip(env, games)):
            if not g['done']:
                e.restoreState(g['emulator'])
                g.setdefault('saves', []).append(len(g['log']))
                held[i] = g['shot']                                # after a restore the emulator shows an old picture until the next button
    t0, n0, kept = took(), sum(len(g['log']) for g in games), took()

    def save():
        for e, g in zip(env, games):
            if not g['done']:
                g['emulator'], g['shot'] = e.cloneState(include_rng=True), e.getScreenRGB().copy()
        new = part.with_suffix('.new')
        new.write_bytes(pickle.dumps(games))
        new.replace(part)
    turn = 0
    while live := [i for i, g in enumerate(games) if not g['done'] and (most is None or len(g['log']) < most)]:
        if turn and turn % 100 == 0:
            print('PLAY', [g['score'] for g in games], 'frames', max(g['frames'] for g in games), 'seconds', took(), flush=True)
        if took() - kept > 100 and turn:
            save(); kept = took()
        if took() > stop:
            save()
            z = [r for g in games for r in g['log']]
            print('PART', [g['score'] for g in games], 'frames', max(g['frames'] for g in games), json.dumps(brief(z)), 'ms a decision', round(1000 * (took() - t0) / max(1, len(z) - n0)))
            return print('RESUME')
        shots = {i: held.pop(i) if i in held else env[i].getScreenRGB().copy() for i in live}
        states = [dict(games[i]['state'], img=Shot(shots[i]), shot=(i, turn), things=C.label(shots[i])) for i in live]
        for i, s, r in zip(live, states, decisions(ws, ps, states, Pictures(q), guess)):
            g = games[i]
            g['state'] = dict(held=s['held'], turn=s['turn'])
            hen = next((sy(mid(t['box'])[1]) for t in s['things'] if t['kind'] == 'chicken'), None)
            c = [s['held'].get(ps[0]['names'][k], (None,))[0] for k in ('kt', 'ku')]
            g['log'].append(dict({k: r[k] for k in ('slot', 'own', 'whole', 'same', 'slips', 'ends', 'looks', 'pages')}, frame=g['frames'], reads=r['reads'], hen=hen, c=None if None in c else c[0] * 10 + c[1], asked=None if hen is None else lane_of(hen)))
            for _ in range(4):
                x = env[i].act(ACT.get(r['slot'], 0))
                g['score'] += x
                if x:
                    g['events'].append([g['frames'], x])
                g['frames'] += 1
                if env[i].game_over():
                    g['done'] = True
                    break
        turn += 1
    for g in games:
        for k in ('emulator', 'shot', 'state'):
            g.pop(k, None)
    path.write_text(json.dumps(dict(args=M.ARGS, program=ps, runs=games), default=int))
    part.unlink(missing_ok=True)
    z = [r for g in games for r in g['log']]
    print('SCORES', [g['score'] for g in games], 'mean', round(sum(g['score'] for g in games) / count, 2), json.dumps(brief(z)))
    for x in wrong(z, ps, 12):
        print('SLIP', x)
    print('tokens a page, longest', {k: max(r['pages'][k]['length'] for r in z) for k in ('hen', 'see', 'decide')}, 'ends', Counter(v for r in z for v in r['ends'].values()).most_common(8), 'ms a decision', round(1000 * (took() - t0) / max(1, len(z) - n0)), 'peak', torch.cuda.max_memory_allocated())
    print('DONE')


@torch.no_grad()
def trial(run):
    if not (OUT / 'record.json').exists():
        return print('no recorded decisions'), print('DONE')
    q, ws = ready()
    ps, c = sets(1)[0], Cases('dev', 24)
    t0 = took()
    rows = score(q, ws, ps, c, Pictures(q))
    print('TRIAL', json.dumps(brief(rows)), 'seconds', took() - t0, 'ends', Counter(v for r in rows for v in r['ends'].values()))
    for x in wrong(rows, ps, 6):
        print('SLIP', x)
    print('READS', rows[0]['reads'], rows[0]['looks'], flush=True)
    del q, ws
    play(run, 32300, 12, ps, 15)


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    run, what, a = M.ARGS[0], M.ARGS[1], [int(x) for x in M.ARGS[2:]]
    if what == 'play':
        play(run, *a, plain(json.loads((OUT / 'choose.json').read_text())['program']))
    else:
        dict(trial=trial, record=record, screen=screen, choose=choose)[what](run, *a)
