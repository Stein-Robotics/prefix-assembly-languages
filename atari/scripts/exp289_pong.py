"""exp289: a short Pong game that the model sees and computes itself. No training. Checkpoint exp288 `look3000`, program pong-short.pal.
Args: glance name                    the 71 recorded things the grader called absent, as pictures
      python name first count cap    Python plays the same program: with the old finder, with the game's colours, and never moving. No model time beyond the old finder
      record name                    recorded decisions with the true digits of the decision before, first decisions, stretches without a ball
      free name                      100 pages written over the whole vocabulary under 20 random name sets; which digit is lost to which word; then 20 pages word by word
      names name sets                random name sets on 100 decisions; the best on 200 others
      ahead name limits...           after the first four games: the program looking fewer frames ahead, same names
      play name first count cap [frames ahead] [seconds a part]      live, resumable; the save points are in the result
      replay name                    a finished play file replayed with its save points, no model"""
import faulthandler, json, pickle, random, resource, sys, time
from collections import Counter
from pathlib import Path
ARGS = sys.argv[1:]
import exp289_page as W
from exp289_page import H, P, Q, R, KEEP, np, torch, D, load, right, spot, digits, scene, off, SEEN
OUT, clock = Path('results/exp289'), time.time()
BUTTON = {1: 3, 2: 0, 3: 4}                                        # up, nothing, down
NAME = {None: 'none', 1: 'UP', 2: 'WAIT', 3: 'DOWN'}
CK = KEEP / 'exp288/look3000.pt'
GIVEN = [None]                                                     # exp290: another program to play, whose save lines carry the cells
pc = lambda x: round(100 * float(np.mean(x)), 1) if len(x) else None
took = lambda: round(time.time() - clock)


def crop(e):
    return e.getScreenRGB().copy()[34:194]


def begin(seed):
    from exp254_play import start
    return start('pong', seed)


class Finder:
    """the old finder of the arcade runs: one peak each for ball and paddle. It always names a place, also when the thing is not there"""
    def __init__(self, v):
        from types import SimpleNamespace
        from exp254_play import Eyes
        self.eyes = Eyes(SimpleNamespace(v=v))

    def __call__(self, frames):
        view, seen = (0, 0, 160, 160), {}
        ask = lambda s: self.eyes({i: ('FIND', view, s) for i in range(len(frames))}, dict(enumerate(frames)), seen)
        b, p = ask('BRIGHT_SMALL'), ask('GREEN_TALL')
        return [dict(ball=digits(b[i][:2]), pad=digits(p[i][:2])) for i in range(len(frames))]


def step(e, r, slot, cap):
    """two frames, sticky buttons as in the emulator's settings"""
    for _ in range(min(2, cap - r['frames'])):
        x = e.act(BUTTON.get(slot, 0))
        if x:
            r['events'].append([r['frames'], x]); r['score'] += x
        r['frames'] += 1
        if e.game_over():
            r['done'] = True
            break


def things(p, d):
    """by name -> by thing of the program"""
    return dict(zip(p['things'], (d['ball'], d['pad'])))


def fresh(p):
    return {c: None for c in p['inputs']}


def carry(p, cells):
    """the fixed rule of Python between two pages: each OLD cell gets what was written into its cell on the page before; `none` if nothing was"""
    return {new: cells.get(was) for new, was in p['old'].items()}


def glance(name):
    from PIL import Image
    d = json.loads(Path('results/exp288/look3000.json').read_text())['frames']['looks']
    seq = []
    for k in range(4):                                             # as exp283_look.recorded
        e, r, b, one = begin(28300 + k), random.Random(k), 0, []
        for t in range(400):
            if t % 6 == 0:
                b = r.choice((3, 0, 4))
            for _ in range(2):
                e.act(b)
            a = crop(e)
            one.append((a, (a[:, :, 0] == 236).sum() == 8))
        go = next((t for t in range(len(one) - 75) if one[t][1] and one[t + 1][1]), 0)
        seq += [a for a, _ in one[go:go + 75]]
    rows, tiles = [], []
    for l in d:
        if l['there']:
            continue
        a, what = seq[l['page']], ('ball', 'pad')[l['pong']]
        place, n = spot(a)
        rows.append([l['page'], what, n[what], place[what], l['read'], off(l['read'], place[what])])
        if len(rows) % 9 == 1:
            tiles.append(np.pad(a, ((0, 4), (0, 4), (0, 0)), constant_values=255))
    for w in ('ball', 'pad'):
        z = [r for r in rows if r[1] == w]
        print(w, len(z), 'pixels seen', dict(Counter(r[2] for r in z)), 'nothing in the picture', sum(r[2] == 0 for r in z), 'read within 2 / 5 pixels of the middle of what is seen', [sum(r[5] is not None and r[5] <= x for r in z) for x in (2, 5)])
    for r in rows[::6]:
        print(r)
    Image.fromarray(np.concatenate(tiles[:8], 1)).save(OUT / 'glance.png')
    (OUT / f'{name}.json').write_text(json.dumps(rows, default=float))
    print('DONE')


def python(name, first, count, cap, lead=24):
    from exp254_play import Runtime
    if lead != 24:
        W.SOURCE = W.SOURCE.with_name(f'pong-short{lead}.pal')
    path = OUT / f'{name}.json'
    assert not path.exists(), 'give every run a new name'
    eye, p, res = Finder(Runtime('249-600').v), W.program(random.Random(0)), {}
    for who in ('finder', 'colours', 'never'):
        env = [begin(s) for s in range(first, first + count)]
        rows, cells = [dict(seed=s, score=0, frames=0, done=False, events=[], slots=Counter(), none=0) for s in range(first, first + count)], [fresh(p) for _ in env]
        while live := [i for i, r in enumerate(rows) if not r['done'] and r['frames'] < cap]:
            if who != 'never':
                shots = [crop(env[i]) for i in live]
                see = eye(shots) if who == 'finder' else [{k: digits(x) for k, x in spot(a)[0].items()} for a in shots]
            for j, i in enumerate(live):
                slot = 2
                if who != 'never':
                    slot, end, _ = right(p, cells[i], things(p, see[j]))
                    cells[i] = carry(p, end)
                    rows[i]['none'] += see[j]['ball'][0] is None
                rows[i]['slots'][NAME[slot]] += 1
                step(env[i], rows[i], slot, cap)
        res[who] = rows
        print(who, 'scores', [r['score'] for r in rows], 'mean', np.mean([r['score'] for r in rows]), 'points for / against', [(sum(x > 0 for _, x in r['events']), sum(x < 0 for _, x in r['events'])) for r in rows], 'frames', [r['frames'] for r in rows],
              'buttons', [dict(r['slots']) for r in rows][:2], 'decisions without a ball', [r['none'] for r in rows], 'seconds', took(), flush=True)
    path.write_text(json.dumps(dict(args=ARGS, program=W.SOURCE.read_text(), runs=res)))
    print('DONE')


def kind_of(now, was):
    return 'first' if was is None else 'no ball' if now['ball'] is None else 'back' if was['ball'] is None else 'usual'


GROUPS = dict(free=(28920, 2, 100), dev=(28922, 2, 100), confirm=(28924, 4, 200))
MIX = {'first': .1, 'no ball': .15, 'back': .05, 'usual': .7}


EXTRA = [28940]                                                    # starts for more first decisions


def record(name):
    """The program played by Python with the game's colours, a third of the time random buttons instead. Every group of decisions has its own starts"""
    p, frames, rows = W.program(random.Random(0)), [], []
    extra = EXTRA[0]
    for g, (first, count, want) in GROUPS.items():
        bag = {k: [] for k in MIX}
        for seed in range(first, first + count):
            e, rng, r, cells, was, wild = begin(seed), random.Random(seed), dict(frames=0, score=0, events=[], done=False), fresh(p), None, False
            for t in range(2000):
                if t % 15 == 0:
                    wild = rng.random() < 1 / 3
                a = crop(e)
                now, n = spot(a)
                bag[kind_of(now, was)].append((a, now, n, was, seed, t))
                slot, end, _ = right(p, cells, things(p, {k: digits(x) for k, x in now.items()}))
                cells, was = carry(p, end), now
                if wild and t % 3 == 0:
                    b = rng.choice((1, 2, 3))
                step(e, r, b if wild and t % 15 > 2 or wild and t % 3 == 0 else slot, 10 ** 9)
            print(g, seed, 'score', r['score'], 'decisions by kind', {k: len(x) for k, x in bag.items()}, flush=True)
        for _ in range(round(want * MIX['first']) - len(bag['first'])):       # more first decisions: other starts, one decision each
            a = crop(begin(extra))
            now, n = spot(a)
            bag['first'].append((a, now, n, None, extra, 0)); extra += 1
        rng = random.Random(first)
        for k, share in MIX.items():
            some = rng.sample(bag[k], min(round(want * share), len(bag[k])))
            for a, now, n, was, seed, t in some:
                rows.append(dict(group=g, kind=k, seed=seed, t=t, now=now, seen=n, was=was, frame=len(frames)))
                frames.append(a)
    np.savez_compressed(OUT / 'record.npz', frames=np.stack(frames))
    (OUT / f'{name}.json').write_text(json.dumps(rows, default=float))
    print('kept', Counter((r['group'], r['kind']) for r in rows), 'clipped or no ball', Counter(r['seen']['ball'] for r in rows), 'paddle pixels', Counter(r['seen']['pad'] for r in rows))
    print('last start used', extra - 1)
    print('DONE')


class Cases:
    """recorded decisions of one group, their pictures already looked at for both things"""
    def __init__(self, q, group):
        rows = [r for r in json.loads((OUT / 'record.json').read_text()) if r['group'] == group]
        self.frames = np.load(OUT / 'record.npz')['frames']
        self.rows = rows
        self.feats = pictures(q, [self.frames[r['frame']] for r in rows])

    def jobs(self, p, some=None):
        out = []
        for i in some if some is not None else range(len(self.rows)):
            r = self.rows[i]
            now = things(p, {k: digits(x) for k, x in r['now'].items()})
            end = {} if r['was'] is None else right(p, fresh(p), things(p, {k: digits(x) for k, x in r['was'].items()}))[1]
            out.append(dict(cells=carry(p, end), pix=dict(zip(p['things'], (2 * i, 2 * i + 1))), guess={j: now[x[2][1]] for j, x in enumerate(p['rows']) if x[0] == 'look'}, now=now, kind=r['kind'], case=i, xy=dict(zip(p['things'], (r['now']['ball'], r['now']['pad'])))))
        return out


@torch.no_grad()
def pictures(q, frames):
    """-> image tokens: two sets a frame, ball then paddle"""
    s = [scene(a) for a in frames]
    return Q.features(q, [(x, k) for x in s for k in (0, 1)], 16)


def grade(p, jobs, out):
    """one row a decision. whole: every word is the one the program asks for, given the digits the model itself read, and a legal button at the end. same: its button is the one Python gives from the model's own digits"""
    rows = []
    for j, o in zip(jobs, out):
        looks = {p['rows'][r][2][1]: d for r, d in o['reads'].items()}
        own = right(p, j['cells'], {t: looks.get(t, SEEN) for t in p['things']})[0]
        true = right(p, j['cells'], j['now'])[0]
        ball, pad = p['things']
        rows.append(dict(case=j['case'], kind=j['kind'], slot=o['slot'], own=own, true=true, whole=not o['slips'] and o['end'] == 'done', legal=o['slot'] in BUTTON, same=o['slot'] == own, slips=o['slips'], lost=o['lost'], end=o['end'],
                         ball=looks.get(ball), pad=looks.get(pad), off_ball=off(looks.get(ball, SEEN), j['xy'][ball]), off_pad=off(looks.get(pad, SEEN), j['xy'][pad]), there=j['xy'][ball] is not None, pad_there=j['xy'][pad] is not None))
    return rows


def brief(rows):
    out = dict(pages=len(rows), whole=pc([r['whole'] for r in rows]), same=pc([r['same'] for r in rows]), as_true=pc([r['slot'] == r['true'] for r in rows]), no_legal=pc([not r['legal'] for r in rows]))
    b, a, z = [r for r in rows if r['there']], [r for r in rows if not r['there']], [r for r in rows if r['pad_there']]
    out |= dict(ball_2=pc([r['off_ball'] is not None and r['off_ball'] <= 2 for r in b]), pad_2=pc([r['off_pad'] is not None and r['off_pad'] <= 2 for r in z]), ball_missed=pc([r['ball'] is None or r['ball'][0] is None for r in b]),
                no_ball=len(a), none_said=pc([r['ball'] is not None and r['ball'][0] is None for r in a]), waits=pc([r['slot'] == 2 for r in a]))
    return out


def kinds(rows):
    return {k: brief([r for r in rows if r['kind'] == k]) for k in MIX if any(r['kind'] == k for r in rows)}


def slips(p, rows, n=12):
    """where the model left the right page: row of the program in source names -> how often, with an example"""
    name = {c: x for x, c in p['names'].items()}
    show = lambda i: 'end' if i >= len(p['rows']) else ' '.join(str(name[x[1]] if x[0] == 'c' else x[1]) if type(x) in (tuple, list) else str(name[x] if type(x) is int and k == 1 else x) for k, x in enumerate(p['rows'][i]) if x is not None)
    c, eg = Counter(), {}
    for r in rows:
        for row, want, got in r['slips'][:1]:                      # the first one of a page
            c[row] += 1; eg.setdefault(row, f'{want!r} -> {got!r}')
    return [(k, i, show(i), eg[i]) for i, k in c.most_common(n)]


def ready():
    q = H.Look(load(CK))
    ck = torch.load(CK, map_location='cpu', weights_only=True)
    return q, W.Writer(q, tuple(ck['rule']), ck['drop'])


def free(name):
    q, w = ready()
    c, rng, rows, progs = Cases(q, 'free'), random.Random(28901), [], []
    n = len(c.rows)
    order = random.Random(1).sample(range(n), n)
    for k in range(20):
        p = W.program(rng)
        w.load(p)
        jobs = c.jobs(p, order[k::20])
        got = grade(p, jobs, w.write(jobs, c.feats))
        rows += [dict(r, set=k) for r in got]; progs.append(p)
    asked = sum(sum(1 if d is None or d[0] is None else 6 for d in (r['ball'], r['pad'])) for r in rows)
    lost = [x for r in rows for x in r['lost']]
    print('ALL', brief(rows)); [print('KIND', k, x) for k, x in kinds(rows).items()]
    print('LOST digits', len(lost), 'of', asked, pc([1] * len(lost) + [0] * (asked - len(lost))), 'pages with one', sum(bool(r['lost']) for r in rows), 'by digit', dict(Counter(x[0] for x in lost)), 'words ahead', Counter(x[1] for x in lost).most_common(12))
    print('LOST by kind of decision', Counter(r['kind'] for r in rows if r['lost']), 'by set', Counter(r['set'] for r in rows if r['lost']))
    print('ENDS', Counter(r['end'] for r in rows), 'seconds', took(), 'passes', w.passes, flush=True)
    print('SLIPS (first set\'s names stand for all)', slips(progs[0], rows))
    same, some = [], list(range(0, 20, 2))
    for k in some:                                                 # the same pages word by word, two a name set
        p = progs[k]
        w.load(p)
        jobs = c.jobs(p, order[k::20][:2])
        a, b = w.write(jobs, c.feats), w.alone(jobs, c.feats)
        for j, x, y in zip(jobs, a, b):
            d = next((i for i in range(max(len(x['s']), len(y))) if i >= len(x['s']) or i >= len(y) or x['s'][i] != y[i]), None)
            same.append(dict(set=k, case=j['case'], same=d is None, end=x['end'], at=d, sizes=[len(x['s']), len(y)], slips=len(x['slips']), words=None if d is None else [q.v.tok.decode(x['s'][max(0, d - 4):d + 3]), q.v.tok.decode(y[max(0, d - 4):d + 3])]))
        print('WORD BY WORD', k, [(z['same'], z['end'], z['at'], z['sizes'], z['words']) for z in same[-2:]], 'seconds', took(), flush=True)
    print('word by word the same:', sum(x['same'] for x in same), 'of', len(same))
    (OUT / f'{name}.json').write_text(json.dumps(dict(rows=rows, asked=asked, same=same), default=float))
    print('peak', torch.cuda.max_memory_allocated()); print('DONE')


def names(name, many):
    q, w = ready()
    out, part, rng = OUT / f'{name}.json', OUT / f'{name}-part.json', random.Random(28902)
    assert not out.exists(), 'give every run a new name'
    tried = json.loads(part.read_text()) if part.exists() else []
    c, sets = Cases(q, 'dev'), [W.program(rng) for _ in range(many)]
    for k in range(len(tried), many):
        w.load(sets[k])
        jobs = c.jobs(sets[k])
        rows = grade(sets[k], jobs, w.write(jobs, c.feats))
        tried.append(dict(set=k, whole=pc([r['whole'] for r in rows]), brief=brief(rows), kinds=kinds(rows), slips=slips(sets[k], rows, 5)))
        if k % 12 == 0:
            print(k, tried[-1]['brief'], 'seconds', took(), flush=True)
        if time.time() - clock > 420:
            part.write_text(json.dumps(tried)); print('RESUME')
            return
    x = [t['whole'] for t in tried]
    print('sets', many, 'whole: mean', round(float(np.mean(x)), 1), 'first 24', round(float(np.mean(x[:24])), 1), 'best', sorted(x)[::-1][:10], 'under 50%', sum(a < 50 for a in x))
    best = max(tried, key=lambda t: (t['whole'], t['brief']['same'], -t['set']))
    print('BEST on 100', best['set'], best['brief'], best['slips'])
    p, c = sets[best['set']], Cases(q, 'confirm')
    w.load(p)
    jobs = c.jobs(p)
    rows = grade(p, jobs, w.write(jobs, c.feats))
    print('CONFIRM on 200 others', brief(rows)); [print('KIND', k, x) for k, x in kinds(rows).items()]
    lost = [x for r in rows for x in r['lost']]
    print('digits lost to other words', len(lost), Counter(map(tuple, lost)).most_common(8), 'pages', sum(bool(r['lost']) for r in rows), 'ends', Counter(r['end'] for r in rows))
    print('SLIPS', slips(p, rows))
    out.write_text(json.dumps(dict(tried=tried, best=best['set'], program=p, confirm=rows), default=float))
    part.unlink(missing_ok=True)
    print('seconds', took(), 'peak', torch.cuda.max_memory_allocated()); print('DONE')


def ahead(name, *limits):
    """the one repair: 24 x -1 is wrong in 30% of the model's pages. The chosen names, the program looking 24, 20 or 17 frames ahead; the 100 decisions that chose the names, then the 200 others"""
    q, w = ready()
    best, res = json.loads((OUT / 'e289names.json').read_text())['best'], {}
    for lead in (24, *limits):
        W.SOURCE = W.SOURCE.with_name(f'pong-short{"" if lead == 24 else lead}.pal')
        rng = random.Random(28902)
        p = [W.program(rng) for _ in range(best + 1)][-1]
        assert lead != 24 or json.loads(json.dumps(p))['rows'] == json.loads((OUT / 'e289names.json').read_text())['program']['rows']
        w.load(p)
        for group in ('dev', 'confirm'):
            c = Cases(q, group)
            jobs = c.jobs(p)
            rows = grade(p, jobs, w.write(jobs, c.feats))
            res[f'{lead}, {group}'] = dict(program=p, rows=rows)
            print('AHEAD', lead, group, brief(rows), slips(p, rows, 5), flush=True)
    (OUT / f'{name}.json').write_text(json.dumps(res, default=float))
    print('DONE')


def tuples(p):
    """a program again after JSON"""
    p['rows'] = [[r[0], *(tuple(x) if isinstance(x, list) else x for x in r[1:])] for r in p['rows']]
    p['old'] = {int(k): v for k, v in p['old'].items()}
    return p


def play(name, first, count, cap, lead=24, stop=430):
    path, part = OUT / f'{name}.json', OUT / f'{name}.partial'
    assert not path.exists(), 'give every run a new name'
    p = GIVEN[0] or tuples(json.loads((OUT / 'e289names.json').read_text())['program'] if lead == 24 else json.loads((OUT / 'tryahead.json').read_text())[f'{lead}, confirm']['program'])
    q, w = ready()
    w.load(p)
    eye = Finder(q.v)
    env = [begin(s) for s in range(first, first + count)]
    held = {}                                                      # after a restore the emulator shows an old picture until the next button: the model is given the picture that was saved
    if part.exists():
        rows, turn = pickle.loads(part.read_bytes())
        for e, r in zip(env, rows):
            e.restoreState(r['emulator'])
            r.setdefault('saves', []).append(turn)                 # a restored emulator does not go on exactly (exp259): a replay must save and restore at these turns
        print('RESTORED at turn', turn, 'saves so far', rows[0]['saves'], 'pixels unlike the screen that was saved', [int((crop(e) != r['shot']).any(-1).sum()) for e, r in zip(env, rows)], flush=True)
        held = {i: r['shot'] for i, r in enumerate(rows)}
    else:
        turn, rows = 0, [dict(seed=s, score=0, frames=0, done=False, events=[], log=[], cells=fresh(p), old=fresh(p), true=fresh(p), guess={}) for s in range(first, first + count)]
    t0, turn0, kept = time.time(), turn, time.time()

    def save():
        for e, r in zip(env, rows):
            r['emulator'], r['shot'] = e.cloneState(include_rng=True), crop(e)       # never called before the first decision after a restore
        new = part.with_suffix('.new')
        new.write_bytes(pickle.dumps((rows, turn)))
        new.replace(part)
    while live := [i for i, r in enumerate(rows) if not r['done'] and r['frames'] < cap]:
        if (turn - turn0) % 100 == 0:
            z = [l for r in rows for l in r['log']]
            print(turn, [r['score'] for r in rows], 'decisions', len(z), 'whole', pc([not l['slips'] and l['slot'] in BUTTON for l in z]), 'button as Python from the same digits', pc([l['slot'] == l['own'] for l in z]), 'no legal button', sum(l['slot'] not in BUTTON for l in z), 'seconds', took(), flush=True)
        if time.time() - kept > stop / 4:                          # against a part that dies: nothing is restored here, the game goes on
            save()
            kept = time.time()
        if time.time() - clock > stop:
            faulthandler.cancel_dump_traceback_later()
            save()
            print('turns', turn - turn0, 'ms a turn', round(1000 * (time.time() - t0) / max(1, turn - turn0)), 'passes', w.passes)
            print('RESUME')
            return
        faulthandler.dump_traceback_later(80, exit=True)
        shots = [held[i] if i in held else crop(env[i]) for i in live]
        held = {}
        feats, found = pictures(q, shots), eye(shots)
        jobs = [dict(cells=rows[i]['cells'], pix=dict(zip(p['things'], (2 * j, 2 * j + 1))), guess=rows[i]['guess']) for j, i in enumerate(live)]
        for i, a, o, f in zip(live, shots, w.write(jobs, feats), found):
            r = rows[i]
            looks = {p['rows'][k][2][1]: d for k, d in o['reads'].items()}
            looks = {t: looks.get(t, SEEN) for t in p['things']}
            now, n = spot(a)
            own, should, _ = right(p, fresh(p) | r['cells'], looks)
            old, end, _ = right(p, r['old'], things(p, f))
            true, end2, _ = right(p, r['true'], things(p, {k: digits(x) for k, x in now.items()}))
            r['log'].append(dict(frame=r['frames'], slot=o['slot'], own=own, finder=old, colours=true, ball=looks[p['things'][0]], pad=looks[p['things'][1]], was=[r['cells'].get(c) for c in p['inputs']], xy=[now['ball'], now['pad']], seen=n['ball'], slips=o['slips'], lost=o['lost'], end=o['end']))
            if any(x[0] == 'save' for x in p['rows']):
                r['log'][-1] |= dict(saved=[[c, v] for c, v in o['saved'].items()], carried=o['saved'] == carry(p, o['cells']), as_program=o['saved'] == carry(p, should), length=len(o['s']))
            r['cells'], r['old'], r['true'], r['guess'] = dict(o['saved']) if any(x[0] == 'save' for x in p['rows']) else carry(p, o['cells']), carry(p, end), carry(p, end2), o['reads']
            step(env[i], r, o['slot'], cap)
        turn += 1
    faulthandler.cancel_dump_traceback_later()
    for r in rows:
        r.pop('emulator', None); r.pop('shot', None)
    path.write_text(json.dumps(dict(args=ARGS, program=p, runs=rows), default=float))
    part.unlink(missing_ok=True)
    for r in rows:
        z = r['log']
        print(r['seed'], 'score', r['score'], 'frames', r['frames'], 'decisions', len(z), 'whole', pc([not l['slips'] and l['slot'] in BUTTON for l in z]), 'button as Python from the same digits', pc([l['slot'] == l['own'] for l in z]), 'no legal button', sum(l['slot'] not in BUTTON for l in z))
    print('mean', np.mean([r['score'] for r in rows]), 'ms a turn', round(1000 * (time.time() - t0) / max(1, turn - turn0)), 'peak', torch.cuda.max_memory_allocated(), resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    print('DONE')


def replay(name):
    """the recorded buttons pressed again, with the emulator saved and restored at the run's own turns: the same points at the same frames? Then without the saves"""
    d = json.loads((OUT / f'{name}.json').read_text())
    cap = int(d['args'][4])
    for how in ('saves', 'plain'):
        for r in d['runs']:
            e, x, cuts = begin(r['seed']), dict(score=0, frames=0, done=False, events=[]), set(r.get('saves', ())) if how == 'saves' else ()
            for t, l in enumerate(r['log']):
                if t in cuts:
                    s, e = e.cloneState(include_rng=True), begin(r['seed'])
                    e.restoreState(s)
                step(e, x, l['slot'], cap)
            print('REPLAY', how, r['seed'], 'exact' if x['events'] == [list(z) for z in r['events']] and x['frames'] == r['frames'] else 'DIFFERS', x['score'], r['score'], len(cuts), flush=True)
    print('DONE')


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    globals()[ARGS[0]](ARGS[1], *map(int, ARGS[2:]))
