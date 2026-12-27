"""exp307: the marks. No practice. Needs a GPU; the same command goes on (RESUME / DONE). A result file is results/exp307/score-<which>-<mode>.json.
Args: name <looks|games|save|all> <step0|step1500|step3000|path.pt> [few]
looks  card     the fast scorecard (long pages, reader alone, decisions, cut Pong frames), the eye's slots ending one token before the last digit
       old      exp308's 300 programs with its field looks (exp299's cases): marks 1, 3, 4, 6; the same draws
       new      exp306's new cases (three in ten empty, thin lines, held-out lines) as looks of 60- to 74-line programs: mark 2
       late     180 of exp308's programs with 900 tokens of extra text (before, between, another program's steps; 60 each): field looks past token 900
       pages    recorded decisions with notes before the cells up to 1,980 tokens (mark 8), and 0 / 800 tokens in three places as in exp308
       edge     exp299's twinned cases with the band moved, its width kept, until the thing meant is 0 to 1 pixel inside; the reader alone
games  whole recorded frames, never practised: Pong's paddle, Freeway's lanes and chicken, the reader alone (as exp299); 150 Freeway frames as looks of programs, a page's looks on one frame;
       lanes with the bands `car` and `mid`, unmoved and one step up and down (every third frame); Pong's ball present or away
save   exp290's 300 pages with save lines (mark 11); pong-save.pal written by the model at 0, 400 and 800 extra tokens (its frames were CUT BY PYTHON when recorded; the name set was chosen on save3000: read the fall)
In every field look Python swaps the thing's name for the field's words and numbers. The model's own word at that place (it should be the thing's name) is asked and kept as `name_ok`; it changes nothing on the page."""
import exp307_machine as M
import json, random, sys, time
from pathlib import Path
from exp307_machine import B, F6, G, H, L, P, Q, R, K, OUT, RULE, kit, np, pc, torch, took
from exp284_joint import Pool, fix, split
from exp271_model import ROOT
NAME, MODE, WHICH = M.ARGS[:3]
FEW = 'few' in M.ARGS
OUT.mkdir(parents=True, exist_ok=True)
DRAW, out = 0, None
OLD = json.loads(Path('results/exp299/enc.json').read_text())
GAME = fix(json.loads((ROOT / 'naming-pong.json').read_text())['program'])
KEYS = ('t', 'ts', 'twins', 'others', 'words', 'width', 'group', 'lines', 'line', 'seed', 'twin_off', 'depth')
small = lambda c: {k: c[k] for k in KEYS if k in c}
hit = lambda l: F6.on(l['st'], l['t'], l['ts'])
near = lambda l: l['st'] is not None and max(abs(l['st'][0] - l['t'][0]), abs(l['st'][1] - l['t'][1])) <= 2


def field_brief(looks):
    """looks joined with their cases"""
    tw, em, there = [l for l in looks if l['t'] and l['twins']], [l for l in looks if not l['t']], [l for l in looks if l['t']]
    z = dict(looks=len(looks), twinned=len(tw), on_it=pc([hit(l) for l in tw]), within_2=pc([near(l) for l in tw]), a_twin=pc([not hit(l) and any(F6.on_box(l['st'], b) for b in l['twins']) for l in tw]),
             false_none=pc([l['st'] is None for l in there]), false_none_twinned=pc([l['st'] is None for l in tw]), empty=len(em), none_when_empty=pc([l['st'] is None for l in em]))
    if looks and 'next_ok' in looks[0]:
        z.update(new_line_wrong=pc([not l['line_ok'] for l in looks]), next_name_wrong=pc([not l['next_ok'] for l in looks]), next_name_wrong_4_words=pc([not l['next_ok'] for l in looks if len(l['words']) == 4]), name_ok=pc([l['name_ok'] for l in looks]))
    return z


@torch.no_grad()
def inside(q, progs, cases, extra=None):
    """exp308_field.inside with last=front. progs: (program, thing -> number of its case, page seed); extra: (where, tokens) for each program"""
    feats = torch.cat(M.features(q, [M.field_item(c) for c in cases], 16))
    random.seed(DRAW)
    jobs = []
    for i, (p, which, seed) in enumerate(progs):
        where, n = extra[i] if extra else ('none', 0)
        r = random.Random(f'307 {where} {n} {i}')
        x = [] if not n else M.steps(q.m, r, n) if where == 'other' else M.notes(q.m, r, n)

        def build(reads, p=p, which=which, seed=seed, x=x, where=where):
            g = H.page(q, random.Random(seed), p, None, reads=reads, pix=which)
            g = M.fill(q.m, M.splice(q, g, [M.words(q, cases[k]) for k in g['pix']]), where, x)
            return dict(g, spots=g['spots'] + [a for a, _ in g['names']])
        jobs.append(dict(prog=p, goal={r: M.goal(cases[which[z[2][1]]]) for r, z in enumerate(p['rows']) if z[0] == 'look'}, build=build))
    looks, pages, say = [], [], lambda t: q.v.tok.decode([t])
    for i, ((p, which, _), (g, best, reads, forced)) in enumerate(zip(progs, H.settle(q, jobs, feats, *RULE))):
        got, n = dict(zip(g['spots'], best)), len(g['names'])
        asked, wrong = g['spots'][:-n] if n else g['spots'], []
        digits = {v for a, b in g['asked'] for v in range(a, b + 1)}
        for x in asked:
            if x + 1 in digits or got[x] == g['s'][x + 1]:
                continue
            a = x + 1 - g['first']
            r = g['rows'][a]
            wrong.append([g['kind'][a], r, p['rows'][r][0] if r < len(p['rows']) else 'end', say(g['s'][x + 1]), say(got[x]), x + 1, sum(e < x + 1 for _, e in g['asked'])])
        bad = {w[5] for w in wrong}
        for nth, ((r, d), (at, e), k, (y, name)) in enumerate(zip(reads.items(), g['asked'], g['pix'], g['names'])):
            looks.append(dict(F6.parse(q, cases[k], [q.m.none] if d[0] is None else [q.say[v] for v in d]), page=i, row=r, nth=nth, at=at, case=k, forced=forced[r], line_ok=e + 1 not in bad, next_ok=e + 2 not in bad, name_ok=got[y] == name, name_word=say(got[y])))
        pages.append(dict(page=i, tokens=len(g['s']), rows=len(set(g['rows'])), looks=len(g['asked']), asked=len(asked) - len(digits & {x + 1 for x in asked}), wrong=wrong, where=extra[i][0] if extra else 'none'))
    return dict(looks=looks, pages=pages, cases=[small(c) for c in cases])


def show(key, z):
    j = [dict(z['cases'][l['case']], **l) for l in z['looks']]
    b = dict(field_brief(j), pages=len(z['pages']), whole=pc([not p['wrong'] for p in z['pages']]), past_900=sum(l['at'] >= 900 for l in j), tokens=[min(p['tokens'] for p in z['pages']), max(p['tokens'] for p in z['pages'])])
    z['brief'] = b
    print('MARK', key, json.dumps(b), 'seconds', took(), flush=True)


def write():
    out.write_text(json.dumps(res, default=lambda x: x.item() if hasattr(x, 'item') else list(x)))


def go_on():
    write()
    if took() > 330:
        print('RESUME'); sys.exit()


def old_progs(few=None):
    """exp308's 300 programs"""
    rng, progs, free = random.Random(30801), [], iter(range(1000))
    for _ in range(few or (24 if FEW else 300)):
        p = H.program(rng, size=rng.randint(60, 74))
        progs.append((p, {t: next(free) for t in p['things']}, rng.randrange(10 ** 9)))
    return progs


def cases_of(kind, pool):
    if kind == 'old':
        cs = pool.map(F6.one, [(0, 299000000 + i) for i in range(1000)], 20)
        for c, o in zip(cs, OLD['cases']):
            assert c['seed'] == o['seed'] and c['words'] == o['words'] and json.loads(json.dumps(c['t'], default=float)) == o['t'] and list(c['rows']) == list(o['rows']), 'these are not the cases exp299 was scored on'
        return cs
    return pool.map(F6.one, [(6 + a, 306000000 + (6 + a) * 100000 + i) for a, x in enumerate(F6.NEWGROUPS) for i in range(x[2] // (10 if FEW else 1))], 20)


def moved(cs):
    """the band moved, its width kept, until the thing meant is 0 to 1 pixel inside one of its edges and no twin is inside; the first of the possible moves in a drawn order"""
    out = []
    for i, c in enumerate(cs):
        if not c['t'] or not c['twins']:
            continue
        r, ways = random.Random(f'307 edge {i}'), []
        for axis, side, L_ in (('rows', 1, c['H']), ('cols', 0, c['W'])):
            a, b = c[axis]
            if (a, b) == (0, 79):
                continue
            ways += [(axis, a + d, b + d) for d in range(-(b - a), b - a + 1) if d and a + d >= 0 and b + d <= 79 and 0 <= K.inside(c['t'][side], a + d, b + d, L_) < 1]
        r.shuffle(ways)
        for axis, a, b in ways:
            new = dict(c, **{axis: (a, b)})
            mid = lambda t: ((t[0] + t[2]) / 2, (t[1] + t[3]) / 2)
            if any(K.inside(mid(t)[1], *new['rows'], c['H']) >= -1 and K.inside(mid(t)[0], *new['cols'], c['W']) >= -1 for t in c['twins']):
                continue
            out.append(dict(new, bf=F6.fbag(new['rows'], new['cols'])))
            break
    return out


def looks(q):
    pool = Pool(3)
    if 'card' not in res:
        H.page, res['card'] = M.shorter, {}
        kit.card(q, res['card'], 'try' if FEW else 'fast', limit=520)
        H.page = M._page
        c = res['card']
        l, a = c['long'], c['alone']['rows']
        ok = lambda rows: pc([x['off'] <= 2 for x in rows if x['there']])
        no = lambda rows: pc([x['read'][0] is None for x in rows if not x['there']])
        res['card brief'] = dict(pong=float(np.mean(c['pong']['whole'])), freeway=float(np.mean(c['freeway']['whole'])), long_pages_whole=pc([p['whole'] for p in l['pages']]), long_within_2=ok(l['looks']), long_none=no(l['looks']), alone_within_2=ok(a), alone_none=no(a),
                                 frames_within_2=ok(c['frames']['looks']), done=c.get('done', False))
        print('MARK card', json.dumps(res['card brief']), 'seconds', took(), flush=True)
        go_on()
    for key in ('old', 'late'):
        if key not in res:
            cs = cases_of('old', pool)
            if key == 'old':
                res[key] = inside(q, old_progs(), cs)
            else:
                ps = old_progs()[:6 if FEW else 180]
                res[key] = inside(q, ps, cs, [(M.FILL[i % 3], 900) for i in range(len(ps))])
            show(key, res[key])
            go_on()
    if 'new' not in res:
        cs = cases_of('new', pool)
        rng, order = random.Random(30701), list(range(len(cs)))
        rng.shuffle(order)
        ps = []
        while order:
            p = H.program(rng, size=rng.randint(60, 74))
            if len(p['things']) <= len(order):
                ps.append((p, {t: order.pop() for t in p['things']}, rng.randrange(10 ** 9)))
        res['new'] = inside(q, ps, cs)
        show('new', res['new'])
        go_on()
    if 'edge' not in res:
        cs = moved(cases_of('old', pool))[:20 if FEW else 400]
        z = [dict(small(c), rows=c['rows'], cols=c['cols'], **a) for c, a in zip(cs, F6.answers(q, q.e, cs, GAME, RULE[0]))]
        res['edge'] = dict(rows=z, brief=field_brief(z))
        print('MARK edge, target 0 to 1 pixel inside, reader alone', json.dumps(res['edge']['brief']), 'seconds', took(), flush=True)
        go_on()
    made = None
    for key, where, n in [('to 1980', 'before', 1980), ('none 0', 'none', 0)] + [(f'{w} 800', w, 800) for w in M.FILL]:
        for game in ('pong', 'freeway'):
            if f'{game} {key}' in res.setdefault('pages', {}):
                continue
            r, some, asked, rows = random.Random(28200), split(game)[1][:3 if FEW else 10], [], []
            for k in range(3 if FEW else 24):
                p, cells = R.real_program(game, r)
                for i in some:
                    s, first, kind, *_ = q.m.page_run(random.Random(0), p, cells[i])
                    rr = random.Random(f'308 {where} {n} {game} {k} {i}')
                    m = max(0, 1980 - len(s)) if n == 1980 else n
                    x = [] if not m else M.steps(q.m, rr, m) if where == 'other' else M.notes(q.m, rr, m)
                    asked.append((p, M.fill(q.m, H.plain((s, first, kind)), where, x)))
            random.seed(0)
            _, best = kit.ask(q, asked)
            for a, ((_, g), b) in enumerate(zip(asked, best)):
                bad = [[g['kind'][x + 1 - g['first']], x + 1, q.v.tok.decode([g['s'][x + 1]]), q.v.tok.decode([y])] for x, y in zip(g['spots'], b) if y != g['s'][x + 1]]
                rows.append(dict(item=a, tokens=len(g['s']), wrong=bad))
            res['pages'][f'{game} {key}'] = dict(whole=pc([not z['wrong'] for z in rows]), rows=rows)
            print('MARK pages', game, key, res['pages'][f'{game} {key}']['whole'], 'of', len(rows), 'tokens', min(z['tokens'] for z in rows), 'to', max(z['tokens'] for z in rows), 'seconds', took(), flush=True)
            go_on()
    pool.terminate()


def games(q):
    todo = F6.games()
    free = todo['freeway car']
    CAR = [(K.code(27 + 16 * i, 210), K.code(36 + 16 * i, 210)) for i in range(10)]
    MID = [(K.code(32 + 16 * i, 210) - 1, K.code(32 + 16 * i, 210) + 1) for i in range(10)]
    for what, bands in (('car', CAR), ('mid', MID)):
        for step in (0, -1, 1):
            todo[f'freeway car, band {what} {step:+d}'] = [dict(c, rows=(bands[c['lane']][0] + step, bands[c['lane']][1] + step), bf=F6.fbag((bands[c['lane']][0] + step, bands[c['lane']][1] + step), F6.WHOLE)) for a, c in enumerate(free) if (a // 10) % 3 == 0]
    todo['pong ball'] = [dict(c, bt=F6.bag(['white', 'tiny']), bf=F6.fbag(F6.WHOLE, F6.WHOLE), words=['white', 'tiny'], cols=F6.WHOLE) for c in todo['pong paddle']]
    todo['pong ball, rows 13 to 73'] = [dict(c, bf=F6.fbag((13, 73), F6.WHOLE), rows=(13, 73)) for c in todo['pong ball']]
    for what, cs in todo.items():
        got = res.setdefault(what, [])
        while len(got) < len(cs):
            part = cs[len(got):len(got) + 1500]
            got += [dict(r, frame=c['frame'], **({'lane': c['lane']} if 'lane' in c else {})) for c, r in zip(part, F6.answers(q, q.e, part, GAME, RULE[0], first=len(got)))]
            print('GAME', what, len(got), 'of', len(cs), 'none', sum(r['st'] is None for r in got), 'seconds', took(), flush=True)
            go_on()
    if 'freeway inside' not in res:                                # every page's looks share one frame: ten lanes and the chicken of a frame on four pages of three (the last of two)
        n = 6 if FEW else 150
        cs = []
        for f in range(n):
            cs += free[10 * f:10 * f + 10] + [todo['freeway chicken'][f]]
        rng, ps = random.Random(30702), []
        for f in range(n):
            mine = list(range(11 * f, 11 * f + 11))
            rng.shuffle(mine)
            while mine:
                p = H.program(rng, size=rng.randint(60, 74))
                if len(p['things']) <= len(mine):
                    ps.append((p, {t: mine.pop() for t in p['things']}, rng.randrange(10 ** 9)))
        for c in cs:                                               # no truth is given to the page maker: the first guess is `none`, the model's own digits settle it
            c.update(t=None, ts=None, twins=[], width=0, group='game')
        z = inside(q, ps, cs)
        res['freeway inside'] = dict(looks=[dict(l, frame=cs[l['case']]['frame'], lane=cs[l['case']].get('lane')) for l in z['looks']], pages=z['pages'])
        print('GAME freeway inside programs, looks', len(z['looks']), 'pages without a wrong word', pc([not p['wrong'] for p in z['pages']]), 'seconds', took(), flush=True)
        go_on()


def save(q):
    if 'saves' not in res:
        pool = Pool(3)
        B.WORDS.update({x: q.v.tok.decode([t]).strip() for x, t in zip(R.NUM, q.m.sym)} | {'none': 'none'})
        H.page = M.shorter
        random.seed(DRAW)
        z = L.look_score(q, B.cases(20 if FEW else 300, 29001, pool), *RULE)
        H.page = M._page
        res['saves'], res['brief'] = B.saved_well(z), L.brief(z)
        print('MARK saves', res['saves'], {k: v for k, v in res['brief'].items() if k != 'words'}, 'seconds', took(), flush=True)
        pool.terminate()
        go_on()
    import exp290_play as Y
    X = Y.set_up('save3000')
    W = X.W

    class Long(W.Writer):
        add, where = [], 'none'

        def opening(self, cells):
            s = super().opening(cells)
            assert s[-2] == self.m.go
            at = len(s) - 2 if self.where == 'between' else 1
            return s[:at] + self.add + s[at:]

        def propose(self, job, fixed, upto, most=2400):
            self.add = job['add']
            g = super().propose(job, fixed, upto, most)
            return dict(g, pics=[(a, e if e is None else e - 1) for a, e in g['pics']])
    w = Long(q, *RULE)
    p = X.tuples(json.loads((Y.OUT / 'choose290.json').read_text())['program'])
    rows = [r for r in json.loads((Y.OUT / 'record.json').read_text()) if r['group'] == 'fresh'][:12 if FEW else 200]
    c = X.Cases.__new__(X.Cases)
    c.rows, c.frames = rows, X.np.load(Y.OUT / 'record.npz')['frames']
    c.feats = X.pictures(q, [c.frames[r['frame']] for r in rows])
    w.load(p)
    for where, n in [('none', 0)] + [(f, n) for n in (400, 800) for f in M.FILL]:
        key = f'pong-save {where} {n}'
        if key in res:
            continue
        w.where, jobs = where, []
        for k, j in enumerate(c.jobs(p)):
            r = random.Random(f'308 {where} {n} save {k}')
            jobs.append(dict(j, add=[] if not n else M.steps(q.m, r, n) if where == 'other' else M.notes(q.m, r, n)))
        random.seed(0)
        done = w.write(jobs, c.feats)
        z = X.grade(p, jobs, done)
        res[key] = dict(brief=X.brief(z), slips=[r['slips'] for r in z], tokens=[len(o['s']) for o in done])
        print('MARK', key, res[key]['brief'], 'slips', sum(map(len, res[key]['slips'])), 'seconds', took(), flush=True)
        go_on()


if __name__ == '__main__':
    done = True
    q = None
    for mode in ('looks', 'games', 'save') if MODE == 'all' else (MODE,):
        out = OUT / f'score-{Path(WHICH).stem}-{mode}{"-few" if FEW else ""}.json'
        res = json.loads(out.read_text()) if out.exists() else dict(which=WHICH, generator=F6.GEN, draw=DRAW, harness="Python swaps the thing's name for the field's words and numbers")
        assert res['generator'] == F6.GEN and res['which'] == WHICH
        if res.get('done'):
            continue
        if q is None:
            q = M.machine(WHICH)
            print('machine', q.about, 'seconds', took(), flush=True)
        with torch.no_grad():
            dict(looks=looks, games=games, save=save)[mode](q)
        res['done'] = True
        write()
        print('peak GPU', round(torch.cuda.max_memory_allocated() / 1e9, 1), 'seconds', took(), flush=True)
    print('DONE')
