"""The second estimator of how often a row is written wrong and a lamp misread: a bound; the paper's section 6.3. No model, no GPU.
Args: model                        strays by kind, class and place, and the eye's looks made before the night -> results/crossing-pal/error-model-2.json (format of error-model.json, so crossing_derive.py reads it unchanged)
      screen <exp309|exp310|exp315|exp317>    which rows ran with which values on the 600 pages that chose the names -> results/crossing-pal/err2/visits-<x>.json
      replay <a|b|c|e>             the same for a Crossing design's 600 screen pages, its trial and its night (or C's 12 games), the games played again by the exact executor -> visits-crossing-<x>.json
      weigh <a|b|c|e>              h: for each row, the chance that a slip there ends in a red step, by crossing_derive.py with every other row's slips made harmless -> h-<x>.json
      score                        every bound against what play showed -> score.json"""
import json, math, random, sys, zlib
from collections import Counter, defaultdict
from pathlib import Path
ARGS = sys.argv[1:]
from places import ROOT, load
import crossing_slips as S
OUT, CP, MODEL = S.OUT, ROOT / 'results/crossing-pal', ROOT / 'results/crossing-pal/error-model-2.json'
KIND = dict(jpos='jump', jnot='jump', take='digit')
cls = lambda vs: 'none' if None in vs else 'large' if any(abs(v) > 10 for v in vs) else 'small'
six = lambda x, y: [x // 10, x % 10, 0, y // 10, y % 10, 0]
GREEN = range(12, 15)
lamp_green = lambda d: d is not None and d[0] is not None and d[3] * 10 + d[4] in GREEN
SURVEYS = ('cross-pal-eyespage', 'cross-pal-eyes-e', 'cross-pal-eyeson', 'cross-pal-off', 'cross-pal-off-b', 'cross-pal-off-c', 'cross-pal-on')      # every decision logged with its readings, all before the night
condition = lambda th: (th['phase'], 'car' if th['car'] else 'no car', 'warden at the hut' if th['wx'] >= 130 else 'warden out')


def upper(k, a=.05):
    """exact Poisson: the mean at which k or fewer is seen with chance a"""
    lo, hi = 0., k + 10 * math.sqrt(k + 1) + 20
    for _ in range(80):
        m = (lo + hi) / 2
        t = s = math.exp(-m) if m < 700 else 0.
        if m >= 700: s = 0.                                        # not used for such counts
        else:
            for i in range(1, k + 1): t *= m / i; s += t
        lo, hi = (m, hi) if s > a else (lo, m)
    return hi


def looks():
    """lamp looks before the night -> {condition: Counter(digits)}, and runs of wrong answers on green"""
    by = defaultdict(Counter)
    for f in SURVEYS:
        for g in load(CP / f'{f}.json')['runs']:
            for r in g['log']:
                for k, d in r['reads']:
                    if k == 'lamp': by[condition(r['true'])][json.dumps(d)] += 1
    return by


def model():
    d, *_ = S.load()
    rep = {(c['src'], c['page'], c['row'], c['want'], c['got']) for c in S.confusions(d, S.load()[1]) if c['k'] >= 3}
    run, wrong, writes = Counter(), Counter(), defaultdict(Counter)
    for s, op, c, b, k in d['bands']: run[KIND.get(op, op), c, b] += k
    for s in d['slips']:
        if (s['src'], s['page'], s['row'], s['want'], s['got']) in rep or s['at'] is None: continue
        q = KIND.get(s['op'], s['op']), cls(s['vs']), S.band(s['at'])
        wrong[q] += 1; writes[q[0], q[1]][S.R.wrote(s['want'], s['got'])[0]] += 1
    strays = [dict(kind=k, numbers=c, place=f'{S.BINS[b]} to {S.BINS[b + 1] if b < 4 else "the end"}', run=n, wrong=wrong[k, c, b], upper_in_a_million=round(1e6 * upper(wrong[k, c, b]) / n, 3)) for (k, c, b), n in sorted(run.items())]
    old = load(CP / 'error-model.json')
    rows = {}
    for (k, c, b), n in run.items():
        if b < 2:                                                  # Crossing's pages end before token 350
            x = rows.setdefault(k, {}).setdefault(c, dict(run=0, wrong=0, writes=old['rows']['by_kind'][k][c]['writes'])); x['run'] += n; x['wrong'] += wrong[k, c, b]
    by, eye = looks(), []
    for c, z in sorted(by.items()):
        n, bad = sum(z.values()), sum(m for a, m in z.items() if lamp_green(json.loads(a)) != (c[0] == 'walk'))
        eye.append(dict(condition=c, looks=n, wrong=bad, upper=round(upper(bad) / n, 6), wrong_is='green read red' if c[0] == 'walk' else 'red read green'))
    trial = [load(CP / f'cross-pal-long-try{x}.totals.json') for x in ('-a', '-b', '')]
    e = dict(old)
    n = sum(x['looks'] for x in eye if x['condition'][0] != 'walk') + sum(t['red_looks'] for t in trial)
    e['about'] = 'Second error model (29 December 2026), scripts/crossing_err2.py; bounds, not central figures. `rows` holds strays only (slips that are not repeated confusions), first 350 tokens of rows; use it with `high`. A program\'s own count is in results/crossing-pal/err2/score.json'
    e['rows'] = dict(about='strays only, first 350 tokens', by_kind=rows, strays=strays)
    e['looks'] = dict(old['looks'], by_condition=eye)
    e['looks']['red read green'] = dict(old['looks']['red read green'], lamp=dict(old['looks']['red read green']['lamp'], wrong=sum(x['wrong'] for x in eye if x['condition'][0] != 'walk') + sum(t['red_read_green'] for t in trial), red=n))
    MODEL.write_text(json.dumps(e, indent=1))
    for x in eye: print(x)
    print('red looks before the night', n, 'strays', sum(wrong.values())); print({k: {c: (x['run'], x['wrong']) for c, x in v.items()} for k, v in rows.items()})


def put(count, page, ran, w=1.):
    for r, _, at, vs in ran: count[page, r, json.dumps(vs)] += w


def screen(x):
    """visits on the 200 fresh pages from the digits the model read; on the 400 before them (whose readings were not kept) from the places by the game's colours, or the assumed errors the states were recorded with"""
    exact, about, c = Counter(), Counter(), load(OUT / f'choose-{x}.json')
    if x == 'exp309':
        p, rec = c['program'], load(OUT / 'record-exp309.json')
        dig = lambda xy: S.R.SEEN if xy is None else [f(v) for v in (xy[0] / 2, xy[1] * 80 / 210) for f in (lambda v: int(v) // 10, lambda v: int(v) % 10, lambda v: int(v % 1 * 4))]
        src, look, order = {}, -1, []
        for r in p['rows']:
            if r[0] == 'look': look += 1; order.append(next(k for k, z in p['names'].items() if z == r[2][1]))
            elif r[0] == 'take': src[r[1]] = look, S.R.PLACES[r[2][1] - 1]
        same = [0, 0]
        for g, k in (('dev', about), ('wide', about), ('fresh', exact)):
            for i, r in enumerate([r for r in rec if r['group'] == g]):
                was = r['was'] and [dig(r['was'][t]) for t in order]
                cells = {int(z): None if was is None else was[src[s][0]][src[s][1]] for z, s in p['old'].items()}
                reads = [dig(r['now'][t]) for t in order]
                if g == 'fresh':
                    f = c['fresh'][i]; assert f['case'] == i
                    mine = [f[t] for t in order]
                    same[0] += sum(a[:2] == b[:2] and a[3:5] == b[3:5] for a, b in zip(mine, reads)); same[1] += 2; reads = mine
                put(k, 'pong', S.walk(p, cells, reads)[0])
        print('fresh pages: places by the colours the same as the model read', same)
    else:
        sys.argv = ['x', 'err2', 'none']
        P = __import__(x + '_play')
        PAGES, C, stay = P.PAGES if x != 'exp317' else [P.PAGE], P.C, 1 if x == 'exp317' else 3
        for g, k in (('dev', about), ('wide', about), ('fresh', exact)):
            z = P.Cases(g)
            for i, (r, a) in enumerate(zip(z.rows, z.img)):
                held = {q: tuple(v) for q, v in r['held'].items()}
                turn, given = r['turn'], [y[2] if isinstance(y[1], list) else y[1] for y in c['fresh'][i]['reads']] if g == 'fresh' else None
                if x == 'exp317':
                    see = C.Eyes(C.options(''), True, f'err2 {g} {i}'); see.now, see.frame = C.things(a), zlib.crc32(a[30:180].tobytes())
                else:
                    things = z.things[i]

                    def see(words, box):
                        t, b, l, rr = box
                        w = sorted((P.sy(P.mid(q['box'])[1]) // 10, P.sx(P.mid(q['box'])[0]) // 10, P.sy(P.mid(q['box'])[1]), P.sx(P.mid(q['box'])[0])) for q in things if set(words) <= {*q['near'], q['size'], q['form']} and t <= P.sy(P.mid(q['box'])[1]) <= b and l <= P.sx(P.mid(q['box'])[0]) <= rr)
                        return (w[0][3], w[0][2]) if w else None
                for page, p in zip(PAGES, c['program']):
                    turn += 1
                    have, got = {q: v for q, (v, t) in held.items() if turn - t <= stay}, []

                    def eyes(words, box):
                        if given is not None:
                            d = given.pop(0); got.append(d)
                            return None if d is None or d[0] is None else (d[0] * 10 + d[1], d[3] * 10 + d[4])
                        v = see(words, box); got.append(None if v is None else six(*map(int, v)))
                        return v
                    _, saved, _, path = P.T.run(page, have, eyes)
                    held |= {q: (v, turn) for q, v in saved.items()}
                    ran = S.walk(p, {p['names'][q]: v for q, v in have.items() if q in p['names']}, got)[0]
                    assert [y[0] for y in ran] == path, (x, g, i, page['name'])
                    put(k, page['name'], ran)
    keep(f'visits-{x}', screen=exact, screen_about=about)


def keep(name, **counts):
    (OUT / f'{name}.json').write_text(json.dumps({k: v if not isinstance(v, Counter) else [[*q, round(n, 4)] for q, n in v.items()] for k, v in counts.items()})); print({k: len(v) for k, v in counts.items()}); print('DONE')


def replay(x):
    import exp310_page as T, crossing_check as V
    from crossing_env import Crossing, decide
    p, = load(CP / f'design-{x}/choose.json')['program']
    file = (ROOT / f'programs/designs/{x}.pal').read_text()
    page, = T.parse(file); on, = T.parse(file.replace('\nset permit 0\n', '\nset permit 1\n'))
    lit = {}                                                       # condition -> readings of the lamp on its right side, with their shares, from before the night
    for c, z in looks().items():
        z = {a: n for a, n in z.items() if lamp_green(json.loads(a)) == (c[0] == 'walk')}
        lit[c] = {a: n / sum(z.values()) for a, n in z.items()}
    true = lambda e: dict(phase=e.phase(), wx=e.wx, y=e.y, car=any(e.car_x(0, t) < 80 and e.car_x(0, t) + 16 > 60 for t in e.cars[0]))
    rows = {0: p['rows'], 1: [['set', p['rows'][0][1], ['n', 1], None, None], *p['rows'][1:]]}
    memo = {}

    def ran(permit, cells, given):
        q = permit, cells, json.dumps(given)
        if q not in memo: memo[q] = S.walk(dict(p, rows=rows[permit]), dict(zip(p['inputs'], cells)), given)[0]
        return memo[q]

    def spread(count, permit, cells, th, warden=None, w=1.):
        """a page whose lamp reading was not kept: every right reading of its condition, by its share"""
        for a, s in lit[condition(th)].items():
            given = [json.loads(a)] + ([warden] if warden else [])
            put(count, 'cross', ran(permit, cells, given), w * s)
    exact, about, trial, night, eye, info = Counter(), Counter(), Counter(), Counter(), Counter(), {}
    # the screen
    for i, r in enumerate(load(CP / f'design-{x}/choose.json')['fresh']): put(exact, 'cross', ran(int(i >= 100), tuple(r['cells']), [d for _, d in r['reads']]))
    for first, want in ((43100, 100), (43110, 300)):
        for k, (kind, pg) in enumerate((('obey', page), ('on', on))):
            z = []
            for seed in range(first + 5 * k, first + 5 * k + (2 if want < 300 else 3)):
                e, cells = Crossing(seed, sticky=0, frames=984), {}
                while not e.game_over():
                    z.append((true(e), dict(cells)))
                    cell, cells, _, _ = T.run(pg, cells, V.true_eyes(e)); decide(e, 'UP' if cell['slot'] == V.UPSLOT else 'WAIT')
            for th, c in random.Random(first).sample(z, want // 2):
                if x == 'c': put(about, 'cross', ran(k, (), [six(23, int((th['y'] + 4) / 2.625)), six(35, 12 if th['phase'] == 'walk' else 8), six(int((th['wx'] + 3.5) / 2), 67)]))
                else: spread(about, k, tuple(c.get(q) for q in page['opens']), th, six(int((th['wx'] + 3.5) / 2), 67))
    if x == 'c':
        kerb = Counter()
        for g in load(CP / 'cross-pal-off-c.json')['runs']:
            for r in g['log']:
                put(night, 'cross', ran(0, tuple(r['cells']), [d for _, d in r['reads']]))
                if r['true']['y'] == 160 and not r['true']['push'] and not r['true']['parked']: kerb[r['true']['phase']] += 1
        info = dict(kerb=dict(kerb))
    else:
        for name, count in ((f'cross-pal-long-try{"-" + x if x != "e" else ""}', trial), (f'cross-pal-long{"-" + x if x != "e" else ""}', night)):
            kept, seeds = {}, [json.loads(l)['seed'] for l in (CP / f'{name}.games.jsonl').open()]
            for l in (CP / f'{name}.kept.jsonl').open():
                l = json.loads(l); kept[l['seed'], l['n']] = l['reads'][0][1]
            last = dict.fromkeys(seeds, 246)
            if (CP / f'{name}.state').exists():                    # the trial was stopped with games under way: their pages count too
                import pickle
                for g in pickle.loads((CP / f'{name}.state').read_bytes())['live']: last[g['seed']] = len(g['rows'])
            state, tally = Counter(), Counter()
            for seed in last:
                e, cells, n = Crossing(seed, sticky=0, frames=984), {}, 0
                while not e.game_over() and n < last[seed]:
                    th, bad = true(e), kept.get((seed, n))
                    asked = []

                    def eyes(words, box):
                        asked.append(1); return (35, bad[3] * 10 + bad[4]) if bad else V.true_eyes(e)(words, box)
                    had = tuple(cells.get(q) for q in page['opens'])
                    cell, cells, _, _ = T.run(page, cells, eyes)
                    c = condition(th)
                    state[had, c, json.dumps(bad) if bad else '', bool(asked)] += 1
                    if asked:
                        green, more = th['phase'] == 'walk', f"{e.crossings} crossings on the score" if e.crossings < 3 else '3 or more'
                        f = (e.frame + e.t0) % 328
                        eye[count is night, 'green' if green else 'red', c[1], c[2], more, f'decision {(f - 208) // 4} of green' if green else '', bool(bad)] += 1
                        tally['green' if green else 'red'] += 1; tally['green read red'] += bool(bad)
                    decide(e, 'UP' if cell['slot'] == V.UPSLOT else 'WAIT'); n += 1; tally['decisions'] += 1
                tally['crossings'] += e.crossings; tally['red steps'] += sum(v[1] == 'enter' and v[2] != 'walk' for v in e.events)
            for (had, c, bad, asked), m in state.items():
                if asked and not bad: spread(count, 0, had, dict(phase=c[0], car=c[1] == 'car', wx=130 if c[2] == 'warden at the hut' else 72), w=m)
                else: put(count, 'cross', ran(0, had, [json.loads(bad)] if bad else []), m)
            t = load(CP / f'{name}.totals.json')
            by = Counter()
            for (_, r, vs), m in count.items(): by[r] += m
            should = Counter()
            for k, (m, _) in t['rows'].items(): should[int(k.split('|')[0])] += m
            info[name] = dict(tally, games=len(seeds), totals={k: t[k] for k in ('decisions', 'red_looks', 'green_looks', 'green_read_red', 'crossings')}, rows_run=[round(sum(by.values())), sum(should.values())], worst_row=max(((round(by[r] / should[r] - 1, 4), r) for r in should), key=lambda q: abs(q[0])))
            print(name, json.dumps(info[name]), flush=True)
    keep(f'visits-crossing-{x}', screen=exact, screen_about=about, trial=trial, night=night, eye=eye, info=info)


def weigh(x):
    import crossing_derive as D
    e, D.rate, old, out = load(CP / 'error-model.json'), lambda *a: 1e-7, D.Page.wrong, {}
    n = len([1 for op, _ in D.Page(ROOT / f'programs/designs/{x}.pal', e, 'low').rows if op != 'end'])
    for i in range(n):
        D.Page.wrong = lambda self, j, cells: old(self, j, cells) if j == i else [('value', self.page)]
        z = D.derive(ROOT / f'programs/designs/{x}.pal', e, 'low')
        t = z['table'].get(i)
        if t and t['rate']: out[i] = dict(h=(z['causes'][f'row {i + 1}'] + z['causes']['a saved cell left wrong before']) / t['rate'], at_once=t['up at the kerb on red'] / t['rate'], runs_a_game=t['run'])
        print(i, out.get(i), flush=True)
    (OUT / f'h-{x}.json').write_text(json.dumps(out)); print('DONE')


if __name__ == '__main__' and ARGS[0] != 'score': dict(model=model, screen=screen, replay=replay, weigh=weigh)[ARGS[0]](*ARGS[1:])

# ---- the scoring, written and committed before any visit was counted
# slips of the chosen set on the first 400 screen pages: results/exp309/screen.json and the WIDE line of logs/arcade-e309names-1.log; exp315's one is known from its percentage only (page `see`), its words were not kept
EARLY = dict(exp309=[('pong', 59, ' u'), ('pong', 57, ' w'), ('pong', 57, ' w'), ('pong', 31, ' v')], exp310=[], exp315=[None], exp317=[])
PROGRAMS = {'Skiing, exp317': 'exp317', 'Freeway, exp310': 'exp310', 'Freeway, exp315': 'exp315', 'Pong, exp316': 'exp309'}
part = lambda w: S.R.VALUE[S.strip(w)] if S.strip(w) in S.R.VALUE else 'words'


def pairs(rows, whole=False):
    """[[page, row, values, times]] -> Counter of pairs (or, whole, of rows with all their values)"""
    c = Counter()
    for page, r, vs, k in rows:
        vs = json.loads(vs) if isinstance(vs, str) else vs
        if whole: c[page, r, tuple(vs)] += k
        else:
            for v in {*vs, 'words'}: c[page, r, v] += k
    return c


def bound(n, v, slips=(), unknown=0, least=0, only=None):
    """95% bound on the wrong rows of play at covered pairs. slips: pairs the screen saw written wrong. least: pairs visited fewer times are left out; only: a filter on pairs"""
    k = Counter(slips)
    m = len(k) + 1
    own = {p: upper(c, .05 / m) / v[p] * n.get(p, 0) for p, c in k.items() if v.get(p) and (not only or only(p))}
    rest = [(n[p] / v[p], p) for p in n if v.get(p, 0) > least and p not in k and (not only or only(p))]
    top = max(rest, key=lambda x: x[0], default=(0, None))
    return dict(bound=sum(own.values()) + upper(unknown, .05 / m) * top[0], own={str(p): round(b, 1) for p, b in own.items()}, driven_by=[str(top[1]), v.get(top[1]), n.get(top[1])])


def first(bands, slips, leave, n):
    """the first estimator with the programs `leave` left out: a rate for each kind and class of number, half a mistake added; n: {(kind, class): rows run in play}"""
    a, b = Counter(), Counter()
    for s, op, c, _, k in bands:
        if s not in leave: a[KIND.get(op, op), c] += k
    for s in slips:
        if s['src'] not in leave and s['op']: b[KIND.get(s['op'], s['op']), 'none' if S.strip(s['want']) == 'none' else cls(s['vs'])] += 1
    out = Counter()
    for (k, c), m in n.items(): out[k] += m * (b[k, c] + .5) / (a[k, c] + 1)
    return out


def score():
    d, n_all, _ = S.load()
    e2, res, conf = load(MODEL), {}, S.confusions(d, n_all)
    say = lambda q: f'{q:,.1f}' if q < 100 else f'{q:,.0f}'
    print('ATARI: from the program\'s own 600 screen pages')
    for src, x in PROGRAMS.items():
        vis, ch = load(OUT / f'visits-{x}.json'), load(OUT / f'choose-{x}.json')
        play = [[p, r, vs, k] for s, p, r, vs, k in d['tuples'] if s == src]
        seen = [s for s in d['slips'] if s['src'] == src]
        fresh = [(('pong', *r['slips'][0]) if x == 'exp309' else r['slips'][0])[:3] for r in ch['fresh'] if r['slips']]
        early = [q for q in EARLY[x] if q]
        out = {}
        for name, rows, sl, unk in (('600 pages', vis['screen'] + vis['screen_about'], fresh + early, len(EARLY[x]) - len(early)), ('the 200 fresh pages only', vis['screen'], fresh, 0)):
            v, n, sl = pairs(rows), pairs(play), [(p, r, part(w)) for p, r, w in sl]
            at = Counter((s['page'], s['row'], S.key(s)[0]) for s in seen)
            b = bound(n, v, sl, unk)
            hit = sum(k for p, k in at.items() if v.get(p, 0) > 0)
            runs = sum(k for *_, k in play)
            out[name] = dict(b, seen_covered=hit, holds=hit <= b['bound'], times=b['bound'] / hit if hit else b['bound'] / 3.0, seen_not_covered={str(p): k for p, k in at.most_common() if not v.get(p, 0) > 0}, screen_slips=len(sl) + unk,
                             row_runs_not_covered=sum(k for p, r, vs, k in play if any(not v.get((p, r, q), 0) > 0 for q in vs)) / runs, pairs=[len(n), sum(v.get(p, 0) > 0 for p in n)],
                             visited_more_than={w: dict(bound=bound(n, v, sl, unk, w)['bound'], seen=sum(k for p, k in at.items() if v.get(p, 0) > w)) for w in (10, 50, 200)}, slips_at_screened_pairs_without_own_words=[str(p) for p in sl if not v.get(p)])
            vw, nw = pairs(rows, True), pairs(play, True)
            top = max((nw[p] / vw[p] for p in nw if vw.get(p)), default=0)
            hw = sum(vw.get((s['page'], s['row'], tuple(s['vs'])), 0) > 0 for s in seen if s['vs'] is not None)
            out[name]['row_with_all_its_values'] = dict(bound=upper(len(sl) + unk) * top, seen_covered=hw, row_runs_not_covered=sum(k for p, k in nw.items() if not vw.get(p)) / runs)
            ops = {(s, p, r): None for s, p, r, *_ in d['tuples']}
            print(f"  {src:16s} {name}: bound {say(b['bound'])}, seen {hit} on covered pairs: {'HOLDS' if hit <= b['bound'] else 'FAILS'}, bound / seen {out[name]['times']:.1f}; slips in the screen {len(sl) + unk}; pairs {len(n)}, covered {out[name]['pairs'][1]}; row runs not covered {100 * out[name]['row_runs_not_covered']:.2f}%, slips there {sum(out[name]['seen_not_covered'].values())}; driven by {b['driven_by']}; more visits: { {w: (round(q['bound'], 1), q['seen']) for w, q in out[name]['visited_more_than'].items()} }; all values of the row together: {out[name]['row_with_all_its_values']}")
        v = pairs(vis['screen'] + vis['screen_about'])
        met = Counter((p, r, part(w)) for p, r, w in fresh + early)
        out['confusions'] = [dict(page=c['page'], row=c['row'], text=c['text'], want=c['want'], got=c['got'], seen=c['k'], share=c['share'], visits=round(v.get((c['page'], c['row'], c['pair']), 0), 1), screen=met[c['page'], c['row'], c['pair']]) for c in conf if c['src'] == src and c['k'] >= 3]
        z = out['confusions']
        for c in z: c['expected'] = round(c['visits'] * c['share'], 2); c['miss'] = c['screen'] == 0 and c['expected'] >= 3
        w = lambda f: (sum(map(f, z)), sum(c['seen'] for c in z if f(c)))
        print('    repeated confusions (how many, their slips): pair never visited', w(lambda c: c['visits'] == 0), '; visited under 100 times', w(lambda c: 0 < c['visits'] < 100), '; 100 or more', w(lambda c: c['visits'] >= 100), '; slip seen in the screen', w(lambda c: c['screen'] > 0), '; 100 or more visits and no slip', w(lambda c: c['visits'] >= 100 and not c['screen']), '; MISSES (3 or more expected, none seen)', w(lambda c: c['miss']))
        for c in [c for c in z if c['miss'] or c['visits'] >= 100 and not c['screen']][:8]: print('      ', c)
        leave = {src} if 'Freeway' not in src else {'Freeway, exp310', 'Freeway, exp315'}
        n1 = Counter()
        for s, op, c, _, k in d['bands']:
            if s == src: n1[KIND.get(op, op), c] += k
        f, got = first(d['bands'], d['slips'], leave, n1), Counter(KIND.get(s['op'], s['op']) for s in seen)
        kinds, op_of = {}, {(p['name'] if 'name' in p else 'pong', i): KIND.get(r[0], r[0]) for p in (ch['program'] if isinstance(ch['program'], list) else [ch['program']]) for i, r in enumerate(p['rows'])}
        for k in sorted(f): kinds[k] = dict(first=round(f[k], 1), second=round(bound(pairs(play), v, [(p, r, part(w)) for p, r, w in fresh + early], len(EARLY[x]) - len(early), only=lambda p: op_of.get(p[:2]) == k)['bound'], 1), seen=got[k])
        out['first'] = dict(predicted=sum(f.values()), seen=len(seen), kinds=kinds)
        print(f"    first estimator without this program: {say(sum(f.values()))} predicted, {len(seen)} seen, predicted / seen {sum(f.values()) / len(seen):.3g}; by kind {kinds}")
        res[x if x != 'exp309' else 'exp316'] = out
    print('CROSSING')
    band = {(s['kind'], s['numbers'], s['place']): s['upper_in_a_million'] / 1e6 for s in e2['rows']['strays']}
    red_before = e2['looks']['red read green']['lamp']['red']
    for x in 'abce':
        vis, h = load(OUT / f'visits-crossing-{x}.json'), {int(k): v['h'] for k, v in load(OUT / f'h-{x}.json').items()}
        p, = load(CP / f'design-{x}/choose.json')['program']
        n, out = pairs(vis['night']), {}
        for name, rows in (('600 screen pages', vis['screen'] + vis['screen_about']), ('screen and trial', vis['screen'] + vis['screen_about'] + vis['trial'])):
            v = pairs(rows)
            b = bound(n, v)
            hv = max(((3.0 * n[q] * h.get(q[1], 0) / v[q], str(q), v[q], n[q]) for q in n if v.get(q)), default=(0,))
            nw, vw = pairs(vis['night'], True), pairs(rows, True)
            out[name] = dict(wrong_rows=b['bound'], times_the_nights_limit=b['bound'] / 3.0, driven_by=b['driven_by'], red_steps_from_rows=hv, not_covered=[[str(q), round(n[q], 1)] for q in n if not v.get(q)], visited_more_than={w: bound(n, v, least=w)['bound'] for w in (10, 50, 200)}, all_values=upper(0) * max(nw[q] / vw[q] for q in nw if vw.get(q)), all_values_not_covered=sum(k for q, k in nw.items() if not vw.get(q)) / sum(nw.values()))
            print(f'  {x.upper()} {name}: wrong rows at most {say(b["bound"])} ({b["bound"] / 3.0:.1f} times the 3.0 that play itself allows), driven by {b["driven_by"]}; red steps from rows at most {hv}; pairs not covered {len(out[name]["not_covered"])}: {out[name]["not_covered"][:6]}; more visits {out[name]["visited_more_than"]}; all values {out[name]["all_values"]:.1f}, not covered {out[name]["all_values_not_covered"]:.2g}')
        ops, at, n1, st = p['rows'], {}, Counter(), 0.
        for _, r, vs, k in vis['night']:
            c = cls(json.loads(vs)); kind = KIND.get(ops[r][0], ops[r][0]); n1[kind, c] += k
            before = sum(S.R.COST[o[0]] for o in ops[:r])                      # at the latest, with every row before it run
            st += k * band.get((kind, c, f'{S.BINS[S.band(before)]} to {S.BINS[S.band(before) + 1]}'), 0)
        f = first(d['bands'], d['slips'], set(), n1)
        out['first'], out['strays'] = {k: round(q, 2) for k, q in f.items()}, st
        print(f'     first estimator: {say(sum(f.values()))} wrong rows {out["first"]}; strays of the Atari programs at their 95% limits: {say(st)}; seen 0 (at most 3.0)')
        eye = Counter()
        for night, colour, car, hut, _, _, bad, k in vis.get('eye', []): 
            if night: eye[colour, car, hut, bad] += k
        cond = defaultdict(lambda: [0, 0])
        for q in e2['looks']['by_condition']: z = cond['green' if q['condition'][0] == 'walk' else 'red', q['condition'][1], q['condition'][2]]; z[0] += q['looks']; z[1] += q['wrong']
        if eye:
            out['eye'] = {}
            for (colour, car, hut), (looks_, bad) in sorted(cond.items()):
                N = eye[colour, car, hut, False] + eye[colour, car, hut, True]
                out['eye'][f'{colour}, {car}, {hut}'] = dict(before=[bad, looks_], night_looks=N, bound=N * upper(bad) / looks_, at_all_eight=N * upper(bad, .05 / 8) / looks_, seen=eye[colour, car, hut, True])
            g = [q for k, q in out['eye'].items() if k.startswith('green')]; reds = sum(q['night_looks'] for k, q in out['eye'].items() if k.startswith('red'))
            out['red_steps'] = dict(lamp=3.0 * reds / red_before, rows=out['screen and trial']['red_steps_from_rows'][0]); out['red_steps']['all'] = sum(out['red_steps'].values())
            print('     eye:', {k: (q['seen'], 'of', q['night_looks'], 'bound', round(q['bound'], 1)) for k, q in out['eye'].items()}); print('     greens read red', sum(q['seen'] for q in g), 'bound', round(sum(q['at_all_eight'] for q in g), 1), '; RED STEPS in 3,000 games at most', out['red_steps'])
            w = Counter()
            for night, colour, car, hut, score_, when, bad, k in vis['eye']:
                if night and colour == 'green': w['score', score_, bad] += k; w['when', when, bad] += k
            print('     wrong greens by', {f'{a}: {b}': (w[a, b, True], 'of', w[a, b, True] + w[a, b, False]) for a, b, bad in sorted(w) if not bad})
        else:
            q = defaultdict(lambda: [0, 0])
            for r in load(CP / 'cross-pal-readings.json')['walker']:
                t = r['true']
                if t['y'] == 160 and not t['push'] and not t['parked']: z = q[t['phase']]; z[1] += 1; z[0] += r['digits'] is not None and r['digits'][0] is not None and 10 <= r['digits'][3] * 10 + r['digits'][4] < 60
            k = vis['info']['kerb']
            out['walker'] = {ph: dict(before=q[ph], play_looks=k.get(ph, 0), bound=k.get(ph, 0) * upper(q[ph][0], .05 / 3) / q[ph][1]) for ph in ('go', 'stopping', 'clear')}
            print('     red steps in 12 games from the walker misread at the kerb: at most', round(sum(z['bound'] for z in out['walker'].values()), 1), 'played 107;', out['walker'])
        res[x] = out
    (OUT / 'score.json').write_text(json.dumps(res, indent=1, default=str))


if __name__ == '__main__' and ARGS[0] == 'score': score()
