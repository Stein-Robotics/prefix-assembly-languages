"""exp288 `look`: look and take lines (exp288_page.py) practised beside both old jobs, from exp286 `beside`. The loop, rates and weights are exp286_use's; look pages take the place of its moved readings.
The slot rule and whether a new picture replaces the last one come from results/exp288/rule.json, written before practice (the log says why).
Args: name steps seed [checkpoint of this experiment to start from] [beside=<result file of the `beside` it descends from>]      the same command goes on: practice, then scoring in parts
      exp301: a start in another folder is written from this one (../exp286/besides3); beside= is results/exp286/beside.json unless given, and only feeds one printed comparison
      pages name           no practice: finished pages, every label worked out again, practice beside pong-ask.pal"""
import json, math, random, resource, time
from collections import Counter, defaultdict
from pathlib import Path
import exp288_page as H
import exp288_check as C
from exp288_page import N, P, Q, G, E, R, S, J, KEEP, load, np, torch, F, Pool, A, D
from exp288_check import graded, pc
from exp284_joint import errors, fix, split, whole
from exp271_model import ROOT
OUT, HOME, CLEAN = Path('results/exp288'), KEEP / 'exp288', .3
WATCH = [('short', 28805), ('long', 28806)]
WAS = next((a[7:] for a in J.MINE if a.startswith('beside=')), 'results/exp286/beside.json')
if any(a.startswith('beside=') for a in J.MINE):
    J.MINE[:] = [a for a in J.MINE if not a.startswith('beside=')]
OLD, READS, PAGES = 8, 19, 14                                      # a step: readings on the old page, readings in programs, scenes made for them


def chosen():
    c = json.loads((OUT / 'rule.json').read_text())
    return tuple(c['rule']), c['drop']


def digits(scene, k):
    x, y = scene[1][k][1:]
    return P.goal(x, y) if x >= 0 else H.SEEN


def practice(q, rng, scenes):
    """-> rows [(program, pages)], [(scene, description)] whose features are wanted, number of readings. Checked by H.check in `pages`"""
    rows, need, reads, left, kept = [], {}, 0, list(scenes), []
    while reads < READS and left:
        p, room, row = H.program(rng), 2400, []
        for _ in range(3):
            if not left or reads >= READS:
                break
            scene = left[-1]
            which, busy = Q.pick(rng, p['things']), rng.random() >= CLEAN
            at = len(scenes) - len(left)
            g = H.page(q, rng, p, {t: digits(scene, k) for t, k in which.items()}, busy=busy, pix={t: (at, k) for t, k in which.items()})
            room -= len(g['s'])
            if room < 0 and row:
                break
            left.pop()
            row.append(g)
            kept.append((p, g, which, scene, busy))
            reads += len(g['looks'])
            for x in g['pix']:
                need.setdefault(x, len(need))
            g['pix'] = [need[x] for x in g['pix']]
        rows.append((p, row))
    backwards = list(scenes)[::-1]
    return sorted(rows, key=lambda r: sum(len(g['s']) for g in r[1])), [(backwards[a], k) for a, k in need], reads, kept


def old_pages(q, goals):
    out = []
    for i, d in enumerate(goals):
        say = [q.m.none] if d[0] in (None, 10) else [q.say[x] for x in d]
        n = len(q.ask)
        out.append(dict(s=q.ask + say + [q.m.nl], pics=[(1, n + len(say) - 1)], spots=[n - 1 + j for j in range(len(say))], looks=[0], pix=[i], kind=['digit'] * len(say)))
    return out


@torch.no_grad()
def alone(q, need, prog, rule, few=600):
    """the reader's own page. -> digits, off across, down, both (pixels; 99 for `none`), None where the thing is not there"""
    out = []
    for c in range(0, len(need), few):
        part = need[c:c + few]
        feats = Q.features(q, part)
        jobs = [dict(prog=prog, goal={0: digits(s, k)}, build=lambda reads, i=i: dict(old_pages(q, [reads[0]])[0], pix=[i])) for i, (s, k) in enumerate(part)]
        out += [row(s, k, o[2][0]) for (s, k), o in zip(part, H.settle(q, jobs, feats, rule, False))]
    return out


def row(scene, k, d):
    x, y = scene[1][k][1:]
    if x < 0:
        return dict(there=False, read=d)
    a, b = scene[0].shape[:2]
    across, down = (99., 99.) if d[0] is None else (abs(E.value(d[:A]) - x) * b, abs(E.value(d[A:]) - y) * a)
    return dict(there=True, read=d, goal=P.goal(x, y), across=across, down=down, off=max(across, down))


@torch.no_grad()
def look_score(q, cases, rule, drop, swap=False):
    """cases: [(program, scene, which description each thing gets, page seed, values or None)]. The model reads at every look line, one digit after the other; what follows is worked out from what it read, and every other token is then
    checked. swap: each page shows the next case's pictures. -> a row a look, a row a page, right and all by kind of token"""
    looks, pages, words, n = [], [], defaultdict(lambda: [0, 0]), len(cases)
    for c in range(0, n, 100):
        some = range(c, min(c + 100, n))
        shows = {i: cases[(i + 1) % n][1] if swap else cases[i][1] for i in some}
        need = [(i, k) for i in some for k in sorted(set(cases[i][2].values()))]
        feats, where = Q.features(q, [(shows[i], k) for i, k in need]), {x: a for a, x in enumerate(need)}
        jobs = []
        for i in some:
            p, _, which, seed, values = cases[i]
            jobs.append(dict(prog=p, goal={r: digits(shows[i], which[x[2][1]]) for r, x in enumerate(p['rows']) if x[0] == 'look'},
                             build=lambda reads, p=p, seed=seed, values=values, px={t: where[i, k] for t, k in which.items()}: H.page(q, random.Random(seed), p, None, values=values, reads=reads, pix=px)))
        for i, (g, best, reads, forced) in zip(some, H.settle(q, jobs, feats, rule, drop)):
            p, own, which, _, values = cases[i]
            seen, first = {}, None
            for nth, ((r, d), (at, _)) in enumerate(zip(reads.items(), g['pics'])):
                t = p['rows'][r][2][1]
                looks.append(dict(row(shows[i], which[t], d), page=i, row=r, thing=t, nth=nth, again=t in seen, at=at, forced=forced[r], own=row(own, which[t], d).get('off'),
                                  others=[P.goal(*shows[i][1][k][1:]) for u, k in which.items() if u != t and k < 3], pong=p.get('slot') is not None and p['things'].index(t)))
                seen[t] = d
                first = r if first is None else first
            lines, wrong, right = {}, [], {x: best[a] == g['s'][x + 1] for a, x in enumerate(g['spots'])}
            for a, (k, r, use) in enumerate(zip(g['kind'], g['rows'], g['uses'])):
                x = g['first'] - 1 + a
                if not k or k == 'digit':
                    continue
                op = p['rows'][r][0] if r < len(p['rows']) else 'end'
                what = f'{op}: {k}' if op in ('look', 'take', 'save') else 'other lines'
                words[what][0] += right[x]; words[what][1] += 1
                l = lines.setdefault(r, [True, use, op])
                l[0] &= right[x]
                if not right[x]:
                    wrong.append([k, r, op, q.v.tok.decode([g['s'][x + 1]]), q.v.tok.decode([best[g['spots'].index(x)]])])
            order = list(lines)
            after = [lines[r] for r in order[order.index(first) + 1:]] if first is not None else []
            pages.append(dict(page=i, lines=len(p['rows']), tokens=len(g['s']), after=len(after), after_right=sum(l[0] for l in after), takes=sum(l[2] == 'take' for l in after), takes_right=sum(l[0] and l[2] == 'take' for l in after),
                              use=sum(l[1] for l in after), use_right=sum(l[0] and l[1] for l in after), whole=not wrong, wrong=wrong[:30], saves=[[r, values and p['rows'][r][1] in values, values and values.get(p['rows'][r][1]), g['cell'][p['rows'][r][2][1]], l[0]] for r, l in lines.items() if l[2] == 'save'], slot=g['cell'].get(p.get('slot')), gone=3 in which.values()))
    return dict(looks=looks, pages=pages, words=dict(words))


def brief(z):
    there, p = [l for l in z['looks'] if l['there']], z['pages']
    share = lambda a, b: round(100 * sum(x[a] for x in p) / max(1, sum(x[b] for x in p)), 2)
    return dict(looks=len(z['looks']), within_2=pc([l['off'] <= 2 for l in there]), within_5=pc([l['off'] <= 5 for l in there]), by_turn={n: pc([l['off'] <= 2 for l in there if l['nth'] == n]) for n in range(3)},
                missed=pc([l['read'][0] is None for l in there]), none_when_absent=pc([l['read'][0] is None for l in z['looks'] if not l['there']]), not_the_best_word=pc([l['forced'] > 0 for l in z['looks']]),
                lines_after=share('after_right', 'after'), takes=share('takes_right', 'takes'), use=share('use_right', 'use'), whole=pc([x['whole'] for x in p]), words={k: round(100 * a / b, 1) for k, (a, b) in z['words'].items()})


def cases_of(kind, n, seed, pool):
    """short: 3 to 45 lines; long: as long as Pong's program; pong: pong-ask.pal under random names"""
    rng, out, it, p = random.Random(seed), [], G.ahead(pool, [(seed * 10 ** 6 + i, i // 40) for i in range(n)]), None
    for i in range(n):
        if kind != 'pong' or i % 4 == 0:
            p = H.pong_look(rng) if kind == 'pong' else H.program(rng, size=rng.randint(3, 45) if kind == 'short' else rng.randint(60, 74))
        values = {c: rng.randrange(8 if a % 2 == 0 else 10) for a, c in enumerate(p['inputs'])} if kind == 'pong' else None
        out.append((p, next(it), Q.pick(rng, p['things'], absent=False if kind == 'pong' else None), rng.randrange(10 ** 9), values))
    return out


@torch.no_grad()
def score(q, name, res, few):
    """in parts, each one hold of the GPU"""
    clock, pool = time.time(), Pool(3)
    rule, drop = chosen()
    game = fix(json.loads((ROOT / 'naming-pong.json').read_text())['program'])
    say = lambda k, x: print('SCORE', k, x, 'seconds', round(time.time() - clock), flush=True)
    if 'long' not in res:
        for k, n, seed in (('short', 300, 28801), ('long', 300, 28802)):
            c = cases_of(k, 12 if few else n, seed, pool)
            res[k] = look_score(q, c, rule, drop)
            say(k, brief(res[k]))
            res[k + ' alone'] = [dict(z, page=i, thing=t) for (i, t), z in zip([(i, t) for i, x in enumerate(c) for t in x[2]], alone(q, [(x[1], k) for x in c for k in x[2].values()], game, rule))]
            say(k + ', the same pictures on the reader\'s own page', pc([z['off'] <= 2 for z in res[k + ' alone'] if z['there']]))
        res['long, pictures of another page'] = look_score(q, c[:len(c) // 2], rule, drop, swap=True)
        b = [l['own'] <= 2 for l in res['long, pictures of another page']['looks'] if l['own'] is not None]
        say('long, pictures of another page', brief(res['long, pictures of another page']))
        say('   of them within 2 pixels of what the page\'s own picture shows', pc(b))
    elif 'pong' not in res:
        res['pong'] = look_score(q, cases_of('pong', 12 if few else 120, 28803, pool), rule, drop)
        say('pong', brief(res['pong']))
        prog = H.pong_look(random.Random(28304))
        res['when'], c = Q.recorded(q, prog)
        c = c[:12] if few else c
        res['frames'] = look_score(q, c, rule, drop)
        say('recorded Pong frames in pong-ask', brief(res['frames']))
        for t, what in enumerate(('ball', 'paddle')):
            z = [l for l in res['frames']['looks'] if l['pong'] == t and l['there']]
            y = res['frames alone, ' + what] = alone(q, [(x[1], t) for x in c], game, rule)
            y = [x for x in y if x['there']]
            say(f'recorded frames, {what}, in the program / reader alone, across and down within 2', [pc([x[a] <= 2 for x in v]) for v in (z, y) for a in ('across', 'down')])
    elif 'text' not in res:
        n = 24 if few else 240
        scenes = list(G.ahead(pool, [(28804 * 10 ** 6 + i, i // 40) for i in range(n)]))
        need = [(i, k) for i in range(n) for k in range(3)]
        q.feats, pix = Q.features(q, [(scenes[i], k) for i, k in need]), {x: a for a, x in enumerate(need)}
        res['text'] = {}
        for a, earlier in ((0, 0), (10, 0), (40, 0), (10, 1), (40, 1), (10, 2), (40, 2)):
            k = f'{a} pieces of text, {earlier} earlier looks'
            res['text'][k] = C.readings(q, game, scenes, pix, rule, drop, earlier, a)
            say(k, res['text'][k])
        was = json.loads(Path(WAS).read_text())
        for what, u, k, key in (('practised words', False, 9, 'old page'), ('new words', True, 8, 'old page, new words')):
            v = list(E.ahead(pool, [(k * 10 ** 9 + i, i // 40, u) for i in range(40 if few else 400)], 200))
            res['old page, ' + what] = alone(q, [((s[0], [s[1:4]]), 0) for s in v], game, rule)
            say('old page, ' + what, (pc([z['off'] <= 2 for z in res['old page, ' + what] if z['there']]), 'beside', pc([z['ok'] for z in was[key] if z['there']])))
    else:
        for g in ('pong', 'freeway'):
            r, some = random.Random(28200), split(g)[1][:4 if few else 10]
            bad = [(errors(q.w, p, c, some), len(some)) for p, c in (R.real_program(g, r) for _ in range(3 if few else 24))]
            res['games ' + g] = [whole(b, n) for b, n in bad]
            res['games ' + g + ', wrong'] = [b for b, _ in bad]
            say('games ' + g, (float(np.mean(res['games ' + g])), sorted(res['games ' + g])))
        q.m.prefix = q.together
        res['done'] = True
    pool.terminate()
    return res


def pages(name):
    pool = Pool(3)
    q = H.Look(load(KEEP / 'exp286/beside.pt'))
    rng, n, labels, kinds, made, sizes = random.Random(28810), 100, 0, Counter(), [], []
    it = G.ahead(pool, [(28810 * 10 ** 6 + i, i // PAGES) for i in range(n * PAGES)])
    for i in range(n):
        rows, need, reads, kept = practice(q, rng, [next(it) for _ in range(PAGES)])
        sizes.append((reads, len(kept), sum(len(g['s']) for _, g, *_ in kept), len(need), len(rows)))
        for p, g, which, scene, busy in kept:
            labels += H.check(q, p, g, {t: scene[1][k][1:] for t, k in which.items()})
            kinds.update(k for k in g['kind'] if k)
            for r, d in g['told'].items():
                assert d == digits(scene, which[p['rows'][r][2][1]])
            for x, r in zip(g['pix'], g['looks']):                 # the features asked for are those of the right screen and the right description
                assert need[x][0] is scene and need[x][1] == which[p['rows'][r][2][1]]
            made.append(g)
    print('every label worked out again from', len(made), 'finished pages, all right:', labels, 'labels;', dict(kinds))
    print('a step: readings, pages, tokens, pictures, programs', np.mean(sizes, 0).round(1).tolist(), 'fewest and most readings', min(s[0] for s in sizes), max(s[0] for s in sizes))
    pong = []
    for i in range(200):
        p = H.pong_look(rng) if i % 4 == 0 else p
        sc = next(G.ahead(pool, [(28811 * 10 ** 6 + i, i // 40)]))
        which = Q.pick(rng, p['things'], absent=False)
        g = H.page(q, rng, p, {t: digits(sc, k) for t, k in which.items()}, values={c: rng.randrange(8) for c in p['inputs']}, pix={t: 0 for t in which})
        H.check(q, p, g, {t: sc[1][k][1:] for t, k in which.items()})
        pong.append(g)

    def table(z):
        t = lambda x: '/'.join(str(int(a)) for a in np.percentile(x, (5, 50, 95)))
        reach = lambda g: [x for x in far_reads(q.m, g)]
        return {'page length': t([len(g['s']) for g in z]), 'place of a picture': t([a for g in z for a, _ in g['pics']]), 'first picture': t([g['pics'][0][0] for g in z if g['pics']]), 'looks a page': t([len(g['pics']) for g in z]),
                'from one picture to the next': t([b[0] - a[0] for g in z for a, b in zip(g['pics'], g['pics'][1:])] or [0]), 'lines written': t([len(set(g['rows'])) for g in z]), 'cells before the first line': t([sum(1 for _ in g['s'][:g['first']] if _ == q.m.nl) for g in z]),
                'cell reads, how far back': t([x for g in z for x in reach(g)]), 'from a take to the picture': t([x for g in z for x in takes_from(g)])}
    a, b = table([g for g in made if g['pics']]), table(pong)
    for k in a:
        print('TABLE', k, '| practice', a[k], '| pong-ask', b[k])
    small = next(g for g in made if g['pics'] and g['told'][g['looks'][0]][0] is not None and len(g['s']) < 330)
    print('PAGE', ''.join('<pic>' if t == q.v.IMG else q.v.tok.decode([t]) for t in small['s']).replace('<pic>' * 64, '<64 image tokens>'))
    pool.terminate()
    print('DONE')


def far_reads(m, g):
    last, word, s = {}, set(m.word), g['s']
    for x in range(1, len(s)):
        k = g['kind'][x - g['first']] if x >= g['first'] else None
        if s[x] in word:
            if k in ('operand', 'from') and s[x] in last:
                yield x - last[s[x]]
            if k in (None, 'destination', 'into'):
                last[s[x]] = x


def takes_from(g):
    for a, k in enumerate(g['kind']):
        if k == 'taken':
            x = g['first'] + a
            yield x - max(e for _, e in g['pics'] if e < x)


def main():
    clock = time.time()
    if J.MINE[0] == 'pages':
        return pages(J.MINE[1])
    name, steps, seed = J.MINE[0], int(J.MINE[1]), int(J.MINE[2])
    few_steps, path = steps < 100, HOME / f'{name}.pt'
    OUT.mkdir(parents=True, exist_ok=True); HOME.mkdir(exist_ok=True)
    (HOME / 'README.md').write_text('exp288: one prefix on frozen SmolVLM that runs programs whose look lines get a picture put on the page at that line. From exp286/beside.pt. `look` holds the two new parts; `rule` and `drop` say how the reader\'s slots are seen. scripts/exp288_look.py. See notes/log-visual-language.md.\n')
    rule, drop = chosen()
    begin = 0
    if path.exists():
        z = torch.load(path, map_location='cpu', weights_only=True)
        begin, planned = z['step'], z['planned']
        assert planned == steps, f'{name} was planned for {planned} steps; a longer run needs its own name'
        del z
    if begin == steps:
        out = OUT / f'{name}.json'
        res = json.loads(out.read_text()) if out.exists() else {}
        if 'done' not in res:
            res = score(H.Look(load(path)), name, res, few_steps)
            out.write_text(json.dumps(res, default=lambda x: x.item()))
        print('DONE' if 'done' in res else 'RESUME')
        return
    pool = Pool(3)
    one = E.ahead(pool, (((seed + 90) * 10 ** 7 + i, i // OLD, False) for i in range(begin * OLD, steps * OLD)), 200)
    many = G.ahead(pool, (((seed + 95) * 10 ** 7 + i, i // PAGES) for i in range(begin * PAGES, steps * PAGES)))
    watch = {k: cases_of(k, 8 if few_steps else 50, s, pool) for k, s in WATCH}
    done = load(path) if begin else None
    q = H.Look(done or load(HOME / f'{J.MINE[3]}.pt' if len(J.MINE) > 3 else KEEP / 'exp286/beside.pt'))
    m, w = q.m, q.w
    few = [f for f in m.facts if abs(R.NUM[f[2]]) <= 10]
    opt = torch.optim.Adam([dict(params=[m.p], lr=.006, top=.006), dict(params=[m.head], lr=.003, top=.003), dict(params=[q.lm], lr=.006, top=.006), dict(params=[q.vis, q.visp], lr=.01, top=.01)])
    trace, seen_at = [], {}
    if done:
        opt.load_state_dict(done['opt'])
        trace, seen_at = done['trace'], done['progress']
    del done
    every = [m.p, m.head, q.lm, q.vis, q.visp]

    @torch.no_grad()
    def progress(games):
        res = {}
        for k, c in watch.items():
            res[k] = brief(look_score(q, c, rule, drop))
            print('PROGRESS', k, res[k], 'seconds', round(time.time() - clock), flush=True)
        for g in ('pong', 'freeway') if games else ():
            r, some = random.Random(28200), split(g)[1][:4 if few_steps else 10]
            x = [whole(errors(w, p, c, some), len(some)) for p, c in (R.real_program(g, r) for _ in range(3 if few_steps else 24))]
            res[g] = round(float(np.mean(x)), 1)
            print('PROGRESS', g, 'whole', res[g], 'seconds', round(time.time() - clock), flush=True)
        m.prefix = q.together
        return res

    def save(i):
        torch.save(dict(p=m.p.data[:, :, :q.n0].clone(), look=m.p.data[:, :, q.n0:].clone(), head=m.head.data, lm=q.lm.data, vis=q.vis.data, visp=q.visp.data, opt=opt.state_dict(), step=i, planned=steps, trace=trace, progress=seen_at,
                        start=f'exp288/{J.MINE[3]}' if len(J.MINE) > 3 else 'exp286/beside', rule=list(rule), drop=drop, parts=S.PARTS), path)
    for i in range(begin, steps):
        rng = random.Random(288 * 10 ** 6 + i + seed * 10 ** 9)
        for g in opt.param_groups:
            g['lr'] = g['top'] * min(1, (i + 1) / 50) * (.05 + .95 * (1 + math.cos(math.pi * i / steps)) / 2)
        opt.zero_grad(set_to_none=True)
        run_loss, ok = 0., [0., 0., 0., 0.]
        for _ in range(2):                                         # running, as exp284 `clean`
            progs, rows = [], []
            for _ in range(2):
                p, room = R.draw(rng, 90), 2400
                line = [m.page_book(rng, rng.sample(rng.sample(m.facts, 25) + rng.sample(few, 25), 50))]
                runs = 0
                while len(line) < 14:
                    g = m.page_run(rng, p, busy=not rng.random() < CLEAN)
                    room -= len(g[0])
                    if room < 0 and runs:
                        break
                    line.append(g); runs += 1
                progs.append(p); rows.append([H.plain(g) for g in line])
            want = torch.tensor([g['s'][x + 1] for r in rows for g in r for x in g['spots']], device=D)
            k = torch.tensor([J.weight(k) for r in rows for g in r for k in g['kind'] if k], device=D)
            z = F.linear(H.hidden(q, progs, rows, None, rule, drop), q.full).float()
            loss = (F.cross_entropy(z, want, reduction='none') * k).sum() / k.sum() / 2
            loss.backward()
            run_loss += loss.item()
            ok[0] += (z.argmax(-1) == want).float().mean().item() / 2
            del z, want, loss
        single = [next(one)[:4] for _ in range(OLD)]
        rows, need, reads, _ = practice(q, rng, [next(many) for _ in range(PAGES)])
        need += [((s[0], [s[1:4]]), 0) for s in single]
        made = [Q.features(q, need[c:c + 8]) for c in range(0, len(need), 8)]
        leaf = torch.cat(made).detach().requires_grad_()
        goals = [P.goal(s[2], s[3]) for s in single]
        olds = old_pages(q, goals)
        for a, g in enumerate(olds):
            g['pix'] = [len(need) - OLD + a]
        z = F.linear(H.hidden(q, [R.draw(rng, 90)], [olds], leaf[-OLD:], rule, drop).float(), q.head)
        t = torch.tensor([x for d in goals for x in (d if d[0] < 10 else [10])], device=D)
        old_loss = F.cross_entropy(z, t, reduction='sum')
        (old_loss / (OLD + reads) / 3.5).backward()
        ok[1] = (z.argmax(-1) == t).float().mean().item()
        old_loss = old_loss.item() / len(t)
        weights = sum(H.weight(k) for _, r in rows for g in r for k in g['kind'] if k and k != 'digit')
        page_loss, digit_loss, hits, all_digits, hits2, others = 0., 0., 0, 0, 0, 0
        for c in range(0, len(rows), 2):
            two = rows[c:c + 2]
            some = [g for _, r in two for g in r]
            pix = [x for g in some for x in g['pix']]
            z = F.linear(H.hidden(q, [p for p, _ in two], [r for _, r in two], leaf[pix] if pix else None, rule, drop), q.full).float()
            want = torch.tensor([g['s'][x + 1] for g in some for x in g['spots']], device=D)
            kind = [k for g in some for k in g['kind'] if k]
            digit = torch.tensor([k == 'digit' for k in kind], device=D)
            k = torch.tensor([H.weight(k) for k in kind], device=D) * ~digit
            ce = F.cross_entropy(z, want, reduction='none')
            a, b = (ce * k).sum() / weights, (ce * digit).sum()
            (a + b / (OLD + reads) / 3.5).backward()
            hit = z.argmax(-1) == want
            page_loss += a.item(); digit_loss += b.item()
            hits += int((hit & digit).sum()); all_digits += int(digit.sum()); hits2 += int((hit & ~digit).sum()); others += int((~digit).sum())
            del z, ce, a, b
        torch.autograd.backward(made, list(leaf.grad.split([len(x) for x in made])))
        torch.nn.utils.clip_grad_norm_(every, 1., error_if_nonfinite=True)
        opt.step()
        ok[2], ok[3] = hits2 / others, hits / all_digits
        trace.append([run_loss, old_loss, page_loss, digit_loss / all_digits, *ok, reads, sum(len(r) for _, r in rows), sum(len(g['s']) for _, r in rows for g in r)])
        if (i + 1) % 50 == 0 or i == begin:
            t = np.mean(trace[-50:], 0)
            print(i + 1, 'loss running, a digit on the old page, look pages, a digit in them', *t[:4].round(3), 'tokens right', *(100 * t[4:8]).round(1), '| readings in programs, pages, tokens', *t[8:].round(1), 'seconds', round(time.time() - clock), 'GPU', round(torch.cuda.max_memory_allocated() / 1e9, 1), flush=True)
        if (i + 1) % 250 == 0 or i + 1 == steps:
            seen_at[str(i + 1)] = progress((i + 1) % 750 == 0 or i + 1 == steps)
        if time.time() - clock > 400 and i + 1 < steps:
            save(i + 1)
            break
    else:
        save(steps)
    print('peak', resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, torch.cuda.max_memory_allocated(), round(time.time() - clock, 1))
    pool.terminate()
    print('RESUME')


if __name__ == '__main__':
    main()
