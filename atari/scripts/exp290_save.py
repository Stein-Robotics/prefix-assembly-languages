"""exp290 `save`: exp288's practice (exp288_look.main, unchanged) from `look3000`, with
  (a) save lines at the end of three quarters of the look programs;
  (b) their pages in pairs: the second opens with exactly what the first saved, in that order;
  (c) in every program about a tenth of the lines are small sums and products, or a value that has a twin in the other case and the jump on it, put late: exp290_facts / exp290_place found that both slips belong to places far down the page (1,000 tokens), not to names.
Args: train name steps seed start        practice, then exp288's scoring in parts
      pages name                         finished pages checked label by label; practice beside pong-save.pal
      score name                         save lines on pages never seen, and facts by place on the page"""
import json, random, sys, time
ARGS = sys.argv[1:]
from collections import Counter, defaultdict
from pathlib import Path
import exp288_page as H
H.SAVES[0] = True
import exp288_look as L
from exp288_page import R, G, Q, J, KEEP, load, np, torch, D
OUT, HOME = Path('results/exp290'), KEEP / 'exp290'
SMALL, TWINS = [x for x in R.NUM if x and abs(x) <= 10], [x for x in R.NUM if 9 < x < 179 or -17 < x < 0]
TWINS = [x for x in R.NUM if (x > 9 and R.AT[x] < 52) or R.AT[x] in {R.AT[y] - 26 for y in R.NUM if y > 9 and R.AT[y] < 52}]
plain_draw, plain_program = R.draw, H.program


def spice(rng, p, room):
    """-> the program with blocks of lines like the failing ones, on cells it does not use; nothing else changes. room: lines that may be added"""
    rows = p['rows']
    used = {x[1] for r in rows for x in r[2:4] if x is not None and x[0] == 'c'} | {r[1] for r in rows if r[1] is not None} | set(p['inputs']) | set(p.get('things', ()))
    free, want, blocks = [x for x in range(48) if x not in used], round(.17 * len(rows) + rng.random()), []
    while want > 0 and free and room >= 4:
        c, d, want = rng.choice(free), rng.choice(free), want - 1
        if rng.random() < .6:
            b = [('set', c, ('n', rng.choice(SMALL)), None, None), (rng.choices(('times', 'add'), (3, 2))[0], rng.choice((c, d)), ('c', c), ('n', rng.choice(SMALL)), 'fact')]
        else:
            v = rng.choice(TWINS)
            y = rng.choice(SMALL)
            a = v - y
            b = [('set', c, ('n', a), None, None), ('add', c, ('c', c), ('n', y), None)] if a in R.AT and R.K.g(a + y) == v else [('set', c, ('n', v), None, None)]
            b += [(rng.choice(R.JUMPS), None, ('c', c), None, 'soon'), ('set', d, ('n', rng.choice([0, 1])), None, None)]
        room -= len(b)
        blocks.append((int(len(rows) * rng.random() ** .5), b))
    out, at, facts = [], {}, []
    for j in range(len(rows) + 1):
        at[j] = len(out)
        for k, b in blocks:
            if k == j:
                for r in b:
                    if r[4] == 'fact' or r[4] == 'soon':
                        facts.append(len(out))
                    out.append((*r[:4], ('new', len(out) + 2) if r[4] == 'soon' else None))
        if j < len(rows):
            out.append(rows[j])
    out = [(*r[:4], r[4][1] if type(r[4]) is tuple else None if r[4] is None else at[r[4]]) for r in out]
    spare = [l for l in range(R.NL) if l not in p['labels']]
    old, new = iter(p['labels']), iter(rng.sample(spare, len(out) - len(rows)))
    mine = {i for j in range(len(rows)) for i in [at[j] + sum(len(b) for k, b in blocks if k == j)]}
    return dict(p, rows=out, labels=[next(old) if i in mine else next(new) for i in range(len(out))], like=facts)


def draw(rng, top):
    p = plain_draw(rng, 74)
    return spice(rng, p, R.NL - len(p['rows']))


def program(rng, top=90, size=None, saves=None):
    """a look program, spiced; three in four end with one to six save lines"""
    save = rng.random() < .75 if saves is None else saves
    H.TOP = 80 if size is None else 96
    close = save and rng.random() < .6                             # all that stands at the top of the page was saved, as in Pong
    for _ in range(40):
        p = plain_program(rng, top, size or (rng.randint(62, 80) if save and rng.random() < .5 else None))
        if not close or p['front'] and 1 <= len(p['inputs']) <= 6:
            break
    H.TOP = 96
    if rng.random() < .3 and len(p['rows']) > 45:                  # few jumps, so nearly every line is written
        p['rows'] = [('add', a[1], a, ('n', rng.choice(SMALL)), None) if op in R.JUMPS and rng.random() < .85 else (op, d, a, b, t) for op, d, a, b, t in p['rows']]
    k = (len(p['inputs']) if close and len(p['inputs']) <= 6 else rng.randint(1, 6)) if save else 0
    p = spice(rng, p, R.NL - len(p['rows']) - k)
    if not k:
        return dict(p, saves={})
    k = min(k, R.NL - len(p['rows']))
    n, skipped, sure = len(p['rows']), set(), list(p['inputs'])
    for i, r in enumerate(p['rows']):
        if r[4] is not None:
            skipped |= set(range(i + 1, r[4]))
    sure += [r[1] for i, r in enumerate(p['rows']) if r[1] is not None and i not in skipped]
    sure = list(dict.fromkeys(sure))
    to = rng.sample(p['inputs'], min(k, len(p['inputs'])))
    to += rng.sample([x for x in range(48) if x not in to and x not in p['things']], k - len(to))
    taken = [r[1] for r in p['rows'] if r[0] == 'take' and r[1] not in to]
    other, rows = [x for x in sure if x not in to], []
    last = {r[1]: i for i, r in enumerate(p['rows']) if r[1] is not None}
    early = sorted([x for x in taken + other if x in last], key=last.get)[:4]                 # written long ago: Pong saves digits it took at the top
    for x in to:
        a = x if x in sure and rng.random() < .08 else rng.choice(early) if early and rng.random() < .75 else rng.choice(taken) if taken and rng.random() < .6 else rng.choice(other) if other else x
        rows.append(('save', x, ('c', a), None, None))
    spare = [l for l in range(R.NL) if l not in p['labels']]
    return dict(p, rows=p['rows'] + rows, labels=p['labels'] + rng.sample(spare, k), saves={r[1]: r[2][1] for r in rows})


def opening(rng, p, was=None):
    """values at the top: what the page before saved, and random ones for cells it did not; one first page in eight opens with `none`"""
    small = rng.random() < .6
    v = {c: rng.choice([x for x in R.NUM if abs(x) <= 12] if small or rng.random() < .3 else R.NUM) for c in p['inputs']}
    if was is not None:
        return dict(was) | {c: x for c, x in v.items() if c not in was}
    if p['saves']:
        v |= {c: rng.choice(R.NUM[17:46]) for c in p['saves'] if rng.random() < .5}        # an older value also where the program itself reads none
        if rng.random() < .125:
            v |= {c: None for c in p['saves']}
        else:
            v |= {c: None for c in v if rng.random() < .04}
    return v


def practice(q, rng, scenes):
    """as exp288_look.practice; pages of programs with save lines come in pairs"""
    rows, need, reads, left, kept = [], {}, 0, list(scenes)[::-1], []
    where = {id(s): a for a, s in enumerate(scenes)}
    while reads < L.READS and left:
        p, was, pages = program(rng), None, []
        for turn in range(2 if p['saves'] else 3):
            if not left or reads >= L.READS and was is None:
                break
            scene = left.pop()
            which, busy = Q.pick(rng, p['things']), rng.random() >= L.CLEAN
            at = where[id(scene)]
            g = H.page(q, rng, p, {t: L.digits(scene, k) for t, k in which.items()}, values=opening(rng, p, was), busy=busy, pix={t: (at, k) for t, k in which.items()}, entire=bool(p['saves']), ordered=was is not None)
            g['second'] = was is not None
            was = g['saved'] or None
            pages.append(g); kept.append((p, g, which, scene, busy))
            reads += len(g['looks'])
            for x in g['pix']:
                need.setdefault(x, len(need))
            g['pix'] = [need[x] for x in g['pix']]
        row = []
        for g in pages:
            if row and sum(len(x['s']) for x in row) + len(g['s']) > 2400:
                rows.append((p, row)); row = []
            row.append(g)
        if row:
            rows.append((p, row))
    return sorted(rows, key=lambda r: sum(len(g['s']) for g in r[1])), [(scenes[a], k) for a, k in need], reads, kept


def cases(n, seed, pool, pong=None):
    """pages with save lines, half of them second pages -> as exp288_look.cases_of, values given"""
    rng, out = random.Random(seed), []
    for i, scene in zip(range(n), G.ahead(pool, [(seed * 10 ** 6 + i, i // 40) for i in range(n)])):
        p = pong(rng) if pong else program(rng, saves=True)
        p.setdefault('saves', {r[1]: r[2][1] for r in p['rows'] if r[0] == 'save'})
        v = {c: rng.randrange(8 if a % 2 == 0 else 10) for a, c in enumerate(p['inputs'])} if pong else opening(rng, p)
        out.append((p, scene, Q.pick(rng, p['things'], absent=False if pong else None), rng.randrange(10 ** 9), v))
    return out


def saved_well(z):
    """save lines of `look_score`: right; with a different, older value under the name; that older value written"""
    s = [x + [p] for p in z['pages'] for x in p['saves']]
    diff = [x for x in s if x[1] and x[2] != x[3]]
    old = [x for x in diff if not x[4] and any(w[1] == x[0] and w[0].startswith('value') and w[4].strip() == word_of(x[2]) for w in x[5]['wrong'])]
    pc = lambda a, b: round(100 * a / max(1, b), 2)
    return dict(lines=len(s), right=pc(sum(x[4] for x in s), len(s)), older_value_there=len(diff), right_there=pc(sum(x[4] for x in diff), len(diff)), older_value_written=pc(len(old), len(diff)), none=sum(x[3] is None for x in s), none_right=pc(sum(x[4] for x in s if x[3] is None), sum(x[3] is None for x in s)))


WORDS = {}
word_of = lambda v: WORDS['none' if v is None else v]


def score(name):
    from exp284_joint import Pool
    q, pool = H.Look(load(HOME / f'{name}.pt')), Pool(3)
    WORDS.update({x: q.v.tok.decode([t]).strip() for x, t in zip(R.NUM, q.m.sym)} | {'none': 'none'})
    z = L.look_score(q, cases(300, 29001, pool), ('apart', 'own'), True)
    print('SAVE pages', L.brief(z)); print('SAVE lines', saved_well(z), flush=True)
    json.dump(dict(score=z, brief=L.brief(z), saves=saved_well(z)), open(OUT / f'{name}-saves.json', 'w'), default=lambda x: x.item() if hasattr(x, 'item') else list(x))
    pool.terminate(); print('DONE')


def pages(name):
    from exp284_joint import Pool
    import exp289_page as W
    W.SOURCE = W.SOURCE.with_name('pong-save.pal')
    pool, q = Pool(3), H.Look(load(KEEP / 'exp288/look3000.pt'))
    rng, n, labels, made, sizes, like, all_lines, seconds = random.Random(29010), 100, 0, [], [], [], 0, 0
    it = G.ahead(pool, [(29010 * 10 ** 6 + i, i // L.PAGES) for i in range(n * L.PAGES)])
    for i in range(n):
        rows, need, reads, kept = practice(q, rng, [next(it) for _ in range(L.PAGES)])
        sizes.append((reads, len(kept), sum(len(g['s']) for _, g, *_ in kept), len(need), len(rows)))
        last = None
        for p, g, which, scene, busy in kept:
            labels += H.check(q, p, g, {t: scene[1][k][1:] for t, k in which.items()})
            for x, r in zip(g['pix'], g['looks']):
                assert need[x][0] is scene and need[x][1] == which[p['rows'][r][2][1]]
            if g['second']:                                        # opens with what the page before saved, in that order
                assert last[0] is p
                t, k = g['s'][:g['first'] - 2], []
                for c, v in last[1]['saved'].items():
                    k += [q.m.word[c], q.m.none if v is None else q.m.sym[R.AT[v]], q.m.nl]
                assert any(t[a:a + len(k)] == k for a in range(len(t))), 'the second page does not open with the saved cells'
                seconds += 1
            last = p, g
            made.append((p, g))
    print('labels worked out again, all right:', labels, 'pages', len(made), 'second pages', seconds, '| a step: readings, pages, tokens, pictures, rows', np.mean(sizes, 0).round(1).tolist(), 'most tokens', max(s[2] for s in sizes))
    real = []
    for (p, sc, which, seed, v) in cases(200, 29011, pool, W.program):
        g = H.page(q, random.Random(seed), p, {t: L.digits(sc, k) for t, k in which.items()}, values=v, pix={t: 0 for t in which}, ordered=True)
        H.check(q, p, g, {t: sc[1][k][1:] for t, k in which.items()})
        real.append((p, g))
    t = lambda x: '/'.join(str(int(a)) for a in np.percentile(x or [0], (5, 50, 95)))

    def table(z):
        reach, saves, old, small, twin = [], [], 0, [], []
        for p, g in z:
            last, word = {}, set(q.m.word)
            seen = set()
            for x in range(1, len(g['s'])):
                a = x - g['first']
                k = g['kind'][a] if a >= 0 else None
                if g['s'][x] in word:
                    if k == 'from':
                        reach.append(x - last[g['s'][x]])
                    if k in (None, 'destination', 'into'):
                        last[g['s'][x]] = x
                if a >= 0 and g['rows'][a] in p.get('like', ()) and g['rows'][a] not in seen:
                    seen.add(g['rows'][a]); (twin if p['rows'][g['rows'][a]][0] in R.JUMPS else small).append(x)
            saves.append(len(g['saved']))
        n = [len(set(g['rows'])) for _, g in z]
        return {'page length': t([len(g['s']) for _, g in z]), 'lines written': t(n), 'most lines': max(n), 'save lines a page': t(saves), 'from a save line back to its cell': t(reach), 'place of lines like the failing ones: facts': t(small), 'jumps': t(twin),
                'their share of the lines, %': round(100 * (len(small) + len(twin)) / sum(n), 1), 'facts after token 900': sum(x > 900 for x in small), 'of': len(small)}
    ours, (a, b) = [], (table([x for x in made if x[0]['saves']]), table(real))
    for k in a:
        print('TABLE', k, '| practice', a[k], '| pong-save', b[k])
    for _ in range(300):
        p = draw(rng, 90)
        s, first, kind, _ = q.m.page_run(rng, p, busy=rng.random() < .7)
        ours.append(len(s))
    print('TABLE running pages, length', t(ours))
    x = next(g for p, g in made if g['second'] and len(g['s']) < 420)
    print('PAGE', ''.join('<pic>' if y == q.v.IMG else q.v.tok.decode([y]) for y in x['s']).replace('<pic>' * 64, '<64 image tokens>').replace('\n', ' / '))
    pool.terminate(); print('DONE')


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True); HOME.mkdir(parents=True, exist_ok=True)
    what, name = ARGS[:2]
    if what != 'train':
        globals()[what](name)
    else:
        J.MINE[:] = [name, ARGS[2], str(int(ARGS[3]) + 10), ARGS[4]]        # seeds 11, 12: scenes and programs no earlier run used
        L.OUT, L.HOME, L.practice, R.draw = OUT, HOME, practice, draw
        L.chosen = lambda: (('apart', 'own'), True)
        cases_288, L.WATCH = L.cases_of, [('saves', 29005), ('long', 28806)]
        L.cases_of = lambda kind, n, seed, pool: cases(n, seed, pool) if kind == 'saves' else cases_288(kind, n, seed, pool)
        L.main()
        (HOME / 'README.md').write_text('exp290: exp288/look3000 practised on with save lines and with sums, products and jumps far down the page. `look` holds three new parts: look, take, save (exp288_page.SAVES must be on to load it). scripts/exp290_save.py. See notes/log-visual-language.md.\n')
