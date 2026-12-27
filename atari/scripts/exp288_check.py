"""exp288, before any practice, on exp286 `beside`. Rules are those of exp288_page.RULES, and `old`+`after` as `beside` was trained (cannot be chosen: program lines before the first picture would have no reader slots).
lines      recorded Pong and Freeway decisions, exp286's 24 sets of names and 10 decisions each, with one answered look line on the page: right before `start`, or among the program's lines. The name right after it is given, not counted
readings   ten pieces of text, then one look; the same with one or two earlier looks at other things of the same screen, kept or replaced
inside     the look lines of random long programs and of pong-ask.pal, everything but the digits given: the untrained start of what practice has to raise
Args: name [few]"""
import json, random, time
from pathlib import Path
import exp288_page as H
from exp288_page import P, Q, G, E, R, J, KEEP, load, np, torch, F, Pool, D
from exp284_joint import fix, split
from exp271_model import ROOT
clock, OUT = time.time(), Path('results/exp288')
pc = lambda x: round(100 * float(np.mean(x)), 1) if len(x) else None


def recorded(q, game, few):
    """[(program, cells, page as exp284 `errors` makes it)], 24 sets of names, 10 decisions each"""
    rng, some, out = random.Random(28200), split(game)[1][:4 if few else 10], []
    for _ in range(3 if few else 24):
        p, cells = R.real_program(game, rng)
        q.w.load(p)
        q.m.prefix = q.together
        for i in some:
            s, first, _ = q.w.propose(cells[i], {})
            s2, first2, kind, _ = q.m.page_run(random.Random(0), p, cells[i])
            assert s[first:] == s2[first2:]
            out.append((p, s, first, kind))
    return out


def with_look(q, rng, p, s, first, kind, scene, middle):
    """one answered look line put into a finished page. -> page, features wanted"""
    m, k = q.m, rng.randrange(3)
    seg = [m.lab[rng.choice([l for l in range(R.NL) if l not in p['labels']])], m.look, m.word[P.page_names(rng, p, 1)[0]]]
    a = len(seg)
    seg += q.v.block + q.place + [q.say[x] for x in P.goal(*scene[1][k][1:])] + [m.nl]
    if middle:                                                     # before the sixth line that is written
        starts = [i for i, x in enumerate(kind) if x in ('next line', 'jump taken', 'jump not taken')]
        at = starts[5]
        s, kind, at = s[:first + at] + seg + s[first + at:], kind[:at] + [None] * (len(seg) + 1) + kind[at + 1:], first + at
    else:
        at = first - 2
        s, first = s[:at] + seg + s[at:], first + len(seg)
    g = H.plain((s, first, kind))
    g['pics'] = [(at + a, at + len(seg) - 2)]
    assert s[at + a] == q.v.FAKE and s[at + len(seg) - 1] == m.nl
    return g, (scene, k)


@torch.no_grad()
def lines(q, pages, rule, feats=None, room=9000):
    """pages: [(program, page)] -> share of pages without a wrong token, share of tokens right"""
    order, whole, right, total = sorted(range(len(pages)), key=lambda i: len(pages[i][1]['s'])), 0, 0, 0
    c = 0
    while c < len(order):
        some = order[c:c + 32]
        while len(some) > 1 and len(some) * len(pages[some[-1]][1]['s']) > room:
            some.pop()
        c += len(some)
        best, *_ = H.tops(q, H.hidden(q, [pages[i][0] for i in some], [[pages[i][1]] for i in some], feats[some] if feats is not None else None, rule))
        at = 0
        for i in some:
            g = pages[i][1]
            ok = [best[at + j] == g['s'][x + 1] for j, x in enumerate(g['spots'])]
            at += len(ok)
            whole += all(ok); right += sum(ok); total += len(ok)
    return dict(whole=round(100 * whole / len(pages), 1), tokens=round(100 * right / total, 2), pages=len(pages))


def graded(scene, k, d):
    x, y = scene[1][k][1:]
    six = [10] * 6 if d[0] is None else d
    return P.off(six, x, y, scene[0].shape[:2]) if x >= 0 else None


def readings(q, game, scenes, pix, rule, drop, earlier, before):
    rng, jobs = random.Random(2881), []
    for i, sc in enumerate(scenes):
        k = i % 3
        which = rng.sample([j for j in range(3) if j != k], earlier) + [k]
        seed, true = rng.randrange(10 ** 9), P.goal(*sc[1][k][1:])
        jobs.append(dict(prog=game, goal={0: true}, k=k, build=lambda reads, sc=sc, which=which, seed=seed, i=i: fixed(H.reading(q, random.Random(seed), game, sc, which, reads[0], [pix[i, j] for j in which], before))))
    out = H.settle(q, jobs, q.feats, rule, drop)
    off = [graded(sc, j['k'], o[2][0]) for sc, j, o in zip(scenes, jobs, out)]
    return dict(within_2=pc([x <= 2 for x in off]), none=pc([o[2][0][0] is None for o in out]), not_first_word=pc([o[3][0] > 0 for o in out]), n=len(off))


def fixed(g):
    """only the last picture is answered: settle looks at pairs of looks and pics, so the answered look is told where it is"""
    g['asked'] = g['pics'][-1:]
    return g


def inside(q, progs, scenes, pix, rule, drop):
    jobs = []
    for i, p in enumerate(progs):
        sc = scenes[i]
        which = dict(zip(p['things'], random.Random(i).sample(range(3), len(p['things']))))
        shot = {t: P.goal(*sc[1][k][1:]) for t, k in which.items()}
        px = {t: pix[i, k] for t, k in which.items()}
        jobs.append(dict(prog=p, which=which, goal={r: shot[x[2][1]] for r, x in enumerate(p['rows']) if x[0] == 'look'}, build=lambda reads, p=p, px=px, i=i: H.page(q, random.Random(i), p, None, reads=reads, pix=px)))
    out, off, first = H.settle(q, jobs, q.feats, rule, drop), [], []
    for i, (j, o) in enumerate(zip(jobs, out)):
        for n, (r, d) in enumerate(o[2].items()):
            off.append(graded(scenes[i], j['which'][j['prog']['rows'][r][2][1]], d))
            first.append(n == 0)
    return dict(within_2=pc([x <= 2 for x in off]), first_look=pc([x <= 2 for x, f in zip(off, first) if f]), later=pc([x <= 2 for x, f in zip(off, first) if not f]), looks=len(off))


@torch.no_grad()
def main():
    name, few = J.MINE[0], len(J.MINE) > 1
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / f'{name}.json'
    res = json.loads(out.read_text()) if out.exists() else {}
    pool = Pool(3)
    n = 24 if few else 240
    scenes = list(G.ahead(pool, [(29 * 10 ** 9 + i, i // 40) for i in range(n)]))
    pool.terminate()
    q = H.Look(load(KEEP / 'exp286/beside.pt'))
    need = [(i, k) for i in range(n) for k in range(3)]
    q.feats, pix = Q.features(q, [(scenes[i], k) for i, k in need]), {x: a for a, x in enumerate(need)}
    game = fix(json.loads((ROOT / 'naming-pong.json').read_text())['program'])
    print('pictures ready, seconds', round(time.time() - clock), flush=True)

    def keep(k, x):
        res[k] = x
        out.write_text(json.dumps(res))
        print('CHECK', k, x, 'seconds', round(time.time() - clock), flush=True)
    made = {g: recorded(q, g, few) for g in ('pong', 'freeway')}
    rng = random.Random(2882)
    progs = dict(long=[H.program(rng, size=rng.randint(60, 74)) for _ in range(8 if few else 100)], pong=[H.pong_look(rng) for _ in range(8 if few else 100)])
    for g, pages in made.items():
        if f'lines, {g}, no picture' not in res:
            keep(f'lines, {g}, no picture', lines(q, [(p, H.plain((s, f, k))) for p, s, f, k in pages], ('all', 'after')))
    for rule in H.RULES + [('old', 'after')]:
        r, todo = '+'.join(rule), []
        for g, pages in made.items():
            for middle in (False, True):
                def go(pages=pages, middle=middle, g=g):
                    z = random.Random(2883)
                    x = [with_look(q, z, *t, scenes[i % n], middle) for i, t in enumerate(pages)]
                    f = torch.stack([q.feats[pix[i % n, k]] for i, (_, (_, k)) in enumerate(x)])
                    return lines(q, [(t[0], y[0]) for t, y in zip(pages, x)], rule, f)
                todo.append((f'lines, {g}, look {"among the lines" if middle else "before start"}, {r}', go))
        some = scenes[:200]
        for a, earlier, drop in ((10, 0, False), (10, 1, False), (10, 1, True), (10, 2, False), (10, 2, True), (40, 1, False), (40, 1, True)):
            todo.append((f'readings, {a} pieces, {earlier} earlier{"" if not earlier else ", replaced" if drop else ", kept"}, {r}', lambda a=a, e=earlier, d=drop: readings(q, game, some, pix, rule, d, e, a)))
        for what, ps in progs.items():
            for drop in (False, True):
                todo.append((f'inside, {what}, {"replaced" if drop else "kept"}, {r}', lambda ps=ps, d=drop: inside(q, ps, scenes, pix, rule, d)))
        for k, go in todo:
            if k in res:
                continue
            if time.time() - clock > 420:
                print('RESUME')
                return
            keep(k, go())
    print('peak', torch.cuda.max_memory_allocated())
    print('DONE')


if __name__ == '__main__':
    main()
