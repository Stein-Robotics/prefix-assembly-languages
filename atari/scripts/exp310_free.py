"""exp310: Freeway's program with three other fields for the car ahead, played by plain Python. CPU only, no model. A labelled harness check: every row of the page is taken as written right. exp309_free.py's games, eyes and rows are used as they are.
Args: <run> play <file> <first> <count> <arm+arm+...>     results/exp310/<file>.json; the same command goes on (RESUME / DONE)
      write                                               on the Mac: the forms as files, writeup/one-machine/programs/freeway-<form>.pal
Arms: up      UP all the time
      <form>[-guard]:<eyes>     form = field (freeway-field.pal as it is), tall, lane, lanecut; guard = exp309's three rows: an answer within 5 pixels of my own column is no car beside me
Eyes: exact, errors, errors-hen, errors-ahead, errors-beside as in exp309_free.py. For the new forms the look ahead draws from results/exp310/edge.json (e310edge) by the case the field makes: cars in it, the chicken in it, rows inside, the next car's rows outside
Counted in play: decisions in which the row c the program holds is not the one the chicken's true row asks for, and climbs in which that lasts two decisions or more; how often the chicken stands inside the field ahead."""
import json, random, sys, time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path
sys.path.insert(0, 'scripts')
ARGS, clock = sys.argv[1:], time.time()
OUT, HERE = Path('results/exp310'), Path('writeup/one-machine/programs')
FORMS = ('tall', 'lane', 'lanecut')

# page hen: the two digits of c, the row of the lane ahead, then its field
HOLD = """# c, the row of the lane ahead, two digits kept from decision to decision. Freeway's own two numbers: the lowest lane is at row 67, lanes are 6 rows apart, the highest is held at 13
jnot kt BOTTOM
jnot ht KEEP
add a ht -6
jpos a BOTTOM
# hy - c, tens first
flip m kt
add a ht m
times a a 10
flip m ku
add m hu m
add a a m
# under 2: the next lane up; over 7: one lane down
add j a -1
jpos j DOWN
add ku ku -6
add j ku 1
jpos j KEEP
add ku ku 10
add kt kt -1
jpos kt KEEP
set kt 1
set ku 3
jpos 1 KEEP
DOWN: add j a -7
jnot j KEEP
# 6 more on the last digit without passing 10 (the book has no 15): from 4 on, one ten more and 4 less
add j ku -3
jpos j CARRY
add ku ku 6
jpos 1 KEEP
CARRY: add ku ku -4
add kt kt 1
jpos 1 KEEP
BOTTOM: set kt 6
set ku 7
# the field: rows c-3 to c+3
KEEP: set tt kt
add tu ku -3
add j tu 1
jpos j TOP
add tu tu 10
add tt tt -1
TOP: set bt kt
add bu ku 3
add j bu -9
jnot j FIELD
add bu bu -10
add bt bt 1
"""
CUT = """# but never below hy-2, so that the chicken itself is outside
FIELD: flip m bt
add a ht m
times a a 10
flip m bu
add m hu m
add a a m
add a a -1
jpos a SAVE
set bt ht
add bu hu -2
add j bu 1
jpos j SAVE
add bu bu 10
add bt bt -1
SAVE: """
SAVES = """save ht wt
save hu wu
save kt kt
save ku ku
save tt tt
save tu tu
save bt bt
save bu bu
end
"""
HEAD = dict(tall='# exp310 `tall`: freeway-field.pal, the field ahead two rows higher (hy-9 to hy-2).',
            lane='# exp310 `lane`: freeway-field.pal, the field ahead laid on the lane ahead (rows c-3 to c+3); c is kept in two saved digits.',
            lanecut='# exp310 `lanecut`: freeway-field.pal, the field ahead laid on the lane ahead (rows c-3 to c+3, never below hy-2); c is kept in two saved digits.')
GUARD = (('jpos j S2\nset dx2 99', 'jpos j S2\nN2: set dx2 99'), ('times dx2 a 2\n', 'times dx2 a 2\n# an answer within 5 pixels of my own column is outside the field: no car\nsize m dx2\nadd m m -5\njnot m N2\n'), ('E2: set dy2 0\nsave dx2 dx2\nsave dy2 dy2\n', 'E2: save dx2 dx2\n'))


def text(form, guard=False):
    s = (HERE / 'freeway-field.pal').read_text()

    def swap(a, b):
        nonlocal s
        assert s.count(a) == 1, a
        s = s.replace(a, b)
    if form == 'tall':
        swap('# the car ahead: rows hy-7 to hy-2', '# the car ahead: rows hy-9 to hy-2')
        swap('add p1u wu -7\n', 'add p1u wu -9\n')
    elif form in ('lane', 'lanecut'):
        swap('page hen\nopens wt wu\n', 'page hen\nopens wt wu kt ku\n')
        swap('save ht wt\nsave hu wu\nend\n', HOLD + (CUT if form == 'lanecut' else 'FIELD: ') + SAVES)
        swap('opens wt wu was1 was2\n', 'opens wt wu tt tu bt bu was1 was2\n')
        a, b = s.index('# the car ahead: rows hy-7'), s.index('Q2: look small rows p1t')
        s = s[:a] + '# the car ahead: the field from page `hen`, all columns\n' + s[b:]
        swap('Q2: look small rows p1t p1u q1t q1u cols 0 0 7 9', 'look small rows tt tu bt bu cols 0 0 7 9')
    if guard:
        for a, b in GUARD:
            swap(a, b)
    return (HEAD[form] + '\n' if form in HEAD else '') + s


def pages(form, guard):
    class One:
        read_text = staticmethod(lambda: text(form, guard))
    F.PAL = One
    return F.program()


def fill(form, rec):
    """the answers for a case; a case with fewer than 20 borrows the nearest one with 20: cars in the field first, then the chicken, then rows inside, then the next car"""
    have = {k[1:]: v for k, v in rec.items() if k[0] == form and len(v) >= 20}
    far = lambda k, c: (abs(k[0] - c[0]) * 100 + abs(k[1] - c[1]) * 30 + abs(k[2] - c[2]) * 5 + abs(k[3] - c[3]))
    return {k: (have[k], k) if k in have else (lambda n: (have[n], n))(min(have, key=lambda c: (far(k, c), c))) for k in ((n, h, d, o) for n in (1, 2) for h in (0, 1) for d in range(4) for o in range(-4, 0))}


def setup():
    global F, D
    argv, sys.argv = sys.argv, ['x', 'x']
    import exp309_free as F
    import exp310_edge as D
    sys.argv = argv
    global NEW
    NEW = {}
    if (OUT / 'edge.json').exists():
        rec = {tuple(json.loads(k)): v for k, v in json.loads((OUT / 'edge.json').read_text())['draws'].items()}
        NEW = {f: fill(f, rec) for f in FORMS}

    class Errors(F.Errors):
        form = None

        def __call__(self, words, t, b, l, r):
            if self.form not in FORMS or 'yellow' in words or (l, r) != (0, 79) or self.only not in (None, 'ahead'):
                return super().__call__(words, t, b, l, r)
            hen, cars = next((z for z in self.things if z[1] == 'chicken'), None), [z for z in self.things if z[1] == 'car']
            key, it, two = D.cell((t, b), [z[3] for z in cars], hen[3] if hen else -9)
            name = 'ahead ' + ' '.join(map(str, key))
            if it is None:                                          # no car in the field (c one lane off, or a field turned over): the rates of the empty field beside
                rec = F.REC['beside', 'no car']
            else:
                rec, used = NEW[self.form][key]
                name += '' if used == key else ' from ' + ' '.join(map(str, used))
            self.n[name] += 1
            what, x, y = self.draw.choice(rec)
            clip = lambda x, y: (min(79, max(0, x)), min(79, max(0, y)))
            if what in ('on', 'upper') and it is not None:
                c = cars[it if what == 'on' or two is None else two]
                return clip(c[2] + x, c[3] + y)
            if what == 'none' or what == 'hen' and not hen:
                return None
            if what == 'hen':
                return clip(hen[2] + x, hen[3] + y)
            others = [c for i, c in enumerate(cars) if i not in (it, two)]
            if what == 'car' and others:
                return min(others, key=lambda c: max(0, t - c[3], c[3] - b))[2:4]
            return clip(self.draw.randint(l, r), self.draw.randint(min(t, b), max(t, b)))
    F.Errors = Errors


def play(job):
    arm, seed = job
    random.seed(seed)
    began, e = time.time(), F.start('freeway', seed)
    r = dict(arm=arm, seed=seed, score=0, frames=0, done=False, turns=0, rows=0, lost=0, press=Counter(), off=0, held=0, climbs=0, climbs_off=0, hen_in=0, asked=0, page_rows={})
    prog, _, how = arm.partition(':')
    form, _, guard = prog.partition('-')
    ps = pages(form, bool(guard)) if prog != 'up' else None
    eyes = dict(exact=F.Exact, errors=F.Errors).get(how.partition('-')[0], F.Exact)(seed)
    eyes.only, eyes.form = how.partition('-')[2] or None, form
    cells, age, turn, run_off, bad = {}, {}, 0, 0, False
    look = eyes.__call__

    def ask(words, t, b, l, r_):
        if 'yellow' not in words and (l, r_) == (0, 79):
            hen = next((z for z in eyes.things if z[1] == 'chicken'), None)
            r['asked'] += 1
            r['hen_in'] += bool(hen) and t <= hen[3] <= b
        return look(words, t, b, l, r_)
    while not r['done']:
        button = 'UP'
        if ps:
            eyes.frame(e.getScreenRGB().copy())
            for p in ps:
                turn += 1
                cell, saved, n = F.run(p, {c: v for c, v in cells.items() if turn - age[c] <= 3}, ask)
                r['rows'] += n
                r['page_rows'][p['name']] = max(n, r['page_rows'].get(p['name'], 0))
                for c, v in saved.items():
                    cells[c], age[c] = v, turn
                r['lost'] += p['name'] == 'hen' and saved['wt'] is None
                if p['name'] == 'hen' and 'kt' in saved:
                    hen = next((z for z in eyes.things if z[1] == 'chicken'), None)
                    if hen:
                        wrong = 14 <= hen[3] and saved['kt'] * 10 + saved['ku'] != D.lane_of(hen[3])
                        r['held'] += 1
                        r['off'] += wrong
                        run_off = run_off + 1 if wrong else 0
                        bad = bad or run_off >= 2
            button = 'UP' if cell['slot'] == 4 else 'WAIT'
        r['press'][button] += 1
        r['turns'] += 1
        for _ in range(4):
            got = e.act(F.PRESS[button])
            r['score'] += got
            r['frames'] += 1
            if got:
                r['climbs'] += 1
                r['climbs_off'] += bad
                bad = False
            if e.game_over():
                r['done'] = True
                break
    r['eyes'], r['seconds'] = dict(eyes.n), round(time.time() - began, 1)
    return r


def mean(x):
    m = sum(x) / len(x)
    return round(m, 2), round((sum((v - m) ** 2 for v in x) / max(1, len(x) - 1) / len(x)) ** .5, 2)


def report(runs, arms):
    up = {r['seed']: r['score'] for r in runs if r['arm'] == 'up'}
    for a in arms:
        z = [r for r in runs if r['arm'] == a]
        s = lambda k: sum(r[k] for r in z)
        print('FREEWAY', f'{a:28s}', len(z), 'crossings', *mean([r['score'] for r in z]), 'less UP', *mean([r['score'] - up[r['seed']] for r in z]), 'least, most', min(r['score'] for r in z), max(r['score'] for r in z),
              '| rows a decision', round(s('rows') / s('turns'), 1), 'most rows a page', {k: max(r['page_rows'][k] for r in z) for k in z[0]['page_rows']}, 'UP %', round(100 * sum(r['press'].get('UP', 0) for r in z) / s('turns')),
              '| chicken in the field ahead %', round(100 * s('hen_in') / max(1, s('asked')), 1), '| c off %', round(100 * s('off') / max(1, s('held')), 1), 'climbs with c off twice running', s('climbs_off'), 'of', s('climbs'))


if __name__ == '__main__':
    if ARGS == ['write']:
        for f in FORMS:
            (HERE / f'freeway-{f}.pal').write_text(text(f))
        (HERE / 'freeway-lanecut-guard.pal').write_text(text('lanecut', True))
        sys.exit()
    setup()
    name, _, file, first, count, arms = ARGS
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f'{file}.json'
    runs = json.loads(path.read_text()) if path.exists() else []
    arms, have = arms.split('+'), {(r['arm'], r['seed']) for r in runs}
    todo, slow = [(a, s) for s in range(int(first), int(first) + int(count)) for a in arms if (a, s) not in have], 0
    with Pool(3) as pool:
        while todo and time.time() - clock + 1.6 * slow < 480:
            for r in pool.map(play, todo[:3], chunksize=1):
                runs.append(r)
                slow = max(slow, r['seconds'])
            todo = todo[3:]
            path.write_text(json.dumps(runs, default=int))
    if not todo:
        report(runs, arms)
    print('played', len(runs), 'slowest', slow, 'seconds', round(time.time() - clock))
    print('RESUME' if todo else 'DONE')
