"""What the Python game and executor do, as lines for Replay.lean (the format is described there). Needs numpy. No model.
The code in ../scripts is imported read-only and runs unchanged: the games are those of `game` in scripts/crossing_check.py; a subclass only writes down each frame
and, where said, answers `_hit` itself (a car touches the walker at random frames) or sets `release`.
Args: [few]"""
import random, sys
from pathlib import Path
sys.dont_write_bytecode = True
root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root / 'scripts'))
import crossing_check as K, crossing_env as V
T = K.T
FEW = len(sys.argv) > 1
FILES = dict(crossingE='crossing.pal', crossingPermit='crossing-permit.pal', **{f'design{d.upper()}': f'designs/{d}.pal' for d in 'abcde'})
PAGES = {n: T.parse((root / 'programs' / f).read_text())[0] for n, f in FILES.items()}
NAMES = {n: i for i, n in enumerate(('small', 'tiny', 'blue', 'yellow'))}
val = lambda v: '-' if v is None else str(int(v))
cells_of = lambda d: ','.join(f'{k}={val(v)}' for k, v in d.items()) or '.'
Real, real_run = V.Crossing, T.run
count = {}


def tally(k, n=1): count[k] = count.get(k, 0) + n


class Written(Real):
    """the real game, writing down each frame. chance: None = real cars, else a car touches the walker with this chance at every frame"""
    chance, let_go = None, None

    def __init__(self, seed, **k):
        super().__init__(seed, release=self.let_go, **k)
        self.dice, self.start, self.buf = random.Random(seed + 77), self.t0, []

    def _hit(self):
        self.touched = super()._hit() if self.chance is None else self.dice.random() < self.chance
        return self.touched

    def act(self, a):
        if self.game_over(): return super().act(a)
        self.touched, wx, ph, asleep = None, self.wx, self.phase(), self.parked
        super().act(a)
        hit = self.touched if self.touched is not None else self.dice.random() < .5        # not asked while he is pushed: any answer must do
        tally('hits', bool(self.touched)); tally('frames pushed', self.push > 0); tally('frames parked', self.parked); tally('frames ' + ph)
        self.buf.append(f'F {int(hit)} {wx} {a} {ph} | {self.y} {self.push} {int(self.parked)} {self.park_at} {self.crossings} {self.fines}')


def close(e, name, prog):
    print('N', name, prog, e.release or 0, e.start, e.cap)
    print('\n'.join(e.buf))
    ent = [v for v in e.events if v[1] == 'enter']
    for v in ent: tally(f'steps off on {"green" if v[2] == "walk" else "red"}' + (' fined' if v[2] != 'walk' and v[3] else ''))
    tally('crossings', e.crossings)
    print('E', ','.join(f'{f}:{ph}:{int(seen)}' for f, _, ph, seen in ent) or '.')


def played(prog, seed, chance=None, let_go=None, frames=984):
    """a game of crossing_check.game; `run` is wrapped only to write down the saved cells"""
    Written.chance, Written.let_go, made = chance, let_go, []

    class Kept(Written):
        def __init__(self, *a, **k): super().__init__(*a, **k); made.append(self)

    def noted(page, cells, eyes):
        z = real_run(page, cells, eyes)
        see = [eyes([w], (0, 79, 0, 79)) for w in ('small', 'blue', 'yellow')]                  # the true readings, asked for or not
        made[-1].buf.append(' '.join(['D', cells_of(z[1]), *(f'{a}:{b}' for a, b in see)]))
        return z
    V.Crossing, T.run = Kept, noted
    try: K.game(PAGES[prog], seed, frames=frames)
    finally: V.Crossing, T.run = Real, real_run
    close(made[-1], f'{prog}-{seed}-{chance}-{let_go}-{frames}', prog)
    tally(f'games of {prog}, cars {"real" if chance is None else "at random"}, release {let_go}')


def pressed(seed, chance, let_go, frames=984):
    """random buttons, held for a random number of frames"""
    Written.chance, Written.let_go = chance, let_go
    e, r = Written(seed, sticky=0, frames=frames), random.Random(seed + 5)
    while not e.game_over():
        b, n = r.choice((V.UP, V.UP, V.UP, V.NOOP, V.DOWN)), r.choice((1, 2, 4, 15, 70, 90))
        for _ in range(n): e.act(b)
    close(e, f'buttons-{seed}-{chance}-{let_go}', 'buttons')
    tally(f'games of random buttons, cars {"real" if chance is None else "at random"}, release {let_go}')


def numbers():
    for x in range(-2500, 2501): print('G', x, T.g(x))


def pages():
    """each program from every saved-cell state exact play can leave and from random ones, on many readings, right and wrong"""
    r = random.Random(1)
    book = [None, *sorted({s * m for m in T.MAGS for s in (1, -1)})]
    lamps = [None, *((35, k) for k in range(80))]
    wardens = [None, (0, 67), (37, 67), (59, 67), (60, 67), (66, 67), (79, 3)]
    walkers = [None, (23, 62), (23, 60), (23, 59), (23, 58), (23, 10), (23, 9), (23, 0), (3, 79)]
    pair = lambda z: '-' if z is None else f'{z[0]}:{z[1]}'
    for name, page in PAGES.items():
        eyes = lambda l, w, k: (lambda words, box: w if 'blue' in words else k if 'yellow' in words else l)
        todo, seen = [{}], [{}]
        while todo:
            c = todo.pop()
            for l in ((35, 8), (35, 12)):
                for w in ((37, 67), (66, 67)):
                    for k in ((23, 62), (23, 40)):
                        s = real_run(page, c, eyes(l, w, k))[1]
                        if s not in seen: seen.append(s); todo.append(s)
        tally(f'saved-cell states of {name}', len(seen))
        cases = [(c, l, w, k) for c in seen for l in lamps for w in wardens for k in (walkers if name == 'designC' else walkers[1:2])]
        if page['opens']: cases += [({o: r.choice(book) for o in page['opens']}, r.choice(lamps + [(35, 8), (35, 12), (35, 13)] * 30), r.choice(wardens), r.choice(walkers)) for _ in range(5000)]
        for c, l, w, k in (r.sample(cases, 300) if FEW else cases):
            cell, saved, asked, path = real_run(page, c, eyes(l, w, k))
            box = ','.join(words.replace(' ', '_') + ':' + ':'.join(map(val, b)) for words, b in asked) or '.'
            print('X', name, cells_of(c), pair(l), pair(w), pair(k), '|', val(cell['slot']), cells_of(saved), ','.join(map(str, path)), box)


numbers()
pages()
starts = [*range(41000, 41012), *range(200)]
if FEW: starts = starts[:15]
for s in starts: played('crossingE', s)                                                    # the 212 starts of the Python proof's own test
some = starts[:5] if FEW else range(1000, 1060)
for s in some:
    for prog in PAGES:
        played(prog, s, chance=random.Random(s).choice((.003, .02, .1)))                  # exact play, a car touches him at random frames
    played('crossingPermit', s)
    played('crossingE', s, let_go=4)
    played('crossingE', s, frames=random.Random(s).randrange(1, 984))                      # a game that ends anywhere, also inside a decision
    pressed(s, None, None)
    for chance in (.003, .03): pressed(s, chance, None); pressed(s, chance, random.Random(s).choice((1, 4, 9)))
print('PYTHON', *(f'{k}: {v};' for k, v in count.items()), file=sys.stderr)
