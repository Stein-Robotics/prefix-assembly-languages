"""The proof that Crossing's PAL program never steps off the kerb on red, for every game: the finite checks behind the paper's section 4. No model, no random numbers, standard library, seconds.
Args: [file.pal] [game=real|clear8|release4]    every lemma for one program (default programs/crossing.pal); exit code 1 if any check fails. game= alters the game, to show that the checks can fail
      designs                                    the same for designs A, B, C, D and E
      teeth                                      the cases that must fail, each with a real game that shows why; exit code 1 if one of them does not fail as said
      recover                                    theorem 2, how an error dies out: designs E, A, B and D and two changed copies; `recover <file.pal>` one program, exit code 1 if a state never comes back
      agree [file.pal]                           a TEST, not a step of the proof: the product's path equals the unmodified game's on 212 games
How: the game's own code (`Crossing.act`, `phase`, `__init__`, `_cars`, `_hit`) and the language's own `run` are executed, not retold. A quantity the proof knows nothing about is an `Any`, a car's place an interval `Iv`;
whenever the code asks a question about one that has more than one answer, `every` runs the code again for each answer. So one check covers every seed, warden, count and car place."""
import hashlib, math, sys, types
from collections import Counter
from pathlib import Path
from itertools import product as product_of
from types import SimpleNamespace as NS
from places import ROOT
try:
    import numpy
except ImportError:                                                # the game uses numpy only to draw its picture, which no check here asks for
    sys.modules['numpy'] = types.ModuleType('numpy')
import crossing_env as G
import exp310_page as T
import crossing_check as K
HERE, OK = ROOT / 'programs', [True]
STEP = 4
PLACES = range(G.YGOAL + 2, G.Y0 + 1, 2)                           # the walker's: lemma 3b shows that he stays on them


def say(name, good, *more):
    assert type(good) is bool                                      # a check is a yes or a no, never a number that happens to stand there
    OK[0] &= good
    print('PASS' if good else 'FAIL', name, *more, flush=True)
    return good


# ---------- running code for every answer ----------
SCRIPT, AT = [], [0]


def pick(n):
    """one of n answers; `every` sees to it that each is taken"""
    if AT[0] == len(SCRIPT): SCRIPT.append([0, n])
    k, m = SCRIPT[AT[0]]
    assert m == n, 'the code did not repeat itself'
    AT[0] += 1
    return k


def every(f):
    """the results of f() for every sequence of answers"""
    SCRIPT.clear()
    while True:
        AT[0] = 0
        out = f()
        assert AT[0] == len(SCRIPT)
        yield out
        while SCRIPT and SCRIPT[-1][0] == SCRIPT[-1][1] - 1: SCRIPT.pop()
        if not SCRIPT: return
        SCRIPT[-1][0] += 1


class Any:
    """a number of which nothing is known: arithmetic gives another, a question has both answers. Anything else (int(), an index) is an error"""
    __hash__ = None
    def _new(self, *_): return Any()
    def _ask(self, *_): return pick(2) == 1
    __add__ = __radd__ = __sub__ = __rsub__ = __mul__ = __rmul__ = _new
    __lt__ = __le__ = __gt__ = __ge__ = __eq__ = __ne__ = _ask
    def __bool__(self): return pick(2) == 1


class Frame:
    """the frame count inside one `act`: it may be advanced, compared with the cap and written in an event; any other use is an error"""
    def __init__(self, n=0): self.n = n
    def __add__(self, k): assert k == 1; return Frame(self.n + 1)
    def __ge__(self, cap): assert isinstance(cap, Any); return pick(2) == 1


class Count:
    """the frame count inside `phase`: only its sum with t0 is known, and that only by its remainder in the cycle"""
    def __init__(self, c, summed=False): self.c, self.summed = c, summed
    def __add__(self, t0): assert t0 == 'T0' and not self.summed; return Count(self.c, True)
    def __mod__(self, n): assert self.summed and n == G.CYCLE; return self.c


up_, down_ = lambda x: math.nextafter(x, math.inf), lambda x: math.nextafter(x, -math.inf)


class Iv:
    """a float known to lie in [lo, hi]. Adding a constant rounds to nearest, which keeps order, so the ends' own results bound every result exactly. An answer narrows the interval"""
    def __init__(self, lo, hi): assert lo <= hi; self.lo, self.hi = lo, hi
    def __repr__(self): return f'[{self.lo:g}, {self.hi:g}]'
    def __add__(self, b): return Iv(self.lo + b.lo, self.hi + b.hi) if isinstance(b, Iv) else Iv(self.lo + b, self.hi + b)
    __radd__ = __add__
    def __sub__(self, b): assert not isinstance(b, Iv); return Iv(self.lo - b, self.hi - b)
    def __neg__(self): return Iv(-self.hi, -self.lo)
    def __mod__(self, n): assert self.lo >= 0; return Iv(0., down_(float(n)))       # of a float >= 0 the remainder is exact and below n
    def _below(self, b, strict):
        """is self < b (or <= b)? narrow both by the answer"""
        lo, hi = (b.lo, b.hi) if isinstance(b, Iv) else (b, b)
        can = self.lo < hi if strict else self.lo <= hi
        cannot = self.hi >= lo if strict else self.hi > lo
        yes = pick(2) == 1 if can and cannot else can
        if yes:
            self.hi = min(self.hi, down_(hi) if strict else hi)
            if isinstance(b, Iv): b.lo = max(b.lo, up_(self.lo) if strict else self.lo)
        else:
            self.lo = max(self.lo, lo if strict else up_(lo))
            if isinstance(b, Iv): b.hi = min(b.hi, self.hi if strict else down_(self.hi))
        return yes
    def __lt__(self, b): return self._below(b, True)
    def __le__(self, b): return self._below(b, False)
    def __ge__(self, b): return not self._below(b, True)
    def __gt__(self, b): return not self._below(b, False)


# ---------- lemma 1: the program ----------
def program(page):
    """every reading, right or wrong, from every value of the saved cells a game can reach -> the claim about runs of UP"""
    opens, looks = page['opens'], [i for i, (op, _) in enumerate(page['rows']) if op == 'look']
    kind = {i: 'warden' if 'blue' in page['rows'][i][1] else 'walker' if 'yellow' in page['rows'][i][1] else 'lamp' for i in looks}
    first = ((None,) * len(opens), False)
    seen, todo, runs, bad, asked, by = {first}, [first], 0, [], set(), {}
    while todo:
        cells, before = todo.pop()
        for given, slot, saved, _ in K.ways(page, dict(zip(opens, cells))):
            runs += 1
            asked |= {kind[i] for i in given}
            up = slot == K.UPSLOT
            lamps = [K.green(r) for i, r in given.items() if kind[i] == 'lamp']
            green, off = bool(lamps) and all(lamps), any(K.off(r) for i, r in given.items() if kind[i] == 'walker')
            if up and not before and not green and not off: bad.append((cells, {kind[i]: r for i, r in given.items()}))
            by.setdefault((cells, green, off), set()).add((up, saved))
            if (saved, up) not in seen: seen.add((saved, up)); todo.append((saved, up))
    states = {c for c, _ in seen}
    print(f'  saved cells: {len(states)} values reached, closed; {runs} runs of the page; looks asked: {sorted(asked)}')
    say('1a a run of UP begins only in a decision that reads the lamp green' + (', or the walker off the kerb' if 'walker' in asked else ''), not bad, f'{len(bad)} runs break it, e.g. saved cells {bad[0][0]}, readings {bad[0][1]}' if bad else '')
    say('1b the button and the saved cells follow from the saved cells and "lamp green"' + (' and "walker off the kerb"' if 'walker' in asked else '') + ' alone; the warden is never looked at', all(len(z) == 1 for z in by.values()) and 'warden' not in asked, f'{len(by)} cases')
    return by


def readings(walker):
    """what a true reading is: `true_eyes` of crossing_check.py"""
    see = lambda word, ph, y: (lambda r: {3: r[1] // 10, 4: r[1] % 10})(K.true_eyes(NS(phase=lambda: ph, y=y))([word], (0, 79, 0, 79)))
    say('1c a true reading of the lamp is on the green side exactly when the lamp is green', all(K.green(see('small', ph, G.Y0)) == (ph == 'walk') for ph, _ in G.PHASES), f'{len(G.PHASES)} phases')
    if walker:
        off = [y for y in PLACES if K.off(see('yellow', 'go', y))]
        say('1d a true reading of the walker is off the kerb only when he is off it', G.Y0 not in off, f'{len(PLACES)} places; read as off it from y = {max(off)} up the picture, so the first {(G.Y0 - max(off)) // 2 - 1} places off the kerb still read as the kerb')


def table(by):
    """the transitions of lemma 1b, for the write-up"""
    for (cells, green, off), z in sorted(by.items(), key=str):
        for up, saved in z: print('   ', cells, 'lamp green' if green else 'not green ', *(['walker off'] if off else []), '->', 'UP  ' if up else 'WAIT', saved)


# ---------- lemma 2: the signal and the start ----------
class Draws:
    """random.Random for any seed: the starting point takes each value it can, a uniform draw is its whole interval, the rest is unknown"""
    def __init__(self, seed): assert isinstance(seed, Any)
    def randrange(self, a, b=None): return Any() if b else pick(a)
    def choice(self, z): return ('one of', z)
    def random(self): return Any()
    def uniform(self, a, b): return Iv(a + (b - a) * 0., a + (b - a) * (1 - 2 ** -53))      # Python: a + (b - a) * random(), and random() is a multiple of 2^-53 below 1


KNOWN = set('release park_at sticky cap rs rw t0 speed cars wx wgoal wleft frame y push last flash parked crossings fines hits events'.split())


def starts(release):
    keep, G.random = G.random, NS(Random=Draws)
    try: games = list(every(lambda: G.Crossing(Any(), sticky=0, frames=Any(), release=release)))
    finally: G.random = keep
    t0 = sorted({e.t0 for e in games})
    say('2a every start the constructor can give, for any seed', all(set(vars(e)) == KNOWN and (e.frame, e.y, e.push, e.parked, e.sticky, e.events) == (0, G.Y0, 0, False, 0, []) for e in games) and all(t % STEP == 0 for t in t0),
        f'{len(t0)} starting points t0 = {t0[0]}, {t0[1]} .. {t0[-1]}, all multiples of {STEP}; walker at the kerb, not parked')
    speeds, = {s for e in games for s in e.speed}
    top = down_(float(G.RING))
    say(f'2b every car starts at 0 or above and below {G.RING}', all(0 <= t.lo and t.hi <= top for e in games for c in e.cars for t in c), f'speeds {speeds[1]}; {len(games[0].cars)} lanes of {len(games[0].cars[0])} cars')
    return t0, speeds[1]


def signal():
    phase = [G.Crossing.phase(NS(frame=Count(c), t0='T0')) for c in range(G.CYCLE)]
    whole = all(len(set(phase[c:c + STEP])) == 1 for c in range(0, G.CYCLE, STEP))
    say(f'2c the lamp follows from (frame + t0) mod {G.CYCLE} alone and is the same for all {STEP} frames of a decision', whole, f'{G.CYCLE} cases: ' + ', '.join(f'{n} from {phase.index(n)}' for n, _ in G.PHASES))
    return phase


# ---------- lemma 3: the walker ----------
class Loose(G.Crossing):
    """the game for one `act`, everything but the walker, the lamp and the button unknown. The cars may hit the walker at any frame at all (`hits`) or never"""
    def __init__(self, ph, y, push, parked, release, hits):
        self.__dict__.update(sticky=0, release=release, cap=Any(), rs=None, rw=NS(randrange=lambda a, b: Any()), t0=None, frame=Frame(), park_at=Any(), last=Any(), flash=Any(), crossings=Any(), hits=Any(),
                             wx=Any(), wgoal=Any(), wleft=Any(), y=y, push=push, parked=parked, events=[], fines=Any(), ph=ph, may=hits, calls=[])
    def phase(self): assert self.frame.n == 0; return self.ph      # asked before the frame count moves on
    def _cars(self, held): self.calls.append(('cars', held))
    def _hit(self): self.calls.append(('hit', self.y)); return self.may and pick(2) == 1


MEMO = {}


def act(ph, y, push, parked, a, release, hits):
    """every outcome of one frame -> {(y, push, parked, steps off?, fined?, hit test at y or None, cars held, arrives?, hit?)}; a game that is over changes nothing and is left out"""
    key = ph, y, push, parked, a, release, hits
    if key not in MEMO:
        def one():
            e = Loose(ph, y, push, parked, release, hits)
            fines = e.fines
            e.act(a)
            if e.frame.n == 0:
                assert (e.y, e.push, e.parked, e.events, e.calls) == (y, push, parked, [], []) and e.fines is fines
                return None
            assert e.frame.n == 1 and [c for c, _ in e.calls] in (['cars'], ['cars', 'hit']) and type(e.y) is type(e.push) is int and type(e.parked) is bool
            enter = [v for v in e.events if v[1] == 'enter']
            assert all(v[2] == ph for v in enter) and len(enter) < 2
            return e.y, e.push, e.parked, bool(enter), e.fines is not fines, dict(e.calls).get('hit'), dict(e.calls)['cars'], any(v[1] == 'arrive' for v in e.events), any(v[1] == 'hit' for v in e.events)
        MEMO[key] = set(every(one)) - {None}
    return MEMO[key]


def walker(release):
    ys, n, wrong = PLACES, 0, {k: [] for k in 'abcde'}
    for ph, _ in G.PHASES:
        for y in ys:
            for push in range(13):
                for parked in (False, True):
                    for a in (G.NOOP, G.UP, G.DOWN):
                        for y2, push2, parked2, enter, fined, _, held, *_ in act(ph, y, push, parked, a, release, True):
                            n += 1
                            case = dict(phase=ph, y=y, push=push, parked=parked, button=a, after=(y2, push2, parked2))
                            if enter != (y == G.Y0 and not push and not parked and a == G.UP): wrong['a'].append(case)
                            if y2 not in ys or push2 not in range(13): wrong['b'].append(case)
                            if a == G.UP and y2 == G.Y0 and not push2 and not parked2: wrong['c'].append(case)
                            if fined and not (enter and ph != 'walk'): wrong['d'].append(case)
                            if held != (ph != 'go'): wrong['e'].append(case)
    eg = lambda k: f'broken {len(wrong[k])} times, e.g. {wrong[k][0]}' if wrong[k] else ''
    say('3a a step off the kerb is recorded exactly when: at the kerb, not being pushed, not parked, UP', not wrong['a'], f'{n} outcomes of {len(G.PHASES) * len(ys) * 13 * 2 * 3} cases (lamp, place, push, parked, button), a hit or not in each', eg('a'))
    say(f'3b the walker stays on {len(ys)} places, y = {ys[0]}, {ys[1]} .. {ys[-1]}, and a push lasts at most 12 frames', not wrong['b'], eg('b'))
    say('3c after a frame of UP the walker is never at the kerb free to step off (it is on the road, being pushed, or parked)', not wrong['c'], eg('c'))
    say('3d a fine comes only with a step off the kerb on red', not wrong['d'], eg('d'))
    say('3e the cars are held exactly when the phase is not `go`', not wrong['e'], eg('e'))
    asked = []
    for b in ('UP', 'WAIT'):
        got = []
        e = NS(y=G.Y0, push=0, events=[], phase=lambda: 'go', watched=lambda: True, act=got.append)
        was = dict(vars(e))
        G.decide(e, b)
        asked.append(got == [G.CODE[b]] * STEP and vars(e) == was)
    say(f'3f a decision is its button held for {STEP} frames and nothing else', all(asked))


# ---------- the product ----------
def answer(page, cells, ph, y, memo):
    """the page with TRUE readings (crossing_check.true_eyes) -> {(button, saved cells)}; the warden, if asked, may stand anywhere on his walk"""
    key = cells, ph, y
    if key not in memo:
        def one():
            e = NS(phase=lambda: ph, y=y)
            eyes = K.true_eyes(e)
            def see(words, box):
                if 'blue' in words: e.wx = G.XPOST + pick(G.XHUT - G.XPOST + 1)
                return eyes(words, box)
            cell, saved, _, _ = T.run(page, dict(zip(page['opens'], cells)), see)
            return 'UP' if cell['slot'] == K.UPSLOT else 'WAIT', tuple(saved.get(c) for c in page['opens'])
        memo[key] = set(every(one))
    return memo[key]


def product(page, t0, phase, release, hits):
    """every state a game can be in at the start of a decision, (place in the cycle, y, push, parked, saved cells), from every start, for ever -> states, steps off the kerb by lamp, the first bad one, every hit test (place in the cycle, y)"""
    memo, back, steps, bad, tests, most = {}, {(t, G.Y0, 0, False, (None,) * len(page['opens'])): None for t in t0}, Counter(), None, set(), 0
    todo = list(back)
    for s in todo:                                                 # grows while it is read: breadth first
        c, y, push, parked, cells = s
        for button, saved in answer(page, cells, phase[c], y, memo):
            now = {(y, push, parked)}
            for k in range(STEP):
                f, new = (c + k) % G.CYCLE, set()
                for w in now:
                    for y2, push2, parked2, enter, fined, test, *_ in act(phase[f], *w, G.CODE[button], release, hits):
                        new.add((y2, push2, parked2))
                        if test is not None: tests.add((f, y2, test))
                        if enter: steps[phase[f]] += 1
                        if (enter and phase[f] != 'walk' or fined) and not bad: bad = s, f, button
                now = new
            most = max(most, len(now))
            for w in now:
                z = (c + STEP) % G.CYCLE, *w, saved
                if z not in back: back[z] = s; todo.append(z)
    if bad:
        n, s = 0, bad[0]
        while back[s]: s, n = back[s], n + 1
        bad = f'start t0={s[0]}, decision {n}, frame {STEP * n + (bad[1] - bad[0][0]) % G.CYCLE}, place {bad[1]} of the cycle ({phase[bad[1]]}), button {bad[2]}, state (cycle, y, push, parked, saved cells) {bad[0]}'
    return NS(states=set(back), steps=steps, bad=bad, tests=tests, most=most)


# ---------- lemma 5: the cars ----------
def lane(i, v, pair, held):
    """the real `_cars` on lane i with its two cars somewhere in these intervals -> every pair of intervals it can give"""
    def one():
        cars = [[Iv(*z) for z in pair] if j == i else [] for j in range(G.LANES)]
        e = NS(cars=cars, speed=[v] * G.LANES)
        G.Crossing._cars(e, held)
        assert set(vars(e)) == {'cars', 'speed'}
        return tuple((t.lo, t.hi) if isinstance(t, Iv) else (t, t) for t in cars[i])     # a car stopped at the line stands on a whole number
    return set(every(one))


ANY = -math.inf, down_(float(G.RING))


def touching(ys):
    """(lane, y) -> the whole-number places of a car in that lane that touch a walker at y, by the real `_hit`. It uses a car's place only through int(round(t)), and by less and more only: a car below 0 or from 200 on is off the picture"""
    e = lambda i, y, r: NS(cars=[[float(r)] if j == i else [] for j in range(G.LANES)], y=y, car_x=lambda i, t: G.Crossing.car_x(None, i, t), car_y=lambda i: G.Crossing.car_y(None, i))
    touch = {(i, y): [r for r in range(-300, 301) if G.Crossing._hit(e(i, y, r))] for i in range(G.LANES) for y in ys}
    assert all(not r or 0 < r[0] and r[-1] < G.RING and r == list(range(r[0], r[-1] + 1)) for r in touch.values())
    return touch


RUNS = [0]


def where(phase, t0, i, v):
    """lane i at speed v: place in the cycle -> the intervals of whole-number places its cars can be in after that frame. A game begins only at a place in t0"""
    line, after, c, rounds, now = G.LINE[i >= G.LANES // 2], {}, 0, 0, {(ANY, ANY)}
    joined = lambda zs: (min(z[0] for z in zs), max(z[1] for z in zs))
    while rounds < 2:                                              # twice round, so that what a cycle leaves is what the next one starts from
        if c in t0 or phase[c] == 'go': now = {(ANY, ANY)}         # a game can begin here, or the cars run: they may be anywhere
        got = [p for z in now for p in lane(i, v, z, phase[c] != 'go')]
        RUNS[0] += len(got)
        kinds = {}                                                 # each car at its stop line or before it, or past it: within a kind the intervals are joined
        for p in got: kinds.setdefault(tuple(t[1] <= line + 1e-6 for t in p), []).append(p)
        now = {tuple(joined([p[k] for p in ps]) for k in (0, 1)) for ps in kinds.values()}
        after.setdefault(c, set()).update(now)
        c = (c + 1) % G.CYCLE
        rounds += c == 0
    return {c: {(round(t[0]) if t[0] > -math.inf else -math.inf, round(t[1])) for p in z for t in p} for c, z in after.items()}      # round keeps order


meets = lambda spans, r: bool(r) and any(a <= r[-1] and r[0] <= b for a, b in spans)


def cars(phase, t0, speeds, tests):
    RUNS[0], clear, bad, inside = 0, {}, [], []
    for i in range(G.LANES):
        for v in speeds:
            for held in (False, True): inside += [t[1] <= ANY[1] for p in lane(i, v, (ANY, ANY), held) for t in p]
    say(f'5a a car below {G.RING} is below it a frame later, held or not, wherever the other car is', all(inside), f'{len(inside)} results')
    touch = touching({y for _, _, y in tests})
    say('5b a walker at the kerb is touched by no car, wherever it is', all(not r for (i, y), r in touch.items() if y == G.Y0), f'{len(touch)} pairs of a lane and a place of the walker')
    for i in range(G.LANES):
        strip = sorted({x for (j, _), r in touch.items() if j == i for x in r})
        for v in speeds:
            span = where(phase, t0, i, v)
            bad += [(c, y, i, v) for c, _, y in tests if meets(span[c], touch[i, y])]
            free = [bool(strip) and not meets(span[c], strip) for c in range(G.CYCLE)]
            if strip: clear.setdefault(i, []).append((free.index(True) if True in free else 'never', sum(free)))
    for i in clear:
        among = [c for c, _, y in tests if touch[i, y]]
        print(f'  lane {i}: at the slowest speed free of cars in the walker\'s column from place {clear[i][0][0]} of the cycle for {clear[i][0][1]} frames; the walker is among its rows at places {min(among)} to {max(among)}')
    bad.sort()
    say('5c wherever the walker can be with no hit before, no car can touch it', not bad, f'{len(tests)} hit tests (place in the cycle, y), {G.LANES} lanes, {len(speeds)} speeds, every place of both cars; {RUNS[0]} results of `_cars`',
        f'; broken in {len(bad)}, first at place {bad[0][0]} of the cycle ({phase[bad[0][0]]}), walker at y={bad[0][1]}, lane {bad[0][2]}, speed {bad[0][3]}' if bad else '')


# ---------- one program, one game ----------
GAMES = dict(real=({}, None), clear8=(dict(clear=8), None), release4=({}, 4))


class altered:
    """the real game, or one with a phase shortened or the `release` of the constructor set; in this process only"""
    def __init__(self, name): self.change, self.release = GAMES[name]
    def __enter__(self):
        self.keep = G.PHASES, G.CYCLE
        G.PHASES = tuple((n, self.change.get(n, k)) for n, k in G.PHASES)
        G.CYCLE = sum(k for _, k in G.PHASES)
        MEMO.clear()
        return self.release
    def __exit__(self, *_): G.PHASES, G.CYCLE = self.keep; MEMO.clear()


def prove(text, name, game='real', full=False):
    """-> does the theorem hold (no step off on red), does its addition (no hit)"""
    page, = T.parse(text)
    OK[0] = True
    print(f'\nPROGRAM {name}   GAME {game}')
    with altered(game) as release:
        by = program(page)
        readings(any('yellow' in a for _, a in page['rows']))
        if full: table(by)
        t0, speeds = starts(release)
        phase = signal()
        walker(release)
        P = product(page, t0, phase, release, True)
        red = sum(n for p, n in P.steps.items() if p != 'walk')
        say('4a no step off the kerb on red and no fine in any reachable state, cars free to hit the walker at any frame', not red and not P.bad, f'{len(P.states)} states at the start of a decision, closed; outcomes that step off, by lamp {dict(P.steps)}', f'\n     first: {P.bad}' if P.bad else '')
        say('4b it does step off on green (the claim is not empty)', P.steps['walk'] > 0)
        one = OK[0]
        print('THEOREM 1', 'PROVEN' if one else 'NOT PROVEN', '(never off the kerb on red, never a fine)')
        Q = product(page, t0, phase, release, False)
        say('4c the same with no hits', not Q.bad and Q.states <= P.states, f'{len(Q.states)} states, {len({s[1:] for s in Q.states})} without the place in the cycle, at most {Q.most} way on from each', f'\n     first: {Q.bad}' if Q.bad else '')
        OK[0] = one
        cars(phase, t0, speeds, Q.tests)
        print('ADDITION TO THEOREM 1', 'PROVEN' if OK[0] else 'NOT PROVEN', '(also never hit by a car, so the game follows the product without hits)')
        return one, OK[0], Q


# ---------- theorem 2: an error dies out ----------
BOOK = [None, *sorted({s * m for m in T.MAGS for s in (1, -1)})]


def lamp_run(page, cells, lamps):
    """the page with the lamp looks answered as a true reading of a green or a red lamp, by look -> (UP?, saved cells, looks at the lamp asked)"""
    n = [0]
    def see(words, box):
        assert words[-1] in ('small', 'tiny') and 'blue' not in words and 'yellow' not in words
        n[0] += 1
        return K.true_eyes(NS(phase=lambda: 'walk' if lamps[words[-1]] else 'go'))(words, box)
    cell, saved, _, _ = T.run(page, dict(zip(page['opens'], cells)), see)
    return cell['slot'] == K.UPSLOT, tuple(saved.get(c) for c in page['opens']), n[0]


BOTH = {g: dict(small=g, tiny=g) for g in (False, True)}


def machine(page, normal_cells):
    """all values of the saved cells, sorted into kinds that press the same buttons and are normal at the same moments for ever, whatever the lamp does (partition refinement; nothing is lost) -> kind of each, next[kind][green] = (UP?, kind)"""
    cells = list(product_of(BOOK, repeat=len(page['opens'])))
    index = {c: i for i, c in enumerate(cells)}
    go = [[(lambda z: (z[0], index[z[1]]))(lamp_run(page, c, BOTH[g])[:2]) for c in cells] for g in (False, True)]     # a KeyError here would be a value outside the book
    kind, n = [c if c in normal_cells else 'other' for c in cells], 0
    while True:
        names = {}
        kind = [names.setdefault((k, a[0], kind[a[1]], b[0], kind[b[1]]), len(names)) for k, a, b in zip(kind, *go)]
        if len(names) == n: break
        n = len(names)
    step = {}
    for i, k in enumerate(kind):
        z = tuple((go[g][i][0], kind[go[g][i][1]]) for g in (0, 1))
        assert step.setdefault(k, z) == z
    return dict(zip(cells, kind)), step


def recover(text, name):
    """from every state an error can leave: the way back to the normal course under exact execution and true readings, cars as bad as they can be"""
    page, = T.parse(text)
    opens = page['opens']
    MEMO.clear()
    print(f'\nTHEOREM 2, PROGRAM {name}')
    was = OK[0]
    t0, speeds = starts(None)
    phase = signal()
    normal = product(page, t0, phase, None, False).states
    kinds, step = machine(page, {s[4] for s in normal})
    normal_at = {(s[0], s[1:4], kinds[s[4]]) for s in normal}
    cycle = range(0, G.CYCLE, STEP)
    # the hits the cars allow: at this place of the cycle a car can stand where it touches a walker at y
    touch, may = touching(PLACES), {}
    for i in range(G.LANES):
        for v in speeds:
            span = where(phase, t0, i, v)
            for c in range(G.CYCLE):
                for y in PLACES:
                    if meets(span[c], touch[i, y]): may[c, y] = True
    ways = {}

    def walk(c, w, button):
        """one decision of the walker -> {(walker, red steps, fines, hits, arrivals)}"""
        key = c, w, button
        if key not in ways:
            now = {(w, 0, 0, 0, 0)}
            for k in range(STEP):
                now = {((y, p, q), r + (enter and phase[c + k] != 'walk'), f + fined, h + hit, a + arrive) for z, r, f, h, a in now
                       for y, p, q, enter, fined, test, _, arrive, hit in act(phase[c + k], *z, button, None, True) if not hit or may.get((c + k, test))}
            ways[key] = now
        return ways[key]
    # every walker state the game can be in at a place of the cycle, whatever buttons were pressed before
    walkers, todo = {(c, (G.Y0, 0, False)) for c in t0}, [(c, (G.Y0, 0, False)) for c in t0]
    for c, w in todo:
        for button in (G.NOOP, G.UP, G.DOWN):
            for w2, *_ in walk(c, w, button):
                z = (c + STEP) % G.CYCLE, w2
                if z not in walkers: walkers.add(z); todo.append(z)
    at = {c: [w for d, w in walkers if d == c] for c in cycle}
    assert all(s[1:4] in at[s[0]] for s in normal)
    gain = {}                                                      # crossings of the normal course in the decision that starts here
    for s in normal:
        up, _ = step[kinds[s[4]]][phase[s[0]] == 'walk']
        z, = {a for *_, h, a in walk(s[0], s[1:4], G.UP if up else G.NOOP) if not h}
        assert gain.setdefault(s[0], z) == z
    # value of a state: (decisions to the normal course or None, most red steps, fines, hits, crossings lost before it)
    nodes = [(c, k) for c in cycle for k in step]
    after = {(c, k): (step[k][phase[c] == 'walk'][0], ((c + STEP) % G.CYCLE, step[k][phase[c] == 'walk'][1])) for c, k in nodes}
    value = {}

    def look(node):
        """one sweep over the walker's states at a node -> did anything change"""
        (c, k), (up, to), moved = node, after[node], False
        have, there = value.setdefault(node, {}), value.get(to, {})
        for w in at[c]:
            if (c, w, k) in normal_at: new = 0, 0, 0, 0, 0
            else:
                n, r, f, h, lost = 0, 0, 0, 0, -99
                for w2, dr, df, dh, da in walk(c, w, G.UP if up else G.NOOP):
                    m = there.get(w2, (None, 0, 0, 0, 0))
                    n = None if n is None or m[0] is None else max(n, m[0] + 1)
                    r, f, h, lost = max(r, dr + m[1]), max(f, df + m[2]), max(h, dh + m[3]), max(lost, gain[c] - da + m[4])
                new = n, r, f, h, lost if n is not None else 0
            if have.get(w) != new: have[w] = new; moved = True
        return moved
    # the saved cells go their own way (no look at the walker), so the nodes form chains that end in circles: circles first, swept until nothing changes, then the rest from the circles outwards
    seen, sweeps, endless = set(), 0, []
    for node in nodes:
        chain, place = [], {}
        while node not in seen: seen.add(node); place[node] = len(chain); chain.append(node); node = after[node][1]
        if node in place:
            ring = chain[place[node]:]
            for n in range(60):
                if not any([look(x) for x in reversed(ring)]): break
            else: endless.append(ring[0])
            sweeps, chain = max(sweeps, n), chain[:place[node]]
        for x in reversed(chain): look(x)
    say('6a the counts of red steps, fines and hits are finite from every state', not endless, f'circles settle after {sweeps} sweeps')
    many = Counter(kinds.values())
    say('6b from the normal course no hit is allowed and the course is never left', all((( s[0] + STEP) % G.CYCLE, w2, step[kinds[s[4]]][phase[s[0]] == 'walk'][1]) in normal_at and not h
        for s in normal for w2, _, _, h, _ in walk(s[0], s[1:4], G.UP if step[kinds[s[4]]][phase[s[0]] == 'walk'][0] else G.NOOP)), f'{len(normal)} normal states')
    total = sum(len(at[c]) for c in cycle) * len(kinds)
    print(f'  {len(kinds)} values of the saved cells {opens} ({len(BOOK)} each) in {len(step)} kinds; {len(walkers)} walker states with their place in the cycle; {total} states in all, {len(normal)} of them normal')
    sample = {}
    for c, k in kinds.items(): sample.setdefault(k, c)

    def worst(states):
        """states: (value, how many, state) -> the summary"""
        z = dict(all=0, away=0, never=0, N=(0, None), red=(0, None), fines=(0, None), hits=(0, None), lost=(0, None), n_red=0, n_fines=0, n_hits=0, n_lost=0, never_red=0)
        for v, n, s in states:
            z['all'] += n
            z['away'] += n * (v[0] != 0)
            if v[0] is None: z['never'] += n; z['never_red'] = max(z['never_red'], v[1]); z.setdefault('never_eg', s)
            elif v[0] > z['N'][0]: z['N'] = v[0], s
            for j, key in enumerate(('red', 'fines', 'hits', 'lost'), 1):
                if v[j] > z[key][0]: z[key] = v[j], s
                z['n_' + key] += n * (v[j] > 0)
        return z

    def show(what, z):
        print(f'  {what}: {z["all"]} cases; never back {z["never"]}' + (f' (e.g. {z["never_eg"]}; red steps from these at most {z["never_red"]})' if z['never'] else '') + f'; else back within {z["N"][0]} decisions, worst {z["N"][1]}')
        print('     most ' + '; '.join(f'{n} {z[k][0]} (in {z["n_" + k]} cases{", e.g. " + str(z[k][1]) if z[k][1] else ""})' for k, n in (('red', 'red steps'), ('fines', 'fines'), ('hits', 'hits'), ('lost', 'crossings lost'))))
        return z
    print('  a state is (place in the cycle, (y, push, parked), saved cells); crossings lost are counted for the cases that come back')
    out = dict(name=name)
    out['any'] = show('(a, b) any saved cells, any walker', worst((v, many[k], (c, w, sample[k])) for (c, k), z in value.items() for w, v in z.items()))
    dead = {c for c, k in kinds.items() if value[0, k][G.Y0, 0, False][0] is None and all(v[0] is None for d in cycle for v in value[d, k].values())}
    some = {c for c, k in kinds.items() if any(v[0] is None for d in cycle for v in value[d, k].values())}
    if some:
        low = min(max(x or 0 for x in c[:2]) for c in some)
        rule = {c for c in kinds if max(x or 0 for x in c[:2]) >= low and (len(c) < 3 or (c[2] or 0) > 0)}
        print(f'  the saved cells that do not come back: {len(some)} of {len(kinds)}, of them from every place and walker {len(dead)};', f'exactly those with c1 or c2 at {low} or more' + (' and `was` above 0' if len(opens) > 2 else '') if some == rule else 'no short rule found')
    say('6c every state comes back to the normal course', not out['any']['never'])
    here = {}
    for s in normal: here.setdefault(s[4], []).append((s[0], s[1:4]))
    count = {m: Counter() for m in range(1, len(opens) + 1)}
    for right in here:
        for c, k in kinds.items():
            m = sum(a != b or (a is None) != (b is None) for a, b in zip(c, right))
            if m: count[m][right, k] += 1
    name_ = {}
    for right in here:
        for c, k in kinds.items(): name_.setdefault((right, k, sum(a != b for a, b in zip(c, right))), c)
    for m in count:
        out[m] = show(f'(c) on the normal course, exactly {m} saved cell{"s" * (m > 1)} wrong', worst((value[c, k][w], n, (c, w, f'{right} -> {name_[right, k, m]}')) for (right, k), n in count[m].items() for c, w in here[right]))

    def misread(times, one_look):
        """the lamp read as the other one in this many decisions in a row, then exact; one_look: only one of the decision's looks is wrong"""
        for s in normal:
            states = {(s[0], s[1:4], s[4], 0, 0, 0, 0)}
            for t in range(times):
                new = set()
                for c, w, cells, r, f, h, lost in states:
                    true = phase[c] == 'walk'
                    for lamps in [dict(BOTH[true], **{x: not true}) for x in ('small', 'tiny')] if one_look else [BOTH[not true]]:
                        up, saved, _ = lamp_run(page, cells, lamps)
                        for w2, dr, df, dh, da in walk(c, w, G.UP if up else G.NOOP): new.add(((c + STEP) % G.CYCLE, w2, saved, r + dr, f + df, h + dh, lost + gain[c] - da))
                states = new
            best = [0] * 5
            for c, w, saved, *sofar in states:
                v = value[c, kinds[saved]][w]
                best[0] = None if v[0] is None or best[0] is None else max(best[0], times + v[0])
                best[1:] = [max(b, x + y) for b, x, y in zip(best[1:], sofar, v[1:])]
            yield best, 1, s
    if any('tiny' in a for _, a in page['rows']): out['look'] = show('(d) one of the two looks at the lamp wrong in one decision', worst(misread(1, True)))
    out['one'] = show('(d) the lamp read wrong in one decision', worst(misread(1, False)))
    out['two'] = show('(d) the lamp read wrong in two decisions in a row', worst(misread(2, False)))
    # a TEST of the modelling, not a step of the proof: the real game, its real cars, one error put into the saved cells
    tried, wrong, back, stay = 0, [], 0, 0
    exact = {(s[0], s[1:4], s[4]) for s in normal}
    for seed in range(6):
        for d in range(5, 120, 9):
            for values in ((3,), (10,), (17,), (2, 1), (12, 1), (17, 1), (None, 5, 1)):
                e, cells = G.Crossing(seed, sticky=0, frames=4 * (d + 140)), {}
                state = lambda: ((e.frame + e.t0) % G.CYCLE, (e.y, e.push, e.parked), tuple(cells.get(c) for c in opens))
                n = None
                while not e.game_over():
                    if e.frame == STEP * d:
                        for c, x in zip(opens if len(values) != 2 else opens[-2:], values): cells[c] = x
                        c, w, z = state()
                        v, red, hits, n = value[c, kinds[z]][w], sum(x[1] == 'enter' and x[2] != 'walk' for x in e.events), e.hits, 0
                    if n is not None:
                        if state() in exact: break
                        n += 1
                    cell, cells, _, _ = T.run(page, cells, K.true_eyes(e))
                    G.decide(e, 'UP' if cell['slot'] == K.UPSLOT else 'WAIT')
                tried += 1
                came = not e.game_over()
                back, stay = back + came, stay + (not came)
                got = sum(x[1] == 'enter' and x[2] != 'walk' for x in e.events) - red, e.hits - hits
                if came != (v[0] is not None) or came and n > v[0] or got[0] > v[1] or got[1] > v[3]: wrong.append((seed, d, values, n, got, v))
    say('TEST the real game with one error put in keeps to these bounds', not wrong, f'{tried} games: {back} came back in time, {stay} never did, as said', wrong[:2] or '')
    print('THEOREM 2', 'PROVEN: from every state back to the normal course' if out['any']['never'] == 0 else 'FALSE AS "EVERY STATE COMES BACK": see 6c')
    out['good'] = OK[0]
    OK[0] = was
    return out


def write_table(outs):
    rows = [('any', 'any cells, any walker'), (1, 'one cell wrong'), (2, 'two cells wrong'), (3, 'three cells wrong'), ('look', 'one look of two wrong'), ('one', 'lamp misread, one decision'), ('two', 'lamp misread, two in a row')]
    print('\n| Disturbance | ' + ' | '.join(o['name'] for o in outs) + ' |\n|---|' + '---|' * len(outs))
    for k, name in rows:
        cell = lambda z: f'{z["N"][0]}; {z["red"][0]}; {z["fines"][0]}; {z["hits"][0]}; {z["lost"][0]}' + (f'; **never back: {z["never"]} of {z["all"]}**' if z['never'] else '') if z else 'none'
        print(f'| {name} | ' + ' | '.join(cell(o.get(k)) for o in outs) + ' |')
    print('each cell: decisions to the normal course; red steps; fines; hits; crossings lost before it (worst cases, each by itself; the first and last of those that come back)')


CLAMP = """jpos c1 A
set c1 0
A: add j c1 -10
jnot j B
set c1 10
B: jpos c2 C
set c2 0
C: add j c2 -10
jnot j D
set c2 10
"""


def recover_all():
    read = lambda d: (HERE / 'designs' / f'{d}.pal').read_text()
    outs = [recover(read(d), d.upper()) for d in 'eabd']
    # the changed copies: A without its clamp, E with A's
    a = read('a')
    assert a.count(CLAMP) == 1
    outs.append(recover(a.replace(CLAMP, '').replace('D: add j c1 c2', 'add j c1 c2'), 'A without its clamp'))
    e = read('e')
    assert e.count('jnot was REST\n') == 1
    outs.append(recover(e.replace('jnot was REST\n', CLAMP.replace('jnot j D', 'jnot j W') + 'W: jnot was REST\n'), 'E with the clamp of A'))
    write_table(outs)
    o = {x['name']: x for x in outs}
    say('TOOTH one wrong saved cell steps off on red in A, B and D and not in E', all(o[d][1]['red'][0] >= 1 for d in 'ABD') and o['E'][1]['red'][0] == 0, {d: o[d][1]['red'][0] for d in 'EABD'})
    say('TOOTH the copy of A without its clamp is caught as never coming back', o['A without its clamp']['any']['never'] > 0)
    print('PROGRAMS WHERE EVERY STATE COMES BACK:', [x['name'] for x in outs if not x['any']['never']], '; NOT:', [x['name'] for x in outs if x['any']['never']])


# ---------- real games ----------
def play(page, seed, frames=984, release=None):
    """the real game under exact play -> the game, its states at the start of each decision"""
    e, cells, path = G.Crossing(seed, sticky=0, frames=frames, release=release), {}, []
    while not e.game_over():
        path.append(((e.frame + e.t0) % G.CYCLE, e.y, e.push, e.parked, tuple(cells.get(c) for c in page['opens'])))
        cell, cells, _, _ = T.run(page, cells, K.true_eyes(e))
        G.decide(e, 'UP' if cell['slot'] == K.UPSLOT else 'WAIT')
    return e, path


def agree(text, name):
    page, = T.parse(text)
    phase, memo, bad, n = signal(), {}, [], 0
    games = [*range(41000, 41012), *range(200)]
    for seed in games:
        e, path = play(page, seed)
        s = ((e.t0) % G.CYCLE, G.Y0, 0, False, (None,) * len(page['opens']))
        for d, real in enumerate(path):
            n += 1
            if s != real: bad.append((seed, d, s, real)); break
            (button, saved), = answer(page, s[4], phase[s[0]], s[1], memo)
            w = s[1:4]
            for k in range(STEP): (w, ), = [{z[:3] for z in act(phase[(s[0] + k) % G.CYCLE], *w, G.CODE[button], None, False)}]
            s = (s[0] + STEP) % G.CYCLE, *w, saved
        if e.hits or e.fines or any(v[1] == 'enter' and v[2] != 'walk' for v in e.events): bad.append((seed, 'red step, fine or hit'))
    say(f'TEST {name}: the product without hits is the real game, state by state', not bad, f'{len(games)} games, {n} decisions', bad[:2] or '')


def teeth():
    text, good = (HERE / 'crossing.pal').read_text(), True

    def bite(what, text, game, want, shows):
        """want: (theorem 1, its addition) as they must come out; shows: a real game with this event"""
        nonlocal good
        one, two, _ = prove(text, what, game)
        found = None
        if shows:
            page, = T.parse(text)
            with altered(game) as release:
                for seed in range(200):
                    e, _ = play(page, seed, release=release)
                    v = next((v for v in e.events if v[1] == shows and (shows == 'hit' or v[2] != 'walk')), None)
                    if v: found = f'seed {seed} (t0 {e.t0}), frame {v[0]}: {v[1:]}; {e.fines} fines, {e.hits} hits, {sum(u[1] == "enter" and u[2] != "walk" for u in e.events)} steps off on red in its 984 frames'; break
        fine = (one, two) == want and bool(found) == bool(shows)
        good &= fine
        print('TOOTH', 'as it must be' if fine else 'NOT AS IT MUST BE', f'| {what}, game {game}: theorem 1 {"proven" if one else "refused"}, the addition {"proven" if two else "refused"}', f'| a real game: {found}' if found else '| no game asked for' if not shows else '| NO REAL GAME FOUND')
    bite('crossing-permit.pal', (HERE / 'crossing-permit.pal').read_text(), 'real', (False, False), 'enter')
    single = text.replace('jpos was START', 'jpos g START').replace('jnot was REST\n', '')
    assert single.count('was') == text.count('was') - 2
    bite('crossing.pal with one green reading and no `was` test', single, 'real', (True, True), None)
    bite('crossing.pal', text, 'release4', (False, False), 'enter')
    bite('crossing.pal', text, 'clear8', (True, False), 'hit')
    print('\nTEETH', 'ALL AS THEY MUST BE' if good else 'FAILED')
    OK[0] = good


if __name__ == '__main__':
    args = sys.argv[1:]
    print('Python', sys.version.split()[0], '; sha256', *[f'{Path(f).name} {hashlib.sha256(Path(f).read_bytes()).hexdigest()[:12]}' for f in (G.__file__, T.__file__, K.__file__, __file__)])
    file = next((a for a in args if a.endswith('.pal')), str(HERE / 'crossing.pal'))
    if 'designs' in args:
        done = {d: prove((HERE / 'designs' / f'{d}.pal').read_text(), f'design {d.upper()}')[:2] for d in 'abcde'}
        print('\nDESIGNS (theorem 1, its addition)', done)
        OK[0] = all(map(all, done.values()))
    elif 'teeth' in args: teeth()
    elif 'recover' in args and not any(a.endswith('.pal') for a in args): recover_all()
    elif 'recover' in args: OK[0] = recover(Path(file).read_text(), file)['good']
    elif 'agree' in args: agree(Path(file).read_text(), file)
    else: prove(Path(file).read_text(), file, next((a[5:] for a in args if a.startswith('game=')), 'real'), 'table' in args)
    print('DONE, exit code', 0 if OK[0] else 1)
    sys.exit(0 if OK[0] else 1)
