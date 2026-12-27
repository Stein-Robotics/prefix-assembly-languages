"""exp296 (follow-ups 97 and 107): on the readings the model made in four whole Pong games (results/exp289/whole.json), how much better do speed, forecast and
button get when the program keeps an estimate over time, and does a cell that says how unsure the estimate is tell when it is wrong, so that a plan can use it?
Open-loop replay, plain Python, no numpy, no model: runs on the Mac in a few minutes.   python3 scripts/exp296_filter.py > results/exp296/filter.txt
A reading is six digits: token (20 pixels), step inside it (2 pixels), quarter step (half a pixel), across then down, on the cropped 160 x 160 screen. A decision is
two game frames. Speeds here are pixels a decision.
`places`: where the ball turns, from the truth (the constants below). `try`: the variants of the program version on game 29200 only (how its settings were chosen). `rest`: the main tables on the other three games. `all md`: the wide tables as markdown, for the log. `table`: the update as memorised tables (rows 6), on the three games.
`reset`: small tables with one more program line (24 December: "reset if the surprise is too big"), on the three games: the naive baseline.
`rules`: the usual rules of tracking for when to take a reading in, ignore it or start again (rows 7), on the three games, with counts by kind of event.
`rules try`: their settings (the gate by level), on game 29200 only."""
import json, math, sys
from collections import Counter, defaultdict

# Pong's own numbers, all taken from the truth in whole.json (scratch counts, repeated in the log):
TOP, BOT = -1.5, 159.5            # where the ball's centre turns at the walls: 244 of 245 turns at the top (each across a one-decision blink), 220 of 240 at the bottom.
                                  # The smallest and largest true places are 0.5 and 159.5, but the truth is the centre of what is seen and the ball leaves the picture at the top
LEFT, RIGHT = 20., 140.           # where it turns at the paddles: 845 of 856 at the left, 771 of 856 at the right
COL = 138                         # "reaches our paddle" = the first decision with the ball's centre at 138 or more
REACH = 10.                       # a returned ball was never more than 10 pixels from the paddle's middle (856 returns): a 16-pixel paddle and a 4-pixel ball
SLACK = 4.                        # the paddle still moves in the last frames: "the paddle is there" allows this much more
AHEAD = (2, 4, 8)
sgn = lambda v: (v > 0) - (v < 0)
pc = lambda a, n: f'{100 * a / n:5.1f}' if n else '    -'


# ---------- today's program, run as exp289_page.right runs it (every sum and product rounded to the book of 53 numbers)
def book():
    v = list(range(11))
    while v[-1] < 160:
        v.append(max(v[-1] + 1, round(v[-1] * 1.2)))
    return v
MAGS = book()
NEAR = [min(MAGS, key=lambda m: (abs(m - x), m)) for x in range(2000)]
g = lambda x: NEAR[min(abs(x), 1999)] * (1 if x >= 0 else -1)
CALC = dict(add=lambda a, b: g(a + b), times=lambda a, b: g(a * b), flip=lambda a: -a, set=lambda a: a)
PLACES = (0, 1, 3, 4)


def right(P, cells, digits):
    cell, i, now, rows = dict(cells), 0, None, P['rows']
    while i < len(rows):
        op, dst, a, b, t = rows[i]
        if op == 'look':
            now = digits[a[1]]
        elif op == 'take':
            cell[dst] = now[PLACES[a[1] - 1]]
        elif op != 'save':
            u = [cell.get(x[1]) if x[0] == 'c' else x[1] for x in (a, b) if x is not None]
            if op in ('jpos', 'jnot'):
                if (u[0] is not None and u[0] > 0) == (op == 'jpos'):
                    i = t
                    continue
            else:
                cell[dst] = None if None in u else CALC[op](*u)
        i += 1
    return cell.get(P['slot'])


class Rule:
    """the button of today's program from: ball across and down in steps of 2 pixels, speed down in steps a decision, paddle down in steps, the paddle's move in steps"""
    def __init__(self, P):
        self.P, self.memo = P, {}
        self.ball, self.pad = P['things']
        n = P['names']
        self.was = [n['was1'], n['was2'], n['pwas1'], n['pwas2']]

    def digits(self, ball, pad, was):
        key = (tuple(ball[i] for i in PLACES), pad[3], pad[4], tuple(was))
        if key not in self.memo:
            self.memo[key] = right(self.P, dict(zip(self.was, was)), {self.ball: ball, self.pad: pad})
        return self.memo[key]

    def __call__(self, bx, by, vel, py, slide):
        if None in (bx, by, vel, py, slide):
            return 2
        bx, by, py = (max(0, min(79, v)) for v in (bx, by, py))
        vel = max(-2, min(2, vel))
        return self.digits([bx // 10, bx % 10, 0, by // 10, by % 10, 0], [0, 0, 0, py // 10, py % 10, 0], [by // 10, by % 10 - vel, py // 10, py % 10 - slide])


# ---------- the ball's flight
def wall(p, v):
    if p < TOP:
        return 2 * TOP - p, -v, False
    if p > BOT:
        return 2 * BOT - p, -v, False
    return p, v, False


def straight(p, v):
    return p, v, False


def fore(p, v, k):
    """the place down k decisions on, walls folded in (today's program does that too)"""
    for _ in range(k):
        p, v, _ = wall(p + v, v)
    return p


def vis(c):
    """the truth is the centre of what is seen of the ball (4 pixels tall); at a wall part of it is hidden"""
    lo, hi = max(c - 2, 0.), min(c + 2, 160.)
    return (lo + hi) / 2 if hi > lo else None


# ---------- the ways of following one number. step(reading or None) sets p (place), v (speed, None = no estimate), u (the unsure cell), hit (the forecast turned at a paddle).
# turn(p, v) -> p, v, hit is what the forecast knows of bounces: nothing (straight), the walls, or the paddles. open(): the speed is unknown again. reset(): know nothing
class Two:
    """1. today's rule: speed = difference of two single readings in steps of 2 pixels, limited to 2 steps as the program does"""
    def __init__(self, turn):
        self.prev = self.p = self.v = None
        self.u, self.hit = 0, False

    def step(self, st):
        self.p = None if st is None else 2 * st + 1
        self.v = None if st is None or self.prev is None else 2 * max(-2, min(2, st - self.prev))
        self.prev = st

    def open(self):
        pass
    reset = open


class Last3(Two):
    """2. median or mean of the last three differences of readings (half-pixel readings); the place is the newest reading"""
    def __init__(self, turn, median=True):
        self.z, self.median, self.p, self.v, self.u, self.hit = [], median, None, None, 0, False

    def step(self, z):
        self.z = (self.z + [z])[-4:]
        d = [b - a for a, b in zip(self.z, self.z[1:]) if a is not None and b is not None]
        self.p = z
        self.v = None if not d or z is None else sorted(d)[1] if self.median and len(d) == 3 else sum(d) / len(d)


class Smoothed(Two):
    """exp273's way, copied from scripts/exp273_noise.py (Cope): the filter stands in front of the program and only smooths the place; the program still takes the
    speed from two places in a row. Gains .5 and .2, a surprise over the gate starts the estimate again at the reading; `kalman` works the gains out from the jitter"""
    def __init__(self, turn, way='fixed', jitter=.66):
        Two.__init__(self, turn)
        self.way, self.r, self.gate, self.old = way, max(jitter, .3) ** 2, 8 + 4 * jitter, None

    def step(self, z):
        if z is None:
            self.old = None
            return Two.step(self, None)
        old = self.old
        if old is None or abs(z - (old[0] + old[1])) > self.gate:
            self.old, out = [z, 0., self.r, 0., 16.], z
        else:
            x, v, a, b, c = old
            x, a, b, c = x + v, a + 2 * b + c + .05, b + c, c + .05
            k, h = (a / (a + self.r), b / (a + self.r)) if self.way == 'kalman' else (.5, .2)
            e = z - x
            self.old, out = [x + k * e, v + h * e, a * (1 - k), b * (1 - k), c - h * b], x + k * e
        Two.step(self, int((out + .5) // 2))


class Fixed:
    """3. fixed gains: place and speed corrected by set fractions of the surprise. gate: a reading further than this from the forecast is refused and the
    forecast stands (coasting); after two refusals in a row the track starts again at the reading. A missing reading coasts; five in a row drop the track.
    The first speed is the difference of the first two readings. u = decisions since the last accepted reading"""
    def __init__(self, turn, a=.5, b=.25, gate=None, lost=4):
        self.turn, self.a, self.b, self.gate, self.lost = turn, a, b, gate, lost
        self.reset()

    def reset(self):
        self.p = self.v = None
        self.n = self.m = self.u = 0
        self.hit = False

    def open(self):
        self.n = min(self.n, 1)

    def step(self, z):
        far = lambda q: self.gate is not None and abs(z - q) > self.gate
        self.hit = False
        if self.n == 0:
            self.p, self.v, self.n, self.m = z, None, int(z is not None), 0
        elif self.n == 1:                                        # the speed is not known (new, or opened at a paddle): the next reading gives it
            if z is None:
                self.m += 1
                if self.v is not None:
                    self.p, self.v, self.hit = self.turn(self.p + self.v, self.v)
                if self.m > self.lost:
                    self.reset()
            elif far(self.p + (self.v or 0)):
                self.p, self.v, self.m = z, None, 0
            else:
                self.v, self.p, self.n, self.m = z - self.p, z, 2, 0
        else:
            p, v, self.hit = self.turn(self.p + self.v, self.v)
            if z is None or far(p):
                self.m += 1
                if z is None and self.m > self.lost:
                    self.reset()
                elif z is not None and self.m >= 2:
                    self.p, self.v, self.n, self.m = z, None, 1, 0
                else:
                    self.p, self.v = p, v
            else:
                e = z - p
                self.p, self.v, self.m = p + self.a * e, v + self.b * e, 0
        self.u = self.m


class Kalman:
    """4. the reference, floating point: place, speed and their three variances. r = variance of a reading without token slips (0.66 pixel squared), q = how much
    the speed may drift in a decision. A surprise beyond `sig` standard deviations: plain -> refused (coast), two in a row start the track again.
    reopen -> if it is under `far` pixels it cannot be a token slip (20 pixels), so the speed has changed: the speed's variance is opened again and the
    reading is taken. u = standard deviation of the speed. spread(k) = standard deviation of the place k decisions on"""
    def __init__(self, turn, r=.45, q=1e-3, reopen=True, far=14., sig=4., lost=4, snap=False):
        self.turn, self.r, self.q, self.reopen, self.far, self.sig, self.lost, self.snap = turn, r, q, reopen, far, sig, lost, snap
        self.reset()

    def reset(self):
        self.p = self.v = self.u = None
        self.on = self.hit = False

    def start(self, z):
        self.p, self.v, self.x, self.P, self.on, self.m, self.new = z, None, [z, 0.], [self.r, 0., 9.], True, 0, True
        self.u = 3.

    def open(self):
        if self.on:
            self.P[2] += 16.
            self.u = math.sqrt(self.P[2])

    def spread(self, k):
        a, b, c = self.P
        if self.snap and c < .09:                                 # the speed has been rounded to a whole one: only the place is unsure
            return math.sqrt(max(a, 0.))
        return math.sqrt(max(a + 2 * k * b + k * k * c, 0.))

    def step(self, z):
        self.hit = False
        if not self.on:
            if z is not None:
                self.start(z)
            return
        (p, v), (a, b, c) = self.x, self.P
        a, b, c = a + 2 * b + c, b + c, c + self.q
        p, v, self.hit = self.turn(p + v, v)
        if z is None:
            self.m += 1
            if self.m > self.lost:
                return self.reset()
        else:
            nu, s = z - p, a + self.r
            take = True
            if nu * nu > self.sig ** 2 * s:
                if self.reopen and abs(nu) < self.far:
                    a, c = a + 4., c + 16.
                else:
                    take = False
                    self.m += 1
                    if self.m >= 2:
                        return self.start(z)
            if take:
                s = a + self.r
                k1, k2 = a / s, b / s
                p, v, a, b, c = p + k1 * nu, v + k2 * nu, (1 - k1) * a, (1 - k1) * b, c - k2 * b
                self.m, self.new = 0, False
        self.x, self.P = [p, v], [a, b, c]
        self.p, self.v, self.u = p, None if self.new else v, math.sqrt(max(c, 0.))
        if self.snap and self.v is not None and c < .09:          # whole pixels a frame, once the speed is known to a third of a pixel a decision
            self.v = 2. * math.floor(v / 2 + .5)


class Pal:
    """5. what a prefix assembly program could hold: whole numbers in a small unit (U to the pixel), only add, subtract, compare and halving.
    Three cells for a followed number: p place, v speed, w how unsure. w: 7 = know nothing, 6 = place known and speed not, 5 = speed from two readings,
    4, 3, 2 = one reading more each, 1 = sure.
        forecast p = p + v (turned at a wall or paddle if the program knows of them)
        no reading, or one further than `gate` from the forecast -> keep the forecast, w = w + 2 (7 at most)
        w = 7 and a reading: p = reading, v = 0, w = 6                         start
        w = 6: p = reading, v = v + surprise, w = 5                            the speed is the difference of two readings
        w under 5 and surprise over `jump`: p = reading, v = v + surprise, w = 6     it has turned unannounced: the next reading gives the speed afresh
        w = 5: p = reading, v = v + surprise/2;  w = 4: p = p + surprise/2, v = v + surprise/4;
        w 3 or less: p = p + surprise/4 (/2 with place=1), v one unit towards the surprise if that is over a pixel (steady='nudge'; 'half' = surprise/8)
        after a reading taken this way w = w - 1 (1 at least)
    snap: when w reaches 1 the speed is rounded to a whole pixel a frame (2 pixels a decision).
    spread(k): the unsure range of the place k decisions on, from the cell alone, see RANGE"""
    RANGE = {1: (16, 2), 2: (16, 4), 3: (16, 4), 4: (16, 8), 5: (16, 12)}   # w -> (quarter pixels now, more for every decision ahead); 6 and 7: no range.
    WHOLE = {1: (20, 0)}                                                    # with whole speeds, when sure: 5 pixels however far ahead. Both set on game 29200 to hold 99%

    def __init__(self, turn, U=4, gate=10, jump=4, steady='nudge', snap=False, place=2):
        self.turn, self.U, self.gate, self.jump, self.steady, self.snap, self.place = turn, U, gate * U, jump * U, steady, snap, place
        self.rng = {**self.RANGE, **(self.WHOLE if snap else {})}
        self.reset()

    def reset(self):
        self.P = self.V = 0
        self.w = self.u = 7
        self.p = self.v = None
        self.hit = False

    def open(self):
        if self.w < 6:
            self.w = self.u = 6

    def half(self, x):
        return (x + 1) // 2 if x >= 0 else -((1 - x) // 2)

    def spread(self, k):
        if self.w >= 6:
            return None
        a, b = self.rng[self.w]
        return (a + b * k) / 4

    def step(self, z):
        U, w = self.U, self.w
        self.hit = False
        z = None if z is None else int(math.floor(z * U))
        if w >= 7:
            if z is not None:
                self.P, self.V, self.w = z, 0, 6
                self.p, self.v, self.u = z / U, None, 6
            return
        p, v, self.hit = self.turn((self.P + self.V) / U, self.V / U)
        P, V = round(p * U), round(v * U)
        s = None if z is None else z - P
        known = True
        if s is None or (abs(s) > self.gate and w < 6):
            w = min(w + 2, 7)
        elif w >= 6:
            if abs(s) > self.gate:
                P, V, known = z, 0, False
            else:
                P, V, w = z, V + s, 5
        elif w < 5 and abs(s) > self.jump:
            P, V, w = z, V + s, 6
        else:
            h = self.half(s)
            if w >= 5:
                P, V = z, V + h
            elif w >= 4:
                P, V = P + h, V + self.half(h)
            else:
                P += h if self.place == 1 else self.half(h)
                V += (s > U) - (s < -U) if self.steady == 'nudge' else self.half(self.half(h))
            w = max(1, w - 1)
            if self.snap and w == 1:
                V = (V + U) // (2 * U) * 2 * U
        self.P, self.V, self.w, self.u = P, V, w, w
        if w >= 7:
            self.p = self.v = None
        else:
            self.p, self.v = P / U, V / U if known else None


class Tab(Pal):
    """6. the same update as memorised tables (24 December: can the common filter update be a table like the book's add and times?). The ratio is never
    computed: the level picks the row. Two tables `toward`: level x surprise (quarter pixels, cut to +-N) -> correction to the place, and -> correction to the speed;
    a third gives the next level from the level and whether the reading was taken. Gains by level are the least-squares ones for 2, 3, 4, 5, 6 readings
    (place 1, 5/6, .7, .6, .52; speed 1, 1/2, .3, .2, .14), rounded into the table once; when sure, place 1/4 and the speed one unit if the surprise is over a pixel.
    levels=3: speed unknown, young (.75, .4), sure. Still program lines: forecast, mirrors, the surprise, the two tests (too far: refuse; over 4 pixels: it turned).
    big (24 December: "reset if the surprise is too big"): a surprise larger than the table reaches (over the cut N, under the refuse test) does not use the table.
    It replaces the "it turned" test, and the table needs no row for "speed unknown" (that row was the identity; it is now a program line too):
        speed unknown (6):  place = reading, speed = speed + surprise, next level                       the speed is the difference of two readings
        surprise over the cut, level under 6:
            'unknown': place = reading, speed 0 and said to be unknown, level 6                         the next reading gives the speed
            'turn6':   place = reading, speed = speed + surprise, level 6                               what row 5's "it turned" does: a speed now, and afresh from the next reading
            'turn5':   place = reading, speed = speed + surprise, next level                            what this class's "it turned" ends in, but not cut
    fired = (level, forecast speed, size of the surprise in pixels) when that line ran at a level under 6, for the count of resets."""
    GAIN = {6: {6: (1, 1), 5: (5 / 6, .5), 4: (.7, .3), 3: (.6, .2), 2: (.52, .14), 1: (.25, None)}, 3: {6: (1, 1), 4: (.75, .4), 1: (.25, None)}}

    def __init__(self, turn, N=8, levels=6, snap=False, U=4, big=None):
        Pal.__init__(self, turn, snap=snap, U=U)
        self.big, self.fired = big, None
        rnd = lambda x: int(math.floor(abs(x) + .5)) * sgn(x)
        gain, ws = self.GAIN[levels], sorted(self.GAIN[levels])
        self.N = N
        self.TP = {w: {c: rnd(a * c) for c in range(-N, N + 1)} for w, (a, b) in gain.items()}
        self.TV = {w: {c: (c > U) - (c < -U) if b is None else rnd(b * c) for c in range(-N, N + 1)} for w, (a, b) in gain.items()}
        self.taken = {w: ws[max(0, i - 1)] for i, w in enumerate(ws)}
        self.coast = {w: (ws + [7, 7])[i + (2 if levels == 6 else 1)] for i, w in enumerate(ws)}
        self.entries = 2 * (levels - bool(big)) * (2 * N + 1) + 2 * levels
        if levels == 3:
            self.rng = {1: (20, 0) if snap else (16, 4), 4: (16, 12)}

    def step(self, z):
        U, w = self.U, self.w
        self.hit, self.fired = False, None
        z = None if z is None else int(math.floor(z * U))
        self.act, self.used = None, ()                            # what was done with this reading, for the counts by kind of event; used = ages of the readings a restart was made from
        if w >= 7:
            if z is not None:
                self.P, self.V, self.w = z, 0, 6
                self.p, self.v, self.u = z / U, None, 6
                self.act = 'start'
            return
        p, v, self.hit = self.turn((self.P + self.V) / U, self.V / U)
        P, V = round(p * U), round(v * U)
        s = None if z is None else z - P
        known = True
        if s is None or (abs(s) > self.gate and w < 6):
            w = self.coast[w]
            self.act = None if s is None else 'refused'
        elif w == 6 and abs(s) > self.gate:
            P, V, known = z, 0, False
            self.act, self.used = 'restart', (0,)
        elif self.big and (w == 6 or abs(s) > self.N):            # the reset line: the table is not used
            self.act, self.used = ('restart', (0,)) if w < 6 else ('second', ())
            if w < 6:
                self.fired = (w, V / U, abs(s) / U)
            if w < 6 and self.big == 'unknown':
                P, V, w, known = z, 0, 6, False
            else:
                P, V, w = z, V + s, 6 if w < 6 and self.big == 'turn6' else self.taken[6]
        else:
            self.act = 'second' if w == 6 else 'taken'
            if w < 5 and abs(s) > self.jump:
                w = 6
                self.act, self.used = 'restart', (0,)
            c = max(-self.N, min(self.N, s))
            P, V, w = P + self.TP[w][c], V + self.TV[w][c], self.taken[w]
            if self.snap and w == 1:
                V = (V + U) // (2 * U) * 2 * U
        self.P, self.V, self.w, self.u = P, V, w, w
        self.p, self.v = (None, None) if w >= 7 else (P / U, V / U if known else None)


SPREADS = {5: 2.45, 4: 1.83, 3: 1.58, 2: 1.45, 1: 1.3}       # spread of the surprise in units of a reading's spread, from least squares on 2, 3, 4, 5 readings; 6 or more when sure
GATES = {f'{k} spreads': {w: math.ceil(2 * k * .8 * x) / 2 for w, x in SPREADS.items()} for k in (2, 3, 4)}   # a reading's spread: .65 pixel down, .91 across on game 29200 -> .8; to the half pixel above
GATES.update({f'flat {g}': {w: g for w in SPREADS} for g in (3, 4)})                               # control: the same gate at every level


class Rules(Tab):
    """7. the same tables with the usual rules of tracking for when to take a reading in, when to ignore it and when to start again (24 December: a reading
    is sometimes just wrong; a plain reset on one large surprise makes little sense). Each is a program line or a small table:
      1. a gate that widens with the unsure level: a reading is taken only if its surprise is within GATES[level] (about 3 spreads of the surprise at that level:
         narrow when sure, wide when the speed is unknown). It replaces both fixed tests (10 pixels: refuse; 4 pixels: it turned).
      2. a refused reading, or none: keep the forecast (coast), the level one step wider.
      3. of = 2 or 3: a turn or a new start needs confirming. Only when this reading is refused and one of the last of - 1 readings was refused too, and the two
         agree (their difference is a possible speed, FAST pixels a decision at most), does the estimate start again from those two: place = the newer,
         speed = their difference, level 5. A single wild reading between good ones is ignored.
      4. K: that many decisions in a row with no reading taken and no agreement: know nothing (level 7); the next two readings start it again.
      5. the tables' cut stays: the clipped update, which bounds what one reading can do. Speed unknown (6) is a program line, as a start from two readings is:
         place = reading, speed = reading - place before.
      fresh: a turn that the forecast announces (a paddle; `open`) starts from readings, not from the smoothed place, which lags: if this decision's reading was
         taken, place = that reading; if it was refused (the turn came before the forecast said so), it is kept as the first of the two readings to start from.
    cells: place, speed, level, and for the rules the refused reading(s) kept and the count in a row. Tables: the two `toward` (5 levels), next level, gate by level."""
    GATES = GATES
    FAST = 10                                                     # pixels a decision: the largest true speed on game 29200 is 7, the largest change at a paddle 8. Also the gate when the speed is unknown

    def __init__(self, turn, N=4, U=2, snap=False, gates='3 spreads', of=2, K=3, fresh=False):
        self.fresh = fresh
        self.cut = dict(zip((5, 4, 3, 2, 1), N)) if type(N) is tuple else {w: N for w in range(1, 6)}       # N: one cut, or one for each level from 5 down to 1 (young wide, sure narrow)
        self.of, self.K, self.G = of, K, {**{w: self.cut[w] if gates == 'as the cut' else int(g * U) for w, g in GATES['3 spreads' if gates == 'as the cut' else gates].items()}, 6: self.FAST * U}
        Tab.__init__(self, turn, N=max(self.cut.values()), levels=6, snap=snap, U=U)
        self.entries = sum(2 * (2 * n + 1) for n in self.cut.values()) + 2 * 6 + 6

    def reset(self):
        Tab.reset(self)
        self.n, self.held = 0, []

    def open(self):
        if self.w < 6:
            self.w = self.u = 6
            if self.fresh and self.act == 'taken':
                self.P, self.p = self.z, self.z / self.U

    def wider(self, w):
        """rule 2: one step wider, 5 at most: a coast never leads to level 6, which says the place is known. Rule 4, or with no K the next step from 5: know nothing"""
        return 7 if w >= 6 or (self.n >= self.K if self.K else w >= 5) else min(w + 1, 5)

    def step(self, z):
        U, w = self.U, self.w
        self.hit, self.act, self.used, known = False, None, (), True
        self.z = z = None if z is None else int(math.floor(z * U))
        self.held = [(a + 1, q) for a, q in self.held if self.of and a + 1 < self.of]      # the refused readings of the last of - 1 decisions, with their age
        first = self.fresh and w == 6 and z is not None and any(a == 1 and abs(z - q) <= self.FAST * U for a, q in self.held)
        P, V = self.P, self.V
        if w < 7:
            p, v, self.hit = self.turn((P + V) / U, V / U)
            P, V = round(p * U), round(v * U)
        if z is None:
            if w < 7:                                             # rule 2
                self.n += 1
                w = self.wider(w)
        elif w < 7 and abs(z - P) <= self.G[w] and not first:     # rule 1: inside the gate of this level
            s, self.n = z - P, 0
            if w == 6:
                P, V, w, self.act = z, V + s, 5, 'second'
            else:
                c = max(-self.cut[w], min(self.cut[w], s))        # rule 5
                P, V, w, self.act = P + self.TP[w][c], V + self.TV[w][c], self.taken[w], 'taken'
                if self.snap and w == 1:
                    V = (V + U) // (2 * U) * 2 * U
        else:
            pair = next(((a, q) for a, q in self.held if abs(z - q) <= self.FAST * U * a), None)
            if pair:                                              # rule 3: two refused readings that agree
                a, q = pair
                P, V, w, self.n, self.held = z, z - q if a == 1 else self.half(z - q), 5, 0, []
                self.act, self.used = 'restart', (0, a)
            elif w >= 7:
                P, V, w, known, self.n, self.act = z, 0, 6, False, 0, 'start'
            else:                                                 # rule 2, and rule 4
                self.n += 1
                self.held.append((0, z))
                w = self.wider(w)
                self.act = 'lost' if w >= 7 else 'refused'
        self.P, self.V, self.w, self.u = P, V, w, w
        self.p, self.v = (None, None) if w >= 7 else (P / U, V / U if known else None)


step2 = lambda z, d: d                                             # the two digits the program takes
step3 = lambda z, d: None if z is None else int((z + .5) // 2)     # three digits, rounded to a step the right way (half a pixel added before cutting)
fine = lambda z, d: z


def methods(which):
    M = [('1  today: two readings, two digits', Two, {}, step2, False),
         ('1b two readings, three digits', Two, {}, step3, False),
         ('2a median of the last three', Last3, dict(median=True), fine, False),
         ('2b mean of the last three', Last3, dict(median=False), fine, False),
         ('x  exp273: place smoothed, fixed gain', Smoothed, {}, fine, False),
         ('x  exp273: place smoothed, Kalman', Smoothed, dict(way='kalman'), fine, False),
         ('3a fixed gains 1/2 1/4, no gate', Fixed, {}, fine, False),
         ('3b fixed gains, gate 10 px', Fixed, dict(gate=10.), fine, False),
         ('3c fixed gains, gate 3 px', Fixed, dict(gate=3.), fine, False),
         ('3r fixed gains, gate 10, KNOWS BOUNCES', Fixed, dict(gate=10.), fine, True),
         ('4a Kalman, plain gate', Kalman, dict(reopen=False), fine, False),
         ('4b Kalman, speed reopened', Kalman, {}, fine, False),
         ('4r Kalman, reopened, KNOWS BOUNCES', Kalman, {}, fine, True),
         ('4s Kalman, KNOWS BOUNCES, whole speeds', Kalman, dict(snap=True), fine, True),
         ('5  program: quarter px, halving', Pal, {}, fine, False),
         ('5r program, KNOWS BOUNCES', Pal, {}, fine, True),
         ('5s program, KNOWS BOUNCES, whole speeds', Pal, dict(snap=True), fine, True)]
    if which == 'table':
        M = [m for m in M if m[0][:2] in ('4r', '4s', '5r', '5s')]
        M += [(f'6{"s" if sn else "r"} tables, cut at {n / 4:g} px, {lv} levels' + (', whole speeds' if sn else ''), Tab, dict(N=n, levels=lv, snap=sn), fine, True) for sn in (False, True) for lv in (6, 3) for n in (4, 8, 16)]
        M += [(f'6{"s" if sn else "r"} tables in HALF pixels, cut at 4 px, 6 levels' + (', whole speeds' if sn else ''), Tab, dict(N=8, U=2, snap=sn), fine, True) for sn in (False, True)]
    if which == 'reset':
        ws = lambda sn: ', whole speeds' if sn else ''
        unit = {4: 'quarter', 2: 'half'}
        R = [m for m in M if m[0][:2] in ('5r', '5s')]
        for U in (4, 2):
            R += [(f'6{"rs"[sn]} tables, {unit[U]} px, cut at 4 px, 6 levels' + ws(sn), Tab, dict(N=4 * U, U=U, snap=sn), fine, True) for sn in (False, True)]
        for lv in (6, 3):
            for U in (4, 2):
                for cut in (.5, 1, 2, 4):
                    R += [(f'6{"rs"[sn]} {unit[U]} px, cut at {cut:g} px + RESET {way}, {lv} levels' + ws(sn), Tab, dict(N=int(cut * U), U=U, levels=lv, snap=sn, big=way), fine, True)
                          for way in ('unknown', 'turn6', 'turn5') for sn in (False, True)]
        M = R
    if which == 'rules':
        ws = lambda sn: ', whole speeds' if sn else ''
        unit = {4: 'quarter', 2: 'half'}
        RAGGED = ((4, 2, 2, 2, 2), (4, 3, 2, 2, 2), (4, 4, 2, 2, 2), (3, 3, 2, 2, 2), (4, 3, 2, 2, 1.5))
        sets = (('rules 1 2', dict(of=None, K=None)), ('rules 1 2 3 (2 of 2)', dict(of=2, K=None)), ('rules 1 to 4 (2 of 2, K 3)', dict(of=2, K=3)), ('rules 1 to 4 (2 of 3, K 3)', dict(of=3, K=3)))
        R = [m for m in M if m[0][:2] in ('5r', '5s')]
        R += [(f'6{"rs"[sn]} tables, half px, cut at 4 px: fixed tests 10 and 4 px' + ws(sn), Tab, dict(N=8, U=2, snap=sn), fine, True) for sn in (False, True)]
        R += [(f'6{"rs"[sn]} half px, cut at 2 px + plain RESET' + ws(sn), Tab, dict(N=4, U=2, snap=sn, big='turn6'), fine, True) for sn in (False, True)]
        cuts = lambda cut: '/'.join(f'{c:g}' for c in cut) + ' px by level' if type(cut) is tuple else f'{cut:g} px'
        row = lambda U, cut, nm, kw, sn, fresh=False, ga='3 spreads': (
            f'7{"rs"[sn]} {unit[U]} px, cut at {cuts(cut)}, {nm}' + (f', gate {ga}' if ga != '3 spreads' else '') + (', turns from readings' if fresh else '') + ws(sn), Rules,
            dict(N=tuple(int(U * c) for c in cut) if type(cut) is tuple else int(cut * U), U=U, snap=sn, gates=ga, fresh=fresh, **kw), fine, True)
        if 'try' in sys.argv:                                     # on game 29200: the gate by level; a cut that depends on the level; an announced turn started from readings
            R += [row(2, cut, *sets[2], sn, ga=ga) for cut in (2, 4) for ga in list(GATES) + ['as the cut'] for sn in (False, True)]
            R += [row(2, cut, *sets[2], sn) for cut in RAGGED for sn in (False, True)]
            R += [row(2, cut, *sets[2], sn, fresh=True) for cut in (1, 2, 4) + RAGGED[:2] for sn in (False, True)]
        else:
            for fresh in (False, True):
                R += [row(U, cut, nm, kw, sn, fresh) for U in (2, 4) for cut in (1, 2, 4) for nm, kw in sets for sn in (False, True)]
                R += [row(2, cut, nm, kw, sn, fresh) for cut in RAGGED[:2] for nm, kw in sets[2:] for sn in (False, True)]
                R += [row(2, 2, *sets[2], sn, fresh, ga) for ga in ('flat 3', 'flat 4') for sn in (False, True)]
        M = R
    if which == 'try':
        pick = lambda *pre: [m for m in M if m[0][:2] in pre]
        M = pick('1 ', '4r', '4s', '5r', '5s') + [(f'5r U={u} gate={ga} jump={j} {st} place 1/{2 ** pl}', Pal, dict(U=u, gate=ga, jump=j, steady=st, place=pl), fine, True)
                                                    for u, ga, j, st, pl in ((4, 10, 4, 'nudge', 1), (4, 10, 3, 'nudge', 2), (4, 10, 5, 'nudge', 2), (4, 10, 4, 'half', 2), (8, 10, 4, 'nudge', 2), (2, 10, 4, 'nudge', 2), (4, 6, 4, 'nudge', 2), (4, 14, 4, 'nudge', 2))]
        M += [(f'3r gains {a} {b}, gate 10', Fixed, dict(a=a, b=b, gate=10.), fine, True) for a, b in ((.75, .5), (.5, .125), (.25, .0625))]
        M += [(f'4r Kalman, q={q} sig={sg}', Kalman, dict(q=q, sig=sg), fine, True) for q, sg in ((1e-4, 4.), (1e-2, 4.), (1e-3, 3.), (1e-3, 5.))]
    return M


# ---------- the recorded games
def read(run):
    def px(gd):
        if gd is None or gd[0] is None or any(v is None or v > 9 for v in gd):
            return None, None
        return (2 * (gd[0] * 10 + gd[1]) + (gd[2] + .5) / 2, 2 * (gd[3] * 10 + gd[4]) + (gd[5] + .5) / 2), (gd[0] * 10 + gd[1], gd[3] * 10 + gd[4])
    out = []
    for e in run['log']:
        zb, sb = px(e['ball'])
        zp, sp = px(e['pad'])
        out.append(dict(b=e['xy'][0], p=e['xy'][1], zb=zb, sb=sb, zp=zp, sp=sp, colours=e['colours'], own=e['own'], slot=e['slot'], ball=e['ball'], pad=e['pad'], was=e['was']))
    return out


def mark(L):
    """from the truth: speed over the last decision, decisions since it last changed and why, paddle hits and serves, and when the ball reaches our paddle"""
    T = len(L)
    B = [e['b'] for e in L]
    tv = [[None if t == 0 or B[t] is None or B[t - 1] is None else B[t][i] - B[t - 1][i] for t in range(T)] for i in (0, 1)]
    gone = [0] * T                                             # decisions the ball was away just before t
    for t in range(1, T):
        gone[t] = 0 if B[t - 1] is not None else gone[t - 1] + 1
    lag, why = [[None] * T, [None] * T], [[None] * T, [None] * T]
    for i in (0, 1):
        last, kind = None, None
        for t in range(1, T):
            if tv[i][t] is None:
                if B[t] is None and gone[t] >= 1:
                    last = None
                continue
            if tv[i][t - 1] is None:
                last, kind = t, 'blink' if gone[t - 1] == 1 else 'serve'
            elif abs(tv[i][t] - tv[i][t - 1]) > .75:
                hit = tv[0][t] == 0 or (t + 1 < T and tv[0][t + 1] is not None and sgn(tv[0][t + 1]) != sgn(tv[0][t - 1])) or sgn(tv[0][t]) != sgn(tv[0][t - 1])
                edge = i == 1 and (min(B[t][1], B[t - 1][1]) < 8 or max(B[t][1], B[t - 1][1]) > 152)
                if last is None or t - last > 1 or kind in ('blink', 'serve'):          # a turn spread over two decisions counts from its first
                    last, kind = t, 'paddle' if hit else 'wall' if edge else 'other'
            if last is not None:
                lag[i][t], why[i][t] = t - last, kind
    ev, wl, n, s, nw = [0] * T, [0] * T, 0, 0, 0                # paddle hits and serves so far; turns at a wall so far
    for t in range(T):
        if B[t] is not None and gone[t] >= 2:
            n, s = n + 1, 0
        v = tv[0][t]
        if v is not None:
            if v == 0 or (s and sgn(v) != s):
                n += 1
            if v != 0:
                s = sgn(v)
        if lag[1][t] == 0 and why[1][t] in ('wall', 'blink'):
            nw += 1
        ev[t], wl[t] = n, nw
    arr = [None] * T
    for a in range(1, T):
        if B[a] is not None and B[a][0] >= COL and tv[0][a] is not None and tv[0][a] > 0 and B[a - 1][0] < COL:
            t = a - 1
            while t >= 0 and a - t <= 80 and ev[t] == ev[a]:
                if B[t] is not None:
                    arr[t] = a
                t -= 1
    return tv, lag, why, ev, wl, arr


class Score:
    def __init__(self):
        self.c = Counter()
        self.cell = defaultdict(Counter)
        self.plan = defaultdict(Counter)
        self.cross = defaultdict(list)
        self.stay = defaultdict(Counter)
        self.last = {}

    def add(self, key, ok=True):
        self.c[key, 'n'] += 1
        self.c[key, 'ok'] += bool(ok)

    def pc(self, key):
        return pc(self.c[key, 'ok'], self.c[key, 'n'])


MD = 'md' in sys.argv            # second argument: the wide tables as markdown
BANDS = ((1, 5), (6, 10), (11, 20), (21, 40), (41, 80))
EARLY = ((1, 2), (3, 5), (6, 10), (11, 15), (16, 20), (21, 30), (31, 40), (41, 50), (51, 80))
PLANS = ('wait', 'hold', 'aim at the ball now')
SAYS = 2.576                      # the Kalman range is this many standard deviations: it promises 99%, as the program's range is meant to


def replay(games, M, rule):
    S = {m[0]: Score() for m in M}
    check = Counter()
    for gi, L in games:
        T = len(L)
        tv, lag, why, ev, wl, arr = mark(L)
        B = [e['b'] for e in L]
        # the paddle three ways: as today (two digits), three digits with a refusal of token slips, and the truth
        pad2 = [None if e['sp'] is None else e['sp'][1] for e in L]
        pad3, padz, keep = [], [], None
        for e in L:
            z = None if e['zp'] is None else e['zp'][1]
            if z is not None and (keep is None or abs(z - keep) <= 16):
                keep = z
            padz.append(None if z is None else keep)
            pad3.append(None if z is None or keep is None else int((keep + .5) // 2))
        padt = [None if e['p'] is None else int(e['p'][1] // 2) for e in L]
        slide = lambda a, t: None if t == 0 or a[t] is None or a[t - 1] is None else a[t] - a[t - 1]
        for t, e in enumerate(L):                                 # does this file run the program as the recording did?
            check['own, n'] += 1
            check['own, same'] += rule.digits(e['ball'], e['pad'], e['was']) == e['own']
            if B[t] is not None and e['p'] is not None and t and B[t - 1] is not None and L[t - 1]['p'] is not None:
                check['colours, n'] += 1
                bs = [int(B[t][0] // 2), int(B[t][1] // 2)]
                check['colours, same'] += rule(bs[0], bs[1], bs[1] - int(B[t - 1][1] // 2), padt[t], slide(padt, t)) == e['colours']
                check['own is colours'] += e['own'] == e['colours']
        for name, cls, kw, feed, aware in M:
            sc = S[name]
            ctx = dict(pad=None, y=None)

            def pads(p, v):
                if v > 0 and p > RIGHT:
                    if ctx['pad'] is None or ctx['y'] is None or abs(ctx['y'] - ctx['pad']) <= REACH + SLACK:      # our paddle is there, by our own reading of it
                        return 2 * RIGHT - p, -v, True
                elif v < 0 and p < LEFT:                          # the other paddle is not in the recording: taken to be there always
                    return 2 * LEFT - p, -v, True
                return p, v, False
            K = [cls(pads if aware else straight, **kw), cls(wall if aware else straight, **kw)]
            today = cls is Two and feed is step2
            acts, vs = ([], []), ([], [])
            for t, e in enumerate(L):
                z = [None if e['zb'] is None else feed(e['zb'][i], e['sb'][i]) for i in (0, 1)]
                ctx['pad'] = padz[t]
                K[1].step(z[1])
                ctx['y'] = K[1].p
                K[0].step(z[0])
                if aware:
                    if K[0].hit:                                  # Pong changes the angle at a paddle: the speed down is not known after it
                        K[1].open()
                        sc.c['paddle turns forecast'] += 1
                    if z[0] is None and K[0].p is not None and (K[0].p > RIGHT + 4 or K[0].p < LEFT - 4):         # past a paddle and gone: a point. The next ball is a serve
                        K[0].reset()
                        K[1].reset()
                p, v, u = [k.p for k in K], [k.v for k in K], K[1].u
                for i in (0, 1):
                    acts[i].append((getattr(K[i], 'act', None), getattr(K[i], 'used', ())))
                    vs[i].append(v[i])
                for i, ax in ((0, 'across'), (1, 'down')):       # the reset line: how often it runs, and whether the truth had turned (its speed changed in the last 2 decisions)
                    f = getattr(K[i], 'fired', None)
                    sc.c['read', ax] += z[i] is not None
                    if f:
                        kind = 'ball back' if tv[i][t] is None else 'turned' if lag[i][t] is not None and lag[i][t] <= 2 else 'not turned'
                        sc.c['fire', ax, kind] += 1
                        if kind == 'turned':
                            sc.c['fire', ax, why[i][t]] += 1
                        if kind == 'not turned':                  # and was the speed held before it right (within 1 pixel)? then the reading was off and the reset threw a good speed away
                            sc.c['fire', ax, 'speed was right'] += abs(f[1] - tv[i][t]) <= 1
                            sc.c['fire', ax, 'not turned, level', f[0]] += 1
                            sc.c['fire', ax, 'not turned, size', min(int(f[2]), 9)] += 1
                # speed, against the truth over the last decision
                for i, ax in ((0, 'across'), (1, 'down')):
                    if tv[i][t] is None:
                        continue
                    true, est = tv[i][t], v[i]
                    after = lag[i][t] is not None and lag[i][t] <= 2
                    kind = 'after' if after else 'still' if true == 0 else 'slow' if abs(true) <= 2.5 else 'fast'
                    good = est is not None and sgn(est if abs(est) >= 1 else 0) == sgn(true if abs(true) >= 1 else 0)
                    for k in ('all', kind):
                        sc.add((ax, k, 'sign'), good)
                        sc.add((ax, k, 'exact'), est is not None and abs(est - true) < .5)
                        sc.add((ax, k, 'within1'), est is not None and abs(est - true) <= 1)
                    if lag[i][t] is not None and lag[i][t] <= 8:
                        sc.add((ax, 'lag', why[i][t], lag[i][t]), est is not None and abs(est - true) <= 1)
                    if i == 1 and est is not None:
                        c = sc.cell[u]
                        c['speed n'] += 1
                        c['speed err'] += abs(est - true)
                        c['speed within1'] += abs(est - true) <= 1
                        c['speed sign'] += good
                if B[t] is not None:
                    sc.cell[u]['n'] += 1
                    sc.add('has a speed', v[1] is not None)
                    if p[1] is not None and vis(p[1]) is not None:
                        sc.add('place within 1', abs(vis(p[1]) - B[t][1]) <= 1)
                # forecast some decisions ahead
                for k in AHEAD:
                    if B[t] is None or t + k >= T or B[t + k] is None:
                        continue
                    f = None if p[1] is None or v[1] is None else vis(fore(p[1], v[1], k))
                    d = None if f is None else abs(f - B[t + k][1])
                    conds = ['any']
                    if ev[t + k] == ev[t]:
                        conds.append('clear')
                        if wl[t + k] != wl[max(t - 2, 0)] and ev[t] == ev[max(t - 2, 0)]:
                            conds.append('wall')
                    for cond in conds:
                        sc.add(('ahead', k, cond, 2), d is not None and d <= 2)
                        sc.add(('ahead', k, cond, 4), d is not None and d <= 4)
                    if k == 4 and ev[t + k] == ev[t]:
                        fx = None if p[0] is None or v[0] is None else abs(p[0] + k * v[0] - B[t + k][0])
                        sc.add(('ahead across', k, 2), fx is not None and fx <= 2)
                        c = sc.cell[u]
                        c['ahead n'] += 1
                        c['ahead 2'] += d is not None and d <= 2
                        c['ahead err'] += 20 if d is None else min(d, 20)
                # where it will be when it reaches our paddle; the time from the place across, at 2 pixels a decision as the program has it
                if arr[t] is not None and B[t] is not None:
                    go = arr[t] - t
                    k = None if p[0] is None else max(0, math.ceil((COL - .5 - p[0]) / 2))
                    f = None if None in (p[0], p[1], v[1]) else vis(fore(p[1], v[1], k))
                    d = None if f is None else abs(f - B[arr[t]][1])
                    for b in (next(b for b in BANDS if b[0] <= go <= b[1]), 'all'):
                        sc.add(('paddle', b, 2), d is not None and d <= 2)
                        sc.add(('paddle', b, 4), d is not None and d <= 4)
                    ft = None if None in (p[1], v[1]) else vis(fore(p[1], v[1], go))
                    sc.add(('paddle', 'true time', 2), ft is not None and abs(ft - B[arr[t]][1]) <= 2)
                    sc.add(('paddle', 'true time', 4), ft is not None and abs(ft - B[arr[t]][1]) <= 4)
                    r = None
                    if f is not None and hasattr(K[1], 'spread') and K[1].spread(k) is not None:
                        r = K[1].spread(k) * (SAYS if cls is Kalman else 1)
                    early = next(b for b in EARLY if b[0] <= go <= b[1])
                    sc.cross[early].append((999. if d is None else d, r))
                    if cls is Pal:
                        sc.cross['w', u, early].append(999. if d is None else d)
                    if go <= 10:
                        sc.cell[u]['paddle n'] += 1
                        sc.cell[u]['paddle 4'] += d is not None and d <= 4
                    # The use meant: the paddle may meet the ball off its middle by REACH less the unsure range less a margin. Does the paddle, where it stands, already cover the crossing?
                    if e['p'] is not None and padz[t] is not None:
                        covered = abs(B[arr[t]][1] - e['p'][1]) <= REACH
                        for plan, room in (('cell', None if r is None else REACH - r - 1), ('fixed 2', REACH - 3), ('fixed 4', REACH - 5), ('middle', 2.)):
                            c = sc.stay[early, plan]
                            says = f is not None and room is not None and abs(f - padz[t]) <= room
                            c['n'] += 1
                            c['stay'] += says
                            c['stay, covered'] += says and covered
                    # and a button that does not depend on today's program: towards the crossing place, against the same from the true places
                    if e['p'] is not None:
                        aim = lambda c, q: 2 if c is None or q is None else 1 if c - q < -2 else 3 if c - q > 2 else 2
                        ok = aim(f, padz[t]) == aim(B[arr[t]][1], e['p'][1])
                        sc.add(('aim', 'all'), ok)
                        if go <= 10:
                            sc.add(('aim', 'near'), ok)
                # the button, by today's program from these estimates
                if today:
                    bx, by = (None, None) if e['sb'] is None else e['sb']
                    vel = None if v[1] is None else L[t]['sb'][1] - L[t - 1]['sb'][1]
                else:
                    bx, by = (None if q is None else int((q + .5) // 2) for q in p)
                    vel = None if by is None else 0 if v[1] is None else int(math.floor(abs(v[1]) / 2 + .5)) * sgn(v[1])
                    if cls in (Two, Last3, Smoothed) and v[1] is None:
                        vel = None                                # no saved state to fall back on: these wait, as today's program does
                scored = B[t] is not None and e['p'] is not None and t > 0 and B[t - 1] is not None and L[t - 1]['p'] is not None
                slots = {}
                for pk, pa in (('pad as today', pad2), ('pad three digits', pad3), ('pad true', padt)):
                    slots[pk] = rule(bx, by, vel, pa[t], slide(pa, t))
                    if scored:
                        sc.add(('button', pk), slots[pk] == e['colours'])
                base = slots['pad as today']
                if scored:
                    sc.add(('button by game', gi), base == e['colours'])
                    sc.cell[u]['button n'] += 1
                    sc.cell[u]['button ok'] += base == e['colours']
                # the plain uses of the unsure cell: when it is at or over a threshold, do something else
                if cls in (Pal, Kalman, Fixed):
                    for th in ((6, 5, 3) if cls is Pal else (2., 1., .5) if cls is Kalman else (1,)):
                        unsure = u is not None and u >= th
                        for plan in PLANS:
                            alt = base
                            if unsure:
                                alt = 2 if plan == 'wait' else sc.last.get((th, plan), 2) if plan == 'hold' else rule(bx, by, None if by is None else 0, pad2[t], slide(pad2, t))
                            sc.last[th, plan] = alt
                            if scored:
                                c = sc.plan[th, plan]
                                c['n'] += 1
                                c['unsure'] += unsure
                                c['agree'] += alt == e['colours']
                                if alt != base:
                                    c['changed'] += 1
                                    c['was right, now wrong'] += base == e['colours']
                                    c['was wrong, now right'] += alt == e['colours']
            if issubclass(cls, Tab):
                events(sc, L, tv, lag, why, acts, vs)
    return S, check


EVENTS = (('paddle', 'a real turn at a paddle (the speed changed)', ('at once', 'late by 1', 'late by 2', 'late by 3 to 8', 'missed')),
          ('wrong', 'one wrong reading, 2 to 14 px off', ('ignored', 'taken in', 'false restart', 'speed wrong after')),
          ('slip', 'one token slip, 14 px or more off', ('ignored', 'taken in', 'false restart', 'speed wrong after')),
          ('missing', 'one missing reading', ('speed kept',)))


def events(sc, L, tv, lag, why, acts, vs):
    """counts by kind of event, from the truth. A wrong reading or slip counts when the readings before and after it are within 2 pixels of the truth.
    false restart = the estimate was started again from it (or dropped because of it); speed wrong after = the speed was within 1 pixel of the truth before it and is not
    at the next decision. A turn is caught at the first decision the speed is within 1 pixel of the truth again (0 = the decision in which it changed)."""
    T = len(L)
    for i, ax in ((0, 'across'), (1, 'down')):
        err = [None if e['zb'] is None or e['b'] is None else e['zb'][i] - e['b'][i] for e in L]
        good = lambda t: 0 <= t < T and err[t] is not None and abs(err[t]) <= 2
        near = lambda t: 0 <= t < T and tv[i][t] is not None and vs[i][t] is not None and abs(vs[i][t] - tv[i][t]) <= 1
        A = acts[i]
        for t in range(T):
            if err[t] is not None and abs(err[t]) > 2 and good(t - 1) and good(t + 1):
                kind = 'slip' if abs(err[t]) >= 14 else 'wrong'
                sc.c['event', ax, kind, 'n'] += 1
                again = A[t][0] == 'lost' or any(t + k < T and A[t + k][0] == 'restart' and k in A[t + k][1] for k in (0, 1, 2))
                sc.c['event', ax, kind, 'false restart' if again else 'taken in' if A[t][0] in ('taken', 'second', 'start') else 'ignored'] += 1
                if near(t - 1) and tv[i][t + 1] is not None and lag[i][t + 1] is not None and lag[i][t + 1] > 2:
                    sc.c['event', ax, kind, 'speed wrong after'] += not near(t + 1)
            if 0 < t < T - 2 and L[t]['zb'] is None and L[t - 1]['zb'] is not None and L[t + 1]['zb'] is not None and tv[i][t + 2] is not None:
                sc.c['event', ax, 'missing', 'n'] += 1
                sc.c['event', ax, 'missing', 'speed kept'] += near(t + 2)
            if lag[i][t] == 0 and why[i][t] == 'paddle':
                sc.c['event', ax, 'paddle', 'n'] += 1
                got = None
                for k in range(9):
                    if t + k >= T or (lag[i][t + k] is not None and lag[i][t + k] != k):
                        break
                    if near(t + k):
                        got = k
                        break
                sc.c['event', ax, 'paddle', 'missed' if got is None else 'at once' if got == 0 else f'late by {got}' if got < 3 else 'late by 3 to 8'] += 1


def table(S, M):
    names = [m[0] for m in M]
    W = max(len(n) for n in names) + 1

    def show(title, cols, note=''):
        if MD:                                                   # the same table as markdown, for the log
            print(f'\n**{title}**' + (f'\n({note})' if note else '') + '\n\n| | ' + ' | '.join(h for h, _ in cols) + ' |\n|---|' + '---:|' * len(cols))
            for n in names:
                print(f'| {n} | ' + ' | '.join(f(S[n]).strip() for _, f in cols) + ' |')
            return
        print(f'\n== {title}' + (f'\n   ({note})' if note else ''))
        print(' ' * W + ' '.join(f'{h:>11s}' for h, _ in cols))
        for n in names:
            print(f'{n:{W}s}' + ' '.join(f'{f(S[n]):>11s}' for _, f in cols))
    k = lambda *key: (lambda s: s.pc(key if len(key) > 1 else key[0]))
    n0 = S[names[0]]
    N = lambda *key: n0.c[key, 'n']
    names = [n for n in names]
    show('speed down, against the true move over the last decision: sign right / exact (under half a pixel) / within 1 pixel, %',
         [('sign', k('down', 'all', 'sign')), ('exact', k('down', 'all', 'exact')), ('within 1', k('down', 'all', 'within1'))] +
         [(f'{c} exact', k('down', c, 'exact')) for c in ('still', 'slow', 'fast', 'after')] + [(f'{c} sign', k('down', c, 'sign')) for c in ('still', 'slow', 'fast', 'after')],
         'n: ' + ', '.join(f'{c} {N("down", c, "sign")}' for c in ('all', 'still', 'slow', 'fast', 'after')) + '; after = up to 2 decisions after the speed changed or the ball came back; no estimate counts as wrong')
    show('speed across, %', [('sign', k('across', 'all', 'sign')), ('exact', k('across', 'all', 'exact')), ('within 1', k('across', 'all', 'within1')),
                             ('after sign', k('across', 'after', 'sign')), ('after w1', k('across', 'after', 'within1'))],
         f'n {N("across", "all", "sign")}, after a paddle or a serve {N("across", "after", "sign")}')
    show('how fast each learns of a change: speed down within 1 pixel, % by decisions since the change (0 = the decision in which it changed)',
         [(f'{w[:3]} {l}', k('down', 'lag', w, l)) for w in ('paddle', 'wall') for l in (0, 1, 2, 3, 4, 6, 8)],
         'n at 0: ' + ', '.join(f'{w} {N("down", "lag", w, 0)}' for w in ('paddle', 'wall', 'blink', 'serve', 'other')))
    show('the same after the ball comes back: a one-decision blink at the top wall (bli), and a serve (ser); and the speed across after a paddle (pad)',
         [(f'{w[:3]} {l}', k('down', 'lag', w, l)) for w in ('blink', 'serve') for l in (0, 1, 2, 3, 4)] + [(f'pad {l}', k('across', 'lag', 'paddle', l)) for l in (0, 1, 2, 3)])
    show('forecast of the place down, decisions ahead: within 2 / within 4 pixels, %',
         [(f'{a} ahead {w}', k('ahead', a, 'clear', w)) for a in AHEAD for w in (2, 4)] + [(f'{a} wall {w}', k('ahead', a, 'wall', w)) for a in AHEAD for w in (2,)] +
         [(f'{a} any {w}', k('ahead', a, 'any', w)) for a in (4, 8) for w in (2,)] + [('across 4: 2', k('ahead across', 4, 2))],
         'ahead = no paddle hit or serve in between, n ' + ', '.join(f'{a}: {N("ahead", a, "clear", 2)}' for a in AHEAD) + '; wall = of those, a wall turn in between or in the 2 decisions before, n ' +
         ', '.join(f'{a}: {N("ahead", a, "wall", 2)}' for a in AHEAD) + '; any = all, n ' + ', '.join(f'{a}: {N("ahead", a, "any", 2)}' for a in (4, 8)) + '. Every row\'s forecast folds the walls in, as today\'s program does')
    show('forecast of where the ball is when it reaches our paddle, by decisions still to go: within 2 / within 4 pixels, %',
         [(f'{b[0]}-{b[1]}: {w}', k('paddle', b, w)) for b in BANDS for w in (2, 4)] + [('all: 2', k('paddle', 'all', 2)), ('all: 4', k('paddle', 'all', 4)), ('true time 2', k('paddle', 'true time', 2)), ('true time 4', k('paddle', 'true time', 4))],
         'n ' + ', '.join(f'{b[0]}-{b[1]}: {N("paddle", b, 2)}' for b in BANDS) + '; today\'s program looks 10 decisions ahead at most')
    show('button: as today\'s program presses from the true places (`colours`), %; and a button towards the crossing place against the same from the true places',
         [(pk, k('button', pk)) for pk in ('pad as today', 'pad three digits', 'pad true')] + [(f'game {gi}', k('button by game', gi)) for gi in sorted({key[0][1] for key in n0.c if key[0][0] == 'button by game'})] +
         [('aim, <=10', k('aim', 'near')), ('aim, all', k('aim', 'all')), ('has speed', k('has a speed')), ('place w1', k('place within 1'))],
         f'n {N("button", "pad true")}: ball and paddle there now and the decision before; by game with the paddle as today. aim: n {N("aim", "near")} with 10 decisions or fewer to go, {N("aim", "all")} in all')


def cells(S, name, bins=None):
    sc = S[name]
    print(f'\n== the unsure cell of "{name.strip()}" (for the place down): what the estimate is worth at each value of the cell')
    print(f'{"cell":>10s} {"share %":>8s} {"speed: mean err":>16s} {"within 1 %":>11s} {"sign %":>7s} {"4 ahead w2 %":>13s} {"mean err":>9s} {"at paddle w4 %":>15s} {"button %":>9s} {"n":>7s}')
    groups = defaultdict(Counter)
    for u, c in sc.cell.items():
        key = 'none' if u is None else u if bins is None else next((f'<{b}' for b in bins if u < b), f'>={bins[-1]}')
        groups[key].update(c)
    tot = sum(c['n'] for c in groups.values())
    for key in sorted(groups, key=lambda x: (x == 'none', str(x).startswith('>'), float(str(x).lstrip('<>=')) if x != 'none' else 0)):
        c = groups[key]
        print(f'{str(key):>10s} {pc(c["n"], tot):>8s} {c["speed err"] / c["speed n"] if c["speed n"] else float("nan"):16.2f} {pc(c["speed within1"], c["speed n"]):>11s} {pc(c["speed sign"], c["speed n"]):>7s} '
              f'{pc(c["ahead 2"], c["ahead n"]):>13s} {c["ahead err"] / c["ahead n"] if c["ahead n"] else float("nan"):9.2f} {pc(c["paddle 4"], c["paddle n"]):>15s} {pc(c["button ok"], c["button n"]):>9s} {c["n"]:7d}')


def plans(S, name):
    sc = S[name]
    print(f'\n== plain uses in planning, "{name.strip()}": when the cell is at or over the threshold, do something else (paddle as today; right = the button of `colours`)')
    print(f'{"threshold":>9s} {"instead":>20s} {"unsure %":>9s} {"changed %":>10s} {"wrong->right":>13s} {"right->wrong":>13s} {"other":>6s} {"agreement %":>12s}')
    for (th, plan), c in sorted(sc.plan.items(), key=lambda x: (-x[0][0], PLANS.index(x[0][1]))):
        print(f'{th:>9} {plan:>20s} {pc(c["unsure"], c["n"]):>9s} {pc(c["changed"], c["n"]):>10s} {c["was wrong, now right"]:13d} {c["was right, now wrong"]:13d} '
              f'{c["changed"] - c["was wrong, now right"] - c["was right, now wrong"]:6d} {pc(c["agree"], c["n"]):>12s}')


def quant(a, q):
    return a[min(len(a) - 1, int(q * len(a)))] if a else float('nan')


def offsets(S, names):
    print('\n== how precisely can the paddle be aimed, and how early? The crossing place forecast against the true one, by decisions still to go.')
    print('   has = share of forecasts that come with an unsure range (the rest say "speed not known": aim the middle). Of those with a range (all, for a way that gives none):')
    print('   err 50/99/99.9 = that share of forecasts are this close (pixels; none = no forecast). offset = REACH %d less that error: how far off its middle the paddle could have met' % REACH)
    print('   the ball, in 99% and 99.9% of crossings. range = the unsure range given (middle one); inside = how often the truth is within it (it promises 99%);')
    print('   promised = REACH less the range less 1: the offset a plan would allow itself (middle one).')
    for n in names:
        sc = S[n]
        print(f'\n-- {n.strip()}')
        print(f'{"to go":>7s} {"n":>6s} {"has %":>6s} {"err 50":>7s} {"err 99":>7s} {"err 99.9":>9s} {"offset 99":>10s} {"offset 99.9":>12s} | {"range":>6s} {"inside %":>9s} {"promised":>9s}')
        for b in EARLY + ('1-50',):
            rows = sc.cross[b] if b != '1-50' else [x for q in EARLY[:-1] for x in sc.cross[q]]
            wr = [(d, r) for d, r in rows if r is not None]
            e = sorted(d for d, _ in (wr or rows))
            rs = sorted(r for _, r in wr)
            f = lambda x: f'{x:.1f}' if x < 900 else 'none'
            o = lambda q: f(max(0., REACH - quant(e, q))) if quant(e, q) < 900 else 'none'
            print((f'{b[0]:>3d}-{b[1]:<3d}' if b != '1-50' else f'{b:>7s}') + f' {len(rows):6d} {pc(len(wr), len(rows)):>6s} {f(quant(e, .5)):>7s} {f(quant(e, .99)):>7s} {f(quant(e, .999)):>9s} {o(.99):>10s} {o(.999):>12s} | '
                  + (f'{quant(rs, .5):6.1f} {pc(sum(d <= r for d, r in wr), len(wr)):>9s} {max(0., REACH - quant(rs, .5) - 1):9.1f}' if wr else f'{"-":>6s} {"-":>9s} {"-":>9s}'))


def stays(S, names):
    print(f'\n== the main use in planning: the less unsure, the further off its middle the paddle may meet the ball. Decisions with the ball coming.')
    print('   A plan says "the paddle already covers the crossing" when the forecast crossing lies within (REACH less the unsure range less 1) of the paddle\'s middle. says = how often it says so;')
    print('   true = how often the true crossing then is within REACH of where the paddle truly stands. fixed 2 / fixed 4: the same with a set range of 2 or 4 pixels and no cell;')
    print('   middle: only when the forecast is within 2 pixels of the middle (no freedom).')
    for n in names:
        sc = S[n]
        print(f'\n-- {n.strip()}')
        print(f'{"to go":>7s} {"n":>6s} ' + ' '.join(f'{p + ": says":>14s} {"true %":>7s}' for p in ('cell', 'fixed 2', 'fixed 4', 'middle')))
        tot = defaultdict(Counter)
        for b in EARLY + ('all',):
            line = ''
            for p in ('cell', 'fixed 2', 'fixed 4', 'middle'):
                c = tot[p] if b == 'all' else sc.stay[b, p]
                if b != 'all':
                    tot[p].update(c)
                line += f' {pc(c["stay"], c["n"]):>14s} {pc(c["stay, covered"], c["stay"]):>7s}'
            c = tot['cell'] if b == 'all' else sc.stay[b, 'cell']
            print((f'{b[0]:>3d}-{b[1]:<3d}' if b != 'all' else f'{"all":>7s}') + f' {c["n"]:6d}' + line)


def places(d):
    """where the ball turns, from the truth alone: the constants at the top of this file"""
    top, bot, left, right_, reach, away = Counter(), Counter(), Counter(), Counter(), [], []
    for r in d['runs']:
        B, P = [e['xy'][0] for e in r['log']], [e['xy'][1] for e in r['log']]
        away += [b[1] for b in B if b]
        for t in range(2, len(B) - 3):
            for gap in (0, 1):                                    # a turn at a wall, seen whole (gap 0) or across a one-decision blink (gap 1)
                i = [t - 2, t - 1, t + gap, t + gap + 1]
                if any(B[j] is None for j in i) or (gap and B[t] is not None):
                    continue
                a0, a, b, b1 = (B[j][1] for j in i)
                v = a - a0
                if v == b - b1 and abs(v) in (2, 4) and sgn(B[i[1]][0] - B[i[0]][0]) == sgn(B[i[3]][0] - B[i[2]][0]) and (min(a, b) < 10 or max(a, b) > 150):
                    (top if v < 0 else bot)[(a + b + (1 + gap) * v) / 2] += 1
            if all(B[t - 2:t + 3]):
                x = [b[0] for b in B[t - 2:t + 3]]
                if x[1] > x[0] and x[2] > x[1] and x[3] <= x[2] and x[4] < x[3]:
                    right_[(x[2] + x[3] + 2) / 2] += 1
                    if P[t]:
                        reach.append(abs(B[t][1] - P[t][1]))
                if x[1] < x[0] and x[2] < x[1] and x[3] >= x[2] and x[4] > x[3]:
                    left[(x[2] + x[3] - 2) / 2] += 1
    print('true place down of the ball: smallest', min(away), 'largest', max(away), '(the centre of what is seen of it)')
    for name, c in (('top wall', top), ('bottom wall', bot), ('left paddle', left), ('right paddle (ours)', right_)):
        print(f'the ball\'s centre turns at the {name} at:', ', '.join(f'{k:g} ({n})' for k, n in c.most_common(4)), 'of', sum(c.values()))
    reach.sort()
    print('returned balls:', len(reach), '| ball to the paddle\'s middle at the last decision before the turn: middle one', reach[len(reach) // 2], '99%', quant(reach, .99), 'largest', reach[-1])


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else 'all'
    d = json.load(open('results/exp289/whole.json'))
    if which == 'places':
        return places(d)
    rule = Rule(d['program'])
    games = [(r['seed'], read(r)) for r in d['runs']]
    n = sum(len(L) for _, L in games)
    print('exp296: replay of', n, 'recorded decisions of', len(games), 'whole Pong games (results/exp289/whole.json), two game frames apart. Open loop: scores on recorded frames, not games.')
    print('ball there', sum(e['b'] is not None for _, L in games for e in L), '| read when there', sum(e['b'] is not None and e['zb'] is not None for _, L in games for e in L),
          '| read when not there', sum(e['b'] is None and e['zb'] is not None for _, L in games for e in L),
          '| away for one decision (blink at the top wall)', sum(L[t]['b'] is None and L[t - 1]['b'] is not None and L[t + 1]['b'] is not None for _, L in games for t in range(1, len(L) - 1)))
    if which == 'try' or (which == 'rules' and 'try' in sys.argv):
        games = games[:1]
        print('SETTINGS, on game', games[0][0], 'only')
    if which in ('rest', 'table', 'reset') or (which == 'rules' and 'try' not in sys.argv):
        games = games[1:]
        print('THE THREE GAMES the settings were not chosen on:', [gi for gi, _ in games])
    M = methods(which)
    S, check = replay(games, M, rule)
    print('check of this file\'s copy of the program: the button from the recorded digits and cells is the recorded `own` in', pc(check['own, same'], check['own, n']).strip(),
          '% | from the true places it is the recorded `colours` in', pc(check['colours, same'], check['colours, n']).strip(), '% of', check['colours, n'])
    print('recorded: the button from the model\'s digits (`own`) is that from the true places (`colours`) in', pc(check['own is colours'], check['colours, n']).strip(), '% of those')
    if which in ('table', 'reset', 'rules'):
        print('\n| | table entries | speed down exact | within 1 px, 2 decisions after a wall | 2 after a paddle | crossing within 2 | within 4 | button | has a range, 1 to 50 to go | truth inside it (promise 99) |\n|---|' + '---:|' * 9)
        for name, cls, kw, _, _ in M:
            sc = S[name]
            wr = [(d, r) for b in EARLY[:-1] for d, r in sc.cross[b]]
            ok = [(d, r) for d, r in wr if r is not None]
            print(f'| {name} | {cls(straight, **kw).entries if issubclass(cls, Tab) else "-"} | ' + ' | '.join(sc.pc(k).strip() for k in (('down', 'all', 'exact'), ('down', 'lag', 'wall', 2), ('down', 'lag', 'paddle', 2),
                  ('paddle', 'all', 2), ('paddle', 'all', 4), ('button', 'pad as today'))) + f' | {pc(len(ok), len(wr)).strip()} | {pc(sum(d <= r for d, r in ok), len(ok)).strip()} |')
        if which == 'rules':
            for ax in ('down', 'across'):
                print(f'\ncounts by kind of event, from the truth, for the place {ax}. ' + events.__doc__.split('truth. ')[1].replace('\n   ', ''))
                print('\n| | ' + ' | '.join(f'{title}: n | ' + ' | '.join(outs) for _, title, outs in EVENTS) + ' |\n|---|' + '---:|' * sum(len(o) + 1 for _, _, o in EVENTS))
                for name, cls, kw, _, _ in M:
                    if issubclass(cls, Tab):
                        c = S[name].c
                        print(f'| {name} | ' + ' | '.join(str(c['event', ax, k, o]) for k, _, outs in EVENTS for o in ('n',) + outs) + ' |')
        if which == 'reset':
            print('\nthe reset line (at a level under 6): how often it runs, per 100 readings; of those, the truth had not turned (its speed did not change in the last 2 decisions), %; '
                  'of those, the speed held was right within 1 pixel (a good speed thrown away), %\n')
            print('| | down: resets per 100 | truth had not turned | of those, speed was right | across: resets per 100 | truth had not turned | of those, speed was right | down, not turned: by level 1..5 | by size 0..9 px |\n|---|' + '---:|' * 8)
            for name, cls, kw, _, _ in M:
                if kw.get('big'):
                    c, line = S[name].c, ''
                    for ax in ('down', 'across'):
                        n = sum(c['fire', ax, k] for k in ('turned', 'not turned', 'ball back'))
                        line += f' {100 * n / c["read", ax]:.2f} | {pc(c["fire", ax, "not turned"], n).strip()} | {pc(c["fire", ax, "speed was right"], c["fire", ax, "not turned"]).strip()} |'
                    print(f'| {name} |' + line + ' ' + ' '.join(str(c['fire', 'down', 'not turned, level', w]) for w in range(1, 6)) + ' | ' + ' '.join(str(c['fire', 'down', 'not turned, size', k]) for k in range(10)) + ' |')
        return
    table(S, M)
    names = [m[0] for m in M]
    pick = lambda *pre: [n for n in names if n[:2] in pre]
    if which == 'try':
        offsets(S, pick('1 ', '4r', '4s', '5r', '5s')[:5])
        for n in pick('5r', '5s')[:2]:
            print(f'\n-- {n.strip()}: crossing error by the cell w and decisions to go: n, 50%, 95%, 99%')
            for w in sorted({k[1] for k in S[n].cross if type(k) is tuple and k[0] == 'w'}):
                print(f'  w={w}: ' + ' | '.join(f'{b[0]}-{b[1]}: {len(e)} {quant(e, .5):.1f} {quant(e, .95):.1f} {quant(e, .99):.1f}' for b in EARLY for e in [sorted(S[n].cross['w', w, b])] if e))
        return
    for n in pick('5r', '5s'):
        cells(S, n)
    cells(S, pick('4r')[0], (.1, .2, .5, 1., 2.))
    cells(S, pick('3r')[0])
    offsets(S, pick('1 ', 'x ', '3b', '3r', '4b', '4r', '4s', '5 ', '5r', '5s'))
    stays(S, pick('4r', '4s', '5r', '5s'))
    for n in pick('5r', '4r', '3r'):
        plans(S, n)


if __name__ == '__main__':
    main()
