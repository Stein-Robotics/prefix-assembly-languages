"""exp316, step 1: plain Python plays Pong to frame 65,100: the dumb strategies, the program with exact eyes, and the program with erring eyes drawn from the model's own 24,000 played decisions (exp309). CPU only, no model.
A LABELLED HARNESS CHECK, NEVER THE MODEL'S SCORE. Python does everything here: emulator, true places by the game's colours, answers, rows, buttons.
Args: <run> <file> <first> <count> <cap> <arm+arm+...>    results/exp316/<file>.json, only the games not yet in it; prints the table when all are there
Arms: still            no button at all
      random           one of the three buttons, drawn anew each decision
      up               UP all the time (what a bare model that always says UP would do)
      follow3          the ball's row, no speed: ball more than 3 / 2 pixels above / below the paddle's middle -> UP / DOWN (the program's own CUT -3 2), exact places; no ball: nothing
      follow0, follow8 the same with a dead zone of 0 and of 8 pixels
      follow3-played   follow3 with the erring eyes
      exact            pong-save-whole.pal, exact places in steps
      played           the same with the erring eyes: the thing's true place gets an error drawn among the played answers of the same thing at the same place inside the image token (paddle whole and partly hidden apart), `none` and far answers included
      played-slips     and with exp309's share of decisions whose button is not the one the model's own digits call for (1.50%: half of them no button, half another button)
      fine             played, with the error drawn by the exact pixel row inside the token (RULE below) and the step across; a case under 20 answers gives way to the case of `played`; a thing that has not moved keeps its last error
      logN             trial 3, the last: fine, but a thing that has not moved keeps its last answer only as often as in the played log (paddle near 2,809 of 3,649, far 28 of 47; ball 9 of 22; `none` 0 of 1), else a fresh one; N as in harshN.
                       Why: `fine` kept a `none` for the paddle at the top wall for ever: no paddle, so WAIT, so the paddle stands still, so `none` again (1,383 decisions in one stand; the longest in the played log is 8 with a far answer)
      harshN           fine, and in N% of the looks at a ball one step more, up or down, on its row
      speedtrue-<eyes> <eyes>, but the ball's speed is the one of the true rows (the saved row is set by hand); every place stays as read
      speedread-<eyes> every place exact, the ball's speed the one of the rows as <eyes> read them
A seventh argument <draws> plays every start that often, each time with other draws (random numbers seeded by start, arm, draw).
Beside the points: how often the button is the one from the true digits (exp309: 68.5%), and points lost and won."""
import sys
ARGS = sys.argv[1:]
sys.argv = [sys.argv[0], 'e316', '-']
import exp289_pong as X
from exp246_env import start
import json, random, re, time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path
import numpy as np
W, OUT, clock = X.W, Path('results/exp316'), time.time()
PROGRAM = Path('writeup/one-machine/programs/pong-save-whole.pal')
step_of = lambda xy: (min(79, int(xy[0] / 2)), min(79, int(xy[1] / 2.625)))


def pools():
    """thing -> place inside the token -> played answers: None, ('by', across, down) or, over 8 steps off, ('at', across, down)"""
    out = dict(ball={}, pad={}, hid={})
    for r in json.loads(Path('results/exp309/e309pongc.json').read_text())['runs']:
        for l in r['log']:
            for k, t in enumerate(('ball', 'pad')):
                if l['xy'][k]:
                    x, y = step_of(l['xy'][k])
                    d = l[t]
                    kind = 'hid' if t == 'pad' and l['seen'][1] < 16 else t
                    if d[0] is None:
                        a = None
                    else:
                        u, v = d[0] * 10 + d[1], d[3] * 10 + d[4]
                        a = ('at', u, v, d[2], d[5]) if max(abs(u - x), abs(v - y)) > 8 else ('by', u - x, v - y, d[2], d[5])
                    out[kind].setdefault((x % 10, y % 10), []).append(a)
                    FINE[kind].setdefault(place(l['xy'][k]), []).append(None if d[0] is None else ('to', *spot_of(d)) if a[0] == 'at' else ('off', spot_of(d)[0] - l['xy'][k][0], spot_of(d)[1] - l['xy'][k][1]))
    return out


FINE = dict(ball={}, pad={}, hid={})
TOKEN = 210 / 8                                                    # rows of pixels in one image token
spot_of = lambda d: ((d[0] * 10 + d[1] + (d[2] + .5) / 4) * 2, (d[3] * 10 + d[4] + (d[5] + .5) / 4) * 2.625)      # six digits -> pixels
place = lambda xy: (step_of(xy)[0] % 10, int(xy[1] % TOKEN))       # RULE of `fine`: whole rows of pixels inside the token. Trial 1 carried the error over in whole steps (ball within 2 pixels 82.9%, the model 96.0: a case mixes rows on both sides of a step's border); trial 2 in pixels


POOL = pools()
CELL = {k: {(a, b): min(o, key=lambda c: (abs(c[0] - a) + abs(c[1] - b), c)) for a in range(10) for b in range(10)} for k, o in POOL.items()}


def err(kind, xy, rng):
    x, y = step_of(xy)
    return put(rng.choice(POOL[kind][CELL[kind][x % 10, y % 10]]), xy)


def put(a, xy):
    x, y = step_of(xy)
    return None if a is None else (a[1], a[2]) if a[0] == 'at' else (min(79, max(0, x + a[1])), min(79, max(0, y + a[2])))


class Fine:
    """the erring eyes of `fine` and `harshN`: thing by thing, with the last error kept while the thing stands still"""
    def __init__(self, more, keep=True):
        self.more, self.keep, self.last = more, keep, {}

    def again(self, k, a, rng):
        return self.keep is True or a is not None and rng.random() < (9 / 22 if k == 'ball' else 28 / 47 if a[0] == 'to' else 2809 / 3649)

    def __call__(self, k, kind, xy, rng):
        if k in self.last and self.last[k][0] == (kind, xy) and self.again(k, self.last[k][1], rng):
            a = self.last[k][1]
        else:
            have = FINE[kind].get(place(xy), [])
            if len(have) < 20:                                     # the case of `played`: every row of pixels of the same step
                x, y = CELL[kind][step_of(xy)[0] % 10, step_of(xy)[1] % 10]
                have = [a for (u, v), z in FINE[kind].items() if u == x and int(v / 2.625) == y for a in z] or have or sum(FINE[kind].values(), [])
            a = rng.choice(have)
        self.last[k] = (kind, xy), a
        if a is None:
            return None, False
        x, y = a[1:] if a[0] == 'to' else (xy[0] + a[1], xy[1] + a[2])
        s = step_of((max(0, x), max(0, y)))
        if k == 'ball' and self.more and rng.random() < self.more:
            up = rng.choice((-1, 1))
            s, y = (s[0], min(79, max(0, s[1] + up))), y + up * 2.625
        return s, max(abs(x - xy[0]), abs(y - xy[1])) <= 2


def one(job):
    arm, seed, cap, draw = job
    t, e, rng = time.time(), start('pong', seed), random.Random(f'{seed} {arm}' + (f' {draw}' if draw else ''))
    kind_of_eyes = arm.split('-')[-1]
    m = re.fullmatch(r'(fine|harsh|log)(\d*)', kind_of_eyes)
    fine = Fine(int(m[2] or 0) / 100, m[1] != 'log') if m else None
    ball_true = ball_read = None
    W.SOURCE = PROGRAM
    p = W.program(random.Random(0))
    cells, true, n = X.fresh(p), X.fresh(p), Counter()
    r = dict(arm=arm, seed=seed, cap=cap, draw=draw, frames=0, score=0, done=False, events=[])
    six = lambda s: X.SEEN if s is None else [s[0] // 10, s[0] % 10, 0, s[1] // 10, s[1] % 10, 0]
    while not r['done'] and r['frames'] < cap:
        a = e.getScreenRGB()
        at, seen = W.spot(a[34:194])
        at = {k: v and (v[0], v[1] + 34) for k, v in at.items()}
        exact = {k: v and step_of(v) for k, v in at.items()}
        eyes = exact
        if 'played' in arm:
            eyes = {k: v and err('hid' if k == 'pad' and seen['pad'] < 16 else k, v, rng) for k, v in at.items()}
        if fine:
            eyes = {}
            for k, v in at.items():
                eyes[k], a = fine(k, 'hid' if k == 'pad' and seen['pad'] < 16 else k, v, rng) if v else (None, None)
                if v:
                    n[k] += 1; n[k + ' near'] += a
        read, was = eyes['ball'], None
        if arm.startswith('speed'):                                # the row that is saved is chosen so that row now less row saved is the move wanted
            from_, move = (read, (exact['ball'], ball_true)) if 'speedtrue' in arm else (exact['ball'], (read, ball_read))
            if 'speedread' in arm:
                eyes = exact
            if from_ and all(move):
                was = divmod(from_[1] - (move[0][1] - move[1][1]), 10)
            c1, c2 = (p['names'][x] for x in ('was1', 'was2'))
            cells[c1], cells[c2] = was or (None, None)
        ball_true, ball_read = exact['ball'], read
        if arm in ('still', 'random', 'up'):
            slot = dict(still=2, up=1).get(arm) or rng.choice((1, 2, 3))
        elif arm.startswith('follow'):
            slot = 2
            if eyes['ball'] and eyes['pad']:
                d, z = (eyes['ball'][1] - eyes['pad'][1]) * 2.625, int(arm[6])
                slot = 1 if d < -z else 3 if d > (2 if z == 3 else z) else 2
        else:
            slot, end, _ = X.right(p, cells, X.things(p, {k: six(v) for k, v in eyes.items()}))
            cells = X.carry(p, end)
            want, end, _ = X.right(p, true, X.things(p, {k: six(v) for k, v in exact.items()}))
            true = X.carry(p, end)
            n['decisions'] += 1
            n['as true'] += slot == want
            if arm.endswith('slips') and rng.random() < .015:
                slot = None if rng.random() < .5 else rng.choice([s for s in (1, 2, 3) if s != slot])
        X.step(e, r, slot, cap)
    ev = [v for _, v in r.pop('events')]
    return dict(r, plus=sum(v > 0 for v in ev), minus=sum(v < 0 for v in ev), n=dict(n), seconds=round(time.time() - t, 1))


def table(runs):
    for a in dict.fromkeys(r['arm'] for r in runs):
        z = [r for r in runs if r['arm'] == a]
        f, g = np.array([r['plus'] for r in z]), np.array([r['minus'] for r in z])
        s = f.sum() / max(1, (f + g).sum())
        se = float(np.sqrt(((f - s * (f + g)) ** 2).sum() * len(z) / max(1, len(z) - 1)) / max(1, (f + g).sum()))      # ratio of sums, games as the units
        d, k = sum(r['n'].get('decisions', 0) for r in z), sum(r['n'].get('as true', 0) for r in z)
        print('TABLE', a, 'games', len(z), 'over', sum(r['done'] for r in z), 'won', int((f > g).sum()), 'points', int(f.sum()), int(g.sum()), 'share', round(100 * s, 1), 'se', round(100 * se, 1),
              'mean score', round(float((f - g).mean()), 1), 'frames a point', round(sum(r['frames'] for r in z) / max(1, int((f + g).sum()))), 'points a game', round(float((f + g).mean()), 1), 'button as true digits', round(100 * k / d, 1) if d else None,
              'by draw', round(100 * float(np.std([sum(r['n']['as true'] for r in z if r.get('draw', 0) == x) / sum(r['n']['decisions'] for r in z if r.get('draw', 0) == x) for x in {r.get('draw', 0) for r in z}])), 2) if d else None,
              'within 2 pixels', {q: round(100 * sum(r['n'].get(q + ' near', 0) for r in z) / sum(r['n'].get(q, 0) for r in z), 1) for q in ('ball', 'pad') if any(r['n'].get(q) for r in z)})


if __name__ == '__main__':
    run, name, first, count, cap, arms, draws = (ARGS + ['1'])[:7]
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f'{name}.json'
    runs = json.loads(path.read_text()) if path.exists() else []
    have = {(r['arm'], r['seed'], r['cap'], r.get('draw', 0)) for r in runs}
    todo = [j for a in arms.split('+') for d in range(int(draws)) for s in range(int(first), int(first) + int(count)) if (j := (a, s, int(cap), d)) not in have]
    print('pools', {k: (sum(map(len, o.values())), 'none', sum(a is None for v in o.values() for a in v), 'far', sum(a is not None and a[0] == 'at' for v in o.values() for a in v)) for k, o in POOL.items()}, 'to play', len(todo), flush=True)
    with Pool(2) as pool:
        for i, r in enumerate(pool.imap_unordered(one, todo)):
            runs.append(r)
            if i % 12 == 11:
                path.write_text(json.dumps(runs, default=int))
    path.write_text(json.dumps(runs, default=int))
    print('fine cases', {k: (len(o), 'under 20', sum(len(v) < 20 for v in o.values())) for k, o in FINE.items()})
    table([r for r in runs if r['cap'] == int(cap)])
    print('seconds', round(time.time() - clock)); print('DONE')
