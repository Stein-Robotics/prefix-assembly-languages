"""exp255: how many crossings are possible in Freeway? Colour detector, diagnostic only, development starts 26000-26005.

plan     breadth-first search over (time, height) with every car carried forward at its measured speed
look H   go up if the next H frames going up are clear, else stay if 4 frames of staying are clear, else go down
up       always up
Prediction: plan reaches 30 or more; look with H near 16-24 gets most of it; both beat always up (21-22).
"""
from exp246_env import *
import sys
root = Path('results/exp255')
root.mkdir(exist_ok=True, parents=True)
TOPS = [27 + 16 * i for i in range(10)]              # car rows top..top+9
V = [-.2, -.25, -1 / 3, -.5, -1., 1., .5, 1 / 3, .25, .2]
YEL = (252, 252, 84)


def yellow(f):
    return (f[..., 0] == YEL[0]) & (f[..., 1] == YEL[1]) & (f[..., 2] == YEL[2])


class Sense:
    def __init__(self, f):
        m = yellow(f)[180:196, 40:56]
        ys, xs = np.nonzero(m)
        self.sprite = m[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        self.x0 = 40 + int(xs.min())
        self.h, self.w = self.sprite.shape
        self.line = yellow(f)[:, self.x0:self.x0 + self.w].copy()
        self.line[180:196] = False

    def __call__(self, f):
        m = yellow(f)[:, self.x0:self.x0 + self.w]
        clean = m & ~self.line
        s = [(clean[y:y + self.h] & self.sprite).sum() - (m[y:y + self.h] & ~self.sprite & ~self.line[y:y + self.h]).sum()
             for y in range(12, 200 - self.h)]
        y = 12 + int(np.argmax(s))
        cars = []
        for t in TOPS:
            col = np.flatnonzero((f[t:t + 10, 8:160] == 0).all(-1).any(0))    # the black wheels
            cars.append(None if not len(col) else (8 + int(col[0]), 8 + int(col[-1])))
        return y, cars


def danger(sense, cars, t, y, m):
    """Is height y (sprite top) hit at time t? m = margin in columns."""
    for top, v, c in zip(TOPS, V, cars):
        if c and y + sense.h > top and y < top + 10:
            if c[1] + v * t + 1 + m >= sense.x0 and c[0] + v * t - 1 - m <= sense.x0 + sense.w - 1:
                return True
    return False


def choose(kind, sense, y, cars, k, H, m):
    if kind == 'up':
        return 2
    if kind == 'look':
        if not any(danger(sense, cars, t, max(12, y - t), m) for t in range(1, H + 1)):
            return 2
        if not any(danger(sense, cars, t, y, m) for t in range(1, k + 3)):
            return 0
        return 5 if not any(danger(sense, cars, t, min(187, y + t), m) for t in range(1, k + 3)) else 2
    T, goal, bits = 420, 14, 188
    full = (1 << bits) - 1
    free = []
    for t in range(1, T):
        b = 0
        for top, v, c in zip(TOPS, V, cars):
            if c:
                a = c[0] + v * t
                a = (a - 8) % 160 + 8 if not 0 <= a <= 160 else a
                if a + (c[1] - c[0]) + 1 + m >= sense.x0 and a - 1 - m <= sense.x0 + sense.w - 1:
                    lo, hi = max(0, top - sense.h + 1), min(bits - 1, top + 9)
                    b |= ((1 << (hi - lo + 1)) - 1) << lo
        free.append(full & ~b)
    best = (T + 1, 0)
    for act, d in ((2, -1), (0, 0), (5, 1)):
        p, ok = y, True
        for t in range(k):
            p = min(bits - 1, max(goal, p + d))
            if not free[t] >> p & 1:
                ok = False
                break
        if not ok:
            continue
        r = 1 << p
        for t in range(k, T - 1):
            if r & ((1 << (goal + 1)) - 1):
                best = min(best, (t, {2: 0, 0: 1, 5: 2}[act]))
                break
            r = (r | r >> 1 | r << 1) & free[t]
            if not r:
                break
    return (2, 0, 5)[best[1]]


def play(kind, seed, k=4, H=16, m=1):
    e = start('freeway', seed)
    f = e.getScreenRGB()
    sense = Sense(f)
    score = n = hits = 0
    last, times = None, []
    while not e.game_over():
        y, cars = sense(e.getScreenRGB())
        if last is not None and y > last + k + 1 and last > 30:
            hits += 1
        last = y
        a = choose(kind, sense, y, cars, k, H, m)
        for _ in range(k):
            r = e.act(a)
            n += 1
            if r:
                score += r
                times.append(n)
            if e.game_over():
                break
    return dict(kind=kind, k=k, H=H, m=m, seed=seed, score=score, hits=hits, frames=n, gaps=np.diff([0] + times).tolist())


if __name__ == '__main__':
    seed = int(sys.argv[1])
    out, t0 = [], time.time()
    for kind, kw in [('up', {}), ('plan', dict(k=4, m=1)), ('plan', dict(k=4, m=3)), ('plan', dict(k=2, m=2))] + \
                    [('look', dict(H=H, m=2)) for H in (8, 12, 16, 20, 24, 32)]:
        r = play(kind, seed, **kw)
        out.append(r)
        print(kind, kw, seed, r['score'], 'hits', r['hits'], 'fastest', min(r['gaps'], default=0), round(time.time() - t0, 1))
        (root / f'ceiling-{seed}.json').write_text(json.dumps(out))
    print('DONE')
