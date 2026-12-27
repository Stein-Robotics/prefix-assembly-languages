"""Short clips of random moving shapes with the truth for every frame. For training and testing the visual language.
General on purpose: nothing here is measured from a game. Ranges are wide so that a game should fall inside them.
clip(seed) -> (frames uint8 [T, H, W, 3], things). Each thing has shape, colour, size (h, w), motion, and per frame:
box centre x, y; vx, vy (movement since the last frame, None after a jump); seen = share of its pixels not covered or off screen (0 = hidden, gone or blinking).
Frames are exact truth plus optional camera noise. Run  python -m wsp.scenes sheet.png  to check itself and draw examples.
Cases for the look lines (two frames, a question, its truth, twins): wsp/looks.py, checked by the same command (sheet-looks.png)."""
import colorsys, sys
import numpy as np

COLOURS = dict(red=(0, .85, .85), orange=(.08, .9, .95), yellow=(.15, .85, .95), green=(.33, .75, .75), cyan=(.5, .7, .9), blue=(.61, .8, .9), purple=(.77, .65, .8), pink=(.92, .45, .95), white=(0, 0, .97), grey=(0, 0, .55))
SHAPES = 'block disc ring cross triangle sprite'.split()
MOTIONS = 'still straight bounce wrap turn stopgo speedup'.split()


def shade(r, name):
    h, s, v = COLOURS[name]
    j = lambda a, w: a + r.uniform(-w, w)
    return np.array(colorsys.hsv_to_rgb(j(h, .02) % 1, np.clip(j(s, .1), 0, 1) if s else 0, np.clip(j(v, .06), 0, 1))) * 255


def mask(r, shape, h, w):
    y, x = np.mgrid[:h, :w]
    a, b = (y + .5) / h * 2 - 1, (x + .5) / w * 2 - 1
    d = a * a + b * b
    if shape == 'block':
        return np.ones((h, w), bool)
    if shape == 'disc':
        return d <= 1.05
    if shape == 'ring':
        return (d <= 1.05) & (d >= .3)
    if shape == 'cross':
        return (abs(a) <= .36) | (abs(b) <= .36)
    if shape == 'triangle':
        return abs(b) <= (a + 1.15) / 2
    k = r.random((6, 3)) < .62                                   # sprite: random blocks, mirrored left to right
    k[:, 2] |= ~k.any(1)
    k = np.concatenate([k, k[:, ::-1]], 1)
    return k[np.minimum(y * 6 // h, 5), np.minimum(x * 6 // w, 5)]


def quarters(H, W, margin=8):
    """Four overlapping views for a closer look: (top, left, height, width) and which half of the picture each one answers for.
    Each view reaches `margin` pixels past its own quarter, so a thing up to twice that size is whole in the view that answers for its centre."""
    h, w = H // 2 + margin, W // 2 + margin
    return [(t * (H - h), l * (W - w), h, w, t, l) for t in (0, 1) for l in (0, 1)]


def background(r, H, W):
    base = shade(r, r.choice(list(COLOURS))) * r.uniform(0, .75)
    img = np.broadcast_to(base, (H, W, 3)).copy()
    kind = r.choice(['flat', 'bands', 'columns', 'walls', 'speckle'], p=[.3, .2, .15, .2, .15])
    other = np.clip(base + r.uniform(-60, 60, 3), 0, 255)
    if kind in ('bands', 'columns'):
        n = int(r.integers(6, 40))
        on = np.arange(H if kind == 'bands' else W) // n % 2 == 1
        img[on if kind == 'bands' else (slice(None), on)] = other
    elif kind == 'walls':
        for _ in range(int(r.integers(2, 9))):
            h, w = r.integers(3, 50, 2)
            y, x = r.integers(0, H), r.integers(0, W)
            img[y:y + h, x:x + w] = other
    elif kind == 'speckle':
        img[r.random((H, W)) < r.uniform(.002, .02)] = other
    return img, kind


def move(r, kind, p, v, half, size, t, plan):
    """One axis, one frame. Returns place, speed, and whether it jumped (wrapped)."""
    if kind == 'still':
        return p, 0., False
    if kind == 'stopgo':
        return (p + v if (t + plan) // 6 % 2 else p), v, False
    if kind == 'turn' and t == 4 + plan % 8:
        v = -v
    if kind == 'speedup':
        v *= 1.08
    p += v
    if kind == 'wrap' and not -half <= p <= size + half:
        return p - np.sign(v) * (size + 2 * half), v, True
    if kind == 'bounce':
        if p < half:
            return 2 * half - p, abs(v), False
        if p > size - half:
            return 2 * (size - half) - p, -abs(v), False
    return p, v, False


def clip(seed, T=16, H=192, W=160, count=(1, 9), side=(2, 40), speed=8., noise=6., twins=.3, blink=.08, scroll=.15):
    r = np.random.default_rng(seed)
    back, kind = background(r, H, W)
    pan = r.integers(-3, 4, 2) if r.random() < scroll else np.zeros(2, int)
    things = []
    for i in range(int(r.integers(count[0], count[1] + 1))):
        if things and r.random() < twins:                        # same look as an earlier one, so it can only be told apart by place or motion
            a = things[int(r.integers(len(things)))]
            look = {k: a[k] for k in ('shape', 'colour', 'h', 'w', '_m', '_c')}
        else:
            h, w = (int(round(np.exp(r.uniform(np.log(side[0]), np.log(side[1]))))) for _ in 'hw')
            s = str(r.choice(SHAPES)) if min(h, w) >= 5 else 'block'
            c = str(r.choice(list(COLOURS)))
            while True:                                          # must differ from the background's main colour
                rgb = shade(r, c)
                if abs(rgb - np.median(back.reshape(-1, 3), 0)).max() > 45:
                    break
                c = str(r.choice(list(COLOURS)))
            look = dict(shape=s, colour=c, h=h, w=w, _m=mask(r, s, h, w), _c=rgb)
        h, w = look['h'], look['w']
        th = dict(look, id=i, motion=str(r.choice(MOTIONS)), x=[], y=[], vx=[], vy=[], seen=[])
        p, v, plan, blinks = [r.uniform(w / 2, W - w / 2), r.uniform(h / 2, H - h / 2)], list(r.uniform(-speed, speed, 2) * r.choice([.25, .5, 1])), int(r.integers(0, 12)), r.random() < blink
        th['_path'] = []
        for t in range(T):
            jump = False
            if t:
                for k, (half, size) in enumerate(((w / 2, W), (h / 2, H))):
                    p[k], v[k], j = move(r, th['motion'], p[k], v[k], half, size, t, plan)
                    jump |= j
            th['_path'].append((int(round(p[0] - w / 2)), int(round(p[1] - h / 2)), jump, not (blinks and t % 2)))
        things.append(th)
    frames = np.empty((T, H, W, 3), np.uint8)
    for t in range(T):
        img = np.roll(back, tuple(pan * t), (0, 1)).copy()
        owner = np.full((H, W), -1)
        for th in things:                                        # later things cover earlier ones
            x, y, _, on = th['_path'][t]
            if not on:
                continue
            y0, x0, y1, x1 = max(y, 0), max(x, 0), min(y + th['h'], H), min(x + th['w'], W)
            if y0 < y1 and x0 < x1:
                m = th['_m'][y0 - y:y1 - y, x0 - x:x1 - x]
                img[y0:y1, x0:x1][m] = th['_c']
                owner[y0:y1, x0:x1][m] = th['id']
        for th in things:
            x, y, jump, _ = th['_path'][t]
            old = th['_path'][t - 1] if t else None
            th['x'].append(x + th['w'] / 2)
            th['y'].append(y + th['h'] / 2)
            th['vx'].append(None if jump or not t else x - old[0])
            th['vy'].append(None if jump or not t else y - old[1])
            th['seen'].append(float((owner == th['id']).sum() / th['_m'].sum()))
        frames[t] = np.clip(img + r.normal(0, r.uniform(0, noise), img.shape), 0, 255)
    return frames, [{k: v for k, v in th.items() if k[0] != '_'} for th in things], dict(background=kind, pan=pan.tolist())


def check(n=300):
    from collections import Counter
    c, off, late = Counter(), 0, 0
    for s in range(n):
        f, things, info = clip(s, noise=0.)
        g, _, _ = clip(s, noise=0.)
        assert (f == g).all(), 'same seed, same clip'
        c[info['background']] += 1
        for th in things:
            c[th['shape']] += 1; c[th['motion']] += 1; c[th['colour']] += 1
            c['hidden frames'] += sum(z < .05 for z in th['seen']); c['partly'] += sum(.05 <= z < .95 for z in th['seen']); c['clear'] += sum(z >= .95 for z in th['seen'])
    # independent check of the labels: one block on an unmoving flat ground, found by its pixels
    done = 0
    for s in range(n * 4):
        f, (th,), info = clip(s, noise=0., count=(1, 1), blink=0., scroll=0.)
        if info['background'] != 'flat' or th['shape'] != 'block':
            continue
        for t in range(len(f)):
            if th['seen'][t] < .999:
                continue
            y, x = np.nonzero((f[t] != np.median(f[t].reshape(-1, 3), 0).astype(np.uint8)).any(-1))
            assert abs((x.min() + x.max() + 1) / 2 - th['x'][t]) < .01 and abs((y.min() + y.max() + 1) / 2 - th['y'][t]) < .01, (s, t)
            done += 1
    print(dict(c)); print('places checked against pixels', done)


if __name__ == '__main__':
    from PIL import Image
    check()
    rows = [np.concatenate([clip(s)[0][t] for t in (0, 3, 6, 9)], 1) for s in range(1000, 1006)]
    Image.fromarray(np.concatenate([np.concatenate(rows[:3], 0), np.concatenate(rows[3:], 0)], 1)).save(sys.argv[1])
    from wsp import looks                                        # the look lines' cases (questions, truth, twins) have their own check and sheet
    looks.check(int(sys.argv[2]) if len(sys.argv) > 2 else 2000)
    looks.sheet(sys.argv[1].replace('.png', '-looks.png'), range(1000, 1006))
    print('DONE')
