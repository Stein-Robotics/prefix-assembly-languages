"""cross-bound-scenes: how the lamp look reads GENERATED scenes that hold a lit and a dim lamp on a dark box. Needs a GPU and the Atari study beside this folder (places.py). No frame of the game: scripts/crossing_env.py is not imported; the numbers below are the game's description.
Args: sheet                 CPU: 24 scenes to look at -> work/sheet.png
      anchor                GPU: this file's fast reading against exp306's own `answers` on 400 scenes
      read [seconds]        GPU: the sets of PLAN in parts; ends with RESUME or DONE -> results/crossing-pal/bound/scenes/parts/<set>.npz
      table                 -> scenes/table.json, scenes/answers.json (no game figure is opened)
SCENE: 210 by 160. Ground, clutter (0 to 6 things, digit sprites in half) and noise from the generator of practice (wsp/scenes.py background, wsp/looks.py make, digit, draw), nothing of the clutter in or within 3 pixels of the box and the field, but for the conditions:
  below   a thing just under the field (top row 43 to 50, its columns over 60 to 82): half the size of the described car (12 to 20 by 7 to 13, plain), half a `small` thing of the generator; any colour
  line    behind the box, through the field: half an edge between two grounds (rows 16 to 41), half 1 or 2 lines, 1 or 2 pixels thick, solid or dashed, flat in six of ten
  dark    the lit lamp at .45 to .7 of its described brightness (not allowed by the description; a warning, not part of the bound)
  lone    the lit lamp alone, no box and no dim one: the generator's own kind of case (one fit), a second set
Box: grey 10 to 70, 1 or 2 pixels round lamps of 7 to 9 rows by 5 to 7 columns, middles at row 23 and 33 (each moved by -1 to 1) and column 70 (-1 to 1). Lit: the described colour, hue within .02, strength .9 to 1.05, brightness .9 to 1.1; dim: brightness .8 to 1.6 of the described.
SECOND ROUND (added after six pilot sets of the first were read; later than the first): `exact`: the pair and its box as the description gives them, to the pixel and the colour, no noise; ground, clutter and conditions as before. `size`, `place`, `colour`, `box`, `noise`: exact but for that one, which varies as above.
RED scene: upper lit red, lower dim green. GREEN scene: upper dim red, lower lit green. The question on the page: `look small rows 0 6 1 5 cols 3 3 3 7` (or `look tiny`), after 6 to 14 pieces of random program text of a random program (drawn anew for every batch of 48), so that it stands about where it stands in Crossing's programs."""
import colorsys, json, random, sys, time
from pathlib import Path
ARGS, clock = sys.argv[1:], time.time()
from places import ROOT, WORK, atari
atari()
import numpy as np
OUT, H, W, ROWS, COLS = ROOT / 'results/crossing-pal/bound/scenes', 210, 160, (6, 15), (33, 37)
RED, GREEN, RED_OFF, GREEN_OFF = (228, 52, 52), (52, 212, 84), (76, 36, 36), (36, 72, 44)
# set: (condition, side, scenes)
CONDS = {f'b{b}l{l}d{d}': dict(below=b, line=l, dark=d) for d in (0, 1) for b in (0, 1) for l in (0, 1)}
ALLOWED = [c for c in CONDS if c.endswith('d0')]                   # the conditions the description allows
PILOT = [(f'pilot-{c}-{s}', c, s, n) for c in CONDS for s, n in (('red', 2000), ('green', 1000))]
FREE = ('size', 'place', 'colour', 'box', 'noise')
XPILOT = [(f'xpilot-{c}-{s}', f'{c}:exact', s, 2000) for c in ALLOWED for s in ('red', 'green')]
part_ = lambda s: OUT / 'parts' / f'{s}.npz'
PLACES = [(x, y) for x in range(10) for y in range(10)]


def worst_of(pilot):
    """-> the worst allowed condition by the pilot (most red scenes read green; if equal, the highest 99th in a hundred of the chance given to a green row), and how many fresh red scenes it gets: 100,000, or 20,000 if the pilot already shows 5 or more"""
    z = {c: np.load(part_(f'{pilot}-{c}-red')) for c in ALLOWED}
    n = {c: int(green_(z[c]['digits']).sum()) for c in ALLOWED}
    c = max(ALLOWED, key=lambda c: (n[c], float(np.percentile(z[c]['chance'], 99))))
    return c, 100000 if n[c] < 5 else 20000


def plan():
    have = lambda sets: all(part_(p[0]).exists() for p in sets)
    if not have(PILOT): return PILOT
    if not have(XPILOT): return PILOT + XPILOT
    out = PILOT + XPILOT
    for pilot, main, tail in (('xpilot', 'xmain', ':exact'), ('pilot', 'main', '')):
        c, n = worst_of(pilot); order = [c] + [x for x in ALLOWED if x != c]
        out += [(f'{main}-{x}-red', x + tail, 'red', n if x == c else 5000) for x in order]
        if main == 'main': out += [(f'main-{x}-green', x, 'green', 3000) for x in ALLOWED]
    return out + [(f'free-{f}-{s}', f'mix:{f}', s, n) for f in FREE for s, n in (('red', 2000), ('green', 1000))] + [(f'lone-{s}', 'lone', s, 3000) for s in ('red', 'green')] + [(f'tiny-{c}-{s}', c, s, 1000) for c in ALLOWED for s in ('red', 'green')]


green_ = lambda d: (d[:, 0] >= 0) & (d[:, 3] == 1) & (d[:, 4] >= 2) & (d[:, 4] <= 4)


def shade(r, rgb, hue, sat, val):
    h, s, v = colorsys.rgb_to_hsv(*(x / 255 for x in rgb))
    return np.array(colorsys.hsv_to_rgb((h + r.uniform(-hue, hue)) % 1, min(1, s * r.uniform(*sat)), min(1, v * r.uniform(*val)))) * 255


def scene(job):
    """(set, condition, side, number) -> picture, middle of the lit lamp"""
    import zlib
    import wsp.looks as K
    from wsp.scenes import background
    name, cond, side, i = job
    r = np.random.default_rng([117, zlib.crc32(name.encode()), i])
    cond, _, free = cond.partition(':')
    c = CONDS.get(cond, dict(below=int(r.integers(2)), line=int(r.integers(2)), dark=0))
    img, _ = background(r, H, W)
    img, own, wide = img.astype(float), np.full((H, W), -1), r.random() < .7
    look = [K.make(r, (), (2, 40), wide=wide) for _ in range(int(r.integers(0, 7)))]
    if r.random() < .5: look += [K.digit(r, wide=wide) for _ in range(int(r.integers(1, 5)))]
    for t in look:
        for _ in range(20):
            x, y = int(r.integers(0, max(1, W - t['w'] + 1))), int(r.integers(0, max(1, H - t['h'] + 1)))
            if x < 80 and x + t['w'] > 62 and y < 56 and y + t['h'] > 12: continue
            K.draw(img, own, dict(t, id=0), x, y); break
    if c['line']:
        colour = lambda: K.tint(r, str(r.choice(K.C)), wide)
        if r.random() < .5: img[int(r.integers(16, 42)):] = np.clip(img[60, 10] + r.choice([-1, 1]) * r.uniform(20, 90, 3), 0, 255)
        else:
            for _ in range(int(r.integers(1, 3))):
                thick, flat, dash, col = int(r.integers(1, 3)), r.random() < .6, r.random() < .5, colour()
                a = int(r.integers(16, 42 - thick)) if flat else int(r.integers(66, 76 - thick))
                on = np.ones(W if flat else H, bool)
                if dash: n, m = int(r.integers(2, 13)), int(r.integers(2, 13)); on = np.arange(len(on)) % (n + m) < n
                if flat: img[a:a + thick, on] = col
                else: img[on, a:a + thick] = np.asarray(col)
    if c['below']:
        t = K.make(r, ('small',), (3, 14), wide=wide)
        if r.random() < .5: h, w = int(r.integers(7, 14)), int(r.integers(12, 21)); t = dict(t, h=h, w=w, _m=np.ones((h, w), bool))
        K.draw(img, own, dict(t, id=0), int(r.integers(61 - t['w'], 82)), int(r.integers(43, 51)))
    vary = lambda what: free in ('', what)
    lh, lw = int(r.integers(7, 10)), int(r.integers(5, 8))
    if not vary('size'): lh, lw = 8, 6
    x, ys = int(round(70 + r.integers(-1, 2) - lw / 2)), [int(round(m + r.integers(-1, 2) - lh / 2)) for m in (23, 33)]
    if not vary('place'): x, ys = int(round(70 - lw / 2)), [int(round(m - lh / 2)) for m in (23, 33)]
    if ys[1] < ys[0] + lh: ys[1] = ys[0] + lh
    lit, k = (.45, .7) if c['dark'] else (.9, 1.1), int(side == 'green')
    if cond != 'lone':
        a, b, d, e = (int(v) for v in r.integers(1, 3, 4))
        grey = r.uniform(10, 70)
        if not vary('box'): a, b, d, e, grey = 2, 2, 1, 1, 36
        img[ys[0] - a:ys[1] + lh + b, x - d:x + lw + e] = grey
    for n, y in enumerate(ys):
        if n != k and cond == 'lone': continue
        colour = shade(r, (RED, GREEN)[n], .02, (.9, 1.05), lit) if n == k else shade(r, (RED_OFF, GREEN_OFF)[n], .02, (.9, 1.05), (.8, 1.6))
        img[y:y + lh, x:x + lw] = colour if vary('colour') else (((RED, GREEN) if n == k else (RED_OFF, GREEN_OFF))[n])
    img = np.clip(img + (r.normal(0, r.uniform(0, 6), img.shape) if vary('noise') else 0), 0, 255).astype(np.uint8)
    return img, (x + lw / 2, ys[k] + lh / 2)


def sheet():
    from PIL import Image
    jobs = [('sheet', c, s, i) for i in range(2) for c in [*CONDS][:4] + ['b1l1d1', 'lone'] for s in ('red', 'green')]
    t = [scene(j)[0].repeat(2, 0).repeat(2, 1) for j in jobs]
    Image.fromarray(np.vstack([np.hstack(t[k:k + 8]) for k in (0, 8, 16)])).save((WORK.mkdir(parents=True, exist_ok=True), WORK / 'sheet.png')[1]); print('DONE')


class Reader:
    def __init__(self):
        sys.argv = ['x', 'ask', 'ask', 'step3000']
        import exp307_score as X
        self.X, self.M, self.F6, self.torch = X, X.M, X.F6, X.torch
        self.q = X.M.machine('step3000')

    def feats(self, imgs, words):
        torch, q = self.torch, self.q
        bag = torch.tensor(np.concatenate([self.F6.bag(words), self.F6.fbag(ROWS, COLS)]), device='cuda')
        out = []
        for a in range(0, len(imgs), 16):
            x = torch.tensor(np.stack(imgs[a:a + 16]), device='cuda').permute(0, 3, 1, 2).float() / 127.5 - 1
            x = torch.nn.functional.interpolate(x, size=(512, 512), mode='nearest').to(q.v.dtype)
            out.append(q.look(x, bag[None].expand(len(x), -1)))
        return torch.cat(out)

    def read(self, imgs, mids, words, seed, before=None, prog=None):
        """-> six digits a scene (-1 none; the sixth is the first guess's), chance given to a green row"""
        torch, q, F6, R = self.torch, self.q, self.F6, self.X.R
        f, n = self.feats(imgs, words), len(imgs)
        rng = random.Random(f'117 page {seed}')
        prog = prog or R.draw(rng, 90)
        case = dict(words=words, rows=ROWS, cols=COLS)
        heads = [F6.head(q, random.Random(2990000 + seed * 48 + i) if before else rng, prog, case, before or rng.randint(6, 14)) for i in range(n)]
        guess = [list(self.X.P.goal(m[0] / W, m[1] / H)) for m in mids]
        fixed, digits, chance, live = [0] * n, np.full((n, 6), -1, np.int8), np.zeros(n, np.float32), list(range(n))
        say = torch.tensor(q.say, device='cuda')
        self.at = [len(h[0]) for h in heads]
        while live:
            pages = [dict(s=heads[i][0] + [q.say[d] for d in guess[i]], pics=[(heads[i][1], len(heads[i][0]) + 4)], spots=[len(heads[i][0]) - 1 + k for k in range(5)]) for i in live]
            z = torch.nn.functional.linear(self.X.H.hidden(q, [prog] * len(live), [[g] for g in pages], f[live], self.X.RULE[0], False), q.full).float()[:, say].reshape(len(live), 5, 11)
            z[:, 1:, 10] = -1e9
            best, p, still = z.argmax(-1).tolist(), z.softmax(-1).cpu().numpy(), []
            for j, i in enumerate(live):
                if best[j][0] == 10:
                    if fixed[i] == 0: chance[i] = 0; continue
                k = next((k for k in range(5) if best[j][k] != guess[i][k]), None)
                if k is None:
                    digits[i] = guess[i]
                    chance[i] = p[j, 3, 1] * (p[j, 4, 2:5].sum() if guess[i][3] == 1 else 1)          # after another tens digit than 1: the chance of the 1 alone, more than that of a green row
                else: guess[i][k] = best[j][k]; fixed[i] = 1; still.append(i)
            live = still
        return digits, chance


def ahead(pool, jobs, size=48, wait=8):
    from collections import deque
    line, at = deque(), 0
    while at < len(jobs) or line:
        while len(line) < wait and at < len(jobs): line.append((at, pool.map_async(scene, jobs[at:at + size]))); at += size
        a, f = line.popleft(); yield a, f.get()


def read(stop='430'):
    import multiprocessing as mp
    (OUT / 'parts').mkdir(parents=True, exist_ok=True)
    pool, me = mp.get_context('fork').Pool(4), None                # before the GPU is touched
    while True:
        todo = [p for p in plan() if not part_(p[0]).exists()]
        if not todo: return print('DONE')
        name, cond, side, n = todo[0]
        if me is None:
            me = Reader(); torch = me.torch
        jobs, tmp = [(name, cond, side, i) for i in range(n)], OUT / 'parts' / f'{name}.half.npz'
        half = dict(np.load(tmp)) if tmp.exists() else dict(digits=np.zeros((0, 6), np.int8), chance=np.zeros(0, np.float32), mid=np.zeros((0, 2), np.float16))
        d, c, m, start = [half['digits']], [half['chance']], [half['mid']], len(half['digits'])
        keep = lambda path: np.savez_compressed(path, digits=np.concatenate(d), chance=np.concatenate(c).astype(np.float32), mid=np.concatenate(m).astype(np.float16))
        with torch.no_grad():
            for at, z in ahead(pool, jobs[start:]):
                a, b = me.read([x for x, _ in z], [y for _, y in z], ['tiny'] if name.startswith('tiny') else ['small'], sum(map(ord, name)) * 10000 + (start + at) // 48)
                d.append(a); c.append(b); m.append(np.array([y for _, y in z]))
                if time.time() - clock > float(stop): keep(tmp); print('HALF', name, sum(map(len, d)), 'of', n, 'seconds', round(time.time() - clock)); pool.terminate(); return print('RESUME')
        keep(part_(name)); tmp.unlink(missing_ok=True)
        x = np.concatenate(d)
        print('SET', name, n, 'read green', int(green_(x).sum()), 'none', int((x[:, 0] < 0).sum()), 'chance of green, 99th in a hundred', round(float(np.percentile(np.concatenate(c), 99)), 5), 'look at token', round(float(np.mean(me.at))), 'seconds', round(time.time() - clock), 'GPU', round(torch.cuda.max_memory_allocated() / 1e9, 1), flush=True)


def anchor():
    me = Reader(); X, F6, q = me.X, me.F6, me.q
    jobs = [(f'anchor-{c}-{s}', c, s, i) for c in ('b1l1d0', 'b1l0d1', 'b0l0d0', 'lone') for s in ('red', 'green') for i in range(50)]
    z = [scene(j) for j in jobs]
    with me.torch.no_grad():
        cs = [dict(img=a, bt=F6.bag(['small']), bf=F6.fbag(ROWS, COLS), H=H, W=W, words=['small'], rows=ROWS, cols=COLS) for a, _ in z]
        random.seed(0); slow = [g['digits'] for g in F6.answers(q, q.e, cs, X.GAME, X.RULE[0])]
        t, fast = time.time(), []
        random.seed(0)
        for a in range(0, len(z), 48): fast += me.read([x for x, _ in z[a:a + 48]], [y for _, y in z[a:a + 48]], ['small'], a // 48, before=10, prog=X.GAME)[0].tolist()
    row = lambda d: None if d is None or d[0] in (-1, 10, None) else tuple(d[3:5])
    print('ANCHOR the same five digits', sum((row(a) is None) == (row(b) is None) and (row(a) is None or a[:5] == b[:5]) for a, b in zip(slow, fast)), 'the same row', sum(row(a) == row(b) for a, b in zip(slow, fast)), 'of', len(z), 'fast a second', round(len(z) / (time.time() - t)))
    for s in range(0, 400, 50): print(jobs[s][:3], [f'{row(b)}' for b in fast[s:s + 8]], 'slow', [f'{row(b)}' for b in slow[s:s + 8]])
    print('DONE')


def upper(k, a=.05):
    import math
    lo, hi = 0., k + 10 * math.sqrt(k + 1) + 20
    for _ in range(80):
        m = (lo + hi) / 2; t = s = math.exp(-m) if m < 700 else 0.
        for i in range(1, k + 1): t *= m / i; s += t
        lo, hi = (m, hi) if s > a else (lo, m)
    return hi


def table():
    """by set: scenes, read on the wrong side, 95% limit. For the varied class and for the exact one: the limit a look of the worst condition's fresh red scenes, and the highest limit of the four; no credit for two readings in a row"""
    from collections import Counter
    out, rows = {}, lambda d: Counter('none' if a[0] < 0 else str(int(a[3]) * 10 + int(a[4])) for a in d)
    light = dict(varied=Counter(), exact=Counter())
    for name, cond, side, n in plan():
        z = np.load(part_(name)); g = green_(z['digits']); bad = int(g.sum() if side == 'red' else (~g).sum())
        out[name] = dict(scenes=n, wrong=bad, rate=bad / n, upper=upper(bad) / n if bad < 600 else (bad + 1.645 * bad ** .5 + 2) / n, answers=dict(rows(z['digits']).most_common()), chance_99=float(np.percentile(z['chance'], 99)), chance_max=float(z['chance'].max()),
                         by_middle={str(y): [int(((g if side == 'red' else ~g) & (z['mid'][:, 1] == y)).sum()), int((z['mid'][:, 1] == y).sum())] for y in np.unique(z['mid'][:, 1])})
        if side == 'green' and (name.startswith('main') or name.startswith('xpilot')):
            for a in z['digits']: light['exact' if name[0] == 'x' else 'varied'][None if a[0] < 0 else (int(a[3]), int(a[4]))] += 1
    res = dict(sets=out)
    for what, pilot, main in (('varied', 'pilot', 'main'), ('exact', 'xpilot', 'xmain')):
        red, c = {x: out[f'{main}-{x}-red'] for x in ALLOWED}, worst_of(pilot)[0]
        res[what] = dict(worst_condition=c, wrong=red[c]['wrong'], scenes=red[c]['scenes'], limit=red[c]['upper'], highest_limit_of_four=max(q['upper'] for q in red.values()))
        (OUT / f'answers-{what}.json').write_text(json.dumps(dict(green=[[k, v / sum(light[what].values())] for k, v in light[what].most_common()])))
    (OUT / 'table.json').write_text(json.dumps(res, indent=1))
    for k, v in out.items(): print(k, v['scenes'], 'wrong', v['wrong'], f"{100 * v['rate']:.3f}% limit {v['upper']:.2e}", dict(list(v['answers'].items())[:7]))
    print({k: v for k, v in res.items() if k != 'sets'}); print('DONE')


if __name__ == '__main__': dict(sheet=sheet, anchor=anchor, read=read, table=table)[ARGS[0]](*ARGS[1:])
