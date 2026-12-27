"""exp311 part A: in seven games never looked at before, and in Freeway and Pong again, how many things fit the words a program would use, on the whole frame and in a box round the thing. No model, no GPU, no training.
Python does everything here: random play, finding the things by ONE rule for all games (`find`), the words (exp298's rule, copied: that file reads its arguments on import), the boxes, the counting.
Args: <run> play <tag> <first start> <starts>    CPU -> results/exp311/<tag>-<game>-frames.npz (seeds, times)
      <run> find <tag>                           the rule on the frames; tag `old` = exp298's Freeway and exp291's Pong frames -> <tag>-<game>-things.json.gz
      <run> sheet <tag>                          6 frames a game, enlarged four times, every thing outlined: magenta = moving, cyan = fixed, green = moving by the rule but it keeps its place -> <tag>-<game>-sheet<n>.png
      <run> anchor                               the finder against the two old records, the counter against the proposal's table
      <run> count <tag> [<tag> ...]              the counts -> count.json and what is printed
Breakout and Frostbite are refused by name."""
import colorsys, gzip, json, os, random, sys, time
os.environ.setdefault('OMP_NUM_THREADS', '1'); os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
from collections import Counter, defaultdict
from pathlib import Path
OUT = Path('results/exp311')
GAMES = ['asterix', 'seaquest', 'space_invaders', 'asteroids', 'ms_pacman', 'riverraid', 'skiing']
OLD = ['freeway', 'pong']
FORBIDDEN = ('breakout', 'frostbite')
PLAYED, PER = 6000, 100                                              # emulator frames a start (100 seconds), frames kept of them
STEP = (2., 2.625)                                                   # one of the eye's 80 steps in pixels, across and down
KS = (1, 4, 8)
HUE = dict(red=0, orange=.075, yellow=.155, green=.34, cyan=.5, blue=.62, purple=.77, pink=.9)
_h = sorted(HUE.items(), key=lambda x: x[1])
SPAN = {c: (.45 * ((h - _h[i - 1][1]) % 1), .45 * ((_h[(i + 1) % len(_h)][1] - h) % 1)) for i, (c, h) in enumerate(_h)}      # wsp/looks.py: the wide colours of practice since exp299
mid = lambda b: ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
clock = time.time()
took = lambda: round(time.time() - clock)


# ---- words, copied from exp298_free.py; `wide` added
def words(rgb, w, h):
    hue, sat, val = colorsys.rgb_to_hsv(*(v / 255 for v in rgb))
    if sat < .2:
        word = 'white' if val * 255 >= 197.5 else 'grey'
        near = [word]
        wide = max(rgb) - min(rgb) <= 16 and (min(rgb) >= 207 if word == 'white' else min(rgb) >= 72 and max(rgb) <= 188)
    else:
        far = {k: abs((hue - x + .5) % 1 - .5) for k, x in HUE.items()}
        word = min(far, key=far.get)
        near = [k for k in far if far[k] <= far[word] + .02]
        d = (hue - HUE[word] + .5) % 1 - .5
        wide = -SPAN[word][0] <= d <= SPAN[word][1] and sat >= .35 and val >= .4
    z = (w * h) ** .5
    return dict(colour=word, near=near, wide=bool(wide), size=['tiny', 'small', 'medium', 'large'][int(z >= 5) + int(z >= 11) + int(z >= 20)], form='tall' if h > 1.5 * w else 'wide' if w > 1.5 * h else 'even')


def fits(say, t):
    """say = (colour, size, form) or (colour, size)"""
    return say[0] in t['near'] and say[1] == t['size'] and (len(say) < 3 or say[2] == t['form'])


# ---- playing
def start(game, seed):
    import ale_py as ale
    assert game in GAMES and not any(x in game for x in FORBIDDEN), 'this game is not opened'
    ale.ALEInterface.setLoggerMode(ale.LoggerMode.Error)
    e = ale.ALEInterface()
    e.setInt('random_seed', seed); e.setInt('frame_skip', 1); e.setFloat('repeat_action_probability', .25)
    e.loadROM(str(Path(ale.__file__).parent / 'roms' / f'{game}.bin'))
    return e


def play(arg):
    """random buttons of the minimal set, each held 1 to 8 decisions of 4 frames; PER frames, one from each of PER equal parts, at least 16 frames apart. A game that ends starts again with its seed plus 1,000"""
    import numpy as np
    tag, game, first, starts = arg
    frames, seeds, times, note = [], [], [], []
    for seed in range(first, first + starts):
        e, rng, s, t, held, ends, score = start(game, seed), random.Random(seed), seed, 0, 0, 0, 0
        acts, part = list(e.getMinimalActionSet()), PLAYED // 4 // PER
        keep = {i * part + rng.randrange(part - 4) for i in range(PER)}
        for d in range(PLAYED // 4):
            if not held:
                a, held = rng.choice(acts), rng.randint(1, 8)
            held -= 1
            at = rng.randrange(4) if d in keep else None            # any of the decision's four frames: things that blink every other frame (Asteroids' rocks) were never seen when it was always the first
            for k in range(4):
                if k == at:
                    f = e.getScreenRGB()
                    assert f.shape == (210, 160, 3), f.shape
                    frames.append(f.copy()); seeds.append(seed); times.append(t)
                score += e.act(a); t += 1
                if e.game_over():
                    s, ends = s + 1000, ends + 1
                    e = start(game, s)
        note.append((seed, ends, score))
    np.savez_compressed(OUT / f'{tag}-{game}-frames.npz', frames=np.stack(frames), seeds=np.array(seeds), times=np.array(times))
    return f'PLAYED {game} frames {len(frames)} buttons {len(acts)} (start, games ended, points) {note} seconds {took()}'


# ---- the rule that finds things
class Union(list):
    def top(self, i):
        while self[i] != i:
            self[i] = self[self[i]]; i = self[i]
        return i

    def join(self, a, b):
        a, b = self.top(a), self.top(b)
        if a != b:
            self[max(a, b)] = min(a, b)


def find(f, info=None):
    """one frame -> things [box (left, top, right, bottom edges), rgb, pixels, share of the commonest colour]. 1 pieces of one colour, corners included; 2 longer than 40 pixels = ground, one pixel = dropped;
    3 a small piece in a ground colour inside another small piece's box = a hole; 4 small pieces that touch are one thing, its colour that of most of its pixels"""
    import numpy as np
    c = (f[..., 0].astype(np.int32) << 16) | (f[..., 1].astype(np.int32) << 8) | f[..., 2]
    H, W = c.shape
    cut = np.ones((H, W), bool); cut[:, 1:] = c[:, 1:] != c[:, :-1]
    ys, xs = np.nonzero(cut)
    ends = np.append(xs[1:], W); ends[np.append(ys[1:] != ys[:-1], True)] = W
    runs = list(zip(ys.tolist(), xs.tolist(), ends.tolist(), c[ys, xs].tolist()))
    rows = [[] for _ in range(H)]
    for i, r in enumerate(runs):
        rows[r[0]].append(i)

    def touching():
        """pairs of runs in neighbouring rows that touch, corners included"""
        for y in range(1, H):
            up, j0 = rows[y - 1], 0
            for i in rows[y]:
                _, a, b, _ = runs[i]
                while j0 < len(up) and runs[up[j0]][2] < a:
                    j0 += 1
                j = j0
                while j < len(up) and runs[up[j]][1] <= b:
                    yield i, up[j]; j += 1
    pairs = list(touching())
    u = Union(range(len(runs)))
    for i, j in pairs:
        if runs[i][3] == runs[j][3]:
            u.join(i, j)

    def gather(u, some):
        g = {}
        for i in some:
            y, a, b, col = runs[i]
            z = g.setdefault(u.top(i), [W, H, 0, 0, Counter(), []])
            z[0], z[1], z[2], z[3] = min(z[0], a), min(z[1], y), max(z[2], b), max(z[3], y + 1)
            z[4][col] += b - a; z[5].append(i)
        return g
    pieces = gather(u, range(len(runs)))
    big = [z for z in pieces.values() if max(z[2] - z[0], z[3] - z[1]) > 40]
    ground = {next(iter(z[4])) for z in big}
    small = [z for z in pieces.values() if max(z[2] - z[0], z[3] - z[1]) <= 40]
    ones = [z for z in small if sum(z[4].values()) == 1]
    small = [z for z in small if sum(z[4].values()) > 1]
    hole = lambda z: next(iter(z[4])) in ground and any(o is not z and o[0] <= z[0] and o[1] <= z[1] and o[2] >= z[2] and o[3] >= z[3] for o in small)
    kept = [z for z in small if not hole(z)]
    mine = {i for z in kept for i in z[5]}
    v = Union(range(len(runs)))
    for z in kept:
        for i in z[5][1:]:
            v.join(z[5][0], i)
    for i, j in pairs:
        if i in mine and j in mine:
            v.join(i, j)
    for r in rows:
        for a, b in zip(r, r[1:]):
            if a in mine and b in mine:
                v.join(a, b)
    # the one change after the first sheet (all games at once): things with one or two empty rows between them and columns in common are one thing, if they share a colour or have the same columns within a pixel
    # (a digit drawn in stripes, a lid over its jar, a diver's bubble). The things are those of rule 4; a chain of such steps joins them all
    parts = list(gather(v, sorted(mine)).values())
    for a in parts:
        for b in parts:
            if 1 <= b[1] - a[3] <= 2 and min(a[2], b[2]) > max(a[0], b[0]) and (a[4].keys() & b[4].keys() or max(abs(a[0] - b[0]), abs(a[2] - b[2])) <= 1):
                v.join(a[5][0], b[5][0])
    out = []
    for z in gather(v, sorted(mine)).values():
        n = sum(z[4].values()); col, k = z[4].most_common(1)[0]
        out.append([z[:4], [col >> 16, col >> 8 & 255, col & 255], n, round(k / n, 3)])
    if info is not None:
        info.update(one_pixel=len(ones), holes=len(small) - len(kept), ground=len(big), over_40=sum(max(b[2] - b[0], b[3] - b[1]) > 40 for b, *_ in out))
    return sorted(out, key=lambda t: (t[0][1], t[0][0]))


def frames_of(tag, game):
    """-> frames, the start of each"""
    import numpy as np
    if game == 'freeway':
        return np.load('results/exp298/free-frames.npz')['frames'], [r['seed'] for r in json.loads(Path('results/exp298/free-record.json').read_text())['rows']]
    if game == 'pong':
        rows = json.loads(Path('results/exp291/whole-record.json').read_text())
        return np.load('results/exp291/whole-frames.npz')['frames'][[r['frame'] for r in rows]], [r['seed'] for r in rows]
    z = np.load(OUT / f'{tag}-{game}-frames.npz')
    return z['frames'], z['seeds'].tolist()


def found(arg):
    tag, game = arg
    frames, seeds = frames_of(tag, game)
    rows, infos = [], Counter()
    for f in frames:
        info = {}
        rows.append(find(f, info)); infos.update(info)
    same = defaultdict(Counter)
    for s, r in zip(seeds, rows):
        same[s].update({(*t[0], *t[1]) for t in r})
    n = Counter(seeds)
    here = defaultdict(Counter)                                     # `keeps`: a thing of its colour stands within 3 pixels of its place in a quarter of its start's frames (score digits that change, lives, dots). Not the rule: a second reading beside it
    for s, r in zip(seeds, rows):
        here[s].update({(*t[1], x, y) for t in r for x in range(int(mid(t[0])[0]) - 3, int(mid(t[0])[0]) + 4) for y in range(int(mid(t[0])[1]) - 3, int(mid(t[0])[1]) + 4)})
    for s, r in zip(seeds, rows):
        for t in r:
            t += [0, int(here[s][(*t[1], int(mid(t[0])[0]), int(mid(t[0])[1]))] >= .25 * n[s])]
            t[4] = (int(same[s][(*t[0], *t[1])] >= .9 * n[s]))
    with gzip.open(OUT / f'{tag}-{game}-things.json.gz', 'wt') as g:
        json.dump(dict(seeds=seeds, rows=rows, info=infos), g)
    k = len(rows)
    return f'FOUND {game} frames {k} things a frame {sum(map(len, rows)) / k:.1f}, moving {sum(not t[4] for r in rows for t in r) / k:.1f}; a frame: ' + ', '.join(f'{a} {b / k:.1f}' for a, b in infos.items()) + f' seconds {took()}'


def things(tag, game):
    """-> starts, rows of things with their words"""
    z = json.loads(gzip.open(OUT / f'{tag}-{game}-things.json.gz', 'rt').read())
    return z['seeds'], [[dict(box=b, rgb=c, pixels=n, share=s, fixed=x, keeps=x or y, **words(c, b[2] - b[0], b[3] - b[1])) for b, c, n, s, x, y in r] for r in z['rows']]


def sheet(arg):
    import numpy as np
    from PIL import Image
    tag, game = arg
    frames, seeds = frames_of(tag, game)
    _, rows = things(tag, game)
    firsts = sorted(set(seeds)); by = {s: [i for i, x in enumerate(seeds) if x == s] for s in firsts}
    use = [by[s][int(len(by[s]) * q)] for s in (firsts if len(firsts) == 2 else firsts[:6]) for q in ((.16, .5, .83) if len(firsts) == 2 else (random.Random(s).random(),))]
    said = []
    for n in range(0, 6, 3):
        ims = []
        for i in use[n:n + 3]:
            im = np.kron(frames[i], np.ones((4, 4, 1), np.uint8))
            for t in rows[i]:
                l, a, r, b = (4 * v for v in t['box'])
                l, a, r, b = max(l - 1, 0), max(a - 1, 0), min(r, 639), min(b, 839)
                im[a, l:r + 1] = im[b, l:r + 1] = im[a:b + 1, l] = im[a:b + 1, r] = (0, 255, 255) if t['fixed'] else (0, 255, 0) if t['keeps'] else (255, 0, 255)
            ims += [im, np.full((840, 6, 3), 255, np.uint8)]
            said.append(f'{i}: {len(rows[i])} ({sum(not t["fixed"] for t in rows[i])} moving)')
        Image.fromarray(np.hstack(ims[:-1])).save(OUT / f'{tag}-{game}-sheet{n // 3}.png')
    return f'SHEET {game} frame: things ' + ', '.join(said)


# ---- counting
def far(b, p):
    """how many pixels a box must grow, the same each way, to hold a point"""
    return max(b[0] - p[0], p[0] - b[2], b[1] - p[1], p[1] - b[3], 0)


def holds(b, k, p, off=(0, 0)):
    return b[0] - (k - off[0]) * STEP[0] <= p[0] <= b[2] + (k + off[0]) * STEP[0] and b[1] - (k - off[1]) * STEP[1] <= p[1] <= b[3] + (k + off[1]) * STEP[1]


def measure(rows, seeds, game, n_words=3, count=None):
    """one row a thing counted (default: all): what else fits its words, and where"""
    out = []
    for i, (r, seed) in enumerate(zip(rows, seeds)):
        ps = [mid(t['box']) for t in r]
        cache, mine = {}, [j for j, t in enumerate(r) if count is None or count(t)]
        for j in mine:
            t = r[j]
            say = (t['colour'], t['size'], t['form'])[:n_words]
            if say not in cache:
                cache[say] = [k for k, u in enumerate(r) if fits(say, u)]
            others, b = [k for k in cache[say] if k != j], t['box']
            rng = random.Random(f'311 {game} {i} {j}')
            off = (rng.randint(-7, 7), rng.randint(-7, 7))
            z = dict(frame=i, j=j, start=seed, fixed=t['fixed'], keeps=t.get('keeps', t['fixed']), kind=' '.join(say), fits=len(others), near=min((far(b, ps[k]) for k in others), default=None), off=off,
                     thin=min(b[2] - b[0], b[3] - b[1]) < 3, line=min(b[2] - b[0], b[3] - b[1]) == 1, out=not t['wide'], mixed=t['share'] < .7,
                     rows_alone=not any(b[1] - STEP[1] <= ps[k][1] <= b[3] + STEP[1] for k in others), cols_alone=not any(b[0] - STEP[0] <= ps[k][0] <= b[2] + STEP[0] for k in others))
            for key, k, o in [(str(k), k, (0, 0)) for k in KS] + [('8 off', 8, off)]:
                ins = [u for u in others if holds(b, k, ps[u], o)]
                z[key] = len(ins); z[key + ' fixed'] = sum(r[u]['fixed'] for u in ins)
                if ins:
                    ways = []
                    for ax in (0, 1):
                        v = sorted(ps[u][ax] for u in ins + [j])
                        apart = all(q - p >= STEP[ax] for p, q in zip(v, v[1:]))
                        end = ps[j][ax] <= min(ps[u][ax] for u in ins) - STEP[ax] or ps[j][ax] >= max(ps[u][ax] for u in ins) + STEP[ax]
                        ways.append((apart, end))
                    z[key + ' part'] = dict(across=ways[0][0], down=ways[1][0], either=ways[0][0] or ways[1][0], end=ways[0][1] or ways[1][1])
            out.append(z)
    size = Counter((z['frame'], z['kind'], z['fixed']) for z in out)
    for z in out:
        z['w'] = 1 / size[z['frame'], z['kind'], z['fixed']]
    return out


def pc(z, f, w=True):
    """percent of f over z; w: each set of words once a frame (the mean over a kind's members, then over kinds), else each thing once"""
    a = sum(x['w'] if w else 1 for x in z)
    return round(100 * sum((x['w'] if w else 1) * bool(f(x)) for x in z) / a, 1) if a else None


def spread(z, f, w=True):
    v = [pc([x for x in z if x['start'] == s], f, w) for s in sorted({x['start'] for x in z})]
    return v


def brief(z):
    """every figure of the proposal for one set of things: [per kind, per thing, each start per kind]"""
    F = {'other fits 0': lambda x: x['fits'] == 0, 'other fits 1': lambda x: x['fits'] == 1, 'other fits 2+': lambda x: x['fits'] > 1,
         'nearest <2.6': lambda x: x['near'] is not None and x['near'] < 2.6, 'nearest 2.6-9': lambda x: x['near'] is not None and 2.6 <= x['near'] < 9, 'nearest <11.6': lambda x: x['near'] is not None and x['near'] < 11.6,
         **{f'second fit, {k}': (lambda x, k=k: x[str(k)] > 0) for k in (*KS, '8 off')},
         'alone in rows': lambda x: x['rows_alone'], 'alone in cols': lambda x: x['cols_alone'], 'thin <3': lambda x: x['thin'], '1 pixel thick': lambda x: x['line'], 'colour outside': lambda x: x['out'], 'mixed': lambda x: x['mixed']}
    r = {k: [pc(z, f), pc(z, f, False), spread(z, f)] for k, f in F.items()}
    r['things'], r['kinds'] = len(z), len({(x['frame'], x['kind']) for x in z})
    for k in ('4', '8', '8 off'):
        s = [x for x in z if x[k]]
        G = {'two': lambda x: x[k] == 1, 'three': lambda x: x[k] == 2, 'more': lambda x: x[k] > 2, 'apart across': lambda x: x[k + ' part']['across'], 'apart down': lambda x: x[k + ' part']['down'], 'apart either': lambda x: x[k + ' part']['either'],
             'meant is first or last': lambda x: x[k + ' part']['end'], 'only fixed ones': lambda x: x[k + ' fixed'] == x[k]}
        r[f'boxes with several, {k}'] = dict(boxes=len(s), **{a: [pc(s, g), pc(s, g, False)] for a, g in G.items()}, fixed_share_of_second_fits=round(100 * sum(x[k + ' fixed'] for x in s) / max(1, sum(x[k] for x in s)), 1))
    return r


def field(b, k, off=(0, 0)):
    """the field part B asks: the thing's own steps and k more each way, moved by off -> rows, cols"""
    sx, sy, clip = lambda p: int(p / 2), lambda p: int(p / 210 * 80), lambda v: min(79, max(0, v))
    return (clip(sy(b[1]) - k + off[1]), clip(sy(b[3] - .01) + k + off[1])), (clip(sx(b[0]) - k + off[0]), clip(sx(b[2] - .01) + k + off[0]))


def counted(arg):
    tag, game = arg
    seeds, rows = things(tag, game)
    res = {}
    for n in (3, 2):
        z = measure(rows, seeds, game, n)
        size = Counter((x['frame'], x['kind']) for x in z if not x['keeps'])
        for what, some in (('moving', [x for x in z if not x['fixed']]), ('fixed', [x for x in z if x['fixed']]), ('leaves its place', [x for x in z if not x['keeps']])):
            if what == 'leaves its place':
                some = [dict(x, w=1 / size[x['frame'], x['kind']]) for x in some]
            r = res[f'{what} {n}'] = brief(some)
            by = defaultdict(list)
            for x in some:
                by[x['kind']].append(x)
            r['by kind'] = {k: dict(frames=len({x['frame'] for x in v}), things=len(v), **{str(s): pc(v, lambda x, s=s: x[str(s)] > 0) for s in (*KS, '8 off')}) for k, v in sorted(by.items(), key=lambda q: -len({x['frame'] for x in q[1]}))}
    return game, res


def anchor():
    """the counter on exp298's own boxes, then the finder against both old records"""
    rec = json.loads(Path('results/exp298/free-record.json').read_text())
    rows, seeds = [r['things'] for r in rec['rows']], [r['seed'] for r in rec['rows']]
    for r in rows:
        for t in r:
            t.update(fixed=t['kind'] == 'score digit', share=1., wide=True)
    _, mine = things('old', 'freeway')
    for kind, want in (('car', '0.0 2.9 20.5'), ('chicken', '0.0 8.0 32.0')):
        z = measure(rows, seeds, 'freeway', 3, lambda t: t['kind'] == kind)
        print('ANCHOR counter, record boxes', kind, len(z), [pc(z, lambda x, k=k: x[str(k)] > 0, False) for k in KS], 'asked', want)
    z = measure(rows, seeds, 'freeway', 3, lambda t: t['kind'] != 'score digit')
    print('ANCHOR counter, per kind, record boxes', [pc(z, lambda x, k=k: x[str(k)] > 0) for k in (4, 8)], 'asked 1.5 13.1')
    tally, miss, pick = Counter(), Counter(), {'car': set(), 'chicken': set()}
    for i, (r, m) in enumerate(zip(rows, mine)):
        for t in r:
            if t['kind'] in ('score digit',) or t.get('cut') or t.get('hid') or t.get('line') or t.get('odd'):
                continue
            p = mid(t['box'])
            j = min(range(len(m)), key=lambda j: max(abs(a - b) for a, b in zip(mid(m[j]['box']), p)))
            place, w = max(abs(a - b) for a, b in zip(mid(m[j]['box']), p)) <= 1, (m[j]['colour'], m[j]['size']) == (t['colour'], t['size'])
            tally[t['kind'], 'all'] += 1; tally[t['kind'], 'ok'] += place and w
            if not (place and w):
                miss[t['kind'], t.get('lane'), 'place' if not place else 'words', str(m[j]['box']) if not place else m[j]['colour'] + ' ' + m[j]['size']] += 1
            elif t['kind'] in pick:
                pick[t['kind']].add((i, j))
    print('ANCHOR finder, Freeway', {f'{k}': f"{tally[k, 'ok']} of {tally[k, 'all']}" for k, a in tally if a == 'all'}, 'wrong:', miss.most_common(12))
    for kind, s in pick.items():
        z = [x for x in measure(mine, seeds, 'freeway', 3) if (x['frame'], x['j']) in s]
        print('ANCHOR finder things', kind, len(z), [pc(z, lambda x, k=k: x[str(k)] > 0, False) for k in KS], 'the rest of the record:', [pc([x for x in measure(rows, seeds, 'freeway', 3, lambda t: t['kind'] == kind and not (t.get('cut') or t.get('hid') or t.get('line') or t.get('odd')))], lambda x, k=k: x[str(k)] > 0, False) for k in KS])
    import numpy as np
    frames, _ = frames_of('old', 'pong')
    old, (_, mine) = json.loads(Path('results/exp291/whole-record.json').read_text()), things('old', 'pong')
    tally, bad = Counter(), []
    for i, (r, f, m) in enumerate(zip(old, frames, mine)):
        g = Counter(map(tuple, f[40:190:3, ::3].reshape(-1, 3).tolist())).most_common(1)[0][0]
        for what, (w, h) in (('ball', (1, 2)), ('pad', (2, 8))):
            if r['now'][what] is None:
                continue
            x, y = r['now'][what][0], r['now'][what][1] + 34
            ok = any(abs(mid(t['box'])[0] - x) <= 1 and abs(mid(t['box'])[1] - y) <= 1 for t in m)
            l, a, q, b = int(max(0, x - w - 1)), int(max(0, y - h - 1)), int(x + w + 1), int(y + h + 1)
            ring = f[a:b, l:q].copy(); ring[1:-1, 1:-1] = g
            touch = bool((ring != np.array(g)).any())
            tally[what, 'touching' if touch else 'free', ok] += 1
            if not ok and not touch:
                bad.append((i, what, x, y))
    print('ANCHOR finder, Pong (what, touching something, found)', dict(tally), 'missed though free:', bad[:8])


if __name__ == '__main__':
    from multiprocessing import Pool
    OUT.mkdir(parents=True, exist_ok=True)
    mode, tags = sys.argv[2], sys.argv[3:]
    assert not any(x in ' '.join(sys.argv).lower() for x in FORBIDDEN), 'this game is not opened'
    if mode == 'anchor':
        anchor()
    elif mode in ('play', 'find', 'sheet'):
        do = dict(play=play, find=found, sheet=sheet)[mode]
        jobs = [(tags[0], g, int(tags[1]), int(tags[2])) for g in GAMES] if mode == 'play' else [(tags[0], g) for g in (OLD if tags[0] == 'old' else GAMES)]
        with Pool(4) as pool:
            for line in pool.imap(do, jobs):
                print(line, flush=True)
    else:
        with Pool(4) as pool:
            res = dict(pool.imap(counted, [(t, g) for t in tags for g in (OLD if t == 'old' else GAMES)]))
        (OUT / ('count.json' if 'try' not in ' '.join(sys.argv) else 'trycount.json')).write_text(json.dumps(res))
    print('peak memory, MB', __import__('resource').getrusage(__import__('resource').RUSAGE_CHILDREN if mode != 'anchor' else 0).ru_maxrss // 1024, 'seconds', took())
    print('DONE')
