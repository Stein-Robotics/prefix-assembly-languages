"""exp298: the reader on Freeway's whole frames. A measurement, no training: a harness check for rows 1 and 3 of notes/diagnosis.md. exp291 (b)'s harness on a second game.
Frames: whole 210 by 160 Freeway frames, spread over whole games from fresh starts (29800 on), played by Python on the game's colours (exp255_ceiling's look-ahead rule, a third of the time random buttons).
Nothing is cropped, painted or masked: the model gets the whole frame. The game's colours are used for grading only (`label`): one car a lane, two chickens, the score's digits, the dashes, the kerbs, the logo.
Each description in ASKS is asked on the reader's own page (exp288_look.alone, as exp291), with exp288 `look3000` and exp290 `save3000`. The first guess given to `settle` is the place of the thing meant or `none`;
the answer is the model's own, digit after digit, whatever the first guess.
Anchor: Pong's whole frames of exp291 go through the same code (ball `white tiny`, paddle `green tall`); exp291 found the ball within 2 pixels in 92.5 and 95.1%.
Args: name frames starts record     CPU only, no model: play, keep the frames and the things in them, count what fits each description. Run as its own capped unit, without the GPU lock
      name frames starts            behind the GPU lock (ops/launch.sh): one checkpoint a part, the same command goes on. Tables: scripts/exp298_table.py on the Mac"""
import colorsys, json, random, sys, time
from collections import Counter
from pathlib import Path
ARGS = sys.argv[1:]
name, FRAMES, STARTS = ARGS[0], int(ARGS[1]), int(ARGS[2])
RECORD = ARGS[3:] == ['record']
OUT, PONG, CKS, FIRST = Path('results/exp298'), Path('results/exp291'), ('look3000', 'save3000'), 29800
REC, clock = OUT / f'{name}-record.json', time.time()
TOPS = [27 + 16 * i for i in range(10)]                             # a car's ten rows start here, one car a lane (exp255); checked by exp298_layout.py
SPEED = [-.2, -.25, -1 / 3, -.5, -1., 1., .5, 1 / 3, .25, .2]         # pixels a frame, exp255
HUE = dict(red=0, orange=.075, yellow=.155, green=.34, cyan=.5, blue=.62, purple=.77, pink=.9)      # exp275_find.HUE, the colour words of practice
SHAPES = 'block disc ring cross triangle sprite'.split()
# What is asked on every frame. role: whom the words are written for. The words were fixed before the run (review, note 2): exp276's `yellow small` for the chicken and `small` for a car;
# "all its words" as exp275_find.kinds gives them for a thing of 8 by 10 pixels (small, even), without a shape word and with `sprite`, the nearest practised shape (no game thing has a practised shape).
ASKS = [dict(words='small', role='car, the program\'s word'), dict(words='yellow small', role='chicken, the program\'s words'), dict(words='yellow small even', role='chicken and yellow cars, all words'),
        dict(words='red small even', role='cars, all words'), dict(words='green small even', role='cars, all words'), dict(words='blue small even', role='cars, all words'),
        dict(words='orange small even', role='cars, all words'), dict(words='pink small even', role='cars, a person\'s word for lane 3'),
        dict(words='yellow sprite small even', role='with a shape word'), dict(words='red sprite small even', role='with a shape word'), dict(words='green sprite small even', role='with a shape word'),
        dict(words='blue sprite small even', role='with a shape word'), dict(words='orange sprite small even', role='with a shape word'),
        dict(words='purple small even', role='not in the frame'), dict(words='white small even', role='not in the frame')]
took = lambda: round(time.time() - clock)
part = lambda ck: OUT / f'{name}-{ck}.json'
done = lambda ck: part(ck).exists() and json.loads(part(ck).read_text()).get('done')
todo = None if RECORD else next((ck for ck in CKS if not done(ck)), None)


def words(rgb, w, h):
    """the words practice would give a thing (exp275_find.kinds and tint): colour = the nearest colour word, near = every colour word nearly as near (within .02 of hue), inside = the colour lies in practice's range
    (hue within .025 of the word's, saturation .45 to 1, value .6 to 1; white 215 to 255 and grey 80 to 180, each channel 8 either way)"""
    hue, sat, val = colorsys.rgb_to_hsv(*(v / 255 for v in rgb))
    if sat < .2:
        word = 'white' if val * 255 >= 197.5 else 'grey'
        near, off = [word], 0.
        inside = max(rgb) - min(rgb) <= 16 and (min(rgb) >= 207 if word == 'white' else min(rgb) >= 72 and max(rgb) <= 188)
    else:
        far = {k: abs((hue - x + .5) % 1 - .5) for k, x in HUE.items()}
        word = min(far, key=far.get)
        near, off = [k for k in far if far[k] <= far[word] + .02], far[word]
        inside = off <= .025 and sat >= .45 and val >= .6
    z = (w * h) ** .5
    return dict(colour=word, near=near, inside=bool(inside), hsv=[round(hue, 3), round(sat, 2), round(val, 2)], off=round(off, 3),
                size=['tiny', 'small', 'medium', 'large'][int(z >= 5) + int(z >= 11) + int(z >= 20)], form='tall' if h > 1.5 * w else 'wide' if w > 1.5 * h else 'even')


def fits(say, thing, strict=False):
    """does a thing fit a description? Shape words are left out: no game thing has a practised shape. strict: its colour must also lie inside practice's range"""
    for w in say.split():
        if w in SHAPES:
            continue
        if w in HUE or w in ('white', 'grey'):
            if w not in thing['near'] or strict and not (thing['inside'] and w == thing['colour']):
                return False
        elif w not in (thing['size'], thing['form']):
            return False
    return True


if RECORD:
    from exp246_env import start, np, Image
    from exp255_ceiling import Sense, choose
    code = lambda f: (f[..., 0].astype(np.int32) << 16) | (f[..., 1].astype(np.int32) << 8) | f[..., 2]
    rgb = lambda c: [int(c) >> 16, int(c) >> 8 & 255, int(c) & 255]
    ROAD, YEL, WHITE, KERB = 0x8e8e8e, 0xfcfc54, 0xd6d6d6, 0xaaaaaa


def runs(on):
    """[start, end) of every run of True"""
    idx = np.flatnonzero(np.diff(np.concatenate(([0], on.astype(np.int8), [0]))))
    return list(zip(idx[::2].tolist(), idx[1::2].tolist()))


def label(f):
    """one whole frame -> its moving things by the game's colours, boxes as [left, top, right, bottom] edges in pixels. Cars: whatever is not road and not chicken-yellow in a lane's ten rows.
    Chickens: the chicken's yellow in its columns; the yellow middle line (rows 102 and 104) is drawn in the same colour, so a row hidden in it is put back (the chicken is always 8 rows)"""
    c, out = code(f), []
    yel = c == YEL
    for kind, lo, hi in (('chicken', 40, 56), ('other chicken', 104, 120)):
        m = yel[:, lo:hi].copy()
        m[[102, 104]] = False
        m[:14] = False                                             # the score's band; the chicken itself never gets there
        ys, xs = np.nonzero(m)
        if not len(ys):
            continue
        top, bot, mend = int(ys.min()), int(ys.max()) + 1, False
        if bot - top < 8 and bot in (102, 104):
            bot, mend = top + 8, True
        elif bot - top < 8 and top in (103, 105):
            top, mend = bot - 8, True
        box = [lo + int(xs.min()), top, lo + int(xs.max()) + 1, bot]
        out.append(dict(kind=kind, box=box, rgb=rgb(YEL), pixels=len(ys), line=top <= 104 and bot > 102, mend=mend, odd=box[2] - box[0] < 6 or len(ys) < 20, **words(rgb(YEL), 7, 8)))      # the words of the whole chicken, also when a car hides a part
    for i, top in enumerate(TOPS):
        band = (c[top:top + 10, 8:160] != ROAD) & ~yel[top:top + 10, 8:160]
        rr = runs(band.any(0))
        if not rr:
            continue
        l, r = max(rr, key=lambda x: x[1] - x[0])
        ys = np.flatnonzero(band[:, l:r].any(1))
        body = Counter(v for v in c[top:top + 10, 8 + l:8 + r][band[:, l:r]].tolist() if v).most_common(1)
        if not body:
            continue
        edge = l == 0 or r == 152
        out.append(dict(kind='car', lane=i, box=[8 + l, top + int(ys[0]), 8 + r, top + int(ys[-1]) + 1], rgb=rgb(body[0][0]), cut=r - l < 8 and edge, hid=r - l < 8 and not edge, split=len(rr) > 1,
                        **words(rgb(body[0][0]), 8, 10)))          # the words of the whole car, 8 by 10, also when the picture's edge cuts it
    top = c[4:14, 8:160] != ROAD
    for l, r in runs(top.any(0)):
        ys = np.flatnonzero(top[:, l:r].any(1))
        col = Counter(c[4:14, 8 + l:8 + r][top[:, l:r]].tolist()).most_common(1)[0][0]
        box = [8 + l, 4 + int(ys[0]), 8 + r, 4 + int(ys[-1]) + 1]
        out.append(dict(kind='score digit', side='own' if l + 8 < 80 else 'other', box=box, rgb=rgb(col), **words(rgb(col), box[2] - box[0], box[3] - box[1])))
    return out


def still(f):
    """what never moves, from a first frame: dashes, kerbs, the logo"""
    c, out = code(f), []
    for y in range(24, 185):
        for kind, col in (('white dash', WHITE), ('yellow dash', YEL)):
            if (c[y, 8:] == col).sum() >= 40:
                out += [dict(kind=kind, box=[8 + l, y, 8 + r, y + 1], rgb=rgb(col), **words(rgb(col), r - l, 1)) for l, r in runs(c[y, 8:] == col)]
    for a, b in runs((c[:, 8:] == KERB).sum(1) >= 100):
        out.append(dict(kind='kerb', box=[8, a, 160, b], rgb=rgb(KERB), **words(rgb(KERB), 152, b - a)))
    low = c[196:] != 0
    (a, b), cols = runs(low.any(1))[0], runs(low.any(0))
    col = Counter(c[196:][low].tolist()).most_common(1)[0][0]
    out.append(dict(kind='logo', box=[cols[0][0], 196 + a, cols[-1][1], 196 + b], rgb=rgb(col), **words(rgb(col), cols[-1][1] - cols[0][0], b - a)))
    return out


def record():
    per, frames, before, rows, fixed = FRAMES // STARTS, [], [], [], None
    for seed in range(FIRST, FIRST + STARTS):
        e, rng = start('freeway', seed), random.Random(seed)
        f = e.getScreenRGB().copy()
        sense, seq, score, t, wild = Sense(f), [], 0, 0, False
        fixed = fixed or still(f)
        while not e.game_over():
            f = e.getScreenRGB().copy()
            if len(seq) % 15 == 0:
                wild = rng.random() < 1 / 3
            y, cars = sense(f)
            a = rng.choice((2, 0, 5)) if wild else choose('look', sense, y, cars, 4, 16, 2)
            seq.append((t, f, a, score, wild))
            for _ in range(4):
                score += e.act(a); t += 1
                if e.game_over():
                    break
        for j in sorted(rng.sample(range(2, len(seq)), per)):       # spread over the whole game
            at, pic, button, points, free = seq[j]
            old = {(x['kind'], x.get('lane'), x.get('side')): x['box'] for x in label(seq[j - 2][1])}
            things = label(pic)
            for x in things:                                       # did it move in the last 8 frames (two decisions)?
                was = old.get((x['kind'], x.get('lane'), x.get('side')))
                x['moved'] = None if was is None else [x['box'][0] - was[0], x['box'][1] - was[1]]
            rows.append(dict(frame=len(frames), seed=seed, t=at, button=button, score=points, wild=free, things=things))
            frames.append(pic); before.append(seq[j - 2][1])
        print('start', seed, 'frames', t, 'decisions', len(seq), 'crossings', score, 'kept', per, 'seconds', took(), flush=True)
    np.savez_compressed(OUT / f'{name}-frames.npz', frames=np.stack(frames), before=np.stack(before))
    REC.write_text(json.dumps(dict(args=ARGS, asks=ASKS, still=fixed, rows=rows)))
    # checks of the truth, and the counts before the model is asked
    of = lambda kind: [x for r in rows for x in r['things'] if x['kind'] == kind]
    print('kept', len(rows), 'frames; things a frame', Counter(len(r['things']) for r in rows).most_common(5))
    print('still:', Counter(x['kind'] for x in fixed), {x['kind']: (x['box'], x['colour'], x['inside'], x['size'], x['form']) for x in fixed if x['kind'] in ('kerb', 'logo')},
          'a dash', [(x['box'], x['colour'], x['inside'], x['size'], x['form']) for x in fixed if 'dash' in x['kind']][:1])
    for kind in ('chicken', 'other chicken', 'score digit'):
        z = of(kind)
        print(kind, len(z), 'boxes wide by tall', Counter((x['box'][2] - x['box'][0], x['box'][3] - x['box'][1]) for x in z).most_common(6), 'pixels', Counter(x.get('pixels') for x in z).most_common(4),
              'left edge', Counter(x['box'][0] for x in z).most_common(6), 'on the middle line', sum(bool(x.get('line')) for x in z), 'mended', sum(bool(x.get('mend')) for x in z), 'partly hidden', sum(bool(x.get('odd')) for x in z),
              'words', Counter((x['colour'], x['inside'], x['size'], x['form']) for x in z).most_common(4), 'moved', Counter(tuple(x['moved']) if x['moved'] else None for x in z).most_common(5))
    print('chicken top row, lowest', min(x['box'][1] for x in of('chicken')), 'frames without a chicken', sum(not any(x['kind'] == 'chicken' for x in r['things']) for r in rows), 'by tens:', sorted(Counter(x['box'][1] // 10 * 10 for x in of('chicken')).items()))
    print('score:', Counter(r['score'] for r in rows).most_common(40))
    for i in range(10):
        z = [x for x in of('car') if x['lane'] == i]
        x = z[0]
        print('lane', i, 'cars', len(z), 'colour %02x%02x%02x' % tuple(x['rgb']), 'word', x['colour'], 'near', x['near'], 'inside practice', x['inside'], 'hue, saturation, value', x['hsv'], 'hue off', x['off'], x['size'], x['form'],
              '| wide by tall', Counter((x['box'][2] - x['box'][0], x['box'][3] - x['box'][1]) for x in z).most_common(4), 'cut by the edge', sum(x['cut'] for x in z), 'partly hidden', sum(x['hid'] for x in z),
              'in two parts', sum(x['split'] for x in z), 'moved across in 8 frames', Counter(x['moved'][0] if x['moved'] else None for x in z).most_common(4), 'colours', len({tuple(x['rgb']) for x in z}))
    for a in ASKS:
        for strict in (False, True):
            n = Counter()
            kinds = Counter()
            for r in rows:
                z = [x for x in r['things'] + fixed if fits(a['words'], x, strict)]
                n[len(z)] += 1
                kinds.update('car, lane %d' % x['lane'] if x['kind'] == 'car' else x['kind'] for x in z)
            print('FITS', a['words'].ljust(26), 'inside practice only' if strict else 'by the nearest word  ', '| things that fit, frames:', sorted(n.items()), '|', dict(kinds.most_common()))
    big = [np.kron(frames[i], np.ones((4, 4, 1), np.uint8)) for i in (0, len(frames) // 2, len(frames) - 1)]
    for im, i in zip(big, (0, len(frames) // 2, len(frames) - 1)):  # the boxes drawn on three frames, for the eye only
        for x in rows[i]['things'] + fixed:
            l, t, r, b = (4 * v for v in x['box'])
            im[t, l:r] = im[b - 1, l:r] = im[t:b, l] = im[t:b, r - 1] = (255, 0, 255)
    Image.fromarray(np.hstack(big)).save(OUT / f'{name}-check.png')
    print('peak memory, kB', __import__('resource').getrusage(__import__('resource').RUSAGE_SELF).ru_maxrss, 'seconds', took())


def ask(ck):
    """one checkpoint: every description on every frame, the reader alone; then Pong's whole frames through the same code. Saved after each description; the same command goes on"""
    rec = json.loads(REC.read_text())
    rows, frames = rec['rows'], np.load(OUT / f'{name}-frames.npz')['frames']
    res = json.loads(part(ck).read_text()) if part(ck).exists() else {}
    X.CK = X.KEEP / ('exp288' if ck == 'look3000' else 'exp290') / f'{ck}.pt'
    q, w = X.ready()
    game = L.fix(json.loads((L.ROOT / 'naming-pong.json').read_text())['program'])        # the reader's own page, as exp288_look and exp291 load it
    print(ck, 'rule', w.rule, 'saves', H.SAVES[0], 'frames', frames.shape, 'seconds', took(), flush=True)

    def said(d, high):
        return None if d[0] in (None, 10) else [E.value(d[:3]) * 160, E.value(d[3:]) * high]

    with torch.no_grad():
        for a in rec['asks']:
            key = a['words']
            if key in res:
                continue
            if time.time() - clock > 400:
                return False
            bag, need = W.G.bagged({W.S.AT[x] for x in key.split()}), []
            for r in rows:
                z = [x for x in r['things'] if fits(key, x)]
                z = [x for x in z if x['kind'] == 'chicken'] or z                       # the first guess only: the chicken if it fits, else the first thing that fits, else none
                xy = [(z[0]['box'][0] + z[0]['box'][2]) / 320, (z[0]['box'][1] + z[0]['box'][3]) / 420] if z else [-1., -1.]
                need.append(((frames[r['frame']], [(bag, *xy)]), 0))
            got = L.alone(q, need, game, w.rule)
            res[key] = [dict(frame=r['frame'], read=g['read'], said=said(g['read'], 210)) for r, g in zip(rows, got)]
            part(ck).write_text(json.dumps(res, default=float))
            print('ASKED', ck, key.ljust(26), len(got), 'none', sum(x['said'] is None for x in res[key]), 'seconds', took(), 'peak', torch.cuda.max_memory_allocated(), flush=True)
        if 'pong ball' not in res:                                                      # the anchor: exp291's whole Pong frames, its truth, its two descriptions, this code
            if time.time() - clock > 400:
                return False
            old, pics = json.loads((PONG / 'whole-record.json').read_text())[:FRAMES], np.load(PONG / 'whole-frames.npz')['frames']
            xy = lambda r, k: [-1., -1.] if r['now'][k] is None else [r['now'][k][0] / 160, (r['now'][k][1] + 34) / 210]
            need = [((pics[r['frame']], [(W.BAGS['ball'], *xy(r, 'ball')), (W.BAGS['pad'], *xy(r, 'pad'))]), k) for r in old for k in (0, 1)]
            got = L.alone(q, need, game, w.rule)
            for k, thing in enumerate(('ball', 'pad')):
                res[f'pong {thing}'] = [dict(frame=r['frame'], read=got[2 * i + k]['read'], said=said(got[2 * i + k]['read'], 210), true=None if r['now'][thing] is None else [r['now'][thing][0], r['now'][thing][1] + 34])
                                        for i, r in enumerate(old)]
                z = res[f'pong {thing}']
                there = [x for x in z if x['true']]
                print('PONG', ck, thing, 'there', len(there), 'within 2 pixels', round(100 * np.mean([x['said'] is not None and max(abs(x['said'][0] - x['true'][0]), abs(x['said'][1] - x['true'][1])) <= 2 for x in there]), 1),
                      'not there', len(z) - len(there), 'none', sum(x['said'] is None for x in z if not x['true']), 'seconds', took(), flush=True)
    res['done'] = True
    part(ck).write_text(json.dumps(res, default=float))
    return True


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    if RECORD:
        record()
        print('DONE')
    elif not REC.exists():
        print('no record: run the `record` part first (CPU)')
        print('FAILED')
    elif todo:
        import exp288_page as H
        H.SAVES[0] = todo == 'save3000'
        import exp289_page as W
        import exp289_pong as X
        import exp288_look as L
        from exp289_page import E, np, torch
        ask(todo)
        print('DONE' if all(done(ck) for ck in CKS) else 'RESUME')
    else:
        print('DONE')
