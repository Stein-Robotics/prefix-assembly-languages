"""CPU replay of the saved Skiing buttons. Helpers from exp317_play and atari_replay."""
import json, random, pickle
from pathlib import Path
import numpy as np
from PIL import Image
import exp317_count as C

ART = Path('writeup/atari/artifacts')
def boxes(f):
    """true places in pixels by the game's colours: the skier's box (None), whether a tree touches it, the blue flags' boxes. Scoring only"""
    y, x = np.where((f[30:72] == C.RED).all(-1))
    ski = [int(x.min()), int(y.min()) + 30, int(x.max()) + 1, int(y.max()) + 31] if len(x) else None
    tree = False
    if ski:
        a = f[max(0, ski[1] - 2):ski[3] + 2, max(0, ski[0] - 2):ski[2] + 2].astype(int)
        tree = bool(((a[..., 1] > a[..., 0] + 20) & (a[..., 1] > a[..., 2] + 20)).sum() > 3)
    m, out = (f == C.BLUE).all(-1), []
    ys = np.where(m.any(1))[0]
    for g in np.split(ys, np.where(np.diff(ys) > 6)[0] + 1) if len(ys) else []:
        xs = np.where(m[g[0]:g[-1] + 1].any(0))[0]
        out += [[int(h[0]), int(g[0]), int(h[-1]) + 1, int(g[-1]) + 1] for h in np.split(xs, np.where(np.diff(xs) > 3)[0] + 1)]
    return dict(ski=ski, tree=tree, flags=out)


def gif(name, shots, a, b):
    z = [shots[f] for f in range(a, b, 2)]
    code = lambda x: (x[..., 0].astype(np.int32) << 16) | (x[..., 1].astype(np.int32) << 8) | x[..., 2]
    colours = np.unique(np.stack([code(x) for x in z]))
    assert len(colours) < 255
    pal = [int(c) >> s & 255 for c in colours for s in (16, 8, 0)]
    big = []
    for x in z:
        im = Image.fromarray(np.searchsorted(colours, code(x)).astype(np.uint8).repeat(3, 0).repeat(3, 1), 'P')
        im.putpalette(pal)
        big.append(im)
    wait = [(30, 30, 40)[i % 3] for i in range(len(z))]
    path = ART / f'{name}.gif'
    big[0].save(path, save_all=True, append_images=big[1:], duration=wait, loop=0, optimize=False, disposal=1)
    got, t = Image.open(path), 0                                   # read back: what is on show at the time of every frame (equal neighbours are stored once, with their times added)
    ends, seen = np.cumsum(wait), []
    for i in range(got.n_frames):
        got.seek(i)
        t += got.info['duration']
        seen.append((t, np.asarray(got.convert('RGB'))))
    k, same = 0, 0
    for i, x in enumerate(z):
        while seen[k][0] < ends[i]:
            k += 1
        same += bool((seen[k][1] == x.repeat(3, 0).repeat(3, 1)).all())
    return dict(file=str(path), frames=[a, b - 2], shown=len(z), seconds=round(sum(wait) / 1000, 2), megabytes=round(path.stat().st_size / 1e6, 2), stored=got.n_frames, stored_seconds=t / 1000, shown_exactly=same, size=list(got.size), colours=len(colours))



g = json.loads(Path('results/exp317/e317play.json').read_text())['runs'][0]
seed = g['seed']
assert seed == 45000
def start():
    e = C.new(seed)
    count = random.Random(seed).randrange(31)
    return e, count, sum(e.act(0) for _ in range(count))

e, frame, score = start()
shots = {}
for i, row in enumerate(g['log']):
    pos = boxes(e.getScreenRGB())
    count = int(e.getRAM()[107])
    assert frame == row['frame'] and row['left'] == count//16*10 + count%16, i
    assert all(pos[k] == row[k] for k in ('ski','flags')), i
    if i in g['saves']:
        state = pickle.dumps(e.cloneState(include_rng=True))
        e, _, _ = start()
        e.restoreState(pickle.loads(state))
    for _ in range(8):
        if 720 <= frame < 1260 and frame % 2 == 0:
            shots[frame] = e.getScreenRGB().copy()
        score += e.act({1:4, 3:3}.get(row['slot'], 0))
        frame += 1
        if e.game_over():
            break
assert e.game_over() and score == g['score'] and frame == g['frames']
report = gif('skiing-play', shots, 720, 1260)
assert report['shown_exactly'] == report['shown'] == 270
print(seed, len(g['log']), score, frame, report)
