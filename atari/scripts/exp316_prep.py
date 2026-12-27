"""exp316, step 3: what the bare model is asked about: the 200 `fresh` recorded frames of Pong (results/exp309/record.npz) and of Freeway (results/exp315/record.npz), for each the frame of the decision before and the button of our program with exact eyes. CPU only, no model.
Args: <run> pong | freeway     results/exp316/bare-<game>.npz (now, before), bare-<game>.json
The frame before was not kept: the recorded games are played again the same way (every random number is seeded) and each kept frame is compared with the one on disk."""
import sys
run, game = sys.argv[1:3]
import json, random
from collections import Counter
from pathlib import Path
OUT = Path('results/exp316')
if game == 'pong':
    sys.argv = ['x', 'e316', 'record']
    import exp309_play as Z
    from exp309_play import np
    X = Z.set_up(True)
    src = Path('results/exp309')
    want = [r for r in json.loads((src / 'record.json').read_text()) if r['group'] == 'fresh']
    p = X.W.program(random.Random(0))
    shots = {}
    for seed in {r['seed'] for r in want if r['was'] is not None}:
        e, rng, r, cells, wild, last = X.begin(seed), random.Random(seed), dict(frames=0, score=0, events=[], done=False), X.fresh(p), False, None
        for t in range(2000):                                      # exp289_pong.record, line for line
            if t % 15 == 0:
                wild = rng.random() < 1 / 3
            a = X.crop(e)
            now, _ = X.spot(a)
            if any(w['seed'] == seed and w['t'] == t for w in want):
                shots[seed, t] = a, last
            last = a
            slot, end, _ = X.right(p, cells, X.things(p, {k: X.digits(x) for k, x in now.items()}))
            cells = X.carry(p, end)
            if wild and t % 3 == 0:
                b = rng.choice((1, 2, 3))
            X.step(e, r, b if wild and t % 15 > 2 or wild and t % 3 == 0 else slot, 10 ** 9)

    def button(r):
        d = lambda s: X.things(p, {k: X.digits(x) for k, x in s.items()})
        end = {} if r['was'] is None else X.right(p, X.fresh(p), d(r['was']))[1]
        return {1: 'UP', 2: 'WAIT', 3: 'DOWN'}[X.right(p, X.carry(p, end), d(r['now']))[0]]
else:
    sys.argv = ['x', 'e316', 'record']
    import exp315_play as A
    from exp315_play import np, G, C, T, PAGES, ACT, begin, cut, sx, sy, mid
    G.POOLS = G.pools()
    src = Path('results/exp315')
    want = [r for r in json.loads((src / 'record.json').read_text()) if r['group'] == 'fresh']
    shots = {}
    for seed in {r['seed'] for r in want}:
        e, rng, held, turn, wild, eyes, last, n = begin(seed), random.Random(seed), {}, 0, False, G.Eyes(f'record {seed}'), None, 0
        while not e.game_over():                                   # exp315_play.record, line for line
            if n % 15 == 0:
                wild = rng.random() < 1 / 3
            a = e.getScreenRGB().copy()
            eyes.frame(cut(C.label(a)))
            if any(w['seed'] == seed and w['t'] == n for w in want):
                shots[seed, n] = a, last
            last, n = a, n + 1
            slot, _, turn = T.decide(PAGES, held, turn, eyes)
            b = rng.choice((0, 2, 5)) if wild else ACT.get(slot, 0)
            for _ in range(4):
                e.act(b)
                if e.game_over():
                    break

    def button(r):
        things = C.label(frames[r['frame']])

        def eyes(words, box):
            t, b, l, q = box
            z = sorted((sy(mid(x['box'])[1]) // 10, sx(mid(x['box'])[0]) // 10, sy(mid(x['box'])[1]), sx(mid(x['box'])[0])) for x in things if set(words) <= {*x['near'], x['size'], x['form']} and t <= sy(mid(x['box'])[1]) <= b and l <= sx(mid(x['box'])[0]) <= q)
            return (z[0][3], z[0][2]) if z else None
        return 'UP' if T.decide(PAGES, {c: tuple(v) for c, v in r['held'].items()}, r['turn'], eyes)[0] == 4 else 'WAIT'
frames = np.load(src / 'record.npz')['frames']
now, before, rows = [], [], []
for r in want:
    a, b = shots.get((r['seed'], r['t']), (None, None))
    rows.append(dict(seed=r['seed'], t=r['t'], button=button(r), same=a is not None and bool((a == frames[r['frame']]).all()), before=b is not None))
    now.append(frames[r['frame']]); before.append(frames[r['frame']] if b is None else b)
np.savez_compressed(OUT / f'bare-{game}.npz', now=np.stack(now), before=np.stack(before))
(OUT / f'bare-{game}.json').write_text(json.dumps(rows))
print(game, 'frames', len(rows), 'played again and equal to the one on disk', sum(r['same'] for r in rows), 'without a frame before', sum(not r['before'] for r in rows), 'buttons', Counter(r['button'] for r in rows)); print('DONE')
