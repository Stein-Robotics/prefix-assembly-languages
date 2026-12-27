"""exp316, the trial of late scores: Pong decisions at own score 10 to 20 (and 0 to 9 beside them), from games Python plays with step 1's erring eyes. CPU only, no model.
Args: <run>     results/exp316/late.json, late.npz, in the form of exp289_pong.record (now, was: true places of this decision and the one before)"""
import sys
sys.argv = [sys.argv[0], 'x', 'x', '0', '0', '0', 'fine']
import exp316_forecast as A
from exp316_forecast import X, W, OUT, Fine, step_of, start, np, json, random
from collections import Counter

p = (setattr(W, 'SOURCE', A.PROGRAM), W.program(random.Random(0)))[1]
WANT = {**{s: 30 for s in range(10, 21)}, **{s: 12 for s in range(10)}}
bag = {s: [] for s in WANT}
six = lambda s: X.SEEN if s is None else [s[0] // 10, s[0] % 10, 0, s[1] // 10, s[1] % 10, 0]
for seed in range(29600, 29624):
    e, rng, eyes, r, cells, was = start('pong', seed), random.Random(seed), Fine(0), dict(frames=0, score=0, events=[], done=False), X.fresh(p), None
    while not r['done'] and r['frames'] < 65100:
        a = e.getScreenRGB().copy()
        now, n = W.spot(a[34:194])
        now = {k: v and (v[0], v[1] + 34) for k, v in now.items()}
        own, other = sum(x > 0 for _, x in r['events']), sum(x < 0 for _, x in r['events'])
        if was is not None and rng.random() < .02:
            bag[min(own, 20)].append((a, now, n, was, seed, r['frames'], own, other))
        see = {k: v and eyes(k, 'hid' if k == 'pad' and n['pad'] < 16 else k, v, rng)[0] for k, v in now.items()}
        slot, end, _ = X.right(p, cells, X.things(p, {k: six(v) for k, v in see.items()}))
        cells, was = X.carry(p, end), now
        X.step(e, r, slot, 65100)
    print(seed, r['score'], r['frames'], flush=True)
frames, rows, rng = [], [], random.Random(316)
for s, k in WANT.items():
    for a, now, n, was, seed, t, own, other in rng.sample(bag[s], min(k, len(bag[s]))):
        rows.append(dict(group='late' if own >= 10 else 'early', kind='usual', seed=seed, t=t, now=now, seen=n, was=was, frame=len(frames), own=own, other=other))
        frames.append(a)
np.savez_compressed(OUT / 'late.npz', frames=np.stack(frames))
(OUT / 'late.json').write_text(json.dumps(rows, default=float))
print('kept', Counter(r['group'] for r in rows), 'by own score', sorted(Counter(r['own'] for r in rows).items()), 'games', len({r['seed'] for r in rows}), 'balls', sum(r['now']['ball'] is not None for r in rows)); print('DONE')
