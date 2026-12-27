"""exp315: freeway-way.pal under names, then played by the model, exp307/step3000.pt. exp310_play.py as it is, with the new file and its results under results/exp315. No training. Needs a GPU.
Args: <run> record             recorded decisions, played by Python with step 1's ERRING eyes (exp315_gate.Eyes), so that the states are those of play; a third of the time random buttons (CPU; no model)
      <run> screen <sets>      random name sets on 100 recorded decisions
      <run> choose             the best 12 on 300 others, the best of them on 200 fresh ones
      <run> fired              the chosen set on 60 decisions in which the new rows set a move against the lane to 0 and 60 in which the chicken's look was wrong, scored apart
      <run> play <first> <count>   whole games, resumable
What Python does while the model plays: the list in exp310_play.py. When the chicken is LOST (page `see` ends at once and saves nothing) its rule `a saved cell opens three pages, then none` leaves page `decide` without cells, and the press is then UP (1,551 of 1,551 in exp310)."""
import sys
sys.path[:0] = ['scripts', 'wsp']
import exp310_page as T
T.FILE = T.HERE / 'freeway-way.pal'
import exp310_play as P
from exp310_play import *
import exp315_gate as G
P.OUT = OUT = Path('results/exp315')
FIRED = dict(zeroed=60, lost=60)
cut = lambda things: [[t['kind'], t.get('lane'), sx(mid(t['box'])[0]), sy(mid(t['box'])[1]), t['box'], '+'.join(t['near'])] for t in things]


def record(run):
    G.POOLS = G.pools()
    frames, rows, extra = [], [], {k: [] for k in FIRED}
    for g, (first, count, want) in GROUPS.items():
        for seed in range(first, first + count):
            e, rng, held, turn, wild, bag, eyes = begin(seed), random.Random(seed), {}, 0, False, [], G.Eyes(f'record {seed}')
            while not e.game_over():
                n = len(bag)
                if n % 15 == 0:
                    wild = rng.random() < 1 / 3
                a = e.getScreenRGB().copy()
                eyes.frame(cut(C.label(a)))
                bag.append((a, dict(group=g, seed=seed, t=n, held={c: list(v) for c, v in held.items()}, turn=turn)))
                slot, _, turn = T.decide(PAGES, held, turn, eyes)
                path = T.run(PAGES[2], {c: v for c, (v, t) in held.items() if turn - t <= 3}, None)[3]
                bag[-1][1].update(zeroed=any(PAGES[2]['rows'][i] == ('set', ['drift', '0']) for i in path), lost=eyes.now['hen'][0] != 'on')
                button = rng.choice((0, 2, 5)) if wild else ACT.get(slot, 0)
                for _ in range(4):
                    e.act(button)
                    if e.game_over():
                        break
            for a, r in random.Random(seed).sample(bag, want // count):
                rows.append(dict(r, frame=len(frames)))
                frames.append(a)
            if g == 'fresh':
                for k in FIRED:
                    extra[k] += [x for x in bag if x[1][k]]
            print('RECORD', g, seed, 'decisions', len(bag), {k: sum(r[k] for _, r in bag) for k in FIRED}, 'seconds', took(), flush=True)
    for k, many in FIRED.items():
        for a, r in random.Random(315).sample(extra[k], many):
            rows.append(dict(r, group=k, frame=len(frames)))
            frames.append(a)
    np.savez_compressed(OUT / 'record.npz', frames=np.stack(frames))
    (OUT / 'record.json').write_text(json.dumps(rows))
    print('kept', Counter(r['group'] for r in rows), {k: Counter(r['group'] for r in rows if r[k]) for k in FIRED}); print('DONE')


@torch.no_grad()
def fired(run):
    ps = plain(json.loads((OUT / 'choose.json').read_text())['program'])
    q, ws = ready()
    out = {}
    for k in FIRED:
        rows = out[k] = score(q, ws, ps, Cases(k), Pictures(q))
        print('GROUP', k, json.dumps(brief(rows)), flush=True)
        for x in wrong(rows, ps):
            print('SLIP', k, x)
    (OUT / 'fired.json').write_text(json.dumps(out, default=int))
    print('peak', torch.cuda.max_memory_allocated()); print('DONE')


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    run, what, a = M.ARGS[0], M.ARGS[1], [int(x) for x in M.ARGS[2:]]
    if what == 'play':
        play(run, *a, plain(json.loads((OUT / 'choose.json').read_text())['program']))
    else:
        dict(record=record, screen=screen, choose=choose, fired=fired)[what](run, *a)
