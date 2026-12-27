"""exp254: one SmolVLM, one runner, any program. Args: name cap game:program:first:count ...
Host jobs are listed in writeup/one-machine/README.md. The only game-specific line is BUTTONS."""
from exp252_query import torch, sys, time, Path, json, resource, start, D, F, np, projection, kernel, field, store
from exp250_play import Runtime, Image, resize, sensors
from exp253_match import arithmetic
from filters import digits
from exp254_lang import Program, SENSORS, MOVES
from functools import lru_cache
import hashlib

BUTTONS = {'pong': (3, 0, 4), 'freeway': (2, 0, 5)}
root, here = Path('results/exp254'), Path('writeup/one-machine/programs')


class Eyes:
    """Answers the programs' requests for readings. FIND: patch queries. READ: visual prefix entries."""

    def __init__(self, rt):
        self.rt = rt
        w = projection(rt.v)
        self.k = kernel(torch.load(store / 'q.pt', map_location=D, weights_only=True), w)
        ck = torch.load(store.parent / 'exp255/q-1.pt', map_location=D, weights_only=True)
        self.k2, self.floor = kernel(ck['q'], w), ck['b'].tolist()       # CAR, HEN and their thresholds

    @torch.no_grad()
    def __call__(self, asks, frames, seen):
        """asks = {job: (kind, view, sensor[, box])}. One batch per kind and view, jobs in order.
        seen keeps both peaks of a frame, so FIND ball and FIND pad cost one pass. New dict every frame."""
        out, groups = {}, {}
        for j, (kind, v, s, *box) in asks.items():
            groups.setdefault(('BOX' if s in ('CAR', 'HEN') else kind, v), []).append(j)
        for (kind, v), js in groups.items():
            todo = [j for j in js if kind == 'READ' or (j, v) not in seen]
            crops = [frames[j][v[1]:v[3], v[0]:v[2]] for j in todo]
            if kind == 'BOX':
                if todo:
                    maps = (F.conv2d(field(np.stack(crops)), self.k2).cpu().numpy())
                    seen.update(((j, v), m) for j, m in zip(todo, maps))
                for j in js:
                    i = ('CAR', 'HEN').index(asks[j][2])
                    m = seen[j, v][i]
                    l, t, r, b = asks[j][3] if len(asks[j]) > 3 else (0, 0, m.shape[1], m.shape[0])
                    l, t = max(0, l), max(0, t)
                    part = m[t:max(t, b), l:max(l, r)]
                    if not part.size:
                        out[j] = (0, 0, 0)
                        continue
                    y, x = divmod(int(part.argmax()), part.shape[1])
                    out[j] = (x + l, y + t, int(part[y, x] > self.floor[i]))
            elif kind == 'FIND':
                w = v[2] - v[0]
                if todo:
                    peaks = F.conv2d(field(np.stack(crops)), self.k).flatten(2).argmax(-1).tolist()
                    seen.update(((j, v), row) for j, row in zip(todo, peaks))
                for j in js:
                    i = seen[j, v][SENSORS['FIND'].index(asks[j][2])]
                    out[j] = (i % w, i // w)
            else:
                ims = [resize(Image.fromarray(c)) for c in crops]
                out.update(zip(js, self.rt.read(ims, [sensors.index(asks[j][2]) for j in js])))
        return out


def main():
    clock = time.time()
    name, cap, *specs = sys.argv[1:]
    cap, path = int(cap), root / (name + '.json')
    root.mkdir(exist_ok=True)
    assert not path.exists(), 'give every run a new name'
    rt = Runtime('249-600')
    eyes, mem = Eyes(rt), arithmetic(rt.v)
    print('eyes', eyes.floor)
    ops = [lru_cache(maxsize=65536)(f) for f in digits(mem)]

    def table(moves):
        """The action table as answered by the model, checked against the source line."""
        row = tuple(MOVES.index(m) for m in moves)
        got = list(rt.machine.tables([row], axis=1)[0])
        assert got == list(row), (moves, got)
        return got

    jobs = []
    for spec in specs:
        game, prog, first, count, *short = spec.split(':')      # short: `10-1.2` rounds all arithmetic to exp261's number line
        file = Path(prog) if '/' in prog else here / (prog + '.pal')      # a path is a development variant
        use = ops
        if short:
            from exp261_prims import Prims, line
            k = Prims(line(int(short[0].split('-')[0]), float(short[0].split('-')[1])))
            use = [lambda a, b, k=k, f=f: k.g(f(k.g(a), k.g(b))) for f in ops]
            prog += ' ' + short[0]
        p = Program(file.read_text(), table, *use)
        jobs += [(game, prog, s, p) for s in range(int(first), int(first) + int(count))]
    meta = dict(specs=specs, cap=cap, src={prog: p.src for _, prog, _, p in jobs}, fingerprints=rt.fingerprints,
                kernel=hashlib.sha256(eyes.k.cpu().numpy().tobytes()).hexdigest(),
                digits=[[*k, v] for k, v in mem.items()])
    env = [start(game, seed) for game, _, seed, _ in jobs]
    rows = [dict(game=g, program=pr, seed=s, score=0, frames=0, done=False, events=[], actions=[], readings=[])
            for g, pr, s, _ in jobs]
    state, turn = [{} for _ in jobs], 0
    while True:
        live = [i for i, r in enumerate(rows) if not r['done'] and r['frames'] < cap]
        if not live:
            break
        if turn % 2500 == 0:
            print(turn, len(live), [rows[i]['score'] for i in live], round(time.time() - clock, 1))
        assert time.time() - clock < 480, 'too slow for one GPU hold'
        frames = {i: env[i].getScreenRGB().copy() for i in live}
        run = {i: jobs[i][3].step(state[i]) for i in live}
        asks, picked, seen = {i: next(g) for i, g in run.items()}, {}, {}
        while asks:
            got, more = eyes(asks, frames, seen), {}
            for i in asks:
                rows[i]['readings'].append(got[i])
                try:
                    more[i] = run[i].send(got[i])
                except StopIteration as e:
                    picked[i] = e.value
            asks = more
        for i in live:
            r, (m, k) = rows[i], picked[i]
            r['actions'].append(m)
            for _ in range(min(k, cap - r['frames'])):
                x = env[i].act(BUTTONS[r['game']][m])
                if x:
                    r['events'].append([r['frames'], x])
                    r['score'] += x
                r['frames'] += 1
                if env[i].game_over():
                    r['done'] = True
                    break
        turn += 1
    assert rt.digest() == rt.fingerprints
    path.write_text(json.dumps(dict(meta=meta, runs=rows)))
    for r in rows:
        print(r['game'], r['program'], r['seed'], r['score'], r['frames'], r['done'])
    print('peak', resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, torch.cuda.max_memory_allocated(),
          round(time.time() - clock, 1))
    print('DONE')


if __name__ == '__main__':
    main()
