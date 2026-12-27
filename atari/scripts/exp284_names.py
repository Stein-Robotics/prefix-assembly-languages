"""exp284, the comparison: joint1, same and clean on the same 96 sets of names and the same recorded decisions, everything loaded. No training.
Args: name sets decisions checkpoints...      a checkpoint is <exp folder>/<file>, for example exp282/joint1
For each checkpoint and game: every set on the 100 development decisions; the best set (first of equals) and the names chosen for j on the 300 others, which choose nothing.
The first 24 sets are those of exp282 `names`, so joint1 must give the scores in results/exp282/e282fix.json. Then random programs of 60 and 90 lines, as in exp282 `why`."""
import json, random, sys, time
from pathlib import Path
import exp284_joint as J
import numpy as np, torch
from exp284_joint import E, L, R, D, KEEP, Writer, cells_of, errors, fix, split, whole, ROOT
from exp271_model import names_of


def main():
    clock = time.time()
    name, many, each, cks = J.MINE[0], int(J.MINE[1]), int(J.MINE[2]), J.MINE[3:]
    out, part = Path('results/exp284') / f'{name}.json', Path('results/exp284') / f'{name}-part.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    assert not out.exists(), 'give every run a new name'
    res = json.loads(part.read_text()) if part.exists() else {}
    w = Writer('j')
    m = w.m
    base = m.prefix
    _, _, ti, ts, *_ = L.calibrate(m.v)
    ti = torch.cat([ti, ti[:, :, :E.TK]], 2)
    now = {}

    def together(programs, rng=random):
        pre, have = base(programs, rng)
        mine = (ti + ts * now['lm'])[:, None].expand(-1, len(programs), -1, -1, -1).to(pre.dtype)
        return torch.cat([mine, pre], 3), torch.cat([torch.ones(len(programs), mine.shape[3], dtype=torch.bool, device=D), have], 1)
    w.shuffled = together
    for ckpt in cks:
        ck = torch.load(KEEP / f'{ckpt}.pt', map_location=D, weights_only=True)
        m.p.data.copy_(ck['p']); m.head.data.copy_(ck['head']); now['lm'] = ck['lm']
        for game in ('pong', 'freeway'):
            key, rng, (held, dev) = f'{ckpt}, {game}', random.Random(28200), split(game)
            r = res.setdefault(key, dict(tried=[]))
            sets = [R.real_program(game, rng) for _ in range(many)]
            for n, (p, cells) in enumerate(sets):
                if n < len(r['tried']):
                    continue
                bad = errors(w, p, cells, dev[:each])
                r['tried'].append(dict(naming=n, whole=whole(bad, len(dev[:each])), bad=bad))
                if time.time() - clock > 400:
                    part.write_text(json.dumps(res)); print('RESUME')
                    return
            if 'final' in r:
                continue
            x = [t['whole'] for t in r['tried']]
            print(key, 'sets', len(x), 'mean', round(float(np.mean(x)), 1), 'first 24', round(float(np.mean(x[:24])), 1), 'best', max(x), 'under 50%', sum(a < 50 for a in x), 'seconds', round(time.time() - clock), flush=True)
            best = max(r['tried'], key=lambda t: (t['whole'], -t['naming']))['naming']
            old = fix(json.loads((ROOT / f'naming-{game}.json').read_text())['program'])
            truth, final = json.loads((R.OUT / f'cells-{game}.json').read_text())['cells'], {}
            some = held[:each] if each < 100 else held
            for what, p, cells in (('best', *sets[best]), ('old', old, cells_of(game, old))):
                bad = errors(w, p, cells, some)
                got = w.decide([cells[i] for i in some])
                final[what] = dict(whole=whole(bad, len(some)), written=round(100 * float(np.mean([e == 0 for _, e in got])), 1),
                                   move=round(100 * float(np.mean([s == truth[i][1] for (s, _), i in zip(got, some)])), 1), bad=bad)
                print('  ', what, best if what == 'best' else '', {k: x for k, x in final[what].items() if k != 'bad'}, 'on', len(some), 'others', flush=True)
            r |= dict(final=final, best=best, program=sets[best][0], names=names_of(game, sets[best][0]))
            part.write_text(json.dumps(res))
        if f'{ckpt}, random' not in res:
            m.prefix, rng, r = together, random.Random(2820), {}
            for k in (60, 90):
                progs = [R.random_program(rng, k) for _ in range(15 if each == 100 else 2)]
                with torch.no_grad():
                    r[k] = R.score(m, [(p, [m.page_run(rng, p) for _ in range(4)]) for p in progs])[0]
                print(ckpt, 'random programs of', k, 'whole', r[k]['whole'], 'tokens', r[k]['tokens'], flush=True)
            res[f'{ckpt}, random'] = r
            part.write_text(json.dumps(res))
    out.write_text(json.dumps(dict(args=J.MINE, res=res)))
    part.unlink()
    print('peak', torch.cuda.max_memory_allocated(), round(time.time() - clock, 1))
    print('DONE')


if __name__ == '__main__':
    main()
