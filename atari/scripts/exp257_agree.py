"""exp257: do the table programs choose what the full programs chose? CPU. Same recorded frames, decision by decision.
Predictions: Freeway 95% or more, Pong 85-95% (most misses one step either side of waiting)."""
import json, sys
from collections import Counter
from pathlib import Path
from exp254_lang import Program, MOVES
here = Path('writeup/one-machine/programs')
index = lambda m: [MOVES.index(x) for x in m]


def pair(full, small, feeds, warm=1):
    a, b = (Program((Path(p) if '/' in p else here / (p + '.pal')).read_text(), index) for p in (full, small))
    print(small, 'tables', len(b.tables), 'entries', [len(t) for t in b.tables.values()], 'total', sum(map(len, b.tables.values())),
          'lines run', len(b.rows))
    mix, n = Counter(), 0
    for feed in feeds:
        s, t = {}, {}
        for see in feed:
            out = []
            for p, st in ((a, s), (b, t)):
                g = p.step(st)
                try:
                    ask = next(g)
                    while True:
                        ask = g.send(see(ask))
                except StopIteration as e:
                    out.append(MOVES[e.value[0]])
            mix[tuple(out)] += 1
            n += 1
    print('  agree', round(sum(v for k, v in mix.items() if k[0] == k[1]) / n, 4), 'of', n, {f'{k[0]}>{k[1]}': v for k, v in mix.items() if k[0] != k[1]})


def pong(tag):
    for _, x, y, p, *_ in json.loads(Path(f'results/exp253/{tag}-trace.json').read_text()):
        yield lambda ask, x=x, y=y, p=p: (x, y) if ask[2] == 'BRIGHT_SMALL' else (141, p)


def freeway(r):
    q = r['readings']
    for i in range(0, len(q), 3):
        hen, up, side = q[i:i + 3]
        yield lambda ask, hen=hen, up=up, side=side: hen if ask[2] == 'HEN' else up if ask[3][1] < hen[1] else side


if __name__ == '__main__':
    pair('pong', sys.argv[2] if len(sys.argv) > 2 else 'pong-tables', [pong('timed')])
    runs = json.loads(Path('results/exp254/testlook.json').read_text())['runs'][:6]
    pair('lookout', sys.argv[1] if len(sys.argv) > 1 else 'lookout-tables', [freeway(r) for r in runs])
    print('DONE')
