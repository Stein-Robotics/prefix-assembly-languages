"""exp264 step 1: both games as plain assembly over the small book (exp266). No model, CPU.
  add d a b | times d a b | flip d a | size d a | quarter d a | set d a | jpos a L (jump if a > 0) | jnot a L (jump if a <= 0)
A test is a subtraction (add of a negative constant) and a jump on the sign (follow-up 89). The host still supplies FIND, SPAN, DIGIT, OLD, BIN.
Prediction: same move as pong-prims / lookout-prims on every recorded decision; 40-60 lines run a decision.
Args: pong|freeway [part parts [dump]]   dump: keep 400 evenly spread decisions (input cells, right slot) for exp264_run.py"""
import sys
from collections import Counter
from exp254_lang import parse, number
from exp261_prims import Prims, line, drive, pong, freeway, json, Path, Program, here, index, MOVES

HOST = ('VIEW', 'FIND', 'SPAN', 'DIGIT', 'OLD', 'BIN')


def assemble(src):
    """-> [[label or None, op, args...]] and the moves of the ACT line"""
    out, n = [], [0]
    emit = lambda *a: out.append(list(a))

    def label():
        n[0] += 1
        return f'L{n[0]}'

    def test(x, cmp, c, skip):
        """jump to skip when `x cmp c` is false"""
        c = int(c)
        jump, k = {'<': ('jpos', c - 1), '<=': ('jpos', c), '>': ('jnot', c), '>=': ('jnot', c - 1), '=': ('jnot', c - 1) if c == 1 else ('jpos', c)}[cmp]
        assert cmp != '=' or c in (0, 1)
        if k:
            emit('add', 't', x, str(-k))
        emit(jump, 't' if k else x, skip)

    for _, guard, op, a in parse(src):
        if op in HOST or op == 'REPEAT':
            continue
        if op == 'NEG' and guard and guard == (a[0], '<', '0'):
            emit('size', a[0], a[0])
            continue
        skip = label() if guard else None
        if guard:
            test(*guard, skip)
        d = a[0]
        if op in ('ADD', 'SUB'):
            x, y = a[1:]
            if op == 'SUB' and number(y) is not None:
                y = str(-int(y))
            elif op == 'SUB':
                emit('flip', 't', y)
                y = 't'
            if x == '0':
                out[-1][1] = d                      # 0 - y is just the flip
            elif y == '0':
                emit('set', d, x)
            else:
                emit('add', d, x, y)
        elif op == 'MUL':
            emit('times', *a)
        elif op == 'DIV':
            assert a[2] == '4'
            emit('quarter', d, a[1])
        elif op == 'NEG':
            emit('flip', d, d)
        elif op == 'SET':
            emit('set', *a)
        elif op == 'CLAMP':
            for cmp, c in (('>', a[2]), ('<', a[1])):
                l = label()
                test(d, cmp, c, l)
                emit('set', d, c)
                emit('label', l)
        elif op == 'CUT':                           # five slots, three moves: two tests are enough
            lo, hi = a[3], a[4]
            l = label()
            emit('set', d, '1')
            test(a[1], '>', lo, l)
            emit('set', d, '2')
            test(a[1], '>', hi, l)
            emit('set', d, '3')
            emit('label', l)
        elif op == 'ACT':
            moves = a[1:]
        if guard:
            emit('label', skip)
    prog, wait = [], []
    for x in out:
        if x[0] == 'label':
            wait.append(x[1])
        else:
            prog.append([wait, *x])
            wait = []
    prog.append([wait, 'end'])
    return prog, moves


def run(prog, cell, k):
    """-> lines run. Everything read or written is on the number line; k.plus and k.times keep the facts met."""
    at = {l: i for i, r in enumerate(prog) for l in r[0]}
    v = lambda x: k.g(cell[x] if number(x) is None else int(x))
    i, path = 0, []
    while prog[i][1] != 'end':
        path.append(i)
        _, op, *a = prog[i]
        i += 1
        if op in ('jpos', 'jnot'):
            if (v(a[0]) > 0) == (op == 'jpos'):
                i = at[a[1]]
        else:
            u = [v(x) for x in a[1:]]
            cell[a[0]] = dict(add=lambda: k.plus(*u), times=lambda: k.times(*u), flip=lambda: -u[0], size=lambda: abs(u[0]), set=lambda: u[0],
                              quarter=lambda: k.g((2 * abs(u[0]) + 4) // 8 * (1 if u[0] >= 0 else -1)))[op]()
    return path


def main():
    game, part, parts = sys.argv[1], *map(int, (sys.argv[2:4] or (0, 1)))
    keep, read = [], None
    src = (here / f"{dict(pong='pong-prims', freeway='lookout-prims')[game]}.pal").read_text()
    prog, moves = assemble(src)
    if part == 0:
        for r in prog:
            print(','.join(r[0]).ljust(6), *r[1:])
    host = '\n'.join(l for l in src.splitlines() if l.split() and l.split()[0] in HOST) + '\nSET slot 0\nACT slot WAIT WAIT WAIT WAIT WAIT\nREPEAT 4'
    k = Prims(line(10, 1.2))
    ref, h = Program(src, index, k.plus, k.times), Program(host, index)
    feeds = [list(pong('timed'))] if game == 'pong' else [list(freeway(r)) for r in json.loads(Path('results/exp254/testlook.json').read_text())['runs'][:4]]
    k2, same, n, lens, ops, taken, bad = Prims(line(10, 1.2)), 0, 0, [], Counter(), Counter(), []
    for f in feeds:
        st, st2 = {}, {}
        for j, s in enumerate(f):
            # frame counts advance with REPEAT; the host program keeps the real one's count
            st2['frame'] = st.get('frame', 0)
            want = drive(ref, st, s)
            drive(h, st2, s)
            cell = dict(h.last)
            read = read or sorted({x for r in prog for x in r[2:] if x in cell})
            row = {x: k2.g(cell[x]) for x in read}
            path = run(prog, cell, k2)
            got = MOVES.index({'1': 'UP', '2': 'WAIT', '3': 'DOWN'}[str(cell['slot'])]) if game == 'pong' else MOVES.index(moves[cell['slot']])
            keep.append([row, cell['slot'], st2['frame']])
            same += got == want
            n += 1
            lens.append(len(path))
            if got != want and len(bad) < 3:
                bad.append((j, MOVES[want], MOVES[got]))
            for x, y in zip(path, path[1:] + [len(prog) - 1]):
                ops[prog[x][1]] += 1
                if prog[x][1][0] == 'j':
                    taken[y != x + 1] += 1
    print(game, 'lines', len(prog) - 1, 'decisions', n, 'same move', same, 'first differences', bad)
    print('lines run a decision: mean', round(sum(lens) / n, 1), 'max', max(lens), 'by op', {o: round(c / n, 1) for o, c in ops.items()}, 'jumps taken / not', taken[True], taken[False])
    print('book facts met: add', len(k2.used['add']), 'times', len(k2.used['mul']))
    if 'dump' in sys.argv:
        out = Path('results/exp264')
        out.mkdir(exist_ok=True)
        (out / f'cells-{game}.json').write_text(json.dumps(dict(prog=prog, cells=keep[7::max(1, len(keep) // 400)][:400])))
        print('kept', len(keep[7::max(1, len(keep) // 400)][:400]), 'inputs', read)
    print('DONE')


if __name__ == '__main__':
    main()
