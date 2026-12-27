"""exp254: one parser, compiler and execution path for the arcade programs. No game names, no torch.

A program is a list of lines run top to bottom once per decision. Every value is a named cell.
Cells are cleared after each decision. What survives is the STATE: `frame` and one `old:<cell>` per DELTA.
A decision is a generator: it yields the pictures it needs read, and returns (move, repeat).
Predictions (before any run): the ported Pong program gives the recorded aim, error and action on every
recorded decision, also with the state written to text and reloaded every time; editing single lines gives
the center, chase and attack programs; Freeway gives the recorded actions from the recorded margins.
exp255 added: FIND ... IN left top right bottom (a search box, numbers or cells, relative to the view),
and <object>.seen, which is 0 if the box is empty or the sensor reports nothing there.
exp257 added small values and compiled tables, so that a running program needs lookups and no arithmetic:
  FIND a S NEAR b [l t r b]   position relative to object b: a.dx, a.dy (the box is relative to b too)
  BIN a u c1 c2 ...           which interval u falls in, 0 .. number of cuts
  DIGIT a u [k]               last digit of u counted in steps of k;   OLD a u   u as it was at the last decision
  TABLE a in1 in2 ... END     the lines between are run once for every combination of inputs when the program is
                              compiled; a decision only looks a up. A BIN input stands for the middle of its interval.
  SPAN a u v                  distance u - v between two places on the screen, measured before any rounding (exp261)
  DIV a u v, SNAP a v1 v2 ..  rounded division, nearest listed size (sign kept)
"""
import operator
from itertools import product

CMP = {'<': operator.lt, '<=': operator.le, '>': operator.gt, '>=': operator.ge, '=': operator.eq}
SENSORS = {'FIND': ('BRIGHT_SMALL', 'GREEN_TALL', 'CAR', 'HEN'), 'READ': ('ORDER_X', 'ORDER_Y', 'AHEAD', 'AHEAD_LEFT')}
MOVES = ('UP', 'WAIT', 'DOWN')
# op: number of source values after the destination cell
ARITH = {'SET': 1, 'NEG': 0, 'ADD': 2, 'SUB': 2, 'MUL': 2, 'CLAMP': 2, 'REFLECT': 2, 'DELTA': 1, 'DIV': 2, 'SNAP': None,
         'DIGIT': None, 'OLD': 1, 'SPAN': 2, 'BIN': None}
STATEFUL = ('DELTA', 'OLD', 'BIN', 'DIGIT', 'SPAN')


def number(x):
    try:
        return int(x)
    except ValueError:
        return None


def parse(src):
    """Text -> list of (line number, guard or None, op, args). Refuses anything a run could trip over."""
    rows, known, view, ended, outer = [], {'frame'}, False, False, None

    def need(x, n):
        if number(x) is None and x not in known:
            raise ValueError(f'line {n}: {x} is read before it is written')

    for n, text in enumerate(src.splitlines(), 1):
        w = text.split('#')[0].split()
        if not w:
            continue
        if ended:
            raise ValueError(f'line {n}: nothing may follow REPEAT')
        guard = None
        if w[0] == 'IF':
            if len(w) < 5 or w[2] not in CMP:
                raise ValueError(f'line {n}: bad IF')
            guard = (w[1], w[2], w[3])
            need(w[1], n)
            need(w[3], n)
            w = w[4:]
            if w[0] not in ARITH or w[0] in STATEFUL:
                raise ValueError(f'line {n}: IF cannot guard {w[0]}')
        op, args = w[0], w[1:]
        if op == 'VIEW':
            v = tuple(map(int, args))
            if len(v) != 4 or not (0 <= v[0] < v[2] <= 160 and 0 <= v[1] < v[3] <= 210):
                raise ValueError(f'line {n}: bad VIEW')
            view = True
        elif op in SENSORS:
            near = op == 'FIND' and len(args) in (4, 8) and args[2] == 'NEAR'
            box = near or op == 'FIND' and len(args) == 7 and args[2] == 'IN'
            if near:
                need(args[3] + '.x', n)
                known |= {args[0] + '.dx', args[0] + '.dy'}
            if not view or not (len(args) == 2 or box) or args[1] not in SENSORS[op]:
                raise ValueError(f'line {n}: bad {op}')
            for x in args[4 if near else 3:]:
                need(x, n)
            known |= {args[0] + s for s in ('.x', '.y', '.seen')} if op == 'FIND' else {args[0]}
        elif op in ARITH:
            if outer and op in STATEFUL:
                raise ValueError(f'line {n}: {op} cannot be inside a TABLE')
            if ARITH[op] is not None and len(args) != ARITH[op] + 1 or len(args) < 1 or number(args[0]) is not None or args[0] == 'frame':
                raise ValueError(f'line {n}: bad {op}')
            for x in args[1:]:
                need(x, n)
            if op in ('BIN', 'SNAP'):
                c = [int(x) for x in args[2 if op == 'BIN' else 1:]]
                if not c or sorted(set(c)) != c:
                    raise ValueError(f'line {n}: bad {op}')
            if op == 'DIGIT' and (len(args) not in (2, 3) or len(args) == 3 and not (number(args[2]) or 0) > 0):
                raise ValueError(f'line {n}: bad DIGIT')
            if op in ('NEG', 'CLAMP', 'REFLECT', 'SNAP') or guard:
                need(args[0], n)
            known.add(args[0])
        elif op == 'TABLE':
            if outer or len(args) < 2:
                raise ValueError(f'line {n}: bad TABLE')
            for x in args[1:]:
                need(x, n)
            outer, known = (known, args[0], n), set(args[1:])
        elif op == 'END':
            if not outer or outer[1] not in known:
                raise ValueError(f'line {n}: the TABLE never writes its result')
            known, outer = outer[0] | {outer[1]}, None
        elif outer:
            raise ValueError(f'line {n}: {op} cannot be inside a TABLE')
        elif op == 'CUT':
            c = [int(x) for x in args[2:]]
            if len(c) != 4 or sorted(c) != c:
                raise ValueError(f'line {n}: bad CUT')
            need(args[1], n)
            known.add(args[0])
        elif op == 'ACT':
            if len(args) != 6 or set(args[1:]) - set(MOVES):
                raise ValueError(f'line {n}: bad ACT')
            need(args[0], n)
        elif op == 'REPEAT':
            if len(args) != 1 or not 1 <= int(args[0]) <= 16:
                raise ValueError(f'line {n}: bad REPEAT')
            ended = True
        else:
            raise ValueError(f'line {n}: unknown {op}')
        rows.append((n, guard, op, tuple(args)))
    if outer or not ended or [r[2] for r in rows].count('ACT') != 1:
        raise ValueError('need one ACT and a final REPEAT')
    return rows


class Program:
    """`table` compiles the ACT line; `plus` and `times` do arithmetic. The caller supplies all three,
    so it is always explicit who owns a table."""

    def __init__(self, src, table, plus=operator.add, times=operator.mul, ask=False):
        self.ask = ask      # True: a TABLE line asks the caller for its answer (a model) instead of looking it up here
        self.src, self.plus, self.times = src, plus, times
        self.rows, self.tables = self.compile(parse(src))
        self.moves = table(next(a[1:] for _, _, op, a in self.rows if op == 'ACT'))

    def compile(self, lines):
        """Run each TABLE body once per combination of its inputs. dom: cell -> {what the page holds: value it stands for}."""
        rows, tables, dom, it = [], {}, {}, iter(lines)
        for line in it:
            n, guard, op, a = line
            if op == 'BIN':
                c = [int(x) for x in a[2:]]
                mid = [c[0]] + [(lo + 1 + hi) // 2 for lo, hi in zip(c, c[1:])] + [c[-1] + 1]
                dom[a[0]] = dict(enumerate(mid))
            elif op == 'DIGIT':
                dom[a[0]] = {k: k for k in range(10)}
            elif op == 'OLD':
                dom[a[0]] = dom.get(a[1])
            elif op == 'FIND':
                dom[a[0] + '.seen'] = {0: 0, 1: 1}
            elif op == 'TABLE':
                body = []
                for sub in it:
                    if sub[2] == 'END':
                        break
                    body.append(sub)
                for x in a[1:]:
                    if not dom.get(x):
                        raise ValueError(f'line {n}: {x} has no short list of values')
                out = {}
                for key in product(*[dom[x] for x in a[1:]]):
                    cell = {x: dom[x][k] for x, k in zip(a[1:], key)}
                    for m, g, o, b in body:
                        if not g or CMP[g[1]](value(g[0], cell), value(g[2], cell)):
                            calc(o, b, cell, operator.add, operator.mul)
                    out[key] = cell[a[0]]
                tables[n], dom[a[0]] = out, {v: v for v in sorted(set(out.values()))}
            rows.append(line)
        return rows, tables

    def step(self, state, trace=None):
        plus, times = self.plus, self.times
        cell, new, view, move, repeat = {'frame': state.get('frame', 0)}, {}, None, None, None
        for n, guard, op, a in self.rows:
            if guard and not CMP[guard[1]](value(guard[0], cell), value(guard[2], cell)):
                continue
            d = a[0]
            if op == 'VIEW':
                view = tuple(map(int, a))
            elif op == 'FIND':
                near = len(a) > 2 and a[2] == 'NEAR'
                ox, oy = (cell[a[3] + '.x'], cell[a[3] + '.y']) if near else (0, 0)
                box = tuple(value(x, cell) for x in a[4 if near else 3:])
                if near and box:
                    box = (box[0] + ox, box[1] + oy, box[2] + ox, box[3] + oy)
                x, y, *seen = yield ('FIND', view, a[1], box) if box else ('FIND', view, a[1])
                cell[d + '.x'], cell[d + '.y'], cell[d + '.seen'] = x, y, seen[0] if seen else 1
                if near:
                    cell[d + '.dx'], cell[d + '.dy'] = x - ox, y - oy
            elif op == 'SPAN':
                cell[d] = value(a[1], cell) - value(a[2], cell)
            elif op == 'READ':
                cell[d] = yield 'READ', view, a[1]
            elif op == 'DELTA':
                now = value(a[1], cell)
                new['old:' + a[1]] = now
                cell[d] = plus(now, -state.get('old:' + a[1], now))
            elif op == 'OLD':
                new['old:' + a[1]] = cell[a[1]]
                cell[d] = state.get('old:' + a[1], cell[a[1]])
            elif op in ('CUT', 'BIN'):
                cell[d] = sum(value(a[1], cell) > int(c) for c in a[2:])
            elif op == 'TABLE':
                key = tuple(cell[x] for x in a[1:])
                cell[d] = (yield 'LOOK', n, key) if self.ask else self.tables[n][key]
            elif op == 'ACT':
                move = self.moves[cell[d]]
            elif op == 'REPEAT':
                repeat = int(d)
                new['frame'] = plus(cell['frame'], repeat)
            else:
                calc(op, a, cell, plus, times)
            if trace is not None:
                trace.append((n, op, dict(cell)))
        state.clear()
        state.update(new)
        self.last = cell
        return move, repeat


def value(x, cell):
    v = number(x)
    return cell[x] if v is None else v


def calc(op, a, cell, plus, times):
    """The arithmetic instructions, shared by decisions and table bodies."""
    d, u = a[0], [value(x, cell) for x in a[1:]]
    if op == 'SET':
        cell[d] = u[0]
    elif op == 'NEG':
        cell[d] = -cell[d]
    elif op == 'ADD':
        cell[d] = plus(u[0], u[1])
    elif op == 'SUB':
        cell[d] = plus(u[0], -u[1])
    elif op == 'MUL':
        cell[d] = times(u[0], u[1])
    elif op == 'DIV':
        q = (2 * abs(u[0]) + u[1]) // (2 * u[1])
        cell[d] = q if u[0] >= 0 else -q
    elif op == 'SNAP':
        m = min(u, key=lambda x: (abs(x - abs(cell[d])), x))
        cell[d] = m if cell[d] >= 0 else -m
    elif op == 'DIGIT':
        cell[d] = u[0] // (u[1] if len(u) > 1 else 1) % 10
    elif op == 'CLAMP':
        cell[d] = max(u[0], min(u[1], cell[d]))
    elif op == 'REFLECT':
        z, (lo, hi) = cell[d], u
        if z < lo:
            z = plus(plus(lo, lo), -z)
        if z > hi:
            z = plus(plus(hi, hi), -z)
        cell[d] = z
    else:
        raise ValueError(op)


def save(state):
    return ''.join(f'SET {k} = {v}\n' for k, v in state.items())


def load(text):
    return {w[1]: int(w[3]) for w in (line.split() for line in text.splitlines())}


def decide(prog, state, answer):
    """Run one decision; answer(kind, view, sensor[, box]) supplies each reading."""
    g = prog.step(state)
    try:
        ask = next(g)
        while True:
            ask = g.send(answer(*ask))
    except StopIteration as e:
        return e.value
