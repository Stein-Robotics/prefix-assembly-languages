"""exp310: freeway-lanecut-guard.pal, which passed the gate, written in lines the model has practised -> freeway-lanecut-lines.pal. Standard library only, no model.
Practice never held: a jump on a constant (`jpos 1 X`), a jump back (the guard's), a save line before the last look, more than 6 saves a page. Changed for that, the play unchanged:
  every `jpos 1 X` jumps on a cell that is above 0 there; the guard jumps forward; saves stand at the end; the top of the field is worked out on page `see`; dy2, always 0, is set on page `decide`. Page `see` still saves 7.
Args: write    the file      check [n]    random decisions in chains, wrong and missing answers included: the same fields asked and the same button as the program that passed; every row checked for the practised shapes
      lint     wsp/lint.py on the three pages, tokens counted with a look as 75 and 13 more for a field"""
import json, random, sys
from pathlib import Path
sys.path[:0] = ['scripts', 'wsp']
HERE = Path('writeup/one-machine/programs')
FILE = HERE / 'freeway-lanecut-lines.pal'
MAGS = list(range(11))
while MAGS[-1] < 160:
    MAGS.append(max(MAGS[-1] + 1, round(MAGS[-1] * 1.2)))
NEAR = [min(MAGS, key=lambda m: (abs(m - x), m)) for x in range(2000)]
g = lambda x: NEAR[min(abs(x), 1999)] * (1 if x >= 0 else -1)
CALC = dict(add=lambda a, b: g(a + b), times=lambda a, b: g(a * b), flip=lambda a: -a, size=abs, set=lambda a: a, quarter=lambda a: g((2 * abs(a) + 4) // 8 * (1 if a >= 0 else -1)))
PLACE = {('right', '1'): 1, ('right', '2'): 2, ('down', '1'): 3, ('down', '2'): 4}
number = lambda x: x.lstrip('-').isdigit()


def build():
    s = (HERE / 'freeway-lanecut-guard.pal').read_text()

    def swap(a, b, n=1):
        nonlocal s
        assert s.count(a) == n, (s.count(a), a)
        s = s.replace(a, b)
    s = s[s.index('every 4'):]
    # page hen
    swap('add q1t q1t 1\njpos 1 EYE\n', 'add q1t q1t 1\njpos q1t EYE\n')
    swap('set kt 1\nset ku 3\njpos 1 KEEP\n', 'set kt 1\nset ku 3\njpos ku KEEP\n')
    swap('add ku ku 6\njpos 1 KEEP\n', 'add ku ku 6\njpos ku KEEP\n')
    swap('add kt kt 1\njpos 1 KEEP\n', 'add kt kt 1\njpos kt KEEP\n')
    top = 'set tt kt\nadd tu ku -3\nadd j tu 1\njpos j TOP\nadd tu tu 10\nadd tt tt -1\n'
    swap('# the field: rows c-3 to c+3\nKEEP: ' + top + 'TOP: set bt kt\n', '# the last row of the field: c+3\nKEEP: set bt kt\n')
    swap('save tt tt\nsave tu tu\n', '')
    # page see
    swap('opens wt wu tt tu bt bu was1 was2\n', 'opens wt wu kt ku bt bu was1 was2\n')
    swap('# the car ahead: the field from page `hen`, all columns\nlook small', '# the car ahead: rows c-3 to the last row from page `hen`, all columns\n' + top + 'TOP: look small')
    swap('set dx1 99\nset dy1 0\nset dr1 0\nset cu 0\njpos 1 E1\n', 'set dy1 0\nset dr1 0\nset cu 0\nset dx1 103\njpos dx1 E1\n')
    swap('E1: save dx1 dx1\nsave dy1 dy1\nsave dr1 dr1\nsave cu was1\n', '')
    swap('# the car beside:', '# the car beside (E1):')
    swap('add p2u wu -1\n', 'E1: add p2u wu -1\n')
    swap('set ru 9\njpos 1 ASK\n', 'set ru 9\njpos ru ASK\n')
    a, b = s.index('ASK: look small rows p2t'), s.index('LOST: end')
    s = s[:a] + """ASK: look small rows p2t p2u q2t q2u cols lt lu rt ru
digit ct 1 right 1
digit cv 1 right 2
add j ct 1
jpos j S2
set dr2 0
set cv 0
set dx2 103
jpos dx2 E2
S2: add a ct -2
times a a 10
add b cv -3
add a a b
times dx2 a 2
flip m was2
add dr2 cv m
times dr2 dr2 2
# an answer within 5 pixels of my own column is outside the field: no car
size m dx2
add m m -5
jpos m E2
set dr2 0
set cv 0
set dx2 103
E2: save dx1 dx1
save dy1 dy1
save dr1 dr1
save cu was1
save dx2 dx2
save dr2 dr2
save cv was2
""" + s[b:]
    # page decide
    swap('opens dx1 dy1 dr1 dx2 dy2 dr2\n', 'opens dx1 dy1 dr1 dx2 dr2\nset dy2 0\n')
    s = s.replace("set near 99", "set near 103").replace("set miss 99", "set miss 103")
    return ('# exp310: freeway-lanecut-guard.pal (the program that passed the gate) in lines the model has practised; the same play (scripts/exp310_page.py, check).\n'
            '# The field ahead lies on the lane ahead: rows c-3 to c+3, never below hy-2. 67 and 6 (rows HOLD) are two numbers of Freeway\'s layout.\n') + s


def parse(text):
    """-> pages: dict(name, opens, rows: [(op, args)], at: label -> row)"""
    pages = []
    for l in text.splitlines():
        w = l.split('#')[0].split()
        if not w or w[0] == 'every':
            continue
        if w[0] == 'page':
            pages.append(dict(name=w[1], opens=[], rows=[], at={}))
        elif w[0] == 'opens':
            pages[-1]['opens'] = w[1:]
        else:
            p = pages[-1]
            if w[0][-1] == ':':
                p['at'][w.pop(0)[:-1]] = len(p['rows'])
            p['rows'].append((w[0], w[1:]))
    return pages


def run(page, cells, eyes):
    """eyes(words, bounds) -> (across, down) or None. -> cells, saved, bounds asked, path"""
    cell, saved, asked, i, now, path = {c: cells.get(c) for c in page['opens']}, {}, [], 0, {}, []
    val = lambda x: int(x) if number(x) else cell[x]
    while i < len(page['rows']) and page['rows'][i][0] != 'end':
        op, a = page['rows'][i]
        path.append(i)
        i += 1
        if op == 'look':
            r, c = a.index('rows'), a.index('cols')
            b = [val(x) for x in a[r + 1:c] + a[c + 1:]]
            b = tuple(None if None in b[k:k + 2] else b[k] * 10 + b[k + 1] for k in (0, 2, 4, 6))
            asked.append((' '.join(a[:r]), b))
            z = eyes(a[:r], b)
            now = dict(zip((1, 2, 3, 4), (z[0] // 10, z[0] % 10, z[1] // 10, z[1] % 10))) if z else {}
        elif op == 'digit':
            cell[a[0]] = now.get(PLACE[a[2], a[3]])
        elif op == 'save':
            saved[a[1]] = cell[a[0]]
        elif op in ('jpos', 'jnot'):
            v = val(a[0])
            if (v is not None and v > 0) == (op == 'jpos'):
                i = page['at'][a[1]]
        else:
            v = [val(x) for x in a[1:]]
            cell[a[0]] = None if None in v else CALC[op](*v)
    return cell, saved, asked, path


def decide(pages, held, turn, eyes):
    """one decision; held: cell -> (value, page number it was saved on); a saved cell opens the next three pages. -> slot, fields asked"""
    asked = []
    for p in pages:
        turn += 1
        cell, saved, z, _ = run(p, {c: v for c, (v, t) in held.items() if turn - t <= 3}, eyes)
        asked += z
        held |= {c: (v, turn) for c, v in saved.items()}
    return cell['slot'], asked, turn


def check(n):
    old, new = parse((HERE / 'freeway-lanecut-guard.pal').read_text()), parse(FILE.read_text())
    bad, looks, slots, empty = 0, 0, {}, 0
    for k in range(n):
        rng = random.Random(k)
        a, b, ta, tb, hy = {}, {}, 0, 0, 72
        for _ in range(40):
            hy = rng.choice((72, hy, max(7, hy - rng.randint(0, 3)), max(7, hy - 2), min(72, hy + rng.randint(1, 6))))
            seed = rng.random()

            def eyes(r):
                def one(words, box):
                    kind = r.random()
                    if kind < .12:
                        return None
                    if 'yellow' in words:
                        return (23 + r.choice((0, 0, 0, 1, -1)), hy) if kind < .9 else (r.randrange(80), r.randrange(80))
                    return r.randrange(80), max(0, hy - r.randint(-1, 9))
                return one
            sa, qa, ta = decide(old, a, ta, eyes(random.Random(seed)))
            sb, qb, tb = decide(new, b, tb, eyes(random.Random(seed)))
            looks += len(qa)
            empty += any(None in x[1] for x in qa)
            slots[sa] = slots.get(sa, 0) + 1
            if (sa, qa) != (sb, qb):
                bad += 1
                if bad < 4:
                    print('DIFFERS', k, hy, sa, sb, qa, qb)
    print('decisions', n * 40, 'looks', looks, 'fields with a missing bound', empty, 'buttons', slots, 'not the same', bad)
    for p in new:
        r = p['rows']
        last = max((i for i, x in enumerate(r) if x[0] not in ('save', 'end')), default=0)
        odd = [i for i, (op, a) in enumerate(r) if op in ('jpos', 'jnot') and (number(a[0]) or p['at'][a[1]] <= i) or op == 'save' and i < last or op in ('add', 'times') and number(a[1])
               or any(number(x) and g(int(x)) != int(x) for x in (a[1:] if op in CALC else []))]
        cells = {x for op, a in r for x in (a if op in CALC else a[:1] if op != 'look' else [y for y in a if y not in ('yellow', 'small', 'rows', 'cols')]) if not number(x)} | set(p['opens'])
        print(p['name'], 'rows', sum(x[0] != 'end' for x in r), 'saves', sum(x[0] == 'save' for x in r), 'opens', len(p['opens']), 'cells', len(cells), 'rows of a shape never practised', [(i, *r[i]) for i in odd])
    print('cells in all pages', len({x for p in new for op, a in p['rows'] if op in CALC for x in a if not number(x)} | {c for p in new for c in p['opens']}))


def lint():
    import lint as N
    L = json.loads(Path('languages/arcade53.json').read_text())
    seen = []
    pages = parse(FILE.read_text())
    taken = {a[1] for p in pages for op, a in p['rows'] if op == 'save'}
    for p in pages:
        prog, more = [], 0
        for i, (op, a) in enumerate(p['rows']):
            l = [k for k, v in p['at'].items() if v == i]
            if op == 'look':
                more += 88 - 6
                prog.append([l, 'set', 'seen', '0'])
            elif op == 'digit':
                prog.append([l, 'set', a[0], 'seen'])
            elif op == 'save':
                prog.append([l, 'set', 'kept', a[0]])
            else:
                prog.append([l, op, *a])
        out, facts = N.lint_program(L, prog, p['opens'], [c for c in p['opens'] if c in ('wt', 'wu', 'was1', 'was2')])
        print('LINT', p['name'], {k: v for k, v in facts.items() if k != 'furthest_reads'}, 'longest page with the looks', facts['longest_page'] + more, 'furthest reads', facts['furthest_reads'][:2])
        for x in out:
            print('   ', *x)


if __name__ == '__main__':
    what = sys.argv[1]
    if what == 'write':
        FILE.write_text(build())
    elif what == 'check':
        check(int(sys.argv[2]) if len(sys.argv) > 2 else 500)
    else:
        lint()
