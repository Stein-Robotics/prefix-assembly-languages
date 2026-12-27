"""exp304, first half: programs with a place as one number, in row form: read, checked, counted, and run by plain Python. Standard library only, no model; the server's player (runner B) imports it.
  python3 scripts/exp304_pal.py table       the table of rows and tokens; writes what wsp/lint.py reads to results/exp304/<program>.json and the linter's output to results/exp304/lint.txt
  python3 scripts/exp304_pal.py worked      the worked decisions of notes/visual-language-v2.md section 5, on the programs as printed there
  python3 scripts/exp304_pal.py boxes       freeway-gap.pal on the 600 recorded frames of exp298 (true places on the reader's steps, open loop): what each look line's box holds, what each guard does
  python3 scripts/exp304_pal.py pong        pong-gap.pal with the cropped screen's walls on exp289's 112,075 recorded decisions: the same button as the same rows unrounded?
The row form: one row a line, `LABEL:` before it; `every N` and `opens <cells>` first; `page NAME` starts another page of the same decision (then `end` closes a page); # a comment.
A row that starts with + is a failure path, and so is a cell written +cell after `opens`; both are left out by paths=0. Places are @0 to @79. `take c k right|down` and `digit` read the newest look.
Python's fixed rules when it runs a page: the look's list comes from the caller; `press` ends the page; a page that ends without a legal `press` presses nothing.
Tokens are on paper (languages/paper304.json): `digits` = each place written as two digits (exp305 `pd`), `words` = v2's own costs."""
import json, random, sys
from collections import Counter
from pathlib import Path
sys.path[:0] = ['wsp', 'scripts']
from lint import lint_program, onward
from exp297_track import g
HERE, OUT, LANG = Path('writeup/one-machine/programs'), Path('results/exp304'), json.loads(Path('languages/paper304.json').read_text())
BUTTONS, MORE = ('UP', 'DOWN', 'WAIT'), 5                          # MORE: tokens for each further thing a look lists
num = lambda x: int(x) if x.lstrip('-').isdigit() else None


def parse(text, paths=True):
    """-> dict(every, pages=[dict(name, opens, rows=[(labels, op, args, plus)])]); jumps stay names"""
    prog, page = dict(every=None, pages=[]), None
    for n, l in enumerate(text.splitlines(), 1):
        w = l.split('#')[0].split()
        if not w:
            continue
        plus = w[0] == '+'
        w = w[plus:]
        if w[0] == 'every':
            prog['every'] = int(w[1])
            continue
        if w[0] == 'page' or page is None:
            page = dict(name=w[1] if w[0] == 'page' else 'page', opens=[], rows=[])
            prog['pages'].append(page)
            if w[0] == 'page':
                continue
        if w[0] == 'opens':
            page['opens'] = [x.lstrip('+') for x in w[1:] if paths or x[0] != '+']
            continue
        if plus and not paths:
            continue
        labels = []
        while w[0].endswith(':'):
            labels.append(w.pop(0)[:-1])
        op, a = w[0], w[1:]
        if op == 'look':                                           # look <words> rows t b cols l r   (each bound one place, or two digits: look8)
            r, c = a.index('rows'), a.index('cols')
            b = a[r + 1:c] + a[c + 1:]
            assert len(b) in (4, 8), (n, l)
            op, a = 'look' if len(b) == 4 else 'look8', ['seen', '+'.join(a[:r]), *b]
        elif op in ('take', 'digit'):
            a = [*a, 'seen']
        assert op == 'end' or op in LANG['ops'] and len(a) == len(LANG['ops'][op]['args']), (n, l)
        page['rows'].append((labels, op, a, plus))
    for p in prog['pages']:
        types(p)
    return prog


def types(page):
    """a cell holds places or numbers, never both: `gap` on a number is a mistake the linter cannot see. Loops until nothing new is learned"""
    kind, was = {}, None

    def put(x, k):
        assert kind.setdefault(x, k) == k, f'`{x}` holds a place in one row and a number in another'
    while kind != was:
        was = dict(kind)
        for _, op, a, _ in page['rows']:
            if op == 'end':
                continue
            for k, x in zip(LANG['ops'][op]['args'], a):
                if k == 'place' and x[0] != '@' or k == 'to' and op in ('take', 'move'):
                    put(x, 'place')
                elif k == 'in' and num(x) is None or k == 'to' and op not in ('look', 'look8', 'set'):
                    if x != 'seen':
                        put(x, 'number')
            if op == 'set' or op == 'save':
                x, y = (a[0], a[1]) if op == 'set' else (a[1], a[0])
                k = 'place' if y[0] == '@' else 'number' if num(y) is not None else kind.get(y)
                if k:
                    put(x, k)


def language(form):
    if form == 'digits':
        return LANG
    return dict(LANG, ops={k: dict(v, tokens=v.get('tokens_word', v['tokens'])) for k, v in LANG['ops'].items()}, tokens_per_opening_cell=LANG['tokens_per_opening_cell_word'])


def linted(page, form='digits', things=3):
    """-> the linter's findings and facts, and the longest path in rows. things: how many a look is taken to list"""
    L = language(form)
    L = dict(L, ops={k: dict(v, tokens=v['tokens'] - MORE * (3 - things)) if k in ('look', 'look8') else v for k, v in L['ops'].items()})
    prog = [[l, op, *a] for l, op, a, _ in page['rows']]
    found, facts = lint_program(L, prog, page['opens'])
    at = {x: i for i, r in enumerate(prog) for x in r[0]}
    far = {len(prog): 0}
    for i in range(len(prog) - 1, -1, -1):
        op = prog[i][1]
        go = [] if op == 'end' or L['ops'][op].get('ends') else onward(L, prog, at, i)
        far[i] = (op != 'end') + max((far[j] for j in go), default=0)
    way, i = [], 0
    while far.get(i) and i < len(prog):                            # the rows of one longest path
        way.append(i)
        if L['ops'][prog[i][1]].get('ends'):
            break
        i = max(onward(L, prog, at, i), key=lambda j: far[j])
    return found, facts, way


def run(page, cell, eyes, form='digits', book=g):
    """one page. cell: {opening cell: number, place (0 to 79) or None}. eyes(words, top, bottom, left, right) -> [(across, down)] in steps, at most three, in the list's order; a bound is None when its cell is.
    -> dict(button or None, rows, tokens, saved, looks=[(words, box, list)], way=[row numbers], cell)"""
    rows, at = page['rows'], page.setdefault('at', {x: i for i, r in enumerate(page['rows']) for x in r[0]})
    ops = page.setdefault(form, {k: v['tokens'] for k, v in language(form)['ops'].items()})
    cell = {x: cell.get(x) for x in page['opens']}
    out = dict(button=None, rows=0, tokens=LANG['opening_tokens'] + (4 if form == 'digits' else 3) * len(cell) + 1, saved={}, looks=[], way=[], cell=cell)
    get = lambda x: int(x[1:]) if x[0] == '@' else num(x) if num(x) is not None else cell[x]
    i, now = 0, []
    while True:
        _, op, a, _ = rows[i]
        if op == 'end':
            return out
        out['rows'] += 1
        out['way'].append(i)
        out['tokens'] += ops[op]
        i += 1
        if op == 'press':
            out['button'] = a[0] if a[0] in BUTTONS else None
            return out
        if op == 'look':
            box = [get(x) for x in a[2:]]
            now = list(eyes(a[1].split('+'), *(d if x is None else x for x, d in zip(box, (0, 79, 0, 79)))))[:3]
            out['looks'].append((a[1], box, now))
            out['tokens'] += MORE * (max(len(now), 1) - 3)
        elif op == 'take':
            k = int(a[1]) - 1
            cell[a[0]] = now[k][a[2] == 'down'] if k < len(now) else None
        elif op in ('jpos', 'jnot', 'jnone'):
            v = get(a[0])
            if v is None if op == 'jnone' else (v is not None and v > 0) == (op == 'jpos'):
                i = at[a[1]]
        elif op == 'save':
            out['saved'][a[1]] = cell[a[0]]
            cell[a[1]] = cell[a[0]]                                # the latest value of a name counts
        elif op == 'near':
            v = [x for x in map(get, a[1:]) if x is not None]
            cell[a[0]] = min(v, key=abs) if v else None            # equally near: the first
        else:
            v = [get(x) for x in a[1:]]
            if None in v:
                cell[a[0]] = None
            elif op == 'move':
                cell[a[0]] = min(79, max(0, v[0] + v[1]))
            elif op == 'set':
                cell[a[0]] = v[0]
            else:
                x = dict(add=lambda: v[0] + v[1], gap=lambda: v[0] - v[1], times=lambda: v[0] * v[1], min=lambda: min(v), max=lambda: max(v), flip=lambda: -v[0], size=lambda: abs(v[0]))[op]()
                cell[a[0]] = book(x)


def load(name, paths=True, change=()):
    text = (HERE / f'{name}.pal').read_text()
    for a, b in change:
        assert a in text, a
        text = text.replace(a, b)
    return parse(text, paths)


def inside(things):
    """the eyes that see right: every thing that fits, its middle in the box, in image-token order (8 by 8 tokens of 10 steps), then the upper, then the left. things: [(words, across, down)]"""
    def eyes(words, t, b, l, r):
        z = [(x, y) for w, x, y in things if set(words) <= set(w) and t <= y <= b and l <= x <= r]
        return sorted(z, key=lambda p: (p[1] // 10, p[0] // 10, p[1], p[0]))
    return eyes


# ---------- what is counted and checked
def zone_and_phase(page, way):
    """rows and tokens a path would take in exp305's zone and phase, by arithmetic: gap = wrap, zone, add, join (wrap alone for a thing against its own last place); move = step, add, max, min; a take, set or save of a place is two;
    jnone one cell, a look the same row (its bounds are digits already). Row costs: wrap and step 16, zone and join 13 (the proposal's), a digit cell as today's (take and set 6, save 7)"""
    n = t = 0
    for i in way:
        _, op, a, _ = page['rows'][i]
        place = lambda x: x[0] == '@' or x in {b for _, o, c, _ in page['rows'] for k, b in zip(LANG['ops'][o]['args'], c) if k == 'place' or k == 'to' and o in ('take', 'move')}
        r = dict(gap=[16] if (a[1:] in (['by', 'was'], ['cx', 'cw'])) else [16, 13, 13, 13], move=[16, 13, 13, 13], take=[6, 6], set=[6] * (1 + place(a[-1])), save=[7] * (1 + place(a[0])),
                 look=[89], jnone=[11]).get(op, [LANG['ops'][op]['tokens']])
        n, t = n + len(r), t + sum(r)
    return n, t + LANG['opening_tokens'] + 6 * len(page['opens']) + 1


def table():
    OUT.mkdir(parents=True, exist_ok=True)
    said, lines = [], []
    names = [('pong-gap', 0), ('pong-gap', 1), ('freeway-gap', 0), ('freeway-gap', 1)] + [('freeway-digit', 1)] * (HERE / 'freeway-digit.pal').exists()
    for name, paths in names:
        prog = load(name, paths)
        tag = name + ('' if paths else '-printed')
        rows = far = looks = 0
        big, few, word, bad, ops, zp = 0, 0, 0, Counter(), Counter(), [0, 0]
        for p in prog['pages']:
            found, facts, way = linted(p)
            f = OUT / f'{tag}{"" if len(prog["pages"]) == 1 else "-" + p["name"]}.json'
            f.write_text(json.dumps(dict(prog=[[l, op, *a] for l, op, a, _ in p['rows']], cells=[[dict.fromkeys(p['opens'], 0), 0, 0]])))
            said.append(f'{f}: {sum(x[0] == "error" for x in found)} errors, {sum(x[0] == "warning" for x in found)} warnings {facts}')
            said += [f'  line {i}: {level}: {t}' for level, i, t in found]
            bad.update(x[0] for x in found)
            rows, far = rows + facts['lines'], far + len(way)
            big, few, word = max(big, facts['longest_page']), max(few, linted(p, things=1)[1]['longest_page']), max(word, linted(p, 'words')[1]['longest_page'])
            ops.update(p['rows'][i][1] for i in way)
            looks += sum(p['rows'][i][1].startswith('look') for i in way)
            zp = [a + b for a, b in zip(zp, zone_and_phase(p, way))] if 'digit' not in name else zp
        saves = {r[2][1] for p in prog['pages'] for r in p['rows'] if r[1] == 'save'}
        lines.append((tag, rows, far, big, few, word, len(prog['pages']), looks, len(saves), bad['error'], bad['warning'], zp, dict(ops.most_common())))
    print('| Program | Rows written | Rows, longest path | Tokens, longest page (digits, three listed a look) | (one listed) | (words, three listed) | Pages | Looks | Saved cells | Errors, warnings | Zone and phase: rows, tokens on the longest path |')
    print('|---|' + '---:|' * 10)
    for tag, rows, far, big, few, word, pages, looks, saves, e, w, zp, _ in lines:
        print(f'| {tag} | {rows} | {far} | {big} | {few} | {word} | {pages} | {looks} | {saves} | {e}, {w} | {f"{zp[0]}, {zp[1]}" if zp[0] else "-"} |')
    for x in lines:
        print(x[0], 'operations on the longest path:', x[-1])
    (OUT / 'lint.txt').write_text('\n'.join(said) + '\n')
    print('\n'.join(said))


CHICKEN, CAR = ('yellow', 'small'), ('small',)
WORKED = [('pong-gap', 'a bounce', dict(was=17, pwas=20), [(('green', 'tall'), 71, 20), (('white', 'tiny'), 62, 15)], ('DOWN', 33, 540)),
          ('pong-gap', 'no ball', dict(was=17, pwas=20), [(('green', 'tall'), 71, 20)], ('WAIT', 7, None)),
          ('pong-gap', 'no paddle', dict(was=17, pwas=20), [(('white', 'tiny'), 62, 15)], ('WAIT', None, None)),
          ('freeway-gap', 'go', dict(hy=60), [(CHICKEN, 23, 59), (CAR, 48, 54)], ('UP', 22, 368)),
          ('freeway-gap', 'wait', dict(hy=60), [(CHICKEN, 23, 59), (CAR, 15, 54)], ('WAIT', 27, 498)),
          ('freeway-gap', 'wait, one coming beside', dict(hy=60), [(CHICKEN, 23, 59), (CAR, 15, 54), (CAR, 16, 60)], ('UP', None, None)),
          ('freeway-gap', 'twins, then wait (lower half)', dict(hy=60), [(CHICKEN, 23, 59), (CHICKEN, 22, 56), ], ('WAIT', 31, None)),
          ('freeway-gap', 'twins, then wait (upper half)', dict(hy=30), [(CHICKEN, 23, 29), (CHICKEN, 22, 26)], ('WAIT', 32, 566)),
          ('pong-gap', 'the longest path: the ball is the second thing listed', dict(was=40, pwas=60), [(('green', 'tall'), 71, 60), (('white', 'tiny'), 30, 15), (('white', 'tiny'), 62, 41)], (None, 35, None)),
          ('freeway-gap', 'the longest path: twins, a car ahead, one beside', dict(hy=30, cw=27), [(CHICKEN, 23, 29), (CHICKEN, 22, 26), (CAR, 27, 24), (CAR, 30, 30)], ('UP', 32, None)),
          ('freeway-gap', 'lost', dict(hy=60), [], ('WAIT', 8, None))]


def worked():
    print('| Program | Decision | v2: button, rows, tokens | As printed (words) | As printed (digits) | With the failure paths (digits) |\n|---|---|---|---|---|---|')
    for name, what, cell, things, want in WORKED:
        got = []
        for paths, form in ((0, 'words'), (0, 'digits'), (1, 'digits')):
            r = run(load(name, paths)['pages'][0], cell, inside(things), form)
            got.append((r['button'], r['rows'], r['tokens']))
        ok = all(w is None or w == x for w, x in zip(want, got[0]))
        print(f'| {name} | {what} | {", ".join("-" if x is None else str(x) for x in want)}{"" if ok else " **differs**"} | ' + ' | '.join(', '.join(map(str, x)) for x in got) + ' |')


def false(things, rng, share, told):
    """an empty box answered with a place: a thing with the words outside the box where there is one (exp299: 68 of 106 false places stood on such a twin), else any place"""
    see = inside(things)

    def eyes(words, *box):
        z = see(words, *box)
        if z or rng.random() >= share:
            return z
        told.append('+'.join(words))
        out = see(words, 0, 79, 0, 79)
        return [rng.choice(out) if out and rng.random() < 68 / 106 else (rng.randrange(80), rng.randrange(80))]
    return eyes


def boxes():
    """open loop, so this scores the boxes and the constants, not the play. The place before: the chicken one step lower (it walks up) or, on every tenth frame, none; the car where its last 8 frames put it 4 frames ago"""
    d = json.loads(Path('results/exp298/free-record.json').read_text())
    sx, sy = lambda b: min(79, int((b[0] + b[2]) / 4)), lambda b: min(79, int((b[1] + b[3]) / 420 * 80))
    still = [((*x['near'], x['size'], x['form']), sx(x['box']), sy(x['box'])) for x in d['still']]
    for paths in (0, 1):
        page, n, held, rows, toks, met, wrong = load('freeway-gap', paths)['pages'][0], Counter(), Counter(), [], [], Counter(), Counter()
        lies, rng, blind = Counter(), random.Random(304), Counter()
        for k, r in enumerate(d['rows']):
            things = [((*x['near'], x['size'], x['form']), sx(x['box']), sy(x['box'])) for x in r['things']]
            hen = next(x for x in r['things'] if x['kind'] == 'chicken')
            y, cars = sy(hen['box']), [(x['lane'], sx(x['box']), sy(x['box']), x['moved']) for x in r['things'] if x['kind'] == 'car']
            up = [c for c in cars if y - 7 <= c[2] <= y - 2]       # the lane ahead by the truth
            back = lambda c: None if c[3] is None or abs(c[3][0]) > 20 else int(c[1] - c[3][0] / 4 + .5)
            cell = dict(hy=None if k % 10 == 0 else min(79, y + 1), cw=back(up[0]) if up else None)
            out = run(page, cell, inside(things + still))
            for _ in range(5):                                     # every empty box answered with a place, five draws
                told = []
                b = run(page, cell, false(things + still, rng, 1, told))['button']
                lies['told'] += bool(told)
                lies[f'{out["button"]} -> {b}'] += bool(told) and b != out['button']
            n[out['button']] += 1
            rows.append(out['rows']); toks.append(out['tokens'])
            for j, (w, _, z) in enumerate(out['looks']):
                held[('chicken', 'lane ahead', 'my own rows')[j], len(z)] += 1
            if y > 13:
                wrong[f'{len({c[0] for c in up})} lanes in the rows ahead'] += 1
                blind[y] += not up
            for i in out['way']:
                if page['rows'][i][1][0] == 'j':
                    met[i, out['way'][out['way'].index(i) + 1] != i + 1] += 1
        print('\nfailure paths', 'in' if paths else 'out', '| buttons', dict(n), '| rows a decision: mean', round(sum(rows) / len(rows), 1), 'most', max(rows), '| tokens: mean', round(sum(toks) / len(toks)), 'most', max(toks))
        print('things listed a look:', sorted(held.items()), '| by the truth, chicken below row 13:', dict(wrong), '| none at my row:', dict(+blind))
        print('every empty box answered with a place (3,000 draws):', dict(+lies))
        print('jumps (row, not taken, taken):', ', '.join(f'{" ".join(page["rows"][i][1:3][0:1] + tuple(page["rows"][i][2]))} {met[i, False]}/{met[i, True]}' for i in sorted({i for i, _ in met})))


def pong():
    d = json.loads(Path('results/exp289/whole.json').read_text())
    crop = [('rows @13 @74 cols @0 @79', 'rows @0 @79 cols @0 @79'), ('by @13', 'by @0'), ('by @74', 'by @79')]
    for limits, change in (('limits as printed', []), ('limits of the design page (DOWN above 1, UP below -2)', [('add t err -2', 'add t err -1'), ('add t err 3', 'add t err 3')])):
        for paths in (0, 1):
            page, n, same, kind, most = load('pong-gap', paths, crop + change)['pages'][0], 0, 0, Counter(), Counter()
            for r in d['runs']:
                for e in r['log']:
                    at = lambda z: None if not z or z[0] is None else (10 * z[0] + z[1], 10 * z[3] + z[4])
                    ball, pad, w = at(e['ball']), at(e['pad']), e['was']
                    cell = dict(was=None if w[0] is None or w[1] is None else 10 * w[0] + w[1], pwas=None if w[2] is None or w[3] is None else 10 * w[2] + w[3])
                    eyes = inside([(w, *z) for w, z in ((('white', 'tiny'), ball), (('green', 'tall'), pad)) if z])
                    a, b = run(page, cell, eyes), run(page, cell, eyes, book=lambda x: x)
                    n += 1
                    same += a['button'] == b['button']
                    kind[f'{b["button"]} -> {a["button"]}'] += a['button'] != b['button']
                    most[a['rows']] += 1
            print(f'{limits}, failure paths {"in" if paths else "out"}: {n} decisions, same button {same} = {100 * same / n:.1f}%', dict(kind.most_common(4)), 'rows a decision (rows: decisions)', dict(most.most_common(5)), flush=True)


if __name__ == '__main__':
    dict(table=table, worked=worked, boxes=boxes, pong=pong)[sys.argv[1]]()
