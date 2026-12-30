"""How often the machine (the released Atari prefix vectors) writes a program row wrong, by kind of row and by the numbers it handles, counted in games it has played: Skiing (exp317), Freeway (exp310, exp315), Pong (exp316).
Standard library, no model. Writes the part `rows` of results/crossing-pal/error-model.json and leaves its other parts alone.
Only the first wrong row of a page counts (what follows it is not independent). Rows run: every page is run again by Python on the digits the model read; Pong's 463,766 decisions are counted on every EACH-th turn and scaled.
A row's numbers: `small` = operands, result and saved value all within -10 to 10 (where the book has every number); `large` = one beyond 10 (the book has only 12, 14, 17, 20, 24 ...); `none` = one of them missing. Its place on the page: before or after token 600, by the language file's costs."""
import glob, gzip, json, sys
from collections import Counter, defaultdict
from pathlib import Path
from places import ROOT, ATARI
import exp310_page as T
OUT, EACH, HALF = ROOT / 'results/crossing-pal/error-model.json', 25, 600
NUM = [-x for x in T.MAGS[:0:-1]] + T.MAGS
SYM = [str(x) if 0 <= x <= 9 else c for x, c in zip(NUM, [chr(65 + i) for i in range(26)] + [chr(97 + i) for i in range(26)] + ['@'])]
VALUE, OPS = dict(zip(SYM, NUM)) | {'none': None}, ('add', 'times', 'flip', 'size', 'quarter')
PLACES, SEEN = (0, 1, 3, 4), [None] * 6
COST = dict(add=13, times=13, flip=10, size=10, quarter=10, set=6, jpos=11, jnot=11, take=7, save=7, look=88)


def rerun(p, cells, looks):
    """the page on the model's own digits -> [(row, kind, class, late)], cells, saved"""
    cell, saved, i, now, out, at, looks = {c: cells.get(c) for c in p['inputs']}, {}, 0, SEEN, [], 3 + 3 * len(p['inputs']), iter(looks)
    get = lambda x: cell.get(x[1]) if x[0] == 'c' else x[1]
    while i < len(p['rows']):
        op, dst, a, b, to = p['rows'][i]
        row, i, vs = i, i + 1, []
        if op == 'look': now = next(looks, None) or SEEN
        elif op == 'take': cell[dst] = now[PLACES[a[1] - 1]]; vs = [cell[dst]]
        elif op == 'save': saved[dst] = get(a); vs = [saved[dst]]
        else:
            vs = [get(x) for x in (a, b) if x is not None]
            if op in ('jpos', 'jnot'):
                if (vs[0] is not None and vs[0] > 0) == (op == 'jpos'): i = to
            else:
                cell[dst] = None if None in vs else T.CALC[op](*vs)
                vs = vs + [cell[dst]]
        kind = {'jpos': 'jump', 'jnot': 'jump', 'take': 'digit'}.get(op, op)
        out.append((row, kind, 'none' if None in vs else 'large' if any(abs(v) > 10 for v in vs) else 'small', at >= HALF))
        at += COST[op]
    return out, cell, saved


def pages():
    """(source, weight, rows run, first slip or None)"""
    for source, path, stay in (('Skiing, exp317', 'results/exp317/e317play.json', 1), ('Freeway, exp310', 'results/exp310/e310free.json', 3), ('Freeway, exp315', 'results/exp315/e315play.json', 3)):
        d = json.loads(Path(path).read_text())
        for g in d['runs']:
            held, turn = {}, 0
            for r in g['log']:
                reads, k = [x[2] if isinstance(x[1], list) else x[1] for x in r['reads']], 0
                slips = {}
                for s in r['slips']: slips.setdefault(s[0], s[1:])
                for p in d['program']:
                    turn += 1
                    n = sum(x[0] == 'look' for x in p['rows'])
                    ran, _, saved = rerun(p, {c: v for c, (v, t) in held.items() if turn - t <= stay}, reads[k:k + n])
                    k += n
                    held |= {c: (v, turn) for c, v in saved.items()}
                    yield source, 1, ran, slips.get(p['name'])
    d = json.loads((ATARI / 'results/exp316/e316pong.json').read_text())
    p, K, before = d['program'], {k: i for i, k in enumerate(d['keys'])}, {}
    at = {c: next(i for i, r in enumerate([x for x in p['rows'] if x[0] in ('look', 'take')]) if r[0] == 'take' and r[1] == src) for c, src in p['old'].items()}
    order = [x for x in p['rows'] if x[0] in ('look', 'take')]
    src = {}                                                       # opening cell -> (which look, which digit) of the decision before
    look = -1
    for x in order:
        if x[0] == 'look': look += 1
        else: src[x[1]] = look, PLACES[x[2][1] - 1]
    things = [next(k for k, c in p['names'].items() if c == x[2][1]) for x in order if x[0] == 'look']
    for f in sorted(glob.glob(f'{ATARI}/results/exp316/e316pong-log/*.gz')):
        for l in gzip.open(f, 'rt'):
            l = json.loads(l)
            reads = [l[K[t]] for t in things]
            slip, count = l[K['slips']], l[K['turn']] % EACH == 0
            if slip or count:
                was = before.get(l[K['game']])
                cells = {int(c): None if was is None or was[src[s][0]] is None else was[src[s][0]][src[s][1]] for c, s in p['old'].items()}
                ran, *_ = rerun(p, cells, reads)
                if count: yield 'Pong, exp316', EACH, ran, None
                if slip: yield 'Pong, exp316', 0, ran, slip[0]
            before[l[K['game']]] = [None if r is None or r[0] is None else r for r in reads]


def wrote(want, got):
    """what a slip is, from the word that belonged there and the word written"""
    w, g = want.strip(' '), got.strip(' ')
    if w in VALUE:
        if g not in VALUE: return 'no number', None
        if VALUE[w] is None or VALUE[g] is None: return 'number for none' if VALUE[w] is None else 'none for a number', None
        return 'value', NUM.index(VALUE[g]) - NUM.index(VALUE[w])
    if w in OPS: return ('operation' if g in OPS else 'no operation'), None
    if w in ('yes', 'no'): return 'yes or no', None
    return ('end of line' if w == '\n' else 'name'), None


if __name__ == '__main__':
    run, wrong, kinds, off, src, lost, late, words = defaultdict(float), Counter(), defaultdict(Counter), defaultdict(Counter), defaultdict(lambda: [0, 0]), 0, defaultdict(lambda: [0, 0]), defaultdict(Counter)
    for source, weight, ran, slip in pages():
        src[source][0] += weight
        for _, k, c, l in ran:
            if weight: run[k, c] += weight; late[c, l][0] += weight
        if slip:
            src[source][1] += 1
            hit = next(((k, c, l) for r, k, c, l in ran if r == slip[0]), None)
            if hit is None: lost += 1; continue
            k, c, l = hit
            what, d = wrote(slip[1], slip[2])
            if slip[1].strip(' ') == 'none': c = 'none'                   # the model held a missing value where the rerun, which knows only the log, has a number
            wrong[k, c] += 1; kinds[k, c][what] += 1; late[c, l][1] += 1; words[k, c][slip[1], slip[2]] += 1
            if d is not None: off[k, c][d] += 1
    rows = {}
    for k, c in sorted(run):
        rows.setdefault(k, {})[c] = dict(run=int(run[k, c]), wrong=wrong[k, c], writes=dict(kinds[k, c].most_common()), book_steps_off={str(a): b for a, b in off[k, c].most_common(8)})
        print(f'{k:6s}{c:6s} run {int(run[k, c]):>10,} wrong {wrong[k, c]:>6,} = {1e6 * wrong[k, c] / run[k, c]:9.1f} in a million', dict(kinds[k, c].most_common(5)), dict(off[k, c].most_common(5)), words[k, c].most_common(3))
    place = {f'{c}, {"after" if l else "before"} token {HALF}': dict(run=int(a), wrong=b) for (c, l), (a, b) in sorted(late.items())}
    print(json.dumps(place, indent=1)); print(dict(src), 'slips in a row the rerun did not reach', lost)
    e = json.loads(OUT.read_text()) if OUT.exists() else {}
    e['arithmetic'] = dict(about='exact, from CALC and g of scripts/exp310_page.py: a result that is not in the book becomes the nearest number that is, the smaller one if two are as near; a missing value (none) in, none out; a jump on none is not taken by jpos and taken by jnot',
                           numbers=T.MAGS, results_from_0_to_30_that_change={str(n): T.g(n) for n in range(31) if T.g(n) != n}, counting_down_by_1_gets_stuck_at=[n for n in T.MAGS if n and T.g(n - 1) == n])
    e['rows'] = dict(about='first wrong row of a page, by kind of row and by the numbers it handles (small: all within -10 to 10; large: one beyond; none: one missing); made by scripts/crossing_rates.py',
                     sources={k: dict(pages=int(a), pages_with_a_wrong_row=b) for k, (a, b) in src.items()}, files=['results/exp317/e317play.json', 'results/exp310/e310free.json', 'results/exp315/e315play.json', 'results/exp316/e316pong.json and e316pong-log/'],
                     slips_not_placed=lost, by_kind=rows, by_place=place)
    OUT.write_text(json.dumps(e, indent=1))
