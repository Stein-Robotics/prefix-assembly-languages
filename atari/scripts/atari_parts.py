"""How well each part of the playing checkpoint (exp307/step3000.pt) works, counted from the kept games. CPU, no model. (python scripts/atari_parts.py)
Pong: results/exp316/e316pong.json and e316pong-log/ (every slip of every page is kept). Freeway: results/exp315/e315play.json (the first two slips of a page are kept).
A slip = a place where the model's word was not the word the program asks for, given all it had written before. Lines run: the rows the program goes through, worked out in Python from the model's own readings and saved cells.
A number wrong in a sum line: a slip in an add, times, flip, size or quarter row where both words are number words (or `none`): the answer, its copy into the cell, or an operand's value. So the share right of the answers alone is at least the one printed.
Out: results/atari/parts.json"""
import sys
sys.path[:0] = ['scripts', '.']
sys.argv = ['atari_parts.py']
import exp315_play
import exp310_play as F
from exp309_play import W, X
import gzip, json, re, time
from collections import Counter
from pathlib import Path
H, R, clock = W.H, W.R, time.time()
SUMS, number = ('add', 'times', 'flip', 'size', 'quarter'), re.compile(r' ?([0-9A-Za-z@]|none)')
is_number = lambda w: bool(number.fullmatch(w))


def run(rows, cells, look):
    """-> cells at the end, saved, rows run"""
    cell, saved, now, i, path = dict(cells), {}, W.SEEN, 0, []
    while i < len(rows):
        op, dst, a, b, t = rows[i]
        path.append(i)
        i += 1
        if op == 'look':
            now = look.get(a[1]) or W.SEEN
        elif op == 'take':
            cell[dst] = now[H.PLACES[a[1] - 1]]
        elif op == 'save':
            saved[dst] = cell.get(a[1])
        else:
            u = [cell.get(x[1]) if x[0] == 'c' else x[1] for x in (a, b) if x is not None]
            if op in R.JUMPS:
                if (u[0] is not None and u[0] > 0) == (op == 'jpos'):
                    i = t
            else:
                cell[dst] = None if None in u else R.CALC[op](*u)
    return cell, saved, path


def show(n):
    s, w = sum(n['line ' + o] for o in SUMS), sum(n['wrong ' + o] for o in SUMS)
    n.update({'sum lines': s, 'sum lines with a number wrong': w})
    d = dict(n)
    d['share of sum lines with every number right, %'] = round(100 * (1 - w / s), 3)
    d['by operation, %'] = {o: round(100 * (1 - n['wrong ' + o] / n['line ' + o]), 3) for o in SUMS if n['line ' + o]}
    d['share of lines without a slip, at least, %'] = round(100 * (1 - n['slips'] / n['lines']), 3)
    return d


def add(n, rows, path, slips):
    n['pages'] += 1; n['lines'] += len(path); n['slips'] += len(slips); n['pages without a slip'] += not slips
    for i in path:
        n['line ' + rows[i][0]] += 1
    seen = set()
    for row, want, got, *_ in slips:
        op = rows[row][0] if row < len(rows) else 'end'
        n['slips in ' + op] += 1
        if op in SUMS and is_number(want) and is_number(got) and row not in seen:
            n['wrong ' + op] += 1
            seen.add(row)


def pong():
    d = json.loads(Path('results/exp316/e316pong.json').read_text())
    p, K, n, cells, which = X.tuples(d['program']), {k: i for i, k in enumerate(d['keys'])}, Counter(), {}, Counter()
    for f in sorted(Path('results/exp316/e316pong-log').glob('*.jsonl.gz')):
        with gzip.open(f, 'rt') as z:
            for l in map(json.loads, z):
                look = dict(zip(p['things'], (l[K['ball']], l[K['pad']])))
                _, saved, path = run(p['rows'], cells.get(l[1], X.fresh(p)), look)
                add(n, p['rows'], path, l[K['slips']])
                n['pages with every saved cell right'] += l[K['as_program']]
                n['tokens on the pages'] += l[K['length']]
                for s in l[K['slips']]:
                    which[f'row {s[0] + 1} {s[1]!r} -> {s[2]!r}'] += 1
                cells[l[1]] = saved
    return dict(show(n), commonest=which.most_common(8))


def freeway():
    d = json.loads(Path('results/exp315/e315play.json').read_text())
    ps, n, capped, by = F.plain(d['program']), Counter(), 0, {p: Counter() for p in ('hen', 'see', 'decide')}
    for g in d['runs']:
        held, turn = {}, 0
        for l in g['log']:
            reads = {k: x for k, _, x in l['reads']}
            for p in ps:
                turn += 1
                have = F.alive(held, turn)
                _, saved, path = run(p['rows'], {c: have.get(c) for c in p['inputs']}, {c: reads[f['thing']] for c, f in p['fields'].items() if f['thing'] in reads})
                slips = [s[1:] for s in l['slips'] if s[0] == p['name']]
                capped += len(slips) == 2
                add(n, p['rows'], path, slips)
                page, b = l['pages'][p['name']], by[p['name']]
                b['pages'] += 1; b['whole'] += page['whole']
                n['tokens on the pages'] += page['length']
                if saved:
                    b['with save lines'] += 1; b['every saved cell right'] += page['saved_right']
                    n['saved cells'] += len(saved)
                held |= {c: (v, turn) for c, v in saved.items()}
            n['decisions'] += 1; n['decisions whole'] += l['whole']; n['button as from its own digits'] += l['same']
    return dict(show(n), pages_with_two_slips_kept=capped, by_page={k: dict(v) for k, v in by.items()})


if __name__ == '__main__':
    out = dict(freeway=freeway())
    print(json.dumps(out['freeway'], indent=1), 'seconds', round(time.time() - clock), flush=True)
    out['pong'] = pong()
    print(json.dumps(out['pong'], indent=1), 'seconds', round(time.time() - clock))
    Path('results/atari/parts.json').write_text(json.dumps(out, indent=1))
    print('DONE')
