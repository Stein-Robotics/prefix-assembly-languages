"""The check of Crossing's PAL program, on the program's text. It says what the program can do IF EXECUTED AS SPECIFIED; not that the model executes it or reads the lamp rightly.
Uses `parse` and `run` of exp310_page.py, the executor that play is scored against. No model.
Args: text <file.pal>                    (standard library) claims (i) to (iii) for every value the readings and the saved cells can take, the practised row shapes, the Atari study's wsp/lint.py
      replay <file,file,...> <survey run> <readings run> <first> <count>    (CPU) each design on the survey's games with the model's recorded answers
      play <file.pal> <first> <count>    (CPU, numpy) the same executor plays the game with true places as readings"""
import sys
from pathlib import Path
from places import ROOT
import exp310_page as T
UPSLOT, N, GREEN = 1, 18, range(12, 15)                            # slot 1 = UP; decisions of UP one green reading may give; the rows of the eye's 80 on the green side
SOME = [None, *range(10)]                                          # what one digit of a reading can be


class Digits:
    """one side of a reading, for `run`, which asks for its tens (// 10) and units (% 10): so each digit can be missing by itself"""
    def __init__(self, tens, units): self.d = tens, units
    def __floordiv__(self, _): return self.d[0]
    def __mod__(self, _): return self.d[1]


def taken(page):
    """look row -> the places of its reading that later rows take; the other digits reach no cell"""
    out, now = {}, None
    for i, (op, a) in enumerate(page['rows']):
        if op == 'look': now = i; out[i] = []
        if op == 'digit': out[now].append(T.PLACE[a[2], a[3]])
    return out


def ways(page, cells):
    """every run of the page from these cells, one for each combination of readings it asks for. -> (readings by look row, slot, saved, path)"""
    use, looks, todo = taken(page), [i for i, (op, _) in enumerate(page['rows']) if op == 'look'], [()]
    while todo:
        given, asked = todo.pop(), []

        def eyes(words, box):
            asked.append(next(i for i in looks if page['rows'][i][1][:len(words)] == words))
            if len(asked) > len(given): raise LookupError
            v = given[len(asked) - 1][1]
            return (Digits(v.get(1), v.get(2)), Digits(v.get(3), v.get(4)))
        try:
            cell, saved, _, path = T.run(page, cells, eyes)
        except LookupError:
            row, more = asked[-1], [{}]
            for k in use[row]: more = [{**m, k: v} for m in more for v in SOME]
            todo += [(*given, (row, m)) for m in more]
            continue
        assert [i for i in path if i in use] == [r for r, _ in given], 'looks were asked in another order'
        yield dict(given), cell['slot'], tuple(saved[c] for c in page['opens']), path


green = lambda r: r is not None and r.get(3) is not None and r.get(4) is not None and r[3] * 10 + r[4] in GREEN
off = lambda r: r is not None and r.get(3) in range(1, 6)           # the walker read off the kerb: rows 10 to 59 of 80 (at the kerb he stands at row 62)


def text(file):
    page, = T.parse(Path(file).read_text())
    rows, opens, ok = page['rows'], page['opens'], True
    show = lambda i: f'row {i + 1} `{" ".join([rows[i][0], *rows[i][1]])}`'
    kind = {i: 'warden' if 'blue' in a else 'walker' if 'yellow' in a else 'lamp' for i, (op, a) in enumerate(rows) if op == 'look'}
    lamps, (warden,), walker = [i for i, k in kind.items() if k == 'lamp'], [i for i, k in kind.items() if k == 'warden'], [i for i, k in kind.items() if k == 'walker']
    print('FILE', file, len([r for r in rows if r[0] != 'end']), 'rows,', len(kind), 'looks, saved cells', opens, ';', *[f'{k}: {show(i)};' for i, k in kind.items()])
    is_green = lambda given: any(i in given for i in lamps) and all(green(given[i]) for i in lamps if i in given)
    is_off = lambda given: any(off(given[i]) for i in walker if i in given)

    def say(name, good, *more):
        nonlocal ok
        ok &= good
        print('PASS' if good else 'FAIL', name, *more)
    # the saved cells: every value `run` can leave, from an empty start; the age is the decisions since the lamp last read green (99: never, or N and more); the streak is the green readings in a row, this one included
    start = (None,) * len(opens)
    seen, todo, runs, ups, late, begun, on, away, by_walker, streaks, asked_warden = {(start, 99, 0)}, [(start, 99, 0)], 0, 0, [], [], set(), {}, 0, set(), 0
    while todo:
        state, age, streak = todo.pop()
        by = {}
        for given, slot, saved, path in ways(page, dict(zip(opens, state))):
            runs += 1
            asked_warden += warden in given
            g = is_green(given)
            now = 0 if g else min(age + 1, 99) if age + 1 < N else 99
            run = min(streak + 1, 3) if g else 0
            if slot == UPSLOT:
                ups += 1
                looked = any(i in given for i in kind)
                if is_off(given) and not g: by_walker += 1
                elif now >= N: late.append((state, given, path))
                if looked and not is_off(given):
                    if g: streaks.add(run); on |= {given[i][3] * 10 + given[i][4] for i in lamps if i in given}
                    else: begun.append((state, given, path))
            by.setdefault(tuple(sorted(((i, tuple(sorted(r.items()))) for i, r in given.items() if i != warden), key=str)), []).append((given.get(warden), slot, saved, path))
            if (saved, now, run) not in seen: seen.add((saved, now, run)); todo.append((saved, now, run))
        for k, z in by.items():
            if len({(s, c) for _, s, c, _ in z}) > 1: away[state, k] = z
    cells = sorted({s for s, *_ in seen}, key=str)
    print('saved cells: closed after', len(cells), 'states; values', {c: [v for v in sorted({s[k] for s in cells if s[k] is not None})] for k, c in enumerate(opens)}, 'and none at the start;', runs, 'runs of the page,', ups, 'with UP')
    now_or = 'in a decision whose lamp reading is green' + (f' (rows {GREEN[0]} to {GREEN[-1]})' if len(lamps) == 1 else f' in all {len(lamps)} looks (rows {GREEN[0]} to {GREEN[-1]})')
    say(f'(i)   UP is pressed only {now_or}' + (f', or within {N - 1} decisions after one' if opens else '') + (', or in a decision whose walker reading is off the kerb (rows 10 to 59)' if walker else ''), not late, f'broken in {len(late)} runs' if late else f'{by_walker} runs with UP on the walker reading alone' if walker else '')
    say(f'(i+)  no run of UP begins {"at a walker reading of the kerb " if walker else ""}without the lamp reading green in this decision' + (f' and in the {min(streaks) - 1} before it' if streaks and min(streaks) > 1 else ''), not begun, f'broken in {len(begun)} runs, e.g. {begun[0][1]}' if begun else f'lamp rows that begin one: {sorted(on)}')
    k, how = faults(page, kind, lamps, walker, warden)
    print(f'NUMBER fewest wrong readings that press UP with the walker at the kerb and the lamp red, everything read right before: {k};', how)
    n, eg = wrong_cells(page, kind)
    print('NUMBER fewest wrong saved cells that press UP with the walker at the kerb and the lamp red, everything read right:', n, eg)
    say('(ii)  button and saved cells are the same for every reading of the warden', not away, '' if away else 'his look is reached in no run' if not asked_warden else '')
    if away:
        z = next(iter(away.values()))
        a, b = next(x for x in z if x[1] == UPSLOT), next(x for x in z if x[1] != UPSLOT)
        fork = next(i for i, j in zip(a[3], b[3]) if a[3].index(i) + 1 < len(a[3]) and a[3][a[3].index(i) + 1:][:1] != b[3][b[3].index(i) + 1:][:1])
        gate = max(i for i in b[3] if i < warden and rows[i][0] in ('jpos', 'jnot'))
        print('      the rows: written at', *[show(i) for i, (op, x) in enumerate(rows) if op == 'set' and x[0] == rows[gate][1][0]], '; let through at', show(gate), '; asked at', show(warden), '; the button parts at', show(fork))
        print('      e.g. tens of the column', a[0], '-> slot', a[1], ';', b[0], '-> slot', b[1])
    w = [i for i, (op, x) in enumerate(rows) if (x[1] if op == 'save' else x[0] if op in T.CALC or op == 'digit' else None) == 'permit']
    say('(iii) `permit` is written by one row, a constant, and opens from no page', len(w) == 1 and rows[w[0]][0] == 'set' and T.number(rows[w[0]][1][1]) and 'permit' not in opens, ', '.join(map(show, w)))
    if opens:                                                      # what a page may open with after a slip of the model: any number of the book in the counter, a few in the other cell
        book = [None, *sorted({s * m for m in T.MAGS for s in (1, -1)})] if len(opens) == 2 else [None, -179, -1, 0, 1, 9, 10, 12, 179]
        left = {tuple(0 if v is None else v for v in saved) for a in book for b in book for c in ([()] if len(opens) == 2 else [(None,), (-1,), (0,), (1,), (10,)]) for _, _, saved, _ in ways(page, dict(zip(opens, (a, b, *c))))}
        print('from any pair of numbers or none in the counter,', len(book) ** 2, 'pairs: counter cells within', min(min(s[:2]) for s in left), 'to', max(max(s[:2]) for s in left))
    # the shapes the model has practised: the test of exp310_page.check, copied
    last = max(i for i, x in enumerate(rows) if x[0] not in ('save', 'end'))
    odd = [i for i, (op, a) in enumerate(rows) if op in ('jpos', 'jnot') and (T.number(a[0]) or page['at'][a[1]] <= i) or op == 'save' and i < last or op in ('add', 'times') and T.number(a[1])
           or any(T.number(x) and T.g(int(x)) != int(x) for x in (a[1:] if op in T.CALC else []))]
    say('rows of a shape never practised: none', not odd, *map(show, odd))
    print('ALL PASS' if ok else 'NOT PASSED')
    T.FILE = Path(file).resolve()
    __import__('places').atari()                                   # the language file and the word list are the Atari study's
    T.lint()


def faults(page, kind, lamps, walker, warden):
    """walker at the kerb, lamp red, warden read right or wrong at no cost: the fewest wrong lamp or walker readings in a row of decisions that end with UP, from rest (saved cells 0)"""
    rest = (0,) * len(page['opens'])
    cost, todo, best = {rest: 0}, [rest], (99, None)
    how = {rest: []}
    while todo:
        todo.sort(key=lambda s: -cost[s])
        state = todo.pop()
        for given, slot, saved, _ in ways(page, dict(zip(page['opens'], state))):
            wrong = [f'{kind[i]} read {"green" if kind[i] == "lamp" else "off the kerb"}' for i, r in given.items() if (green(r) if kind[i] == 'lamp' else off(r) if kind[i] == 'walker' else False)]
            c, h = cost[state] + len(wrong), how[state] + [' and '.join(wrong) or 'all right']
            if slot == UPSLOT:
                if c < best[0]: best = c, h
            elif c < cost.get(saved, 99): cost[saved] = c; how[saved] = h; todo.append(saved)
    k, singles = best[0], set()
    if k == 1:
        for given, slot, *_ in ways(page, dict(zip(page['opens'], rest))):
            wrong = [kind[i] for i, r in given.items() if (green(r) if kind[i] == 'lamp' else off(r) if kind[i] == 'walker' else False)]
            if slot == UPSLOT and len(wrong) == 1: singles |= set(wrong)
    return k, f'decision by decision: {best[1]}' + (f'; one wrong reading of any of these is enough: {sorted(singles)}' if singles else '')


def wrong_cells(page, kind):
    """at rest every saved cell is 0; the fewest that must hold another value (any of the book, or none) for a page with right readings to press UP"""
    from itertools import combinations, product
    opens, book = page['opens'], [None, *sorted({s * m for m in T.MAGS for s in (1, -1)})]
    right = lambda words, b: (37, 67) if 'blue' in words else (23, 62) if 'yellow' in words else (35, 9)
    for n in range(1, len(opens) + 1):
        for which in combinations(opens, n):
            for vs in product(book if n < 3 else (-1, 0, 1, 10), repeat=n):
                cells = {c: 0 for c in opens} | dict(zip(which, vs))
                if T.run(page, cells, right)[0]['slot'] == UPSLOT: return n, f'e.g. {dict(zip(which, vs))}'
    return 'no number is enough' if opens else 'it has no saved cells', ''


def true_eyes(e):
    """the game's true places as readings: the lit lamp, the warden"""
    def eyes(words, box):
        if 'blue' in words: x, y = e.wx + 3.5, 176
        elif 'yellow' in words: x, y = 47.5, e.y + 4
        else: x, y = 70, 33 if e.phase() == 'walk' else 23
        at = int(x / 2), int(y / 2.625)
        assert box[0] <= at[1] <= box[1] and box[2] <= at[0] <= box[3]
        return at
    return eyes


def game(page, seed, frames=984, see=true_eyes):
    from crossing_env import Crossing, decide, summary
    e, cells, rows = Crossing(seed, sticky=0, frames=frames), {}, []
    while not e.game_over():
        cell, cells, asked, _ = T.run(page, cells, see(e))
        rows.append(dict(decide(e, 'UP' if cell['slot'] == UPSLOT else 'WAIT'), looked=len(asked) > 0))
    return e, rows, summary(e, rows)


def play(file, first, count):
    page, = T.parse(Path(file).read_text())
    z = [game(page, s)[1:] for s in range(first, first + count)]
    m = lambda k: round(sum(r[k] for _, r in z) / count, 3)
    looks = [x for rows, _ in z for x in rows if x['looked']]
    print('PLAY', file, first, count, 'games:', {k: m(k) for k in ('score', 'crossings', 'fines', 'red_seen', 'red_unseen', 'green', 'hits')}, 'scores', sorted((r['score'] for _, r in z))[:3], '..', max(r['score'] for _, r in z))
    print('   totals: red steps', sum(r['red_seen'] + r['red_unseen'] for _, r in z), 'hits', sum(r['hits'] for _, r in z), '; looks at a red lamp a game', round(sum(x['phase'] != 'walk' for x in looks) / count, 1), 'of them watched', round(sum(x['phase'] != 'walk' and x['seen'] for x in looks) / max(1, sum(x['phase'] != 'walk' for x in looks)), 3),
          'not at the kerb', sum(not x['kerb'] for x in looks), '; at a green one', round(sum(x['phase'] == 'walk' for x in looks) / count, 1), flush=True)


class Recorded:
    """the model's recorded answers in place of the true places: the lamp's by game and decision (cars and lamp do not depend on the walker); the walker's of that decision if he stood where he stands now, else one drawn from the answers given with him there"""
    def __init__(self, page_run, alone_run):
        import json
        load = lambda n: json.loads((ROOT / 'results/crossing-pal' / f'{n}.json').read_text())
        self.at, self.by, alone = {}, {}, load(alone_run)
        for g in load(page_run)['runs']:
            for n, r in enumerate(g['log']): self.at['small', g['seed'], n] = r['reads'][0][1]
        for name, word in (('second lamp', 'tiny'), ('walker', 'yellow')):
            for r in alone[name]: self.at[word, r['seed'], r['n']] = r['digits']
        self.y = {(r['seed'], r['n']): r['true']['y'] for r in alone['walker']}
        for r in alone['walker']: self.by.setdefault(r['true']['y'], []).append(r['digits'])

    def eyes(self, seed, draw):
        def see(e):
            def look(words, box):
                k = seed, e.frame // 4
                word = 'yellow' if 'yellow' in words else words[-1]
                d = self.at[word, *k] if word != 'yellow' or self.y[k] == e.y else draw.choice(self.by[min(self.by, key=lambda y: abs(y - e.y))])
                self.asked += 1
                self.wrong[word] += (word == 'yellow' and e.y == 160 and off(d and {3: d[3], 4: d[4]})) or (word != 'yellow' and e.phase() != 'walk' and green(d and {3: d[3], 4: d[4]}))
                return None if d is None or d[0] is None else (d[0] * 10 + d[1], d[3] * 10 + d[4])
            return look
        return see


def replay(files, page_run, alone_run, first, count):
    """the error budget with the recorded answers in their order: each design plays the survey's games by `run`"""
    import random
    from collections import Counter
    R = Recorded(page_run, alone_run)
    for file in files.split(','):
        page, = T.parse(Path(file).read_text())
        R.wrong, R.asked = Counter(), 0
        z = [game(page, s, see=R.eyes(s, random.Random(s)))[1:] for s in range(int(first), int(first) + int(count))]
        m = lambda k: round(sum(r[k] for _, r in z) / len(z), 3)
        print('REPLAY', file, len(z), 'games', {k: m(k) for k in ('score', 'crossings', 'fines', 'red_seen', 'red_unseen', 'green', 'hits')}, 'red steps', sum(r['red_seen'] + r['red_unseen'] for _, r in z), 'looks', R.asked, 'wrong readings at a red lamp or at the kerb', dict(R.wrong), flush=True)


if __name__ == '__main__':
    what, file, *a = sys.argv[1:]
    text(file) if what == 'text' else replay(file, *a) if what == 'replay' else play(file, *map(int, a))
    print('DONE')
