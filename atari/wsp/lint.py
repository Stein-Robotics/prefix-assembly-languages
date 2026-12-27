"""Linter for prefix assembly programs and for the language file that describes them (22 December 2026). Pure Python, no model.

  python3 wsp/lint.py languages/arcade53.json results/exp264/cells-pong.json [more programs]
  python3 wsp/lint.py --self-test languages/arcade53.json

A program is a list of lines [[labels], op, arguments...]. All limits come from the language file, so a new language reuses this file unchanged.
Errors stop a program from running as written. Warnings name something the model has not practised, or that has gone wrong before.
Loops: distances are worked out along forward paths only; a backward jump is reported and its extra length is not counted.

Two warnings from notes/lessons-top.md, lessons 9 and 10 (24 December 2026):
- Two names in one program (cells, labels) that differ only by a capital letter. The same for number words, when the language file lists them:
  `number_words`, one word for each of `numbers` in the same order (as `today` in results/exp291/words.json). Without that list the linter says so.
- A subtraction of two cells that both hold readings (`flip m b` then `add d a m`): the difference carries both errors in full. A cell holds a reading when
  a line copies the cell `seen` into it, which is how `take` after `look` is written for this linter (scripts/exp297_track.py, `lint`), or copies a cell
  that holds one; when it opens the page and the program file lists it under `readings`; or when it opens the page and this page saves it while it holds
  a reading (`set kept <cell>`, the same script's `save`). Any other line that writes the cell ends that: `u + 1` is no longer called a reading.
  A language with other names gives them in `roles` (copy, negate, add, reading, saved).
Added 25 December 2026 (exp304), all of it off for a language file that does not ask for it:
- Argument kinds `place` (a cell, or a place on the screen `@0` to `@79`; the file's `places` says how many there are), `any` (a cell, a number or a place) and
  `word` (never a cell: a description, a side, a button, the name a save opens the next page with).
- An operation with `ends` ends its path and the page, as the end line does (`press`). Its tokens and one more for the end count.
- An operation with `saves` keeps its first argument under the name in its second (`save by was`). The saved name reads as a reading on the next page if the cell held one,
  and a later line of the same page that reads that name gets the new value, not the one the page opened with: a warning.
- `jump_above_0` names the jump taken when its cell is above 0: on a constant it always goes, so the lines after it are not on that path.
- The warning for a difference of two readings also sees one line that subtracts (`roles`: `difference`, for example `gap`), a reading stored by `take`, and a reading moved by `move`.
Not checked: a line shape that practice never had (exp288). The language file does not say which shapes were practised, so there is nothing to compare with."""
import json
import sys


def is_number(x):
    return x.lstrip('-').isdigit()


def is_place(x):
    return x.startswith('@')


KINDS = {'to', 'in', 'label', 'place', 'any', 'word'}
READS = ('in', 'place', 'any')
fixed = lambda x: is_number(x) or is_place(x)                    # a constant, not a cell


def onward(L, prog, where, i):
    """the lines that may follow line i: the next one and its jump targets; a jump on a constant above 0 (`jpos 1 X`) always goes, if the language names that jump in `jump_above_0`"""
    _, op, *a = prog[i]
    to = [where[x] for k, x in zip(L['ops'][op]['args'], a) if k == 'label']
    return to if op == L.get('jump_above_0') and is_number(a[0]) and int(a[0]) > 0 else [i + 1] + to


def twins(names):
    """-> [(i, j)]: names[j] is the first appearance of a name that differs from the earlier names[i] only by capital letters"""
    first, seen, out = {}, set(), []
    for j, x in enumerate(names):
        x = x.strip()
        if x not in seen:
            seen.add(x)
            i = first.setdefault(x.lower(), j)
            if i != j:
                out.append((i, j))
    return out


def number_words(L):
    """-> {number: word} if the language file lists one word for each number, else None"""
    w = L.get('number_words')
    return dict(zip(L['numbers'], w)) if isinstance(w, list) and len(w) == len(L['numbers']) else None


def reading_differences(L, prog, where, opening):
    """-> [(line, a, b)]: the line takes b from a and both may hold a reading; {cell: line}: the cell is saved on that line while it may hold a reading.
    Along forward paths, as the rest of the linter. `opening`: the cells that may hold a reading when the page opens."""
    ops, role = L['ops'], dict(dict(copy='set', negate='flip', add='add', reading='seen', saved='kept', take=None, difference=None, move=None), **L.get('roles', {}))
    state = {0: (set(opening), {})}                 # on arriving at a line: the cells that may hold a reading; {cell: the readings it may hold the negative of}
    found, saved = [], {}
    for i, (_, op, *a) in enumerate(prog):
        if i not in state or op == L['end'] or ops[op].get('ends'):
            continue
        R, N = set(state[i][0]), dict(state[i][1])
        to, src = ([x for k, x in zip(ops[op]['args'], a) if k in kinds] for kinds in (('to',), READS))
        holds = lambda x: x == role['reading'] or x in R
        reading, minus, one = False, None, src[0] if len(src) == 1 else None
        if ops[op].get('saves'):
            if holds(src[0]):
                saved.setdefault(a[1], i)
        elif op == role['difference']:
            if all(map(holds, src)):
                found.append((i, *src))
        elif op == role['move']:
            reading = holds(src[0])
        elif op == role['take']:
            reading = holds(one)
        elif op == role['copy'] and one and to == [role['saved']]:
            if holds(one):
                saved.setdefault(one, i)
        elif op == role['copy'] and one:
            reading, minus = holds(one), N.get(one)
        elif op == role['negate'] and one and holds(one):
            minus = {one}
        elif op == role['add'] and len(src) == 2:
            for x, y in (src, src[::-1]):
                if holds(x):
                    found += [(i, x, b) for b in sorted(N.get(y, ())) if b != x]
        for x in to:
            R.discard(x)
            N.pop(x, None)
            if reading:
                R.add(x)
            elif minus:
                N[x] = set(minus)
        for t in onward(L, prog, where, i):
            if i < t < len(prog):
                r, m = state.setdefault(t, (set(), {}))
                r |= R
                for x, s in N.items():
                    m[x] = m.get(x, set()) | s
    return found, saved


def lint_language(L):
    out, seen = [], set()
    for o, d in L['ops'].items():
        if o in seen or o == L['end']:
            out.append(('error', 0, f'operation `{o}` is named twice'))
        seen.add(o)
        if not set(d['args']) <= KINDS:
            out.append(('error', 0, f'operation `{o}` has an argument kind this linter does not know'))
        if d.get('lowered_to') and d['lowered_to'] not in L['ops']:
            out.append(('error', 0, f'operation `{o}` is lowered to `{d["lowered_to"]}`, which does not exist'))
        elif {'place', 'any'} & set(d['args']) and 'places' not in L:
            out.append(('error', 0, f'operation `{o}` takes a place, and the language file does not say how many `places` there are'))
    for a, b in L['opposites']:
        if not (L['ops'][a].get('lowered_to') == b or L['ops'][b].get('lowered_to') == a):
            out.append(('warning', 0, f'`{a}` and `{b}` are opposites and the model sees both; keep one (exp264 g)'))
    for k in ('lines', 'page_tokens', 'read_reach', 'loops', 'checkpoint'):
        if k not in L['practised']:
            out.append(('error', 0, f'the language file does not say what was practised: {k}'))
    if isinstance(L['numbers'], str) or len(set(L['numbers'])) != len(L['numbers']):
        out.append(('error', 0, 'the list of numbers is missing or repeats one'))
    elif 'number_words' not in L:
        out.append(('warning', 0, 'the language file does not list the number words (`number_words`, one for each number), so number words that differ only by a capital letter are not checked'))
    elif number_words(L) is None:
        out.append(('warning', 0, '`number_words` does not give one word for each number, so number words are not checked'))
    else:
        w = [x.strip() for x in L['number_words']]
        pairs = [f'{w[i]}/{w[j]}' for i, j in twins(w)]
        if pairs:
            out.append(('warning', 0, f'{len(pairs)} pairs of number words differ only by a capital letter ({", ".join(pairs)}); exp289: `v` written as `V`'))
    return out


def lint_program(L, prog, inputs, readings=()):
    """-> [(level, line number from 1, message)], facts. `readings`: the opening cells that hold readings"""
    out, ops, P = [], L['ops'], L['practised']
    say = lambda level, i, text: out.append((level, i + 1, text))
    where = {}
    for i, (labels, *_) in enumerate(prog):
        for l in labels:
            if l in where:
                say('error', i, f'label {l} is used twice')
            where[l] = i
    good = []
    for i, (_, op, *a) in enumerate(prog):
        ok = op == L['end'] or op in ops and len(a) == len(ops[op]['args'])
        if op != L['end'] and op not in ops:
            say('error', i, f'unknown operation `{op}`')
        elif not ok:
            say('error', i, f'`{op}` takes {len(ops[op]["args"])} arguments, not {len(a)}')
        if ok and op != L['end']:
            for kind, x in zip(ops[op]['args'], a):
                if kind == 'label' and x not in where:
                    say('error', i, f'jump to {x}, which does not exist')
                    ok = False
                if kind == 'to' and fixed(x):
                    say('error', i, f'writes to the {"number" if is_number(x) else "place"} {x}')
                    ok = False
                if kind == 'place' and is_number(x) or kind == 'in' and is_place(x):
                    say('error', i, f'`{op}` reads {x}, a {"number where a place" if kind == "place" else "place where a number"} belongs')
                    ok = False
                if kind in ('place', 'any') and is_place(x) and not (x[1:].isdigit() and int(x[1:]) < L['places']):
                    say('error', i, f'{x} is not one of the {L["places"]} places')
                    ok = False
                if kind in ('in', 'any') and is_number(x) and int(x) not in L['numbers']:
                    near = min(L['numbers'], key=lambda n: abs(n - int(x)))
                    say('warning', i, f'{x} is not one of the numbers; the model sees {near}')
        good.append(ok)
    if not all(good):
        return out, {}
    n = len(prog)
    cost = lambda i: 1 if prog[i][1] == L['end'] else ops[prog[i][1]]['tokens']
    args = lambda i, *kinds: [x for k, x in zip(ops[prog[i][1]]['args'], prog[i][2:]) if k in kinds] if prog[i][1] != L['end'] else []
    opening = L['opening_tokens'] + L['tokens_per_opening_cell'] * len(inputs)
    # state on arriving at a line: longest page so far, and for each cell the furthest back it may have been written (missing on some path = may be unset)
    arrive = {0: (opening, {c: opening for c in inputs})}
    furthest, used, end = {}, set(), 0
    renamed = {0: {}}                               # {saved name: the line that saved another cell under it}, on some path to this line
    for i in range(n):
        if i not in arrive:
            say('warning', i, 'no forward path reaches this line')
            continue
        page, back = arrive[i]
        for x in args(i, *READS):
            if fixed(x):
                continue
            used.add(x)
            if x in renamed[i]:
                say('warning', i, f'reads `{x}` after line {renamed[i][x] + 1} saved another cell under that name; the latest value counts, not the one the page opened with')
            if x not in back:
                say('error', i, f'reads `{x}`, which may not have been written yet')
            elif back[x] > furthest.get(x, (0, 0))[0]:
                furthest[x] = back[x], i
        if prog[i][1] == L['end']:
            end = max(end, page + 1)
            continue
        c, op = cost(i), ops[prog[i][1]]
        if op.get('ends'):
            end = max(end, page + c + 1)
            continue
        names = dict(renamed[i])
        if op.get('saves') and prog[i][2] != prog[i][3]:
            names[prog[i][3]] = i
        for x in args(i, 'to'):
            names.pop(x, None)
        after = {k: v + c for k, v in back.items()}
        for x in args(i, 'to'):
            after[x] = 3
        for t in onward(L, prog, where, i):
            if i < t < n:
                renamed.setdefault(t, {}).update(names)
            if t >= n:
                say('error', i, 'runs past the last line; there is no end')
            elif t <= i:
                if not P['loops']:
                    say('warning', i, f'jumps back to line {t + 1}; loops were not practised')
            elif t in arrive:
                p, b = arrive[t]
                arrive[t] = max(p, page + c), {k: max(b[k], after[k]) for k in b.keys() & after.keys()}
            else:
                arrive[t] = page + c, after
    cells = set(inputs) | {x for i in range(n) for x in args(i, 'to', *READS) if not fixed(x)}
    lines = sum(p[1] != L['end'] for p in prog)
    if lines > L['limits']['lines']:
        say('error', n - 1, f'{lines} lines; there are only {L["limits"]["lines"]} line names')
    if len(cells) > L['limits']['cells']:
        say('error', n - 1, f'{len(cells)} cells; there are only {L["limits"]["cells"]}')
    if not P['lines'][0] <= lines <= P['lines'][1]:
        say('warning', n - 1, f'{lines} lines; practised with {P["lines"][0]} to {P["lines"][1]}')
    if end > P['page_tokens']:
        say('warning', n - 1, f'the longest page is about {end} tokens; practised up to about {P["page_tokens"]}')
    for x, (d, i) in sorted(furthest.items(), key=lambda q: -q[1][0]):
        if d > P['read_reach']:
            say('warning', i, f'reads `{x}` up to {d} tokens after it was written; practised up to {P["read_reach"]}')
    for x in sorted(cells - used - {'slot'}):
        say('warning', 0, f'`{x}` is never read')
    names = [(c, 0) for c in inputs] + [(x, i) for i, p in enumerate(prog) for x in list(p[0]) + [y for k in (('to',), READS) for y in args(i, *k) if not fixed(y)]]
    for a, b in twins([x for x, _ in names]):
        say('warning', names[b][1], f'`{names[a][0]}` and `{names[b][0]}` differ only by a capital letter (exp289: `v` written as `V`)')
    word = number_words(L)
    if word:
        seen = [(min(L['numbers'], key=lambda m: abs(m - int(x))), i) for i in range(n) for x in args(i, 'in', 'any') if is_number(x)]     # a number off the list is seen as the nearest
        for a, b in twins([word[x] for x, _ in seen]):
            (x, _), (y, i) = seen[a], seen[b]
            say('warning', i, f'the numbers {x} and {y} are written `{word[x].strip()}` and `{word[y].strip()}`, which differ only by a capital letter (exp289: `v` written as `V`)')
    held, opened = set(readings), {}
    while True:                                     # a cell saved while it holds a reading opens the next page with it
        differences, saved = reading_differences(L, prog, where, held)
        more = {c: i for c, i in saved.items() if c in inputs and c not in held}
        if not more:
            break
        held |= set(more)
        opened.update(more)
    for i, a, b in differences:
        why = ''.join(f'; `{c}` is saved holding a reading on line {opened[c] + 1} and opens the next page with it' for c in (a, b) if c in opened)
        say('warning', i, f'takes `{b}` from `{a}`, and both may hold readings: the difference carries both errors in full (exp261: compute first, round last){why}')
    far = sorted(((d, x, i + 1) for x, (d, i) in furthest.items()), reverse=True)[:4]
    return sorted(out, key=lambda q: (q[0], q[1])), dict(lines=lines, cells=len(cells), longest_page=end, furthest_reads=far)


def self_test(L):
    ok = [[[], 'add', 't', 'a', '1'], [[], 'jpos', 't', 'X'], [[], 'set', 'slot', '1'], [['X'], 'set', 'slot', 't'], [[], 'end']]
    T = dict(L, practised=dict(L['practised'], lines=[1, 90]))
    assert lint_program(T, ok, ['a'])[0] == [], lint_program(T, ok, ['a'])
    bad = {
        'unknown operation': [[[], 'subtract', 't', 'a', '1'], *ok[1:]], 'takes 3 arguments': [[[], 'add', 't', 'a'], *ok[1:]], 'does not exist': [ok[0], [[], 'jpos', 't', 'Y'], *ok[2:]],
        'used twice': [ok[0], ok[1], [['X'], 'set', 'slot', '1'], *ok[3:]], 'may not have been written': [ok[1], ok[0], *ok[2:]], 'only on one path': [[[], 'jpos', 'a', 'X'], [[], 'set', 't', '1'], *ok[3:]],
        'not one of the numbers': [[[], 'add', 't', 'a', '11111'], *ok[1:]], 'loops were not practised': [[['B'], 'add', 't', 'a', '1'], [[], 'jpos', 't', 'B'], *ok[2:]], 'there is no end': ok[:-1],
        'never read': [[[], 'set', 'z', '1'], *ok], 'no forward path': [ok[0], ok[1], ok[2], ok[3], ok[4], [[], 'set', 'slot', '2'], ok[4]], 'writes to the number': [[[], 'add', '4', 'a', '1'], *ok[1:]]}
    for want, p in bad.items():
        found = ' | '.join(x[2] for x in lint_program(T, p, ['a'])[0])
        assert ('may not have been written' if want == 'only on one path' else want) in found, (want, found)
    tight = dict(T, practised=dict(T['practised'], page_tokens=20, read_reach=5))
    found = ' | '.join(x[2] for x in lint_program(tight, ok, ['a'])[0])
    assert 'longest page' in found and 'tokens after it was written' in found, found
    assert any('opposites' in x[2] for x in lint_language(dict(L, ops={k: {a: b for a, b in v.items() if a != 'lowered_to'} for k, v in L['ops'].items()})))
    planted = len(bad) + 3
    # names and number words that differ only by a capital letter
    found = ' | '.join(x[2] for x in lint_program(T, [[[], 'set', 'x', '1'], *ok[:3], [['X'], 'set', 'slot', 'x'], ok[4]], ['a'])[0])
    assert '`x` and `X` differ only by a capital letter' in found, found
    plain = {k: v for k, v in L.items() if k != 'number_words'}
    assert any('does not list the number words' in x[2] for x in lint_language(plain))
    unlike = dict(plain, number_words=[f' w{k}' for k in L['numbers']])
    alike = dict(unlike, number_words=[{1: ' k', -1: ' K'}.get(k, f' w{k}') for k in L['numbers']])
    assert not any('number' in x[2] for x in lint_language(unlike)) and any('1 pairs of number words' in x[2] and 'K/k' in x[2] for x in lint_language(alike)), lint_language(alike)
    assert any('not checked' in x[2] for x in lint_language(dict(plain, number_words=[' k'])))
    both = [ok[0], [[], 'add', 't', 't', '-1'], *ok[1:]]
    found = ' | '.join(x[2] for x in lint_program(dict(T, number_words=alike['number_words']), both, ['a'])[0])
    assert 'the numbers 1 and -1 are written `k` and `K`' in found, found
    assert lint_program(dict(T, number_words=unlike['number_words']), both, ['a'])[0] == [] and lint_program(T, both, ['a'])[0] == []
    planted += 5
    # a subtraction of two cells that both hold readings
    look, take = [[], 'set', 'seen', '0'], lambda c: [[], 'set', c, 'seen']
    minus = lambda b, a: [[[], 'flip', 'm', b], [[], 'add', 't', a, 'm']]
    told = lambda p, inputs=('a',), readings=(): ' | '.join(x[2] for x in lint_program(T, p, list(inputs), readings)[0] if 'readings' in x[2])
    two = [look, take('u'), look, take('w')]
    assert 'takes `w` from `u`' in told([*two, *minus('w', 'u'), *ok[1:]]), told([*two, *minus('w', 'u'), *ok[1:]])
    assert 'takes `w` from `u`' in told([*two, [[], 'flip', 'm', 'w'], [[], 'add', 't', 'm', 'u'], *ok[1:]])                      # either order of the sum
    assert 'takes `c` from `u`' in told([*two, [[], 'set', 'c', 'w'], *minus('c', 'u'), *ok[1:]])                                  # a copy of a reading is a reading
    assert 'takes `w` from `u`' in told([*two, [[], 'jpos', 'a', 'Y'], [[], 'set', 'w', '0'], [['Y'], 'flip', 'm', 'w'], [[], 'add', 't', 'u', 'm'], *ok[1:]])     # on one path only
    assert 'takes `b` from `a`' in told([*minus('b', 'a'), *ok[1:]], ('a', 'b'), ['a', 'b'])                                       # opening cells the program file lists
    found = told([look, take('u'), *minus('q', 'u'), [[], 'set', 'q', 'u'], [[], 'set', 'kept', 'q'], *ok[1:]], ('a', 'q'))        # this reading less the one saved the page before
    assert 'takes `q` from `u`' in found and '`q` is saved holding a reading on line 6' in found, found
    planted += 6
    for p, inputs in (([look, take('u'), *minus('a', 'u'), *ok[1:]], ('a',)),                                                     # a reading less a cell that is not one
                      ([*minus('b', 'a'), *ok[1:]], ('a', 'b')),                                                                     # opening cells nobody called readings
                      ([*two, [[], 'add', 'w', 'w', '1'], *minus('w', 'u'), *ok[1:]], ('a',)),                                       # written by another line since
                      ([*two, [[], 'flip', 'm', 'w'], [[], 'set', 'm', '2'], [[], 'add', 't', 'u', 'm'], *ok[1:]], ('a',)),          # the negative was overwritten
                      ([*two, [[], 'add', 't', 'u', 'w'], *ok[1:]], ('a',)),                                                         # a sum, not a difference
                      ([look, take('u'), *minus('q', 'u'), [[], 'set', 'q', 'a'], [[], 'set', 'kept', 'q'], *ok[1:]], ('a', 'q'))):  # saved, but not holding a reading
        assert told(p, inputs) == '', (p, told(p, inputs))
    if 'places' in L:
        planted += self_test_places(L, T)
    print(f'self-test: {planted} faults planted, all found; the sound program and 6 sound subtractions pass')


def self_test_places(L, T):
    """the additions of exp304, for a language that has places: `gap`, `move`, `take`, `save a b`, `press`"""
    see, press = [[], 'look', 'seen', 'white', '@13', '@74', 'lo', '@79'], [[], 'press', 'WAIT']
    take = lambda c, k='1': [[], 'take', c, k, 'down', 'seen']
    sound = [see, take('u'), [[], 'gap', 't', 'u', '@13'], [[], 'jpos', 't', 'X'], [[], 'press', 'UP'], [['X'], 'move', 'p', 'u', '-4'], [[], 'gap', 't', 'lo', '@40'], [[], 'save', 'p', 'lo'], press]
    said = lambda p, inputs=('lo',): ' | '.join(x[2] for x in lint_program(T, p, list(inputs))[0])
    assert said(sound) == '', said(sound)
    put = lambda i, *row: sound[:i] + [[sound[i][0], *row]] + sound[i + 1:]
    bad = {
        'a number where a place belongs': put(2, 'gap', 't', 'u', '13'), 'a place where a number belongs': put(5, 'move', 'p', 'u', '@4'), '@80 is not one of the 80 places': put(2, 'gap', 't', 'u', '@80'),
        'writes to the place @5': put(2, 'gap', '@5', 'u', '@13'), 'there is no end': sound[:-1], 'no forward path': [*sound, press],                          # `press` ends a path; nothing follows it
        'reads `lo` after line 7 saved another cell': [*sound[:6], sound[7], sound[6], press],                                                             # v2's Pong as first printed
        'takes `w` from `u`': [see, take('u'), take('w', '2'), [[], 'gap', 't', 'u', 'w'], *sound[3:]],
        '`lo` is saved holding a reading on line 8': put(6, 'gap', 't', 'u', 'lo')}
    for want, p in bad.items():
        assert want in said(p), (want, said(p))
    word = put(8, 'press', 'never_a_cell')
    assert said(word) == '' and said([*sound[:7], [[], 'save', 'lo', 'lo'], sound[6], press]).count('saved another') == 0        # a word is no cell; a cell kept under its own name may be read again
    assert lint_program(T, sound, ['lo'])[1]['longest_page'] == T['opening_tokens'] + T['tokens_per_opening_cell'] + 1 + sum(T['ops'][r[1]]['tokens'] for i, r in enumerate(sound) if i != 4)
    over = [[[], 'jpos', '1', 'Z'], [[], 'gap', 't', 'lo', '@1'], [['Z'], 'press', 'UP']]
    assert 'no forward path' in said(over) and 'no forward path' not in ' | '.join(x[2] for x in lint_program({k: v for k, v in T.items() if k != 'jump_above_0'}, over, ['lo'])[0])
    assert any('how many `places`' in x[2] for x in lint_language({k: v for k, v in L.items() if k != 'places'}))
    return len(bad) + 2


if __name__ == '__main__':
    args = [a for a in sys.argv[1:] if a != '--self-test']
    L = json.load(open(args[0]))
    for level, _, text in lint_language(L):
        print(f'{args[0]}: {level}: {text}')
    if '--self-test' in sys.argv:
        self_test(L)
    failed = any(x[0] == 'error' for x in lint_language(L))
    for f in args[1:]:
        d = json.load(open(f))
        inputs = [c for c in d['cells'][0][0] if c != 'slot']
        found, facts = lint_program(L, d['prog'], inputs, d.get('readings', ()))
        print(f'{f}: {sum(x[0] == "error" for x in found)} errors, {sum(x[0] == "warning" for x in found)} warnings', facts)
        for level, i, text in found:
            print(f'  line {i}: {level}: {text}')
        failed |= any(x[0] == 'error' for x in found)
    sys.exit(failed)
