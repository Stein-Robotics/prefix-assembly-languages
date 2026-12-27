"""The two decisions of the web page with a plain sentence over each part: pong-turn-labelled.md and freeway-turn-labelled.md in writeup/atari/artifacts, from the key files there (scripts/atari_key.py) and, for what the surrounding code put in, turn-tokens.json.
On the Mac, standard library only: python3 scripts/atari_label.py
Written by hand here: the opening sentences and the sentence over each part. Checked: every row of a key's tables stands once in the labelled file, unchanged and in the same order; every number in a part's sentence stands in the key at that part or before it."""
import json, re
from pathlib import Path
HERE = Path(__file__).resolve().parent.parent / 'writeup/atari/artifacts'
CODE = 'put in by the surrounding code'

PONG = dict(
    title='One decision of Pong, line by line',
    top=['The picture showed the ball low on the screen, moving down and to the right towards the model\'s paddle, which is the green one on the right. The model chose DOWN: it worked out that the ball will be 6 pixels below the paddle when it arrives, and more than 2 is enough to move.',
         'Each line below is one row of the program as the model wrote it: first the line\'s name, then the values it works on, the operation, and after `=` the result and the cell where the result is kept. The names of lines and cells are random words, chosen before play, and mean nothing; the last column gives the same line with readable names.'],
    pages=[(None, [
        (1, 3, 'The paddle: the model finds it 67 steps down the screen and keeps the two digits.'),
        (4, 8, 'The ball: the model finds it 53 steps across and 68 steps down and keeps the four digits.'),
        (9, 14, 'Is anything missing: the places of ball and paddle are known for this decision and for the last one, so the work goes on.'),
        (15, 26, 'The ball\'s speed: it moved 1 step down since the last decision, so the speed is taken as 1 pixel a frame.'),
        (27, 38, 'The time until the ball reaches the paddle: it is 35 pixels away, and the program takes 20 frames, the most it looks ahead.'),
        (39, 39, 'How far the ball will move down in that time: 20 frames at 1 pixel a frame are 20 pixels.'),
        (40, 51, 'The top wall: the ball does not reach it, so the 20 pixels stay.'),
        (52, 64, 'The bottom wall: it is only 12 pixels below the ball, so the ball bounces, and it will end 4 pixels lower than it is now.'),
        (65, 72, 'The ball against the paddle: it is 2 pixels below the paddle now and will be 6 pixels below it.'),
        (73, 81, 'The paddle\'s own movement: it has not moved since the last decision, so the 6 pixels stay.'),
        (82, 88, 'The button: 6 pixels is more than 2, so the model chooses DOWN.'),
        (89, 92, 'Kept for the next decision: how far down the ball is, 68 steps, and the paddle, 67 steps.')])])

FREEWAY = dict(
    title='One decision of Freeway, line by line',
    top=['The picture showed the model\'s chicken, the one on the left, among the lanes, with an orange car close by in the lane ahead and a blue car coming from the left in its own lane. The model chose to press nothing and wait: the orange car would have been in the chicken\'s way when it reached the next lane, and the blue car was still 24 pixels off.',
         'Each line below is one row of the program as the model wrote it: first the line\'s name, then the values it works on, the operation, and after `=` the result and the cell where the result is kept. The names of lines and cells are random words, chosen before play, and mean nothing; the last column gives the same line with readable names.'],
    pages=[
        ('Page 1: the chicken and the lane ahead of it', [
            (1, 18, 'Where to look for the chicken: it was 49 steps down at the last decision, so the model will search from 45 to 52 steps down.'),
            (19, 21, 'The chicken: the model finds it 48 steps down the screen and keeps the two digits.'),
            (22, 31, 'The distance to the lane ahead: that lane is 43 steps down, so the chicken is 5 steps below it.'),
            (32, 53, 'Is it still the lane ahead: 5 steps is more than 1 and not more than 7, so the lane stays the same.'),
            (54, 73, 'How far down to look for a car in the lane ahead: to 46 steps, which leaves out the chicken itself.'),
            (74, 79, 'Kept for later: the chicken at 48 steps, the lane at 43 and the end of the search at 46.')]),
        ('Page 2: the two cars', [
            (1, 5, 'Is there anything to look for: the chicken was found and is not yet past the last lane, so the work goes on.'),
            (6, 16, 'The car in the lane ahead: the model searches from 40 to 46 steps down and finds a car 20 steps across and 42 steps down.'),
            (17, 35, 'How far away that car is: 6 pixels to the left of the chicken and 17 pixels above it.'),
            (36, 38, 'How that car moves: the last digit of its place across was 8 and is now 0, which gives -17 until the next page corrects it.'),
            (39, 61, 'Where to look for a car in the chicken\'s own lane: from 47 to 50 steps down, and only on the left, where the cars of this lane come from.'),
            (62, 75, 'The car in the chicken\'s own lane: the model finds one 10 steps across, which is 24 pixels to the left of the chicken.'),
            (76, 84, 'How that car moves: the last digit of its place across was 0 and is 0 again, so no movement is seen.'),
            (85, 91, 'Kept for later: how far away the two cars are, how they moved, and the last digits of their places.')]),
        ('Page 3: the button', [
            (1, 3, 'The start: going up and standing still both count as safe until a car speaks against it.'),
            (4, 16, 'The movement of the car ahead: the -17 is corrected to 3 pixels to the right since the last decision.'),
            (17, 23, 'Does that fit the lane: cars in this part of the road drive to the right, so the 3 pixels stay.'),
            (24, 38, 'If the chicken goes up: in 8 frames the car will have moved 6 pixels and be 0 pixels from the chicken\'s column, and anything up to 9 counts as a hit, so going up is ruled out.'),
            (39, 51, 'The same question for the moment the chicken is level with the car: the program looks at most 8 frames ahead, so the answer is again 0 pixels and a hit.'),
            (52, 59, 'If the chicken stands still: the car ahead is 17 pixels above it, too far to hit it.'),
            (60, 88, 'The car in the chicken\'s own lane: no movement was seen and it is 24 pixels away, more than 8, so it rules out nothing.'),
            (89, 93, 'The button: going up is ruled out and standing still is safe, so the model presses nothing.')])])


def cells(line):
    return [x.strip() for x in line.strip()[1:-1].split(' | ')]


def key(path):
    """-> the key's row tables (one a page: rows of (number or None, line)), its names of cells, one dict a page, and its text"""
    text = path.read_text()
    pages, names, head = [], [], None
    for l in text.splitlines():
        if l.startswith('| What the model wrote |'):
            head = l
            pages.append([])
        elif l.startswith('| Random name |'):
            names.append({})
            head = None
        elif l.startswith('| `') and head:
            at = re.search(r'` \| `\w+`, (\d+) \|', l)
            pages[-1].append((int(at[1]) if at else None, l))
        elif l.startswith('| `') and names and len(names) > len(pages):
            a, b = cells(l)[:2]
            names[-1][a.strip('`')] = re.match(r'`(\w+)`', b)[1]
        elif not l.startswith('|'):
            head = None
    return pages, names, text


def outside(tokens, names, value):
    """what the surrounding code put on a page -> (row for the top of the page, one row for each look)"""
    first = ''.join(t[0] for t in tokens if t[1] == 'opening' and not t[0].startswith('<|')).split('\n')
    pairs = [re.match(r' ([a-z]+) ?(.+)', x).groups() for x in first if x.strip() and x.strip() != 'start']
    top = f'| {CODE}, before the first line: `{" ".join(a + (b if b.isdigit() else " " + b) for a, b in pairs)} start` | | | values kept earlier: {", ".join(names[a] + " " + value(b) for a, b in pairs)} |'
    looks, field, thing = [], '', None
    for t in tokens:
        if t[1] == 'thing':
            thing = t[0].strip()
        elif t[1] == 'field':
            field += t[0]
        elif t[1] == 'picture':
            what = 'the picture and the word `Place:`'
            if field:
                what = f'the words and numbers `{field.strip()}` (in place of the name `{thing}`, which the model wrote), {what}'
            looks.append(f'| {CODE} in the line above: {what} | | | the digits after `Place:` are the model\'s answer |')
            field, thing = '', None
    return top, looks


def in_key(rows, extra):
    """the numbers the key shows in these rows: those of the last column, and two digits kept as tens and units"""
    out, pair = set(), {}
    for _, l in rows + extra:
        c = cells(l)[-1]
        out |= set(re.findall(r'-?\d+', re.sub(r'\b[a-z]+\d\b', '', c)))
        for name, place, d in re.findall(r'\b([a-z]+\d?)([tu12]) (\d)\b', c):
            pair.setdefault((name, place in 't1'), set()).add(d)
        for a in re.findall(r'Place: (\d) (\d) \d (\d) (\d) \d', c):
            out |= {a[0] + a[1], a[2] + a[3]}
    for (name, tens), ds in pair.items():
        if tens:
            out |= {a + b for a in ds for b in pair.get((name, False), ())}
    for _, l in rows:
        f = re.search(r'rows(\d\d)(\d\d) cols(\d\d)(\d\d)', l)
        out |= set(f.groups()) if f else set()
    return out | {x.lstrip('-') for x in out}                      # -24 across is `24 to the left`


def make(game, plan, tokens):
    pages, names, text = key(HERE / f'{game}-turn-key.md')
    letters = dict(re.findall(r'`([A-Za-z@])` (-?\d+)', next(l for l in text.splitlines() if l.startswith('`A` -179'))))
    value = lambda b: b if b.isdigit() or b == 'none' else letters[b]
    assert len(pages) == len(names) == len(plan['pages']) == len(tokens)
    out = [f'# {plan["title"]}', '', f'![The picture the model was given]({game}-turn-frame.png)', '']
    for p in plan['top']:
        out += [p, '']
    out += ['Places on the screen are given in steps, 80 across and 80 down. A single letter stands for a number of 10 or more or below 0; the list is at the end. The program has more rows than are shown, because the model jumps over those that a decision does not need. '
            f'A table row that begins "{CODE}" shows what the model did not write. Everything else is the model\'s.', '']
    seen, extra = [], []
    for (title, parts), rows, name, toks in zip(plan['pages'], pages, names, tokens):
        top, looks = outside(toks, name, value)
        extra.append((None, top))
        assert parts[0][0] == 1 and all(a[1] + 1 == b[0] for a, b in zip(parts, parts[1:])), 'the parts leave a gap or overlap'
        if title:
            out += [f'## {title}', '']
        used = 0
        for k, (a, b, say) in enumerate(parts):
            mine = [r for r in rows if r[0] is not None and a <= r[0] <= b] + ([r for r in rows if r[0] is None] if k == len(parts) - 1 else [])
            seen += mine
            assert mine, (game, a, b)
            wrong = set(re.findall(r'-?\d+', say)) - in_key(seen, extra)
            assert not wrong, (game, say, 'not in the key', wrong)
            out += [f'{"###" if title else "##"} {say}', '', '| What the model wrote | Its name, row of the program | The program\'s row | The same line in the program\'s names, numbers as numbers |', '|---|---|---|---|']
            out += [top] if k == 0 else []
            for _, l in mine:
                out.append(l)
                if '[picture, Place:]' in l:
                    out.append(looks[used])
                    used += 1
            out.append('')
        assert used == len(looks)
    form = text[text.index('| Kind | Form |'):]
    out += ['## The forms of a line, and the numbers', '', form[:form.index('\n\n')], '', *[l for l in text.splitlines() if l.startswith(('Numbers from 0 to 9', '`A` -179'))]]
    path = HERE / f'{game}-turn-labelled.md'
    path.write_text('\n'.join(out) + '\n')
    want = [l for p in pages for _, l in p]
    have = [l for l in path.read_text().split('## The forms of a line')[0].splitlines() if l.startswith('| `')]
    assert have == want and len(set(want)) >= len(want) - len(pages) + 1, 'rows differ from the key'      # only `end` may stand on several pages
    print(path.name, 'rows', len(have), 'as in the key, once each and in its order; parts', sum(len(p) for _, p in plan['pages']))


if __name__ == '__main__':
    t = json.loads((HERE / 'turn-tokens.json').read_text())
    make('pong', PONG, [t['pong']['decision']['page']['tokens']])
    make('freeway', FREEWAY, [t['freeway']['decision']['pages'][k]['tokens'] for k in ('hen', 'see', 'decide')])
