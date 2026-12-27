"""The text of one decision of each game and its key, for the web page. On the Mac, standard library only: python3 scripts/atari_key.py
In: results/atari/turns.json (scripts/atari_turn.py: every token and who put it there), the two programs in writeup/atari/artifacts. Out, in the same folder: freeway-turn.txt, pong-turn.txt, freeway-turn-key.md, pong-turn-key.md, and turn-tokens.json: the two decisions token by token"""
import json
from collections import Counter
from pathlib import Path
ART = Path('writeup/atari/artifacts')
T = json.loads(Path('results/atari/turns.json').read_text())
MAGS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 17, 20, 24, 29, 35, 42, 50, 60, 72, 86, 103, 124, 149, 179]      # exp261_prims.Prims(line(10, 1.2)).mags
NUM = [-x for x in MAGS[:0:-1]] + MAGS
WORD = {i: chr(65 + i) if i < 26 else chr(71 + i) for i in range(52)} | {52: '@'}
VALUE = {f' {w}': NUM[i] for i, w in WORD.items() if not 0 <= NUM[i] <= 9} | {str(k): k for k in range(10)} | {' none': 'none'}
BUTTON = dict(freeway={4: 'UP', 0: 'nothing'}, pong={1: 'UP', 2: 'nothing', 3: 'DOWN'})


def freeway_rows():
    out, page = {}, None
    for l in (ART / 'freeway-way.pal').read_text().splitlines():
        t = l.split('#')[0].split()
        if not t or t[0] in ('every', 'opens'):
            continue
        if t[0] == 'page':
            page = out[t[1]] = []
        elif t[-1] != 'end' or len(t) > 2:
            page.append(' '.join(t))
    return out


def text(tokens):
    """the page as it stands, the picture's place marked by one line in square brackets; the first token, the start mark of every text, is left out"""
    s, thing = '', None
    for w, who, *_ in tokens[1:]:
        if who == 'thing':
            thing = w
        elif who == 'picture':
            s += '\n[Python: ' + (f'the model wrote the name "{thing.strip()}" after "look"; the words and numbers there now were put in its place. ' if thing else '') + 'Here stand the picture\'s 64 tokens and "Place:"]\n'
            thing = None
        elif who != 'place':
            s += w
    return s


def lines(tokens):
    """-> for every row of the program the page ran, its tokens, the row's name first; the name of the end stands alone as the last"""
    out, now, on = [], [], None
    for w, who, row, draft in tokens:
        if who == 'opening':
            continue
        if row is not None and on is not None and row != on:       # the last word written for a row is the name of the next one
            out.append(now[:-1]); now = now[-1:]
        on = on if row is None else row
        now.append((w, who, row, draft))
    return out + [now[:-1], now[-1:]]


def own(w, names):
    """a token under the program's own names, a number as a number"""
    c = names['cells'].get(w)
    return c if c is not None else str(VALUE[w]) if w in VALUE else w.strip()


def table(page, names, rows):
    at = {l: i for i, l in enumerate(names['lines'])} | {names['end']: 'end'}
    out = ['| What the model wrote | Its name, row of the program | The program\'s row | The same line in the program\'s names, numbers as numbers |', '|---|---|---|---|']
    for l in lines(page['tokens']):
        first = l[0][0]
        if at[first] == 'end':
            out.append(f'| `{first.strip()}` | end of the page | | |')
            continue
        i = at[first]
        say, seen = [], False
        for w, who, *_ in l[1:]:
            if w == '\n' or who == 'field':
                continue
            if who == 'picture':
                say.append('[picture]'); continue
            if who == 'place':
                if w.strip() == ':':
                    say.append('Place:')
                continue
            if w in at and w not in names['cells']:
                say.append('end' if at[w] == 'end' else f'row {at[w] + 1}')
            else:
                say.append(w.strip() if who == 'digit' else own(w, names))
        raw = ''.join(' [picture, Place:] ' if who == 'picture' else '' if who in ('place', 'thing') else w for w, who, *_ in l).strip()
        out.append(f'| `{raw}` | `{first.strip()}`, {i + 1} | `{rows[i]}` | {" ".join(say)} |')
    return out


def counts(pages):
    n = Counter(who for p in pages for _, who, *_ in p['tokens'] if who != 'thing')
    n['picture'] = sum(p['length'] for p in pages) - sum(v for k, v in n.items() if k != 'picture')
    d = [(w, x) for p in pages for w, who, _, x in p['tokens'] if who == 'digit']
    return n, len(d), sum(w != x for w, x in d)


def who(pages):
    n, digits, changed = counts(pages)
    slips, lost = sum(len(p['slips']) for p in pages), sum(len(p['lost']) for p in pages)
    total = sum(p['length'] for p in pages)
    names = sum(w[1] == 'thing' for p in pages for w in p['tokens'])
    return f"""## Which tokens are the model's and which are Python's

The {'pages hold' if len(pages) > 1 else 'page holds'} {total:,} tokens. The run that wrote this text kept the origin of every one, so the two can be told apart.

| Tokens | How many | Who |
|---|---:|---|
| The top of {'each' if len(pages) > 1 else 'the'} page: the start mark (left out of the text file), the cells carried over with their values, the start word | {n['opening']:,} | Python puts them in. The values are those the model wrote in its save lines before |
| Words of the field: colour and size words, `rows`, `cols` and eight digits, after `look` | {n['field']:,} | Python puts them in, in place of the name the model wrote ({names} {'time' if names == 1 else 'times'} here) |
| The picture: 64 image tokens and the marks around them, for each look | {n['picture']:,} | Python puts them in |
| `Place:` | {n['place']:,} | Python puts it in |
| The digits of the answers | {n['digit']:,} | **the model**, held by Python to the ten digits or `none` at the first place, and to the ten digits after it. {'The limit changed nothing here: each digit was also the best word of the whole vocabulary' if not lost else f'At {lost} place(s) the best word of the whole vocabulary was another'} |
| Everything else: line names, operations, operands, values, results, cells, yes and no, line ends, `end` | {n['model']:,} | **the model** |

**The draft.** To save time Python drafts the page the program calls for, and the model gives its own word at every place. At the first place where the two differ the model's word stands and the draft goes on from it. So a drafted word stays only where the model gives the same word itself. In this decision the model's word was the drafted one at {'every one' if not slips else f'all but {slips}'} of the {n['model']:,} places of the last row. The draft of an answer is the answer of the decision before; the model wrote another digit at {changed} of the {digits} places.
"""


READ = """## How to read a line

A line of the page holds one row of the program: the row's name, then what the row does. The name of the next row is the model's to find. A jump ends without a line break, so the row it leads to stands after it on the same line of the text; the tables below give every row its own line. Names of lines and cells are random words, drawn before play and the same through the whole game. Digits stand close to the word before them, because the ten digits are tokens without a space: `green511 add51 =6 iron6` is `green 5 1 1 add 5 1 = 6 iron 6`.

| Kind | Form |
|---|---|
| sum | name, cell, its value, second cell or constant, its value, operation, the two values again, `=`, result, cell to store in, result again |
| `flip`, `size`, `quarter` | the same with one operand |
| set | name, a cell and its value (or a constant twice), cell to store in, value |
| look | name, `look`, thing; then the picture and the answer: tens and units and quarters of a step across, then the same down (80 steps cross the picture) |
| {take} | name, `take`, which digit of the answer (1 tens across, 2 units across, 3 tens down, 4 units down), its value, cell, value |
| jump | name, cell, value, `yes`, name of the row to go to if it is above 0, `no`, name of the row to go to if not, `above`, value, `=`, the answer; then comes the name of the next row |
| save | name, `save`, cell, its value, name of the cell on the next page, value |

Numbers from 0 to 9 are written as digits, all others as one letter:

"""


FREE = """
## What the decision comes to

Page `see` turns the two answers into distances from the chicken in pixels: the car ahead is {dx1} across and {dy1} down (6 to the left, 17 above), the car beside {dx2} across. Page `decide` works out how far the car ahead will have moved to the right when the chicken comes to its lane (6 pixels) and finds it then 0 pixels from the chicken's column. That is within the 9 pixels the program calls a hit, so going up is ruled out (`up` = {up}). Of the car beside, no movement was seen between the last two answers (`dr2` = {dr2}); 24 pixels away, it does not make standing still dangerous (`stay` = {stay}). Up is ruled out and standing is allowed: the slot stays 0, nothing is pressed.
"""
PONG = """
## What the decision comes to

The ball moved one step down since the last decision, so its speed is 1 row of pixels a frame (`vel` = 1). It is 35 pixels short of the paddle, taken as 20 frames, the most the program looks ahead (`lead` = 20), and would move 20 rows down (`shift` = 20). Only 12 rows are left to the bottom wall (`room` = 12), so 8 rows are turned back, twice: `shift` becomes 4. The ball is 2 rows below the paddle now (`err` = 2) and will be 6 below it (`err` = 6). That is more than 2: slot 3, DOWN.
"""


def numbers():
    z = [(f'`{w.strip()}`', v) for w, v in sorted(((w, v) for w, v in VALUE.items() if v != 'none' and not 0 <= v <= 9), key=lambda x: x[1])]
    return ', '.join(f'{w} {v}' for w, v in z) + '. `none` is no value. Results are rounded to the nearest of these 53 numbers.\n'


def names_table(names, kinds):
    return ['| Random name | Cell of the program |', '|---|---|'] + [f'| `{k.strip()}` | `{v}`{kinds.get(v, "")} |' for k, v in sorted(names['cells'].items(), key=lambda x: x[1])]


def freeway():
    F = T['freeway']
    d = next(x for x in F['decisions'] if x['decision'] == 466)
    assert all(d['same'].values()) and not any(p['slips'] for p in d['pages'].values())
    rows = freeway_rows()
    for k, n in F['names'].items():
        assert len(n['lines']) == len(rows[k]), (k, len(n['lines']), len(rows[k]))
    pages = list(d['pages'])
    (ART / 'freeway-turn.txt').write_text('\n'.join(f'[page {i + 1} of 3, "{k}"]\n' + text(d['pages'][k]['tokens']) + '\n' for i, k in enumerate(pages)))
    box = {t['kind'] + str(t.get('lane', '')): t['box'] for t in d['things']}
    mid = lambda b: ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
    step = lambda b: (mid(b)[0] / 2, mid(b)[1] / 2.625)
    val = lambda a: (a[0] * 10 + a[1] + (a[2] + .5) / 4, a[3] * 10 + a[4] + (a[5] + .5) / 4)
    out = [f"""# Key to freeway-turn.txt

One decision of Freeway, three pages (`hen`, `see`, `decide`), written by the model `exp307/step3000.pt` under the program `freeway-way.pal`.

| | |
|---|---|
| Game | start {F['start']}, one of the 12 whole games of exp315 (28 crossings) |
| Decision | number {d['decision']} counted from 0, at frame {d['frame']:,}; one decision every 4 frames. In `freeway-play.gif` it falls at {(d['frame'] - 808) / 60:.1f} s |
| Picture | `freeway-turn-frame.png`: the frame as the emulator gave it, each pixel 3 by 3; the model got it whole, stretched to 512 by 512. The two looks of page `see` and the one of page `hen` look at the same frame |
| Button | slot {d['slot']}: {BUTTON['freeway'][d['slot']]}. The chicken waits. The program gives the same button from the model's own readings |
| Names | set {json.loads(Path('results/exp315/choose.json').read_text())['best']} of 24 random sets, chosen before play |

**Where the text comes from.** The kept game log holds the answers, the page lengths and the button, not the text. The game was replayed exactly to this frame and the model wrote the decision again (`scripts/atari_turn.py`). The three answers, the three page lengths and the button are those of the game's log, and in both every word was as the program asks. The words themselves cannot be compared, since the game did not keep them.

**Chosen because** a car is close in the lane ahead and another comes in the chicken's own lane, all three looks answer, and the program waits. (Fourteen decisions around it were written again. In eight of them an answer came out up to one step otherwise than in the game, and in one a word slipped that had not slipped there; the button was the same in all fourteen. The likely cause is rounding, since the pages were computed in a batch of another size; it was not checked. This decision agrees in full.) (Checked afterwards, `scripts/atari_batch.py`: written again with as many pages side by side as in play, 27 of the 36 decisions agree with the game's log in full, where 19 did, and all 36 give the game's button. So how many pages the model works on at once moves some answers by a step; 9 decisions still differ in an answer and the rest of the cause is not known.)

## What it looked at, and where the things truly were

In steps: 80 across and 80 down the whole screen (a step is 2 pixels across, 2.6 down). True places are from the game's colours; the model never gets them.

| Page, look | Field asked for: rows, columns | Answer | Read as across, down | True middle | What stands there |
|---|---|---|---|---|---|"""]
    what = dict(hen=('chicken', 'the chicken'), ahead=('car5', 'orange car in the lane ahead, moving right'), beside=('car6', 'blue car in the chicken\'s own lane, coming from the left'))
    for k, f, a in d['reads']:
        b = box[what[k][0]]
        out.append(f"| `{'hen' if k == 'hen' else 'see'}`, `{k}` | {f[0]} to {f[1]}, {f[2]} to {f[3]} | `{''.join(map(str, a))}` | {val(a)[0]:.1f}, {val(a)[1]:.1f} | {step(b)[0]:.1f}, {step(b)[1]:.1f} | {what[k][1]} |")
    v = lambda k, c: VALUE[next(x for x in reversed([(l[0], own(l[-3][0], F['names'][k]), l[-2][0]) for l in lines(d['pages'][k]['tokens']) if len(l) > 3 and l[-1][0] == '\n']) if x[1] == c)[2]]
    said = {c: v('see', c) for c in ('dx1', 'dy1', 'dx2', 'dr2')} | {c: v('decide', c) for c in ('miss', 'up', 'stay')}
    assert said['up'] == 0 and said['stay'] == 1 and said['dx1'] == -6 and said['dy1'] == -17 and said['dx2'] == -24 and said['dr2'] == 0, said
    out.append(FREE.format(**said))
    out.append('\n' + who([d['pages'][k] for k in pages]) + '\n' + READ.replace('{take}', '`digit`') + numbers())
    for i, k in enumerate(pages):
        n, saved = F['names'][k], len(d['pages'][k]['saved'])
        out += [f'\n## Page {i + 1}, `{k}`\n', f"{len(rows[k])} rows in the program, {len(lines(d['pages'][k]['tokens'])) - 1} rows run, {d['pages'][k]['length']} tokens, {saved} cells saved.\n"] + names_table(n, dict(hen=' (the chicken)', ahead=' (the car ahead)', beside=' (the car beside)', slot=' (the button: 4 is UP)')) + ['\n'] + table(d['pages'][k], n, rows[k])
    (ART / 'freeway-turn-key.md').write_text('\n'.join(out) + '\n')
    return d


def pong():
    P = T['pong']
    d = next(x for x in P['decisions'] if x['decision'] == 848)
    assert all(d['same'].values()) and not d['page']['slips']
    rows = [l[5:] for l in (ART / 'pong-rows.txt').read_text().splitlines()]
    n = P['names']
    assert len(rows) == len(n['lines']) == P['rows']
    (ART / 'pong-turn.txt').write_text(text(d['page']['tokens']) + '\n')
    r, val = d['page']['reads'], lambda a: (a[0] * 10 + a[1] + (a[2] + .5) / 4, a[3] * 10 + a[4] + (a[5] + .5) / 4)
    look = [int(k) for k in sorted(r, key=int)]
    out = [f"""# Key to pong-turn.txt

One decision of Pong, one page, written by the model `exp307/step3000.pt` under the program `pong-save-whole.pal`, which Python lowers to the 92 rows of `pong-rows.txt`.

| | |
|---|---|
| Game | start {P['start']}, one of the 24 long games of exp316 |
| Decision | number {d['decision']} counted from 0, at frame {d['frame']:,}; one decision every 2 frames. In `pong-play.gif` it falls at {(d['frame'] - 1488) / 60:.1f} s |
| Picture | `pong-turn-frame.png`: the frame as the emulator gave it, each pixel 3 by 3; the model got it whole, stretched to 512 by 512. Both looks look at this frame |
| Button | slot {d['slot']}: {BUTTON['pong'][d['slot']]}. The program gives the same button from the model's own readings, and also from the true places |
| Names | set {json.loads(Path('results/exp309/choose.json').read_text())['best']} of 24 random sets, chosen before play |

**Where the text comes from.** The kept game log holds the answers, the page's length and the button, not the text. The game was replayed exactly to this frame and the model wrote the decision again (`scripts/atari_turn.py`). Both answers, the page's length and the button are those of the game's log, and in both every word was as the program asks. The words themselves cannot be compared, since the game did not keep them.

**Chosen because** the ball is in play, moving down and to the right, close to the bottom wall, so the rows for the bounce have something to do. (Twenty-two decisions around it were written again. In eight of them an answer came out up to one step otherwise than in the game, and in two of these the button changed. The likely cause is rounding, since the pages were computed in a batch of another size; it was not checked. This decision agrees in full.) (Checked afterwards, `scripts/atari_batch.py`: written again with as many pages side by side as in play, 27 of the 36 decisions agree with the game's log in full, where 19 did, and all 36 give the game's button. So how many pages the model works on at once moves some answers by a step; 9 decisions still differ in an answer and the rest of the cause is not known.)

## What it looked at, and where the things truly were

In steps: 80 across and 80 down the whole screen (a step is 2 pixels across, 2.6 down). True places are from the game's colours; the model never gets them.

| Look | Asked | Answer | Read as across, down | True middle |
|---|---|---|---|---|"""]
    for k, (name, ask, t) in zip(look, (('`pad`', '`green tall`, rows 0 to 79, columns 69 to 73', 'pad'), ('`ball`', 'by its name only, no field; the words `white tiny` go to the encoder', 'ball'))):
        a, xy = r[str(k)], d['places'][t]
        out.append(f"| {name} | {ask} | `{''.join(map(str, a))}` | {val(a)[0]:.1f}, {val(a)[1]:.1f} | {xy[0] / 2:.1f}, {xy[1] / 2.625:.1f} |")
    w = [(own(l[-3][0], n), VALUE[l[-2][0]], l[0][2]) for l in lines(d['page']['tokens']) if len(l) > 3 and l[-1][0] == '\n']
    assert [x for c, x, _ in w if c == 'err'] == [0, 1, 2, 6, 6] and [x for c, x, _ in w if c == 'shift'] == [20, 20, 20, 12, 4] and [x for c, x, _ in w if c == 'room'][-1] == 12, w
    out.append(PONG)
    out.append('\n' + who([d['page']]) + '\n' + READ.replace('{take}', '`take`') + numbers())
    out += ['\n## The page\n', f"{len(rows)} rows in the program, {len(lines(d['page']['tokens'])) - 1} rows run, {d['page']['length']} tokens, {len(d['page']['saved'])} cells saved.\n"] + names_table(n, dict(pad=' (the paddle)', ball=' (the ball)', slot=' (the button: 1 UP, 2 nothing, 3 DOWN)')) + ['\n'] + table(d['page'], n, rows)
    (ART / 'pong-turn-key.md').write_text('\n'.join(out) + '\n')
    return d


keep = {g: dict({k: v for k, v in T[g].items() if k != 'decisions'}, decision=f()) for g, f in (('freeway', freeway), ('pong', pong))}
(ART / 'turn-tokens.json').write_text(json.dumps(keep, separators=(',', ':')) + '\n')
for f in ('freeway-turn.txt', 'pong-turn.txt', 'freeway-turn-key.md', 'pong-turn-key.md'):
    print(f, len((ART / f).read_text().splitlines()), 'lines')
