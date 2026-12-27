"""Practice and test cases for the look lines of the visual language (notes/visual-language-v1.md, sections 2, 3 and 7).
Made-up scenes only, wide on purpose. One call, one case, fixed by its seed:

    c = case(seed, **knobs)      knobs and their defaults: KNOBS. Subsets for the tests of section 7: case(seed, **TESTS[4]).
                                 The picture's size is drawn from exp275's four (knob `sizes`), or given: case(seed, H=210, W=160).
    c['before'], c['now']   the two whole frames, uint8 [H, W, 3]. Show them to an encoder with two_frames(before, now, way).
    c['line']               the question as text, e.g. `look white tiny below 2 / green tall`; c['q'] the same in parts (read(line) == q, write(q) == line)
    c['answer']             what the model should write: four numbers of the book (gap across, gap down, speed across, speed down), two for a
                            `size` line (width, height), or 'none'
    c['truth']              the same in exact pixels of the frame (gap, speed, size; book = each as the book's nearest number), which thing is the
                            target and which the reference, missing (None, 'target', 'reference', 'both'), jump and drift, margin = how far the target
                            is inside each asked line, twin_margin = how far the nearest twin is outside it, tie = by how much a which-word was won
    c['twins']              every other thing with the target's words: which asked words it fails, by how much, the answer if it were taken
                            instead, and `taken` = the asked words whose being ignored would make it the answer. Also the reference's twins.
    c['flags']              the rows of "Practice against real use"; c['things'] every thing drawn, with its box, words and movement.

Controls: case(seed, change=...) is the same case, pixel for pixel but for the one change, with the truth read off again:
    'no target', 'no reference'        that thing is gone from both frames (what it covered shows again). A rival or twin may then be the answer.
    'nudge target', 'nudge reference'  that thing stands 1 to 3 pixels elsewhere (each way, in both frames, so its speed is unchanged)
    'swap'                             the pictures as they were; the line asks for the reference from the target (where-words and motion dropped)
c['info']['change'] says what was done, or is None when it cannot be (no such thing; a nudge or swap that would change which thing is meant).
The promises about twins and ties below are made for the case itself, not for its changed forms.

The words for what a thing looks like are exp275_find's 23, by its rule from pixels to words (kinds, tint: copied here, compared with it in check()).
A thing cut by the picture's edge has the place, size and form of the part in view, and keeps its shape word, as there.

DEFINITIONS (lead session, 24 December 2026). Unit: one pixel; positive is right, and down. "Middle" is the middle of a thing's box in view.
- gap: from the middle of the reference to the middle of the target. No `/`: from the middle of the picture. `/ edge top` (bottom, left,
  right): from the middle point of that edge. The target is never the reference thing itself, even if its words fit (flag ref_fits).
- speed: the target's own movement since the frame before, whole pixels. After a jump (a wrap) it is the raw change of place, large and against
  its drift; truth['jump'] says so and truth['drift'] is the movement without the wrap. size: width and height of the part in view.
- the book: 0 to 10, 12, 14, 17, 20, 24, 29, 35, 42, 50, 60, 72, 86, 103, 124, 149, 179, both signs. A tie goes to the number nearer zero, as the
  book itself rounds (exp261 Prims.g): 11 -> 10, a gap of half a pixel -> 0. Beyond 179 it is 179.
- `above n`, `below n`, `left n`, `right n`, n in tenths of the picture: `below 2` keeps what is below two tenths of the height, `below 2 above 9`
  is a band. A thing is inside if its middle is. Made with n from 1 to 9 only (0 and 10 keep all or nothing, so no twin could exist).
- `above ref`, `below ref`, `left ref`, `right ref`: the middle is beyond the reference's edge on that side.
- `level ref`: its rows overlap the reference's rows. `inline ref`: its columns overlap the reference's columns. Touching is not overlapping.
- `near ref`: the gap between the two boxes is less than 1.5 times the reference's size along that axis (provisional). The axis is that of the
  word it stands with: down for above, below and inline; across for left, right and level; alone, both. Overlapping counts as a gap of 0.
- These seven need a thing as the reference; with an edge or no reference only the numbered ones are made.
- which one, if several fit: the nearest to the reference (between middles) unless a word says otherwise: lowest, highest, leftmost, rightmost
  (by middles), largest (by the area of the box in view). A which-word may also follow the reference's words (`/ white wide highest`, as in the
  paper programs). No case is made where the winner leads by less than TIE = 3 pixels (largest: of the square root of the area).
- `moving`, `still`: it moved, or not, since the frame before.
- none: nothing passes the target's words and conditions ('target'), nothing has the reference's words ('reference'), or both.
- No case has a thing's middle within 1 pixel of a line asked of it. Every thing in the picture now was in the picture the frame before (at
  least 2 pixels each way), so movement can always be seen; a `gone` thing may still show in the frame before (a ghost).
- twins: for every asked where-word, `moving`/`still` and which-word the scene holds another thing with the target's words that fails it and
  whose answer differs from the target's. In 'none' cases with such words, about 7 in 10 hold twins on the wrong side of every line.

FIELD OF VIEW BY NUMBER (exp299, 24 December 2026): `look <words> rows <top> <bottom> cols <left> <right>`, numbers in eightieths, the reader's own two digits. These cases
come from field(seed, **knobs), knobs FIELD, defined beside it further down; they replace the numbered words in tenths above, which stay only so that old cases can be made again.

Run  python -m wsp.looks sheet.png  to check itself, print the coverage and draw examples (before, now, dim, channel)."""
import colorsys, sys
import numpy as np
from wsp.scenes import SHAPES, mask, background

HUE = dict(red=0, orange=.075, yellow=.155, green=.34, cyan=.5, blue=.62, purple=.77, pink=.9)
C, Z, G = [*HUE, 'white', 'grey'], ['tiny', 'small', 'medium', 'large'], ['tall', 'wide', 'even']
PARTS = C + SHAPES + Z + G                                       # exp275's 23, in its order
WHERE, RELS, WHICH, MOTION, EDGES = ['above', 'below', 'left', 'right'], ['level', 'inline', 'near'], ['lowest', 'highest', 'leftmost', 'rightmost', 'largest'], ['moving', 'still'], ['top', 'bottom', 'left', 'right']
CHANGES = ['no target', 'no reference', 'nudge target', 'nudge reference', 'swap']
BOOK = list(range(11))
while BOOK[-1] < 160:
    BOOK.append(max(BOOK[-1] + 1, round(BOOK[-1] * 1.2)))
LOOK, TIE = ('colour', 'shape', 'h', 'w', '_m', '_c'), 3
DIGITS = '111101101101111 010110010010111 111001111100111 111001111001111 101101111001001 111100111001111 111100111101111 111001001001001 111101111101111 111101111001111'.split()
KNOBS = dict(sizes=((160, 160), (176, 160), (192, 152), (210, 160)),    # picture heights and widths, as exp275 practised
             none=.15, none_ref=.4,                              # share of cases answered 'none'; of those with a thing as reference, the share where it is the reference that is missing
             ref=(.7, .15, .15),                                 # the reference is a thing, the middle of the picture (no `/`), an edge
             where_num=.25, where_ref=.3, motion=.2,             # share with numbered field-of-view words; with words beside the reference; with `moving` or `still`
             which=.2, ref_which=.12, nearest=.1,                # share with a which-word; with one on the reference; with several fitting and no word (the nearest counts)
             bare=.15, size=.1,                                  # share of cases with where-words whose target has no other words; share of `size` lines
             small=.55,                                          # gaps: share drawn within 10 pixels each way, the rest even on a log scale up to the picture's size
             still=.25, speed=16, slow=.7, jump=.05,             # things not moving; top speed in pixels a frame; share of moving axes at 1 to 4; things that wrap
             cut=.15, overlap=.25, clutter=.6, scroll=.1, noise=6., count=(1, 9), side=(2, 40), long=.08, shapes=tuple(SHAPES))
TESTS = {1: dict(ref=(1, 0, 0), where_num=0, where_ref=0, motion=0, which=0, ref_which=0, nearest=0, bare=0, size=0),      # the gap: target and reference, no new words
         4: dict(ref=(.85, .1, .05), where_num=0, where_ref=.6, motion=.3, which=.35, ref_which=.2, nearest=.15, size=0),   # beside the reference, which one, moving
         5: dict(where_num=.7, where_ref=0, motion=0, which=0, ref_which=0, nearest=0, size=.4)}                             # field of view by number, and size
TESTS[3] = TESTS[1]                                              # speed: the same cases; every answer already carries the two speeds

_hues = sorted(HUE.items(), key=lambda x: x[1])
SPAN = {c: (.45 * ((h - _hues[i - 1][1]) % 1), .45 * ((_hues[(i + 1) % len(_hues)][1] - h) % 1)) for i, (c, h) in enumerate(_hues)}      # exp299, wide colours: how far a hue may lie below and above its word
mid = lambda b: ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
area = lambda b: (b[2] - b[0]) * (b[3] - b[1])
lap = lambda a, b: max(min(a[2], b[2]) - max(a[0], b[0]), 0) * max(min(a[3], b[3]) - max(a[1], b[1]), 0)
view = lambda x, y, t, H, W: (max(x, 0), max(y, 0), min(x + t['w'], W), min(y + t['h'], H))
name = lambda c: c[0] if c[1] is None else f'{c[0]} {c[1]}'
asked = lambda q: q['where'] + ([(q['motion'], None)] if q['motion'] else [])


def tint(r, c, wide=False):
    if wide and c in HUE:                                        # exp299: each hue up to .45 of the way to the next colour word, paler and darker than exp275's
        return np.array(colorsys.hsv_to_rgb((HUE[c] + r.uniform(-SPAN[c][0], SPAN[c][1])) % 1, r.uniform(.35, 1), r.uniform(.4, 1))) * 255
    if c == 'white':
        return np.full(3, r.uniform(215, 255)) + r.uniform(-8, 8, 3)
    if c == 'grey':
        return np.full(3, r.uniform(80, 180)) + r.uniform(-8, 8, 3)
    return np.array(colorsys.hsv_to_rgb((HUE[c] + r.uniform(-.025, .025)) % 1, r.uniform(.45, 1), r.uniform(.6, 1))) * 255


def kinds(colour, shape, w, h):
    z = (w * h) ** .5
    return [colour, shape, Z[int(z >= 5) + int(z >= 11) + int(z >= 20)], 'tall' if h > 1.5 * w else 'wide' if w > 1.5 * h else 'even']


def book(x):
    m = min(BOOK, key=lambda m: (abs(m - abs(x)), m))
    return int(m if x >= 0 else -m)


def two_frames(before, now, way, strength=.3, rule='mix', channel=2):
    """The two frames as an encoder of one RGB picture can take them. Fixed rules, blind to what is in the picture.
    dim:     one picture, the older frame dimmed under the newer one. rule 'mix': (1 - strength) * now + strength * before, so what did not move
             is unchanged, what moved keeps (1 - strength) of its colour and leaves a faint copy where it was. rule 'max': max(now, strength * before),
             the newer frame exact and the copy in the thing's own hue, but a copy darker than its ground cannot be seen.
    channel: one picture. Red and green of the newer frame are kept as they are; its blue is dropped (or the channel given), and that channel holds the
             grey level of the older frame, 0.299 R + 0.587 G + 0.114 B. So colours that differ mostly in blue (yellow and white, red and pink, green and
             cyan) come out close together where nothing moved, and the same where something did. A thing that moved shows as a pair of tinted copies.
    both:    the two frames apart (before, now), for two passes of the encoder."""
    if way == 'both':
        return before, now
    if way == 'dim':
        return np.round(np.maximum(now, strength * before) if rule == 'max' else (1 - strength) * now + strength * before).astype(np.uint8)
    out = now.copy()
    out[..., channel] = np.round(before @ np.array([.299, .587, .114]))
    return out


def write(q):
    t = [q['kind'], *q['target'], *([q['motion']] if q['motion'] else []), *map(name, q['where']), *([q['which']] if q['which'] else [])]
    r = ['/', 'edge', q['edge']] if q['edge'] else [] if q['ref'] is None else ['/', *q['ref'], *([q['ref_which']] if q['ref_which'] else [])]
    return ' '.join(t + r)


def read(line):
    """A line's words -> the question in parts."""
    a, _, b = line.partition(' / ')
    t, u = a.split(), b.split()
    q, i = dict(kind=t[0], target=[], where=[], which=None, motion=None, ref=None, ref_which=None, edge=None), 1
    while i < len(t):
        if t[i] in WHERE + RELS:
            q['where'].append((t[i], 'ref' if t[i + 1] == 'ref' else int(t[i + 1])))
            i += 1
        elif t[i] in WHICH + MOTION:
            q['which' if t[i] in WHICH else 'motion'] = t[i]
        else:
            q['target'].append(t[i])
        i += 1
    if u[:1] == ['edge']:
        q['edge'] = u[1]
    elif u:
        q['ref'], q['ref_which'] = [w for w in u if w not in WHICH], next((w for w in u if w in WHICH), None)
    return q


def side(c, t, ref, q, H, W):
    """How far thing t is inside one asked condition c = (word, n or 'ref' or None), in pixels. It passes if this is above 0. ref = the reference's box."""
    word, n = c
    x0, y0, x1, y1 = t['b']
    mx, my = mid(t['b'])
    if word in MOTION:
        m = max(abs(t['dx']), abs(t['dy']))
        return m if word == 'moving' else 1 - m
    if n != 'ref':
        return dict(above=n * H / 10 - my, below=my - n * H / 10, left=n * W / 10 - mx, right=mx - n * W / 10)[word]
    a0, b0, a1, b1 = ref
    if word in WHERE:
        return dict(above=b0 - my, below=my - b1, left=a0 - mx, right=mx - a1)[word]
    rows, cols = min(y1, b1) - max(y0, b0), min(x1, a1) - max(x0, a0)     # shared rows and columns; below zero, minus the gap between the boxes
    if word != 'near':
        return rows if word == 'level' else cols
    mates = {w for w, n in q['where'] if n == 'ref'} - {'near'}
    down, across = 1.5 * (b1 - b0) + min(rows, 0), 1.5 * (a1 - a0) + min(cols, 0)
    return min([down] * (not mates or bool(mates & {'above', 'below', 'inline'})) + [across] * (not mates or bool(mates & {'left', 'right', 'level'})))


def best(c, which, at):
    """The one a which-word picks (no word: the nearest to the point `at`), and by how much it wins over the next."""
    key = dict(lowest=lambda m, t: m[1], highest=lambda m, t: -m[1], leftmost=lambda m, t: -m[0], rightmost=lambda m, t: m[0],
               largest=lambda m, t: area(t['b']) ** .5).get(which, lambda m, t: -float(np.hypot(m[0] - at[0], m[1] - at[1])))
    s = sorted(((key(mid(t['b']), t), -i) for i, t in enumerate(c)), reverse=True)
    return c[-s[0][1]], (float(s[0][0] - s[1][0]) if len(s) > 1 else None)


def answer(things, q, H, W, ref=None, skip=None):
    """Carry out a question on things (each with b = its box in view, words, dx, dy): the truth by the definitions above.
    ref: take this thing as the reference. skip: leave out one asked condition, or 'which'. Both are for asking what a twin would give.
    -> ref, box (the reference's box, or the point), kin (all with the reference's words), look (all others with the target's words),
       fit (those that also pass every condition), target, missing, tie, ref_tie.
    A reference description that fits several things without a which-word takes the one nearest the middle of the picture; no case is made so."""
    live = [t for t in things if not t.get('gone')]
    out = dict(ref=None, box=None, kin=[], look=[], fit=[], target=None, missing=None, tie=None, ref_tie=None)
    if q['ref'] is None:
        px, py = dict(top=(W / 2, 0), bottom=(W / 2, H), left=(0, H / 2), right=(W, H / 2)).get(q['edge'], (W / 2, H / 2))
        out['box'] = (px, py, px, py)
    else:
        out['kin'] = [t for t in live if set(q['ref']) <= set(t['words'])]
        if out['kin']:
            out['ref'], out['ref_tie'] = (ref, None) if ref is not None else best(out['kin'], q['ref_which'], (W / 2, H / 2))
            out['box'] = out['ref']['b']
    conds = [c for c in asked(q) if c != skip]
    out['look'] = [t for t in live if t is not out['ref'] and set(q['target']) <= set(t['words'])]
    if out['box'] is None:
        free = [c for c in conds if c[1] != 'ref']
        out['missing'] = 'reference' if any(all(side(c, t, None, q, H, W) > 0 for c in free) for t in out['look']) else 'both'
        return out
    out['fit'] = [t for t in out['look'] if all(side(c, t, out['box'], q, H, W) > 0 for c in conds)]
    if out['fit']:
        out['target'], out['tie'] = best(out['fit'], None if skip == 'which' else q['which'], mid(out['box']))
    else:
        out['missing'] = 'target'
    return out


def measure(t, box, kind='look'):
    """The numbers for thing t as the target: exact, as the book's nearest numbers, and the answer a line of this kind gives."""
    x0, y0, x1, y1 = t['b']
    v = dict(gap=((x0 + x1 - box[0] - box[2]) / 2, (y0 + y1 - box[1] - box[3]) / 2), speed=(t['dx'], t['dy']), size=(x1 - x0, y1 - y0))
    bk = {n: tuple(book(z) for z in z2) for n, z2 in v.items()}
    return dict(v, book=bk, answer=list(bk['size'] if kind == 'size' else bk['gap'] + bk['speed']))


def make(r, words=(), side=(2, 40), shapes=SHAPES, long=0., far=160, wide=False):
    """A look that fits the given words by exp275's rule; what they leave open is drawn as exp275 draws it (sides even on a log scale).
    long: the share of bars, one side up to `far` and the other thin (walls, lanes, gauges), which exp275 did not have."""
    words = set(words)
    for _ in range(3000):
        h, w = (int(round(np.exp(r.uniform(np.log(side[0]), np.log(side[1]))))) for _ in 'hw')
        if r.random() < long:
            h, w = (int(r.integers(2, 13)), int(round(np.exp(r.uniform(np.log(40), np.log(far))))))[::int(r.choice([-1, 1]))]
        c = next((x for x in C if x in words), None) or str(r.choice(C))
        s = next((x for x in SHAPES if x in words), None) or (str(r.choice(shapes)) if min(h, w) >= 5 else 'block')
        if (s == 'block' or min(h, w) >= 5) and words <= set(kinds(c, s, w, h)):
            return dict(colour=c, shape=s, h=h, w=w, _m=mask(r, s, h, w), _c=tint(r, c, wide))
    raise LookupError(words)


def furniture(r, H, W, wide=False):
    """What a game draws that nobody asks about, as (kind, look, x, y): a score (a row of digit-like sprites near the top or bottom),
    a gauge (a bar by an edge) or a band right across. They are things like any other, with words; only never chosen as target or reference."""
    kind, c = str(r.choice(['score', 'gauge', 'band'])), str(r.choice(C))
    rgb = tint(r, c, wide)
    look = lambda s, h, w, m=None: dict(colour=c, shape=s, h=h, w=w, _m=np.ones((h, w), bool) if m is None else m, _c=rgb)
    if kind == 'score':
        h = int(r.integers(5, 21))
        w, n = max(3, int(h * r.uniform(.4, .8))), int(r.integers(1, 7))
        pitch, y = w + int(r.integers(1, 7)), int(r.integers(1, 25))
        x, yy, xx = int(r.integers(0, max(1, W - n * pitch))), np.arange(h)[:, None] * 5 // h, np.arange(w)[None] * 3 // w
        glyph = lambda: (np.array(list(DIGITS[int(r.integers(10))])) == '1').reshape(5, 3)[yy, xx]
        return [(kind, look('sprite' if min(h, w) >= 5 else 'block', h, w, glyph()), x + i * pitch, H - h - y if y % 3 == 0 else y) for i in range(n)]
    a, b, off, e = int(r.integers(2, 11)), int(r.integers(12, 91)), int(r.integers(1, 15)), r.random(2)
    if kind == 'gauge':
        return [(kind, look('block', a, b), int(r.integers(0, W - b + 1)), off if e[1] < .5 else H - a - off)] if e[0] < .7 else [(kind, look('block', b, a), off if e[1] < .5 else W - a - off, int(r.integers(0, H - b + 1)))]
    return [(kind, look('block', a, W), 0, int(r.integers(0, H - a + 1)))] if e[0] < .75 else [(kind, look('block', H, a), int(r.integers(0, W - a + 1)), 0)]


def step(r, still, speed, slow):
    """Movement since the frame before, whole pixels: often none, often along one axis only, mostly 1 to 4."""
    if speed < 1 or r.random() < still:
        return 0, 0
    v = lambda: int(r.choice([-1, 1])) * int(r.integers(1, min(speed, 4) + 1) if speed <= 4 or r.random() < slow else r.integers(5, speed + 1))
    a = r.random()
    return (v() if a < .25 or a >= .5 else 0), (v() if a >= .25 else 0)


def gap(r, small, far):
    """One gap for placing a target: a share inside the book's exact range (10 pixels each way), the rest even on a log scale up to `far`."""
    if far <= 10 or r.random() < small:
        return float(r.integers(-10, 11))
    return float(r.choice([-1, 1]) * np.exp(r.uniform(np.log(10), np.log(far))))


def some(r, have, bad):
    """Which of a thing's four words the line says: each with chance .55, at least one (exp275). `bad` refuses words that would also fit what they must not."""
    for _ in range(8):
        w = [p for p in have if r.random() < .55] or [have[int(r.integers(len(have)))]]
        if not bad(w):
            return w
    if bad(have):
        raise LookupError
    return list(have)


def draw(img, own, t, x, y):
    """Paint a thing with its top left corner at x, y. Returns how many of its pixels are in the picture."""
    x0, y0, x1, y1 = view(x, y, t, *own.shape)
    if x0 >= x1 or y0 >= y1:
        return 0
    m = t['_m'][y0 - y:y1 - y, x0 - x:x1 - x]
    img[y0:y1, x0:x1][m] = t['_c']
    own[y0:y1, x0:x1][m] = t['id']
    return int(m.sum())


def attempt(r, H, W, k):
    """One try at a scene and its question. The scene is steered towards what the question needs; finish() then reads the truth off it
    and gives the try up (LookupError) if the scene does not hold what was promised."""
    u, things = r.random, []
    back, ground = background(r, H, W)
    pan = r.integers(-3, 4, 2) if u() < k['scroll'] else np.zeros(2, int)
    old, now, own, used = np.roll(back, tuple(pan), (0, 1)), back.copy(), np.full((H, W), -1), np.zeros((H, W), bool)
    gone = None if u() >= k['none'] else 'reference' if u() < k['none_ref'] else 'target'
    kind = 'size' if u() < k['size'] else 'look'
    rk = 'middle' if kind == 'size' else ['thing', 'middle', 'edge'][int(r.choice(3, p=np.array(k['ref'], float) / sum(k['ref'])))]
    gone = 'target' if gone and rk != 'thing' else gone
    q = dict(kind=kind, target=[], where=[], which=None, motion=None, ref=None, ref_which=None, edge=EDGES[int(r.integers(4))] if rk == 'edge' else None)
    fits = lambda words, t: set(words) <= set(t['words'])
    new = lambda words=(): make(r, words, k['side'], k['shapes'], k['long'], min(H, W))
    same = lambda t: {f: t[f] for f in LOOK}
    pad = lambda img, b, n: img[max(b[1] - n, 0):b[3] + n, max(b[0] - n, 0):b[2] + n]

    def put(look, at=None, move=None, need=None, gone=False, ghost=None, fixed=None, kin=False, clutter=None, tries=30):
        """Find a place and a movement for a thing with this look and draw it; None if nothing passes."""
        h, w = look['h'], look['w']
        cutting, jumping = not fixed and u() < k['cut'], not fixed and move != 'still' and u() < k['jump']      # drawn once, not at every try, or the kinds of place that never fail would be too many
        for _ in range(1 if fixed else tries):
            dx, dy = (0, 0) if fixed or move == 'still' else step(r, 0. if move == 'moving' or jumping else k['still'], k['speed'], k['slow'])
            x, y = fixed or (int(r.integers(0, W - w + 1)), int(r.integers(0, H - h + 1)))
            jump = jumping and bool(dx or dy)
            if fixed or jump:
                pass
            elif cutting:                                        # cut by an edge: 30 to 90% of that side stays in view, at least 2 pixels (exp275's `cut`)
                e, keep = int(r.integers(4)), r.uniform(.3, .9)
                vy, vx = max(2, int(h * keep)), max(2, int(w * keep))
                x, y = [(x, vy - h), (x, H - vy), (vx - w, y), (W - vx, y)][e]
            elif at:                                             # by its gap from a point: the reference's middle
                x, y = int(round(at[0] + gap(r, k['small'], at[2]) - w / 2)), int(round(at[1] + gap(r, k['small'], at[3]) - h / 2))
                if not (0 <= x <= W - w and 0 <= y <= H - h):
                    continue
            bx, by = x - dx, y - dy
            if jump:                                             # a wrap: it comes in at one side now and was leaving at the other side a frame ago
                L, s, v = (W, w, dx) if dx else (H, h, dy)
                p, pb = int(r.integers(max(2, -(-s * 3 // 10)) - s, 2 * abs(v) + 1)), int(r.integers(L - s - 2 * abs(v), L - 1))
                p, pb = (p, pb) if v > 0 else (L - s - p, L - s - pb)
                x, bx, y, by = (p, pb, y, by) if dx else (x, bx, p, pb)
            b, bb = view(x, y, look, H, W), view(bx, by, look, H, W)
            if min(b[2] - b[0], b[3] - b[1], bb[2] - bb[0], bb[3] - bb[1]) < 2:
                continue
            m = look['_m'][b[1] - y:b[3] - y, b[0] - x:b[2] - x]
            if m.any(0).sum() < 2 or m.any(1).sum() < 2:
                continue
            if abs(pad(old, bb, 2) - look['_c']).max(-1).min() < 40 or not gone and abs(pad(now, b, 2) - look['_c']).max(-1).min() < 40:
                continue                                         # must stand out from what is around it (exp275)
            if not gone and pad(used, b, 1).any() and (u() >= k['overlap'] or any(lap(b, o['b']) > .4 * min(area(b), area(o['b'])) for o in things if not o['gone'])):
                continue                                         # apart from the others, or with leave, over at most 0.4 of the smaller box
            t = dict(look, id=len(things), x=x, y=y, bx=bx, by=by, dx=x - bx, dy=y - by, drift=(dx, dy), jump=jump, b=b, words=kinds(look['colour'], look['shape'], b[2] - b[0], b[3] - b[1]),
                     cut=area(b) < w * h, gone=gone, ghost=bool(gone and (u() < .35 if ghost is None else ghost)), clutter=clutter)
            if (kin or q['ref'] is None or not fits(q['ref'], t)) and (need is None or need(t)):      # nobody outside the reference's family may have its words
                things.append(t)
                if not gone:
                    draw(now, own, t, x, y)
                    used[b[1]:b[3], b[0]:b[2]] = True
                return t

    def must(t):
        if t is None:
            raise LookupError
        return t

    if u() < k['clutter']:                                       # first, so that everything else finds its place around it
        for _ in range(int(r.integers(1, 4))):
            for what, look, x, y in furniture(r, H, W):
                put(look, fixed=(x, y), clutter=what)
    # the reference: a thing (with twins of its own if it carries a which-word), or a point
    at, ref = dict(top=(W / 2, 0), bottom=(W / 2, H), left=(0, H / 2), right=(W, H / 2)).get(q['edge'], (W / 2, H / 2)), None
    if rk == 'thing':
        ref = must(put(new(), gone=gone == 'reference', kin=True))
        q['ref'] = some(r, ref['words'], lambda ws: any(fits(ws, t) for t in things if t is not ref))
        if u() < k['ref_which']:
            q['ref_which'] = (WHICH + ['largest'])[int(r.integers(6))]
            if gone != 'reference':
                kin = [ref] + [must(put(same(ref) if q['ref_which'] != 'largest' and u() < .5 else new(q['ref']), kin=True, need=lambda t: fits(q['ref'], t))) for _ in range(int(r.integers(1, 3)))]
                ref = best(kin, q['ref_which'], None)[0]
        at = mid(ref['b'])
    rb = ref['b'] if ref else (*at, *at)
    S = lambda c, t: side(c, t, rb, q, H, W)
    # the target, where the gap puts it; then the words that are true of it
    if u() < k['motion']:
        q['motion'] = 'moving' if u() < .6 else 'still'
    rel = rk == 'thing' and u() < k['where_ref']
    hug, num = rel and u() < .4, u() < k['where_num']            # hug: `near ref` is wanted, so the target is placed close by
    close = lambda t, mate: side(('near', 'ref'), t, rb, dict(where=[(mate, 'ref')]), H, W) >= 1      # near along one axis: down for 'above', across for 'left'
    tl = new()
    tg = must(put(tl, at=(*at, 2 * (rb[2] - rb[0]) + tl['w'] / 2 + 1, 2 * (rb[3] - rb[1]) + tl['h'] / 2 + 1) if hug else (*at, W, H), move=q['motion'], gone=bool(gone) and (gone == 'target' or u() < .25),
                  need=(lambda t: close(t, 'above') or close(t, 'left')) if hug else None, tries=60))
    if num:
        for w in [WHERE[i] for i in r.permutation(4)[:1 + (not rel and u() < .4)]]:
            m, unit, low = mid(tg['b'])[w in WHERE[:2]], (H if w in WHERE[:2] else W) / 10, w in ('above', 'left')
            ns = [n for n in range(1, 10) if (n * unit - m if low else m - n * unit) >= 1]
            if ns:                                               # often the line nearest the target
                q['where'].append((w, (ns[0] if low else ns[-1]) if u() < .4 else ns[int(r.integers(len(ns)))]))
    if rel:
        V, A = ([w for w, least in grp if S((w, 'ref'), tg) >= least] for grp in ((('above', 1), ('below', 1), ('level', .5)), (('left', 1), ('right', 1), ('inline', .5))))
        if hug:                                                  # only words along whose axis it is near
            V, A = [w for w in V if close(tg, 'left' if w == 'level' else 'above')], [w for w in A if close(tg, 'above' if w == 'inline' else 'left')]
        V, A, a = V + [w for w in V if w == 'level'] * 2, A + [w for w in A if w == 'inline'] * 2, u()      # level and inline are rarer to be true, so chosen more often when they are
        pick = ([V[int(r.integers(len(V)))]] if V and a < .7 else []) + ([A[int(r.integers(len(A)))]] if A and a >= .4 else [])
        if set(pick) == {'level', 'inline'}:
            pick.pop(int(r.integers(2)))
        q['where'] += [(w, 'ref') for w in pick + ['near'] * bool(hug or not pick)]
        if q['where'][-1][0] == 'near' and S(('near', 'ref'), tg) < 1:
            q['where'].pop()
    conds = asked(q)
    ok = lambda t, skip=None: all(S(c, t) > 0 for c in conds if c != skip)
    edgy = lambda t: any(abs(S(c, t)) < 1 for c in q['where'] if c[0] not in ('level', 'inline'))
    bad = lambda ws: any(fits(ws, t) and (ok(t) or edgy(t)) for t in things if t is not tg and t is not ref and not t['gone'])
    q['target'] = [] if conds and u() < k['bare'] and not bad([]) else some(r, tg['words'], bad)
    # rivals that pass everything (a which-word or the nearest decides), and for each asked condition a twin that fails it
    if u() < k['which']:
        q['which'] = (WHICH + ['largest'])[int(r.integers(6))]
    twin = lambda: same(tg) if kind == 'look' and q['which'] != 'largest' and not tg['cut'] and u() < .6 else new(q['target'])
    need = lambda t: fits(q['target'], t) and not edgy(t)
    about = lambda: (*at, W, H) if u() < .5 else None
    rival = not tg['gone'] and (q['which'] is not None or u() < k['nearest'])
    for _ in range(int(r.integers(1, 3)) if rival else 0):
        must(put(twin(), at=about(), move=q['motion'], need=lambda t: need(t) and ok(t)))
    tw = bool(conds) and (not tg['gone'] or u() < .7)
    for c in conds if tw else []:
        mv = dict(moving='still', still='moving').get(c[0], q['motion'])
        if (u() >= .75 or put(twin(), at=about(), move=mv, need=lambda t: need(t) and S(c, t) <= 0 and ok(t, c)) is None) and put(twin(), move=mv if c[1] is None else None, need=lambda t: need(t) and S(c, t) <= 0, tries=60) is None:
            raise LookupError
    # the others: any look, 4 in 10 one word away from the target's or the reference's; one may have the target's words only if it fails a condition
    for _ in range(int(r.integers(k['count'][0], k['count'][1] + 1)) - sum(not t['gone'] and not t['clutter'] for t in things)):
        base = q['target'] if u() < .5 else (q['ref'] or [])
        drop = base[int(r.integers(len(base)))] if base and u() < .4 else None
        put(new([w for w in base if w != drop]) if drop else new(), need=lambda t: not fits(q['target'], t) or bool(conds) and not ok(t) and not edgy(t), tries=8)
    if u() < .08:
        put(new(), gone=True, ghost=True)
    return dict(things=things, q=q, back=back, pan=pan, ground=ground, noise=r.normal(0, r.uniform(0, k['noise']), (2, H, W, 3)), gone=gone, rival=rival, tw=tw)


def finish(st, H, W, strict=True):
    """Draw the two frames from the things, read the truth off them with answer(), and build the case.
    strict: give up (LookupError) unless the scene holds what the plan promised: the right thing missing, one reference, one target or a clear
    winner, nothing on a line, everything seen, a twin with another answer for every asked word."""
    things, q, pan = st['things'], st['q'], st['pan']
    old, now, own0, own = np.roll(st['back'], tuple(pan), (0, 1)), st['back'].copy(), np.full((H, W), -1), np.full((H, W), -1)
    for t in things:                                             # later things cover earlier ones; seen = the share of its pixels in the picture that nothing covers, now and before
        n, nb = 0 if t['gone'] else draw(now, own, t, t['x'], t['y']), draw(old, own0, t, t['bx'], t['by']) if not t['gone'] or t['ghost'] else 0
        t['_n'] = n, nb
    for t in things:
        t['seen'] = tuple(float((o == t['id']).sum() / n) if n else 0. for o, n in zip((own, own0), t['_n']))
    res, conds, kind = answer(things, q, H, W), asked(q), q['kind']
    T, R, box, live = res['target'], res['ref'], res['box'], [t for t in things if not t['gone']]
    S = lambda c, t: side(c, t, box, q, H, W)
    fits = lambda words, t: set(words) <= set(t['words'])
    mine, twins = measure(T, box, kind) if T else None, []
    if box:
        for t in res['look']:
            if t is not T:
                off = {name(c): float(-S(c, t)) for c in conds if S(c, t) <= 0}
                twins.append(dict(id=t['id'], role='target', fails=list(off) or [q['which'] or 'nearest'], off=off, taken=[], **measure(t, box, kind)))
        for c in conds + ['which'] * bool(q['which']):
            alt = answer(things, q, H, W, skip=c)['target']
            if alt is not None and alt is not T:
                next(w for w in twins if w['id'] == alt['id'])['taken'].append(q['which'] if c == 'which' else name(c))
        for t in res['kin']:
            if t is not R:
                alt = answer(things, q, H, W, ref=t)['target']
                twins.append(dict(id=t['id'], role='reference', fails=[q['ref_which']], off={}, taken=[], **(measure(alt, t['b'], kind) if alt else dict(answer='none'))))
    if strict:
        told = lambda n, role='target': any(w['role'] == role and n in w['fails'] and (T is None or w['answer'] != mine['answer']) for w in twins)
        gone = st['gone']
        if res['missing'] != gone and not (gone == 'reference' and res['missing'] == 'both'):
            raise LookupError
        if any(t['seen'][0] < .5 for t in live) or any(t['seen'][1] < .5 for t in (T, R) if t):
            raise LookupError
        if box and any(abs(S(c, t)) < 1 for t in res['look'] for c in q['where'] if c[0] not in ('level', 'inline')):
            raise LookupError
        if len(res['kin']) > 1 and not (q['ref_which'] and res['ref_tie'] >= TIE) or len(res['fit']) > 1 and not (st['rival'] and res['tie'] >= TIE):
            raise LookupError
        if (T or st['tw'] and res['missing'] == 'target') and not all(told(name(c)) for c in conds) or T and (q['which'] or len(res['fit']) > 1) and not told(q['which'] or 'nearest'):
            raise LookupError
        if R and len(res['kin']) > 1 and not told(q['ref_which'], 'reference'):
            raise LookupError
    lines = [name(c) for c in q['where']]
    truth = dict(missing=res['missing'], target=T and T['id'], ref=R and R['id'], point=mid(box) if box else None, fit=len(res['fit']), tie=res['tie'], ref_tie=res['ref_tie'],
                 twin_margin={n: min(w['off'][n] for w in twins if n in w['off']) for n in map(name, conds) if any(n in w['off'] for w in twins)})
    if T:
        truth.update({f: mine[f] for f in ('gap', 'speed', 'size', 'book')}, drift=T['drift'], jump=T['jump'], seen=T['seen'], margin={name(c): float(S(c, T)) for c in conds})
    far = max(map(abs, mine['gap'])) if T else None
    flags = dict(near=bool(T) and far <= 10, far=bool(T) and far > 60, zero=bool(T) and T['dx'] == 0 == T['dy'], jump=bool(T) and T['jump'], cut_target=bool(T) and T['cut'], cut_ref=bool(R) and R['cut'],
                 cut_any=any(t['cut'] for t in live), jump_any=any(t['jump'] for t in live), ref_moves=bool(R) and bool(R['dx'] or R['dy']), clutter=any(t['clutter'] for t in live),
                 clutter_twin=any(things[w['id']]['clutter'] for w in twins), missing=res['missing'], overlap=any(lap(t['b'], o['b']) > 0 for t in (T, R) if t for o in live if o is not t),
                 twins=any(w['role'] == 'target' for w in twins), twin_taken=any(w['taken'] for w in twins), several=len(res['fit']) > 1, ref_fits=bool(R) and fits(q['target'], R), scroll=bool(pan.any()),
                 ghost=any(t['ghost'] and (fits(q['target'], t) or q['ref'] is not None and fits(q['ref'], t)) for t in things),
                 line_near=any(v < 4 for d in (truth.get('margin', {}), truth['twin_margin']) for n, v in d.items() if n in lines))
    before, now = (np.clip(img + z, 0, 255).astype(np.uint8) for img, z in zip((old, now), st['noise']))
    pub = [dict({f: t[f] for f in ('id', 'colour', 'shape', 'words', 'dx', 'dy', 'drift', 'jump', 'cut', 'seen', 'gone', 'ghost', 'clutter')}, box=t['b'], full=(t['w'], t['h']), at=(t['x'], t['y']), was=(t['bx'], t['by']),
                rgb=tuple(int(z) for z in np.clip(t['_c'], 0, 255).astype(np.uint8))) for t in things]
    return dict(before=before, now=now, line=write(q), q=q, answer=mine['answer'] if T else 'none', truth=truth, twins=twins, flags=flags, things=pub,
                info=dict(H=H, W=W, background=st['ground'], pan=pan.tolist(), change=None))


def vary(st, c, change, r, H, W):
    """The same scene with one change (see the top), as a new state for finish(), and a note of what was done; None if it cannot be done."""
    things, q, (what, _, who) = [dict(t) for t in st['things']], st['q'], change.partition(' ')
    i = c['truth']['target' if who == 'target' else 'ref'] if who else None
    if what == 'swap':
        q2 = dict(q, target=q['ref'], ref=q['target'], which=q['ref_which'], ref_which=q['which'], where=[], motion=None)
        res = answer(things, q2, H, W) if q['ref'] and q['target'] and i is None and c['truth']['target'] is not None else None
        if res is None or len(res['kin']) > 1 and not (q2['ref_which'] and res['ref_tie'] >= TIE) or len(res['fit']) > 1 and not (q2['which'] and res['tie'] >= TIE):
            return None
        if (res['target'] and res['target']['id'], res['ref']['id']) != (c['truth']['ref'], c['truth']['target']):      # the same two things must be meant
            return None
        return dict(st, q=q2), dict(swap=True)
    if i is None:
        return None
    if what == 'no':
        things[i].update(gone=True, ghost=False)
        return dict(st, things=things), dict(removed=i)
    t0, others = st['things'][i], [o for o in st['things'] if o['id'] != i and not o['gone']]
    for j in r.permutation(49):                                  # a shift that leaves it as much in view, no more over the others, and still the thing the line means
        ex, ey = int(j) % 7 - 3, int(j) // 7 - 3
        t = dict(t0, x=t0['x'] + ex, y=t0['y'] + ey, bx=t0['bx'] + ex, by=t0['by'] + ey)
        t['b'] = view(t['x'], t['y'], t, H, W)
        if (ex or ey) and area(t['b']) == area(t0['b']) and area(view(t['bx'], t['by'], t, H, W)) == area(view(t0['bx'], t0['by'], t0, H, W)) and all(lap(t['b'], o['b']) == lap(t0['b'], o['b']) for o in others):
            things[i] = t
            res = answer(things, q, H, W)
            if (res['target'] and res['target']['id']) == c['truth']['target'] and (res['ref'] and res['ref']['id']) == c['truth']['ref']:
                return dict(st, things=things), dict(moved=i, by=(ex, ey))
    return None


def case(seed, H=None, W=None, change=None, **knobs):
    k = dict(KNOBS, **knobs)
    assert set(k) == set(KNOBS) and change in [None] + CHANGES, (set(k) - set(KNOBS), change)
    if H is None:
        H, W = k['sizes'][int(np.random.default_rng([seed, 0]).integers(len(k['sizes'])))]
    for t in range(1, 2000):
        try:
            st = attempt(np.random.default_rng([seed, t]), H, W, k)
            c = finish(st, H, W)
            break
        except LookupError:
            continue
    else:
        raise RuntimeError(f'no case for seed {seed}')
    new = vary(st, c, change, np.random.default_rng([seed, 0, 1]), H, W) if change else None
    if new:
        c = finish(new[0], H, W, strict=False)
        c['info']['change'] = dict(new[1], kind=change)
    c['info'].update(seed=seed, tries=t)
    return c


# ---- exp299: a field of view by number. Its own cases and knobs; case() and every knob above give what they gave before (scripts/exp299_hash.py).
# The line: `look <words> rows <top> <bottom> cols <left> <right>`, always all four numbers, in that order; the whole picture is `rows 00 79 cols 00 79`.
# A number is two digits, the reader's own for a place: image token (8 across, 8 down), then step inside it (10), so eightieths of the picture (2 pixels across, 2.6 rows down at 210 by 160).
# A thing is inside `rows a b` when the number its middle reads down, code(middle, H), has a <= number <= b, both ends counted; the same across. So a band taken from a place just read always holds
# that thing. Cases keep the target's middle at least 1 pixel inside every line that is not the picture's edge and every other thing with its words at least 2 pixels outside the field.
# This replaces `above n`, `below n`, `left n`, `right n` in tenths (KNOBS where_num, TESTS[5]), which no model was ever taught; they stay above so that old cases can be made again.
FULL = 80
FIELD = dict(sizes=KNOBS['sizes'], plain=.25, none=.15,          # share of looks at the whole picture (no twin can exist); share answered 'none' (nothing with the words inside the field)
             twinned=.8, twins=(1, 15), near=.45,                # share of the others with twins outside the field; how many; share of twins put in the band next to the field (half of those near the target along it)
             narrow=3, kinds=(.4, .3, .3),                       # the narrowest band, in eightieths (a lane of 16 rows of 210 is 6); rows only, columns only, both
             others=(0, 6), digits=.5, wide=.7, pairs=None,      # things without the words; share of scenes with 1 to 4 digit-like sprites standing anywhere; share with wide colours; 'practised' or 'unseen' pairs only
             cut=.15, overlap=.25, clutter=.6, noise=6., side=(2, 40), long=.05, shapes=tuple(SHAPES),
             # exp306, all off by default (then every case is the old one, pixel for pixel):
             lines=0., line_set='practised',                     # share of cases with 1 to 3 thin lines across the field (lay); 'practised': 1 or 2 pixels thick, solid or dashed; 'held': dashed in yellow or white, or 3 pixels thick (tests only)
             hide=False,                                         # the same scene with its lines not painted (the control for a line)
             dark=0.,                                            # share of scenes with light ground and dark things
             none_near=None)                                     # of the `none` cases of a field, the share with a twin in the band next to it; the others have no twin at all
held = lambda colour, shape: (C.index(colour) + 2 * SHAPES.index(shape)) % 5 == 0      # exp275_find.HELD: the pairs of colour and shape kept out of practice
code = lambda m, L: min(int(m * FULL / L), FULL - 1)             # the two digits for a middle m along a side of L pixels (exp277_read.spell without its third digit)
inside = lambda m, a, b, L: min(m - a * L / FULL if a > 0 else np.inf, (b + 1) * L / FULL - m if b < FULL - 1 else np.inf)      # pixels inside the band a..b; below zero: outside
field_line = lambda q: 'look ' + ' '.join(q['target']) + ' rows %02d %02d cols %02d %02d' % (*q['rows'], *q['cols'])


def read_field(line):
    t = line.split()
    i = t.index('rows')
    assert t[0] == 'look' and t[i + 3] == 'cols' and len(t) == i + 6
    return dict(kind='look', target=t[1:i], rows=(int(t[i + 1]), int(t[i + 2])), cols=(int(t[i + 4]), int(t[i + 5])))


def digit(r, colour=None, wide=False):
    """a small digit-like sprite, as one digit of a score, to stand anywhere"""
    h = int(r.integers(5, 15))
    w, c = max(3, int(h * r.uniform(.4, .8))), colour or str(r.choice(C))
    m = (np.array(list(DIGITS[int(r.integers(10))])) == '1').reshape(5, 3)[np.arange(h)[:, None] * 5 // h, np.arange(w)[None] * 3 // w]
    return dict(colour=c, shape='sprite' if min(h, w) >= 5 else 'block', h=h, w=w, _m=m, _c=tint(r, c, wide))


def darken(r, look):
    """exp306: the same thing in a dark shade of its colour word (white stays as it is)"""
    if look['colour'] in HUE:
        h, s, _ = colorsys.rgb_to_hsv(*np.clip(look['_c'] / 255, 0, 1))
        return dict(look, _c=np.array(colorsys.hsv_to_rgb(h, max(s, .5), r.uniform(.2, .6))) * 255)
    return dict(look, _c=np.full(3, r.uniform(80, 115))) if look['colour'] == 'grey' else look


class LineFits(LookupError):
    """a line inside the field has the words of the look, so the case would have two answers: thrown away"""


def lay(r, H, W, k, kind, rows, cols, tg, gone, now, used, things, wide, dark):
    """exp306: one to three thin lines right across the picture that cross the field, solid or dashed, at least 1 pixel from the target, in any colour, a third of them in the target's own. A solid line, or each dash of a dashed one,
    is a thing like any other, with words: one that fits the look outside the field is a twin, one that fits it inside makes the case fail (field_attempt). -> what was laid"""
    laid, many = [], int(r.integers(1, 4))
    for _ in range(60):
        if len(laid) == many:
            break
        flat = (r.random() < .6) == (kind == 'rows') if kind in ('rows', 'cols') else r.random() < .5      # flat: a full row. Six in ten run along the band
        thick, dashed, own = int(r.integers(1, 3)), bool(r.random() < .5), bool(r.random() < 1 / 3)
        c = tg['colour'] if own else str(r.choice(C))
        if k['line_set'] == 'held':
            if r.random() < .5:
                dashed = True
                if c not in ('yellow', 'white'):
                    c, own = str(r.choice(['yellow', 'white'])), False
            else:
                thick = 3
        elif c in ('yellow', 'white'):
            dashed = False
        look = dict(colour=c, shape='block', _c=tg['_c'] if own else tint(r, c, wide))
        if dark and not own:
            look = darken(r, look)
        (a, b), L, M = (rows, H, W) if flat else (cols, W, H)
        lo, hi = int(np.ceil(a * L / FULL)), int((b + 1) * L / FULL)
        at = int(r.integers(lo, max(min(hi, L) - thick, lo) + 1))
        t0, t1 = (tg['b'][1], tg['b'][3]) if flat else (tg['b'][0], tg['b'][2])
        if not gone and at < t1 + 1 and at + thick > t0 - 1 or any(z['flat'] == flat and abs(at - z['at']) < 6 for z in laid):
            continue
        under = now[at:at + thick] if flat else now[:, at:at + thick]
        if (abs(under - look['_c']).max(-1) >= 40).mean() < .7:
            continue
        on, off = (int(r.integers(2, 13)), int(r.integers(2, 13))) if dashed else (M, 0)
        for s in range(-int(r.integers(0, on)) if dashed else 0, M, on + off):
            e, s = min(s + on, M), max(s, 0)
            box = (s, at, e, at + thick) if flat else (at, s, at + thick, e)
            w, h = box[2] - box[0], box[3] - box[1]
            things.append(dict(look, h=h, w=w, _m=np.ones((h, w), bool), id=len(things), x=box[0], y=box[1], b=box, words=kinds(c, 'block', w, h), cut=False, gone=False, role='line'))
            now[box[1]:box[3], box[0]:box[2]] = look['_c']
            used[box[1]:box[3], box[0]:box[2]] = True
        laid.append(dict(flat=bool(flat), at=at, thick=thick, dashed=dashed, own=own, colour=c))
    if not laid:
        raise LookupError
    return laid


def field_attempt(r, H, W, k):
    """One try at a scene with a field of view: the target (or, for 'none', the place where it would be), a field that holds it, twins with its very words outside, things without its words anywhere."""
    u, things = r.random, []
    back, ground = background(r, H, W)
    now, own, used, clear = back.copy(), np.full((H, W), -1), np.zeros((H, W), bool), np.zeros((H, W), bool)
    wide, plain, gone = u() < k['wide'], u() < k['plain'], u() < k['none']
    n = 0 if plain or u() >= k['twinned'] else int(r.integers(k['twins'][0], k['twins'][1] + 1))
    next_to = dark = False                                       # exp306
    if gone and not plain and k['none_near'] is not None:
        next_to = u() < k['none_near']
        n = 0 if not next_to else n or int(r.integers(k['twins'][0], k['twins'][1] + 1))
    if k['dark'] and u() < k['dark']:
        dark, back = True, 255 - .6 * back
        now = back.copy()
    side_ = (2, 16) if n > 5 else k['side']                      # many twins need room
    fits = lambda words, t: set(words) <= set(t['words'])
    pad = lambda img, b, m: img[max(b[1] - m, 0):b[3] + m, max(b[0] - m, 0):b[2] + m]

    def new(words=(), side=None, first=False):
        for _ in range(60):
            l = make(r, words, side or k['side'], k['shapes'], k['long'], min(H, W), wide)
            if held(l['colour'], l['shape']) == (k['pairs'] == 'unseen') if first and k['pairs'] else k['pairs'] != 'practised' or not words or not held(l['colour'], l['shape']):
                return darken(r, l) if dark else l
        raise LookupError

    def put(look, role, at=None, need=None, apart=False, fixed=None, gone=False, tries=30):
        """find a place for a thing and draw it; None if nothing passes. apart: it touches nothing, and nothing later touches it"""
        h, w = look['h'], look['w']
        cutting = not fixed and not at and u() < k['cut']
        for _ in range(1 if fixed else tries):
            x, y = fixed or (at() if at else (int(r.integers(0, W - w + 1)), int(r.integers(0, H - h + 1))))
            if cutting:
                e, keep = int(r.integers(4)), r.uniform(.3, .9)
                vy, vx = max(2, int(h * keep)), max(2, int(w * keep))
                x, y = [(x, vy - h), (x, H - vy), (vx - w, y), (W - vx, y)][e]
            b = view(x, y, look, H, W)
            if min(b[2] - b[0], b[3] - b[1]) < 2:
                continue
            m = look['_m'][b[1] - y:b[3] - y, b[0] - x:b[2] - x]
            if m.any(0).sum() < 2 or m.any(1).sum() < 2:
                continue
            t = dict(look, id=len(things), x=x, y=y, b=b, words=kinds(look['colour'], look['shape'], b[2] - b[0], b[3] - b[1]), cut=area(b) < w * h, gone=gone, role=role)
            if need is not None and not need(t):
                continue
            if not gone:
                if abs(pad(now, b, 2) - look['_c']).max(-1).min() < 40:
                    continue                                     # must stand out from what is around it (exp275)
                if pad(used, b, 1).any() and (apart or pad(clear, b, 1).any() or u() >= k['overlap'] or any(lap(b, o['b']) > .4 * min(area(b), area(o['b'])) for o in things if not o['gone'])):
                    continue
                draw(now, own, t, x, y)
                used[b[1]:b[3], b[0]:b[2]] = True
                if apart:
                    clear[b[1]:b[3], b[0]:b[2]] = True
            things.append(t)
            return t

    if u() < k['clutter']:                                       # first, so that everything else finds its place around it
        for _ in range(int(r.integers(1, 4))):
            for what, look, x, y in furniture(r, H, W, wide):
                put(darken(r, look) if dark else look, 'clutter', fixed=(x, y))
    tg = put(new(side=side_, first=True), 'target', apart=True, gone=gone, tries=60)
    if tg is None:
        raise LookupError
    mx, my = mid(tg['b'])

    def band(m, L):
        for _ in range(30):
            wd = int(round(np.exp(r.uniform(np.log(k['narrow']), np.log(60)))))
            a = int(np.clip(code(m, L) - r.integers(0, wd), 0, FULL - wd))
            if inside(m, a, a + wd - 1, L) >= 1:
                return a, a + wd - 1
        raise LookupError
    kind = 'plain' if plain else ('rows', 'cols', 'box')[int(r.choice(3, p=np.array(k['kinds'], float) / sum(k['kinds'])))]
    rows, cols = band(my, H) if kind in ('rows', 'box') else (0, FULL - 1), band(mx, W) if kind in ('cols', 'box') else (0, FULL - 1)
    depth = lambda t: float(min(inside(mid(t['b'])[1], *rows, H), inside(mid(t['b'])[0], *cols, W)))      # pixels inside the field; a thing with the words must be the target or at most -2
    live = lambda: [t for t in things if not t['gone'] and t is not tg]
    laid = lay(r, H, W, k, kind, rows, cols, tg, gone, now, used, things, wide, dark) if k['lines'] and u() < k['lines'] else []
    if laid and any(fits(tg['words'], t) and depth(t) > -2 for t in live() if t['role'] == 'line'):
        raise LineFits                                           # not even all four words tell the target from a line in the field
    if k['pairs'] == 'unseen':                                   # the line names a colour and a shape that practice never had together
        words = [w for w in tg['words'] if w in (tg['colour'], tg['shape']) or u() < .55]
        if any(fits(words, t) and depth(t) > -2 for t in live()):
            raise LookupError
    else:
        words = some(r, tg['words'], lambda ws: any(fits(ws, t) and depth(t) > -2 for t in live()))
    q = dict(kind='look', target=words, rows=rows, cols=cols)
    out = lambda t: fits(words, t) and depth(t) <= -2
    lim = [ax for ax, band_ in ((0, cols), (1, rows)) if band_ != (0, FULL - 1)]

    def beside(l):
        """a corner that puts a thing in the band next to the field, half the time near the target along it"""
        ax = lim[int(r.integers(len(lim)))]
        (a, b), L = ((cols, W), (rows, H))[ax]
        lo, hi = a * L / FULL, (b + 1) * L / FULL
        d = r.uniform(2, max(hi - lo, 8))
        m = lo - d if (u() < .5 and a > 0) or b == FULL - 1 else hi + d
        o = (mx, my)[1 - ax] + r.uniform(-20, 20) if u() < .5 else r.uniform(0, (H, W)[ax])
        c = (m, o) if ax == 0 else (o, m)
        return int(round(c[0] - l['w'] / 2)), int(round(c[1] - l['h'] / 2))
    made = 0
    for i in range(n):
        l = {f: tg[f] for f in LOOK} if not tg['cut'] and u() < .6 else new(words, side_)
        made += put(l, 'twin', at=(lambda l=l: beside(l)) if u() < k['near'] or next_to and i == 0 else None, need=out, apart=True, tries=25) is not None
        if next_to and not made:
            raise LookupError
    if n and not made:
        raise LookupError
    free = lambda t: not fits(words, t) or depth(t) <= -2
    for _ in range(int(r.integers(k['others'][0], k['others'][1] + 1))):
        drop = words[int(r.integers(len(words)))] if u() < .4 else None
        put(new([w for w in words if w != drop]) if drop else new(), 'other', need=free, tries=8)
    if u() < k['digits']:
        for _ in range(int(r.integers(1, 5))):
            d = digit(r, tg['colour'] if u() < .5 else None, wide)
            put(darken(r, d) if dark else d, 'digit', need=free, tries=8)
    twins = [t for t in live() if fits(words, t)]
    if any(depth(t) > -2 for t in twins) or plain and twins:
        raise LookupError
    if k['pairs'] == 'practised' and any(held(t['colour'], t['shape']) for t in [tg] + twins):
        raise LookupError
    if k['pairs'] == 'unseen' and not (held(tg['colour'], tg['shape']) and tg['colour'] in words and tg['shape'] in words):
        raise LookupError
    if k['hide'] and laid:                                       # the same scene again without its lines
        things, twins, now, own = [t for t in things if t['role'] != 'line'], [t for t in twins if t['role'] != 'line'], back.copy(), np.full((H, W), -1)
        for t in things:
            if not t['gone']:
                draw(now, own, t, t['x'], t['y'])
    now = np.clip(now + r.normal(0, r.uniform(0, k['noise']), (H, W, 3)), 0, 255).astype(np.uint8)
    cell = lambda t: (int(mid(t['b'])[0] * 8 / W), int(mid(t['b'])[1] * 8 / H))
    x0, y0, x1, y1 = tg['b']
    crossed = any(lo < e * L / FULL < hi for (a, b), L, lo, hi in ((rows, H, y0, y1), (cols, W, x0, x1)) for e in ([a] * (a > 0) + [b + 1] * (b < FULL - 1)))
    truth = dict(missing='target' if gone else None, target=None if gone else tg['id'], place=None if gone else (mx, my), code=(code(mx, W), code(my, H)), depth=depth(tg), twins=[t['id'] for t in twins],
                 twin_off=min((-depth(t) for t in twins), default=None))
    flags = dict(kind=kind, none=gone, wide=wide, twins=len(twins), twin_token=any(cell(t) == cell(tg) for t in twins), width=min((b - a + 1 for a, b in (rows, cols) if (a, b) != (0, FULL - 1)), default=FULL),
                 crossed=bool(crossed), cut_target=tg['cut'], clutter=any(t['role'] == 'clutter' for t in things), clutter_twin=sum(t['role'] in ('clutter', 'digit') for t in twins),
                 pairs='unseen' if held(tg['colour'], tg['shape']) and tg['colour'] in words and tg['shape'] in words else None if any(held(t['colour'], t['shape']) for t in [tg] + twins) else 'practised')
    if k['lines'] or k['dark'] or k['none_near'] is not None:    # only then, so that old cases keep their old record
        flags.update(lines=laid, hidden=bool(k['hide']), dark=dark, line_twins=sum(t['role'] == 'line' for t in twins))
    pub = [dict({f: t[f] for f in ('id', 'colour', 'shape', 'words', 'cut', 'gone', 'role')}, box=t['b'], rgb=tuple(int(z) for z in np.clip(t['_c'], 0, 255).astype(np.uint8))) for t in things]
    return dict(now=now, line=field_line(q), q=q, answer='none' if gone else truth['code'], truth=truth, flags=flags, things=pub, info=dict(H=H, W=W, background=ground))


def field(seed, H=None, W=None, **knobs):
    """One field-of-view case, fixed by its seed. c['now'] the whole frame; c['line']; c['q'] (target words, rows, cols); c['answer'] the two numbers of the target's place (across, down) or 'none';
    c['truth'] (place in pixels, which things are twins, how far the nearest twin is outside); c['flags']; c['things'] with role target, twin, other, digit or clutter."""
    k = dict(FIELD, **knobs)
    assert set(k) == set(FIELD), set(k) - set(FIELD)
    if H is None:
        H, W = k['sizes'][int(np.random.default_rng([seed, 0]).integers(len(k['sizes'])))]
    thrown = 0
    for t in range(1, 3000):
        try:
            c = field_attempt(np.random.default_rng([seed, t]), H, W, k)
            break
        except LookupError as e:
            thrown += isinstance(e, LineFits)
    else:
        raise RuntimeError(f'no field case for seed {seed}')
    c['info'].update(seed=seed, tries=t, **({'line_fits': thrown} if k['lines'] else {}))      # line_fits: tries thrown away because a line in the field had every word of the target
    return c


def field_check(n=1000, **knobs):
    """Every case against the definitions, from its record alone; same seed, same case; what the cases cover."""
    from collections import Counter
    assert code(0, 160) == 0 and code(159.9, 160) == 79 and code(104.9, 210) == 39 and code(105, 210) == 40 and inside(105, 40, 45, 210) == 0 and inside(100, 0, 45, 210) == 20.75 and inside(30, 20, 79, 160) == -10
    flags, tries, sizes = Counter(), 0, Counter()
    for i in range(n):
        c = field(i, **knobs)
        if i < 30:
            d = field(i, **knobs)
            assert (c['now'] == d['now']).all() and repr([c[f] for f in ('line', 'truth', 'flags', 'things')]) == repr([d[f] for f in ('line', 'truth', 'flags', 'things')]), 'same seed, same case'
        q, H, W, tr = c['q'], c['info']['H'], c['info']['W'], c['truth']
        assert read_field(c['line']) == q and c['now'].shape == (H, W, 3)
        deep = lambda t: min(inside((t['box'][1] + t['box'][3]) / 2, *q['rows'], H), inside((t['box'][0] + t['box'][2]) / 2, *q['cols'], W))
        fit = [t for t in c['things'] if not t['gone'] and set(q['target']) <= set(t['words'])]
        T = [t for t in fit if deep(t) >= 0]
        assert len(T) == (tr['target'] is not None) and all(t['id'] == tr['target'] for t in T), 'one thing with the words inside the field, or none'
        assert sorted(t['id'] for t in fit if t['id'] != tr['target']) == sorted(tr['twins']) and all(deep(t) <= -2 for t in fit if t['id'] != tr['target']), 'every twin is at least 2 pixels outside'
        if T:
            (x0, y0, x1, y1), (a, b), (l, r_) = T[0]['box'], q['rows'], q['cols']
            assert c['answer'] == (code((x0 + x1) / 2, W), code((y0 + y1) / 2, H)) and a <= c['answer'][1] <= b and l <= c['answer'][0] <= r_ and deep(T[0]) >= 1, 'the target reads inside its band'
        else:
            assert c['answer'] == 'none'
        tries += c['info']['tries']
        f = c['flags']
        flags.update([f['kind'], 'none' * f['none'] or 'answered', 'wide' if f['wide'] else 'old colours', f'pairs {f["pairs"]}', 'twins %s' % ('0' if not f['twins'] else '1-2' if f['twins'] < 3 else '3-6' if f['twins'] < 7 else '7+'),
                      'width %s' % ('whole' if f['width'] == FULL else '3-5' if f['width'] < 6 else '6-9' if f['width'] < 10 else '10-24' if f['width'] < 25 else '25+')] +
                     ['twin in the target\'s token'] * f['twin_token'] + ['a line crosses the target'] * f['crossed'] + ['a twin is clutter or a digit'] * bool(f['clutter_twin']) + ['target cut'] * f['cut_target'] +
                     ['a twin within 6 pixels of the field'] * (tr['twin_off'] is not None and tr['twin_off'] < 6))
        sizes[len([t for t in c['things'] if not t['gone']])] += 1
    print(f'{n} field cases, {tries / n:.1f} tries each')
    print('  ' + '  '.join(f'{f} {v}' for f, v in sorted(flags.items())))
    print('  things a scene: ' + ' '.join(f'{a}:{sizes[a]}' for a in sorted(sizes)))
    return flags


def blocks(img):
    """For checking: every one-coloured rectangle that is not the flat ground, found from the pixels alone, as (x0, y0, x1, y1, colour)."""
    left, out = (img != np.median(img.reshape(-1, 3), 0).astype(np.uint8)).any(-1), []
    while left.any():
        y, x = np.argwhere(left)[0]                              # the first in reading order is a top left corner
        mine = (img == img[y, x]).all(-1) & left
        x1 = x + int(np.argmin(np.append(mine[y, x:], False)))
        y1 = y + int(np.argmin(np.append(mine[y:, x:x1].all(1), False)))
        left[y:y1, x:x1] = False
        out.append((int(x), int(y), int(x1), int(y1), tuple(int(z) for z in img[y, x])))
    return out


def by_eye(c):
    """For checking: the things of a simple case (one-coloured blocks on a flat ground, nothing covered) found again from the two pictures alone,
    each with its box, its words and its movement. None if a movement cannot be told (no block of that colour and size close by, or two,
    or one that two things would claim: twins that crossed)."""
    colour, old, out, used = {t['rgb']: t['colour'] for t in c['things']}, blocks(c['before']), [], set()
    for x0, y0, x1, y1, rgb in blocks(c['now']):
        was = sorted((abs(o[0] - x0) + abs(o[1] - y0), o) for o in old if o[4] == rgb and (o[2] - o[0], o[3] - o[1]) == (x1 - x0, y1 - y0))
        if not was or was[0][0] > 32 or len(was) > 1 and was[1][0] < 80 or was[0][1] in used:
            return None
        used.add(was[0][1])
        out.append(dict(b=(x0, y0, x1, y1), dx=x0 - was[0][1][0], dy=y0 - was[0][1][1], words=kinds(colour[rgb], 'block', x1 - x0, y1 - y0)))
    return out


def recheck(c):
    """For checking: one case against the definitions, from its record alone."""
    q, H, W = c['q'], c['info']['H'], c['info']['W']
    th = [dict(t, b=t['box']) for t in c['things']]
    res, conds = answer(th, q, H, W), {name(x): x for x in asked(q)}
    T, tr = res['target'], c['truth']
    assert c['now'].shape == c['before'].shape == (H, W, 3) and read(c['line']) == q and write(q) == c['line'], c['line']
    assert res['missing'] == tr['missing'] and (T and T['id']) == tr['target'] and c['answer'] == (measure(T, res['box'], q['kind'])['answer'] if T else 'none')
    assert len(res['kin']) <= 1 or q['ref_which'] and res['ref_tie'] >= TIE, 'the reference words fit one thing, or a which-word decides'
    assert len(res['fit']) <= 1 or res['tie'] >= TIE and c['flags']['several'], 'the target words fit one thing or none, or a which-word or the nearest decides'
    assert T is None or all(abs(a) in BOOK for a in c['answer']) and all(side(x, T, res['box'], q, H, W) >= (1 if x[0] in WHERE + ['near'] else 0) for x in conds.values())
    for w in c['twins']:
        t = th[w['id']]
        if w['role'] == 'target':
            assert t is not T and t is not res['ref'] and set(q['target']) <= set(t['words']), 'a twin has the target words'
            for f in w['fails']:
                assert side(conds[f], t, res['box'], q, H, W) <= 0 if f in conds else t in res['fit'] and f == (q['which'] or 'nearest'), 'a twin fails what it is said to fail'
            assert w['answer'] == measure(t, res['box'], q['kind'])['answer']
        else:
            assert t in res['kin'] and t is not res['ref']
    if T:
        for f in [*conds, *([q['which']] if q['which'] else []), *(['nearest'] if len(res['fit']) > 1 and not q['which'] else [])]:
            assert any(w['role'] == 'target' and f in w['fails'] and w['answer'] != c['answer'] for w in c['twins']), 'every asked word has a twin that fails it, with another answer'


def check(n=2000, show=True, eyes=None, **knobs):
    from collections import Counter
    # the definitions, on boxes worked out by hand
    B = lambda x0, y0, x1, y1, dx=0, dy=0: dict(b=(x0, y0, x1, y1), dx=dx, dy=dy, words=[])
    R, Q = (50, 100, 60, 120), lambda *w: dict(where=[(x, 'ref') for x in w])                   # a reference 10 wide and 20 high
    s = lambda word, t, *mates, n='ref': side((word, n), t, R, Q(word, *mates), 210, 160)
    assert s('above', B(0, 80, 4, 90)) == 15 and s('below', B(0, 80, 4, 90)) == -35 and s('left', B(40, 0, 48, 4)) == 6 and s('right', B(62, 0, 70, 4)) == 6
    assert s('level', B(0, 95, 4, 101)) == 1 and s('level', B(0, 90, 4, 100)) == 0 and s('inline', B(59, 0, 70, 4)) == 1 and s('inline', B(60, 0, 70, 4)) == 0
    assert s('near', B(0, 61, 4, 71), 'above') == 1 and s('near', B(0, 60, 4, 70), 'above') == 0     # 30 pixels = 1.5 heights above the top edge: no longer near
    assert s('near', B(74, 0, 80, 4), 'level') == 1 and s('near', B(75, 0, 80, 4), 'level') == 0 and s('near', B(74, 0, 80, 4)) == -66 and s('near', B(74, 110, 80, 114)) == 1
    assert s('below', B(0, 42, 4, 46), n=2) == 2 and s('above', B(0, 42, 4, 46), n=2) == -2 and s('left', B(70, 0, 78, 4), n=5) == 6 and s('right', B(70, 0, 78, 4), n=5) == -6
    assert s('moving', B(0, 0, 4, 4), n=None) == 0 and s('moving', B(0, 0, 4, 4, 0, -3), n=None) == 3 and s('still', B(0, 0, 4, 4), n=None) == 1 and s('still', B(0, 0, 4, 4, 1), n=None) == 0
    assert [book(x) for x in (0, .5, -.5, 1.5, 10, 11, -11, 13, 15.5, 16, 164, 165, 900, -900)] == [0, 0, 0, 1, 10, 10, -10, 12, 14, 17, 149, 179, 179, -179] and len(BOOK) == 27
    three = [B(0, 0, 10, 10), B(20, 30, 24, 34), B(100, 5, 130, 45)]
    assert [three.index(best(three, w, (30, 30))[0]) for w in WHICH + [None]] == [1, 0, 0, 2, 2, 1] and best(three, 'lowest', None)[1] == 7
    a, b = np.full((2, 2, 3), 100, np.uint8), np.full((2, 2, 3), 200, np.uint8)
    assert (two_frames(a, b, 'dim') == 170).all() and (two_frames(b, a, 'dim', rule='max') == 100).all() and (two_frames(a, b, 'channel')[0, 0] == (200, 200, 100)).all()
    try:                                                         # the rule from pixels to words is exp275's
        sys.path.insert(0, 'scripts')
        import exp275_find as E
        assert PARTS == E.PARTS and all(set(kinds(C[c], SHAPES[s], w, h)) == {PARTS[i] for i in E.kinds(c, s, w, h)} for c in range(10) for s in range(6) for w in range(2, 60) for h in range(2, 60))
        assert all((tint(np.random.default_rng(i), C[i % 10]) == E.tint(np.random.default_rng(i), i % 10)).all() for i in range(200))
        print('words and colours are exp275_find\'s, compared with it')
    except ImportError:
        print('exp275_find is not here: its rule was not compared')
    # same seed, same case; every case against the definitions; the changed forms
    same = lambda a, b, but=(): all((a[f] == b[f]).all() for f in ('now', 'before')) and repr([a[f] for f in ('line', 'answer', 'truth', 'twins', 'flags', 'things') if f not in but]) == repr([b[f] for f in ('line', 'answer', 'truth', 'twins', 'flags', 'things') if f not in but])
    done = Counter()
    for i in range(n // 20):
        c = case(i, **knobs)
        assert same(c, case(i, **knobs)), 'same seed, same case'
        for ch in CHANGES:
            v = case(i, change=ch, **knobs)
            note = v['info']['change']
            assert (i > 20 or same(v, case(i, change=ch, **knobs))) and (note or same(v, c))
            if not note:
                continue
            done[ch] += 1
            if ch == 'swap':
                assert same(v, c, ('line', 'answer', 'truth', 'twins', 'flags')) and (v['truth']['target'], v['truth']['ref']) == (c['truth']['ref'], c['truth']['target'])
                assert v['truth']['gap'] == tuple(-g for g in c['truth']['gap']) and v['truth']['speed'] == (c['things'][c['truth']['ref']]['dx'], c['things'][c['truth']['ref']]['dy']), 'swapped: the gap turns round'
            elif ch[:2] == 'no':
                t, hole = c['things'][note['removed']], np.zeros(c['now'].shape[:2], bool)
                assert v['truth']['target' if ch == 'no target' else 'ref'] != t['id'] and v['things'][t['id']]['gone']
                assert c['truth']['fit' if ch == 'no target' else 'ref_tie'] not in (1, None) or v['truth']['missing'], 'the only one removed: none'
                for f, (x, y) in (('now', t['at']), ('before', t['was'])):
                    hole[:] = True
                    hole[max(y, 0):y + t['full'][1], max(x, 0):x + t['full'][0]] = False
                    assert (v[f] == c[f])[hole].all() and (v[f] != c[f]).any(), 'removed: nothing else changes'
            else:
                d, sign = note['by'], 1 if ch == 'nudge target' else -1
                assert 1 <= max(map(abs, d)) <= 3 and (c['truth']['missing'] or v['truth']['gap'] == tuple(g + sign * e for g, e in zip(c['truth']['gap'], d)) and v['truth']['speed'] == c['truth']['speed']), 'nudged: the gap follows'
    words, flags, slots, tries = Counter(), Counter(), [Counter() for _ in range(6)], 0
    for i in range(n):
        c = case(i, **knobs)
        recheck(c)
        tries += c['info']['tries']
        words.update(c['line'].split())
        flags.update(f if v is True else f'{f} {v}' for f, v in c['flags'].items() if v)
        flags.update(f'twin of `{f.split()[0]}`' for w in c['twins'] for f in w['fails'])
        flags.update(['ref ' + ('edge' if c['q']['edge'] else 'thing' if c['q']['ref'] else 'middle'), 'answered' if c['answer'] != 'none' else 'none', 'size %d x %d' % (c['info']['H'], c['info']['W'])])
        if c['answer'] != 'none':
            for j, a in enumerate(c['answer']):
                slots[j + 4 * (c['q']['kind'] == 'size')][a] += 1
    # the truth from the pixels alone, on blocks over a flat ground: with movement, then with things cut by the edge (which stand still), then plain cases
    for simple in (dict(cut=0.), dict(cut=.5, still=1.), dict(TESTS[1], cut=0.)):
        for i in eyes or range(n // 4):
            c = case(i, **dict(knobs, noise=0., clutter=0., scroll=0., overlap=0., jump=0., long=0., shapes=('block',), **simple))
            th = by_eye(c) if c['info']['background'] == 'flat' else None
            if th is None:
                done['skipped: ground not flat, or a movement the check cannot tell'] += 1
                continue
            q, H, W = c['q'], c['info']['H'], c['info']['W']
            res = answer(th, q, H, W)
            T, me = res['target'], c['truth']['target']
            assert (T and T['b']) == (None if me is None else c['things'][me]['box']) and res['missing'] == c['truth']['missing'], (i, c['line'])
            done['none, from pixels'] += T is None
            if T:
                m = measure(T, res['box'], q['kind'])
                assert all(m[f] == c['truth'][f] for f in ('gap', 'speed', 'size')) and m['answer'] == c['answer'], (i, c['line'])
                assert sorted(t['b'] for t in res['look'] if t is not T) == sorted(c['things'][w['id']]['box'] for w in c['twins'] if w['role'] == 'target'), (i, c['line'])
                done['answers, from pixels'] += 1
                if not (asked(q) or q['which'] or q['ref_which'] or q['edge']) and q['ref']:      # plain cases once more without answer(): two descriptions, two boxes, a subtraction
                    one = [t for t in th if set(q['ref']) <= set(t['words'])]
                    two = [t for t in th if set(q['target']) <= set(t['words']) and t is not one[0]]
                    assert len(one) == 1 and (len(two) == 1 or c['flags']['several'])
                    if len(two) == 1:
                        (a0, b0, a1, b1), (x0, y0, x1, y1) = one[0]['b'], two[0]['b']
                        assert c['truth']['gap'] == ((x0 + x1 - a0 - a1) / 2, (y0 + y1 - b0 - b1) / 2) and c['truth']['speed'] == (two[0]['dx'], two[0]['dy']) and c['truth']['size'] == (x1 - x0, y1 - y0)
                        done['plain, by subtraction'] += 1
    if show:
        order = ['look', 'size', '/', 'edge', 'ref', *PARTS, *WHERE, *RELS, *WHICH, *MOTION, 'top', 'bottom', *map(str, range(11))]
        print(f'{n} cases, {tries / n:.1f} tries each. Words in the lines:')
        print('  ' + '  '.join(f'{w} {words[w]}' for w in order))
        print('Flags and kinds:')
        print('  ' + '  '.join(f'{f} {v}' for f, v in sorted(flags.items())))
        for j, what in enumerate(('gap across', 'gap down', 'speed across', 'speed down', 'width', 'height')):
            got = slots[j]
            print(f'{what}: ' + ' '.join(f'{a}:{got[a]}' for a in sorted(got)))
            print(f'   {len(got)} numbers' + (f'; of the book\'s 53 never: {[a for a in [-x for x in BOOK[:0:-1]] + BOOK if a not in got]}' if j < 2 else ''))
        print('checked:', dict(done))
    return words, flags, slots, done


def sheet(path, seeds, scale=2, **knobs):
    """Examples to look at: each row is before, now, dim and channel, with the line, the answer and the flags underneath."""
    from PIL import Image, ImageDraw
    rows = []
    for s in seeds:
        c = case(s, **knobs)
        fill = lambda p: np.pad(p, ((0, 210 - p.shape[0]), (0, 166 - p.shape[1]), (0, 0)), constant_values=40)
        strip = np.concatenate([fill(p) for p in (c['before'], c['now'], two_frames(c['before'], c['now'], 'dim'), two_frames(c['before'], c['now'], 'channel'))], 1)
        im = Image.new('RGB', (strip.shape[1] * scale, strip.shape[0] * scale + 34), (40, 40, 40))
        im.paste(Image.fromarray(strip).resize((strip.shape[1] * scale, strip.shape[0] * scale), Image.NEAREST))
        d = ImageDraw.Draw(im)
        d.text((4, strip.shape[0] * scale + 2), f"{s}: {c['line']}   ->   {c['answer'] if c['answer'] == 'none' else ' '.join(map(str, c['answer']))}", fill=(255, 255, 255))
        d.text((4, strip.shape[0] * scale + 17), ' '.join(f if v is True else f'{f}={v}' for f, v in c['flags'].items() if v) + ''.join(f"  twin {w['id']} fails {w['fails']}: {w['answer']}" for w in c['twins'][:3]), fill=(170, 170, 170))
        rows.append(np.asarray(im))
    Image.fromarray(np.concatenate(rows, 0)).save(path)


if __name__ == '__main__':
    if sys.argv[1] == 'field':                                   # python -m wsp.looks field 1000
        field_check(int(sys.argv[2]) if len(sys.argv) > 2 else 1000)
    else:
        check(int(sys.argv[2]) if len(sys.argv) > 2 else 2000)
        sheet(sys.argv[1], range(1000, 1006))
    print('DONE')
