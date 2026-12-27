"""exp304, second half: plain Python plays pong-gap.pal and freeway-gap.pal (a place as one number) and today's Freeway program. CPU only, no model. A labelled harness check:
an upper bound, with every row and every list right; it says nothing about what the model will do with operations it was never taught.
Every decision: the whole frame -> the things in it by the game's colours (exp298_free.label) -> each look line gets a list -> exp304_pal.run runs the page with the book's rounding -> the button.
Eyes:  pixel     (today's program only) the true middle to the pixel: the anchor to exp271 and exp273
       exact     the true middle on the reader's steps, 2 pixels across and 2.625 rows down
       readings  the same moved by an error of look3000 (exp298, answers that stand on a fitting thing), drawn among those recorded at the same place inside the image token; one draw a thing a decision,
                 from (start, decision, thing), so every program meets the same errors
       miss      readings, and one look in 20 answers `none`
       falseN    readings, and N% of the empty boxes answer a place: another thing that fits the words, outside the box, in 68 of 106 (exp299), else anywhere
List:  list      every thing that fits the words inside the box, three at most, in image-token order
       meant     Python drops what the look line was not written for (the chicken's look keeps the own chicken, a car's look keeps cars): Python choosing, as today's FIND does
Between pages only the saved cells live, and only if the last page saved them (v2: "a reading lives one page").
Args: <run> free <commit> <first> <count> <cap> <arm,arm,...>     arm = program:eyes:list  program = gap, printed, nodrift, nobox, today, or gap@old=new (one change of a row, _ for a space)
A run is taken up again only from a file with the same arguments; RESUME before 530 seconds, DONE at the end."""
import json, os, random, sys, time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path
os.environ['CUDA_VISIBLE_DEVICES'] = ''
ARGV, clock = sys.argv[1:], time.time()
sys.path[:0] = ['wsp', 'scripts']
sys.argv = ['exp298_free.py', 'x', '1', '1', 'record']              # exp298_free reads its arguments on import; `record` = no model
import exp304_pal as P
import exp298_free as F
from exp246_env import start
from exp254_lang import Program, MOVES
sys.argv = ['exp304_play.py', *ARGV]
OUT = Path('results/exp304')
BOX = ['gap t lo ny', 'jpos t LOST', 'gap t ny hi', 'jpos t LOST', 'take cy 1 down', 'gap t top cy', 'jpos t GO', 'gap t cy bot', 'jpos t GO', 'gap t c ox', 'jpos t STAY', 'gap t ox d', 'jpos t STAY']
DRIFT = ['gap v cx cw', 'save cx cw', 'max v v -2', 'min v v 2', 'times v v 4', 'move fx cx v', 'gap g fx @23', 'size g g', 'add g g -4', 'jpos g GO']
PRESS = dict(UP=2, WAIT=0, DOWN=5)
sx, sy = lambda px: min(79, max(0, int(px / 2))), lambda py: min(79, max(0, int(py / 210 * 80)))
mid = lambda b: ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)


def drop(text, rows):
    """the `+` rows named, taken out once each, in order"""
    out, want = [], list(rows)
    for l in text.splitlines():
        if want and l.split('#')[0].strip() == '+ ' + want[0]:
            want.pop(0)
        else:
            out.append(l)
    assert not want, want
    return '\n'.join(out)


def program(name):
    """-> one page of the row form"""
    name, *change = name.split('@', 1)
    text = (P.HERE / 'freeway-gap.pal').read_text()
    if name == 'nodrift':
        text = drop(text, DRIFT).replace('opens hy +cw', 'opens hy')
    elif name == 'nobox':
        text = drop(text, BOX)
    elif name[:4] in ('wide', 'both'):                             # the one fix, not in runner A's file: the chicken is in the lane's rows from about 2.4 to 7 decisions on, the drift looked at one moment
        m, k = name[4], name[5]
        new = [*DRIFT[:4], 'size w v', f'times w w -{k}', f'times v v {m}', *DRIFT[5:9], 'add g g w', 'jpos g GO'] if name[:4] == 'wide' else \
              [*DRIFT[:4], 'gap g cx @23', f'times e v {m}', 'add e g e', 'size e e', f'times f v {k}', 'add f g f', 'size f f', 'min g e f', 'add g g -4', 'jpos g GO']
        text = drop(text, DRIFT).replace('move top ny -1\n', '\n'.join('+ ' + x for x in new) + '\nmove top ny -1\n')      # wideMK: moment M, wider by K steps a step of speed; bothMK: clear at moment M and at moment K
    for c in (change[0].split('@@') if change else []):
        a, b = c.replace('_', ' ').split('=')
        assert text.count('\n' + a + '\n') == 1, (a, text.count('\n' + a + '\n'))
        text = text.replace('\n' + a + '\n', '\n' + b + '\n')
    return P.parse(text, name != 'printed')['pages'][0]


def errors():
    """look3000's errors in steps, by the true place's step inside the image token (across, down)"""
    rec, res = (json.loads(Path(f'results/exp298/free-{k}.json').read_text()) for k in ('record', 'look3000'))
    far = lambda b, x, y: max(b[0] - x, x - b[2], b[1] - y, y - b[3], 0)
    kinds = lambda *k: [t for t in rec['still'] if any(x in t['kind'] for x in k)]
    out = {}
    for a in rec['asks']:
        for r, z in zip(rec['rows'], res[a['words']]):
            if z['said'] is None:
                continue
            x, y = z['said']
            for group in (r['things'] + kinds('logo'), kinds('dash'), kinds('kerb')):      # the thing it stands on, as exp298_table.stands
                near = [(far(t['box'], x, y), i) for i, t in enumerate(group) if far(t['box'], x, y) <= 3]
                if near:
                    t = group[min(near)[1]]
                    if F.fits(a['words'], t) and t['kind'] in ('car', 'chicken', 'other chicken'):
                        mx, my = mid(t['box'])
                        out.setdefault((sx(mx) % 10, sy(my) % 10), []).append((sx(x) - sx(mx), sy(y) - sy(my)))
                    break
    return out


OFF = errors()
CELL = {(a, b): min(OFF, key=lambda k: (abs(k[0] - a) + abs(k[1] - b), k)) for a in range(10) for b in range(10)}      # an empty place takes the nearest one's
KIND = {'yellow+small': 'chicken', 'small': 'car'}


class Eyes:
    def __init__(self, seed, eyes, how):
        self.seed, self.kind, self.how, self.turn, self.n = seed, eyes, how, -1, Counter()
        self.false = int(eyes[5:]) / 100 if eyes.startswith('false') else 0
        self.noisy = eyes not in ('exact', 'pixel')
        self.look = -1

    def frame(self, f):
        """the frame's things: (words, kind, step across, step down, true middle in pixels from the frame's corner)"""
        self.turn, self.look = self.turn + 1, -1
        self.rng = random.Random(f'{self.seed} {self.turn} looks')
        if not self.turn:
            self.still = F.still(f)
        self.things = []
        for t in F.label(f) + self.still:
            m = mid(t['box'])
            x, y = sx(m[0]), sy(m[1])
            if self.noisy:
                a, b = random.Random(f'{self.seed} {self.turn} {t["kind"]} {t.get("lane")} {t.get("side")} {t["box"] if t in self.still else ""}').choice(OFF[CELL[x % 10, y % 10]])
                x, y = min(79, max(0, x + a)), min(79, max(0, y + b))
            self.things.append(((*t['near'], t['size'], t['form']), t['kind'], x, y, m))

    def missed(self):
        return self.kind == 'miss' and self.rng.random() < .05

    def __call__(self, words, t, b, l, r):
        """one look line of the row form: the list"""
        self.look += 1
        self.n[f'look {self.look}'] += 1
        fit = [z for z in self.things if set(words) <= set(z[0])]
        here = [z for z in fit if t <= z[3] <= b and l <= z[2] <= r]
        keep = [z for z in here if self.how == 'list' or z[1] == KIND['+'.join(words)]]
        out = sorted(((z[2], z[3]) for z in keep), key=lambda p: (p[1] // 10, p[0] // 10, p[1], p[0]))
        self.n[f'look {self.look}: other things in the box'] += len(here) > sum(z[1] == KIND['+'.join(words)] for z in here)
        if out and self.missed():
            self.n[f'look {self.look}: missed'] += 1
            out = []
        if not out:
            self.n[f'look {self.look}: empty'] += 1
            if self.false and self.rng.random() < self.false:
                self.n[f'look {self.look}: false place'] += 1
                away = [(z[2], z[3]) for z in fit if z not in here]
                return [self.rng.choice(away) if away and self.rng.random() < 68 / 106 else (self.rng.randrange(80), self.rng.randrange(80))]
        self.n[f'look {self.look}: more than one'] += len(out) > 1
        self.n[f'look {self.look}: more than three'] += len(out) > 3
        return out

    def find(self, view, what, box):
        """today's FIND: pixels from the view's corner. The hen is always given (its last place when missed or hidden, as exp273); of several cars in the box the nearest row"""
        self.look += 1
        self.n[f'look {self.look}'] += 1
        z = [q for q in self.things if q[1] == dict(HEN='chicken', CAR='car')[what]]
        at = lambda q: (int(q[4][0]), int(q[4][1])) if self.kind == 'pixel' else (2 * q[2] + 1, int((q[3] + .5) * 2.625))
        z = [(x - view[0], y - view[1]) for x, y in map(at, z)]
        z = [p for p in z if box[0] <= p[0] < box[2] and box[1] <= p[1] < box[3]]
        gone = bool(z) and self.missed()
        self.n[f'look {self.look}: missed'] += gone
        self.n[f'look {self.look}: empty'] += not z or gone
        if what == 'HEN':
            if z and not gone:
                self.hen = z[0]
            return (*getattr(self, 'hen', (39, 175)), int(bool(z) and not gone))
        return (*max(z, key=lambda p: p[1]), 1) if z and not gone else (0, 0, 0)


def play(job):
    arm, seed, cap = job
    prog, kind, how = arm.rsplit(':', 2)
    random.seed(seed)
    began, e, eyes = time.time(), start('freeway', seed), Eyes(seed, kind, how)
    r = dict(arm=arm, seed=seed, random_seed=seed, frames=0, score=0, done=False, turns=0, rows=0, tokens=0, looks=0, most_rows=0, no_button=0, press=Counter(), jumps=Counter())
    if prog == 'today':
        g = P.g
        p = Program((P.HERE / 'lookout-prims.pal').read_text(), lambda ms: [MOVES.index(m) for m in ms], lambda a, b: g(g(a) + g(b)), lambda a, b: g(g(a) * g(b)))
    else:
        page = program(prog)
        name = [f'{i} {op} {" ".join(a)}' for i, (_, op, a, _) in enumerate(page['rows'])]
    cells = {}
    while not r['done'] and r['frames'] < cap:
        eyes.frame(e.getScreenRGB().copy())
        if prog == 'today':
            s = p.step(cells)
            q = next(s)
            try:
                while True:
                    q = s.send(eyes.find(*q[1:]))
            except StopIteration as x:
                button = MOVES[x.value[0]]
        else:
            o = P.run(page, cells, eyes)
            cells, button = o['saved'], o['button']
            r['rows'] += o['rows']; r['tokens'] += o['tokens']; r['looks'] += len(o['looks'])
            r['most_rows'] = max(r['most_rows'], o['rows'])
            r['no_button'] += button is None
            for a, b in zip(o['way'], o['way'][1:]):
                if page['rows'][a][1][0] == 'j':
                    r['jumps'][name[a] + (' : taken' if b != a + 1 else ' : not taken')] += 1
        r['press'][str(button)] += 1
        r['turns'] += 1
        for _ in range(4):
            r['score'] += e.act(PRESS.get(button, 0))
            r['frames'] += 1
            if e.game_over():
                r['done'] = True
                break
            if r['frames'] >= cap:
                break
    r['eyes'], r['seconds'] = dict(eyes.n), round(time.time() - began, 1)
    return r


if __name__ == '__main__':
    run, game, commit, first, count, cap, arms = ARGV
    assert game == 'free', 'Pong is not built'
    path, arms = OUT / f'{run}.json', arms.split(',')
    OUT.mkdir(parents=True, exist_ok=True)
    for a in arms:                                                  # a mistyped arm stops the run before any game
        a.startswith('today:') or program(a.rsplit(':', 2)[0])
    jobs = [(a, s, int(cap)) for s in range(int(first), int(first) + int(count)) for a in arms]
    runs = []
    if path.exists():
        old = json.loads(path.read_text())
        assert old['args'] == ARGV, f'{path} holds another run: {old["args"]}'
        runs = old['runs']
        print('TAKEN UP AGAIN:', len(runs), 'games of', len(jobs), 'from', path, flush=True)
    have = {(r['arm'], r['seed']) for r in runs}
    todo = [j for j in jobs if j[:2] not in have]
    print('errors kept', sum(map(len, OFF.values())), 'in', len(OFF), 'places inside the token; mean size across, down',
          *(round(sum(abs(e[k]) for v in OFF.values() for e in v) / sum(map(len, OFF.values())), 2) for k in (0, 1)), 'games to play', len(todo), flush=True)
    slow = 0
    with Pool(3) as pool:
        while todo and time.time() - clock + 1.6 * slow < 500:       # three games at a time, so that a part ends in time
            for r in pool.map(play, todo[:3], chunksize=1):
                runs.append(r)
                slow = max(slow, r['seconds'])
                print(r['arm'], r['seed'], 'crossings', r['score'], 'frames', r['frames'], 'over' if r['done'] else 'CAP', 'rows', round(r['rows'] / r['turns'], 1), 'seconds', r['seconds'], flush=True)
            todo = todo[3:]
            tmp = path.with_suffix('.part')
            tmp.write_text(json.dumps(dict(args=ARGV, commit=commit, runs=runs)))
            tmp.replace(path)
    print('peak MB', __import__('resource').getrusage(__import__('resource').RUSAGE_SELF).ru_maxrss // 1024, 'seconds', round(time.time() - clock))
    if not todo:
        for a in arms:
            z = [r['score'] for r in runs if r['arm'] == a]
            print('MEAN', a, round(sum(z) / len(z), 2), 'of', len(z))
    print('RESUME' if todo else 'DONE')
