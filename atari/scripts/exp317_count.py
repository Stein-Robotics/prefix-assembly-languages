"""exp317, drafting count: Skiing's program (PROGRAM below, the .pal form of Freeway's) played by plain Python, with exact places and with drawn reading errors, beside the simple strategies. CPU only, no model.
A LABELLED HARNESS CHECK, NEVER THE MODEL'S SCORE. Python does everything here: emulator, true places by the game's colours, answers, rows, buttons. The rows run through exp310_page.run, the arithmetic of the book included.
Args: <run> play <file> <first start> <starts> <arm+arm+...>    -> results/exp317/<file>.json and the table
      <run> write <path>                                      the program as a file
      <run> gates <arm> <seed>                                which gate is missed
      <run> check                                             (Mac) wsp/lint.py on the page, its size
Arms: nothing, left, right, random (a new button each decision); followD (steer to the gate's middle by place only, no speed, dead zone D steps, exact places);
      exact[:options]  the program with exact places;  err[:options]  with drawn errors (class Eyes; the rates are assumptions put together from exp311, not played ones)
Options, joined by commas: k= weight of the speed (6), d= dead zone (2), cap= most distance (8), r0= r1= rows of the gate's field (22, 60), fav= which of two fits is named (any, left, right), far= none= empty= off= rates of Eyes, every= frames a decision (8)"""
import json, random, sys, time, zlib
from pathlib import Path
sys.path[:0] = ['scripts', 'wsp']
OUT = Path('results/exp317')
RED, BLUE = (214, 92, 92), (66, 72, 200)
PROGRAM = """# exp317: Skiing on one page. Steer to the middle of the next gate; brake by the skier's own speed across, which is weighed more than the place.
every 8
page ski
opens w1 w2 w3 u n
# slot 1 = LEFT, 2 = nothing, 3 = RIGHT; a missing place leaves it at 2
set slot 2
# the skier: always at rows 15 to 22
look red medium rows 1 2 2 6 cols 0 0 7 9
digit x1 1 right 1
digit x2 1 right 2
# a flag of the next gate: from the skier's feet to one gate's distance below
look blue small rows 2 2 6 0 cols 0 0 7 9
digit a1 1 right 1
digit a2 1 right 2
digit a3 1 down 2
# no skier or no flag found: nothing to steer by, but a skier who stands still would get the same picture and the same answer for ever
add j x1 1
jnot j BACK
add j a1 1
jnot j BACK
# the flag stands on the same row as at the last decision: the skier has turned across the slope and stands still
flip m w3
add g a3 m
size g g
flip g g
add g g 1
jpos g BACK
# he moves
set n 0
# is there another one 8 steps or more to its right? (a gate is 16 steps wide)
set l1 a1
add l2 a2 8
add j l2 -9
jnot j FIT
add l2 l2 -10
add l1 l1 1
FIT: add j l1 -7
jnot j ASK
set l1 7
ASK: look blue small rows 2 2 6 0 cols l1 l2 7 9
digit b1 1 right 1
digit b2 1 right 2
# side: 8 steps to the right of flag a, unless the second answer does not lie about 16 steps from it
set side -8
# no second flag: a is the right one, and nothing is computed on `none`
add j b1 1
jnot j MID
flip m a1
add g b1 m
times g g 10
flip m a2
add t b2 m
add g g t
add g g -17
size g g
flip g g
add g g 4
jnot g MID
set side 8
MID: flip m x1
add q a1 m
times q q 10
flip m x2
add t a2 m
add q q t
add q q side
# at most 8 steps count
add j q -8
jnot j LOW
set q 8
LOW: add j q 8
jpos j MOVE
set q -8
# steps moved since the last decision
MOVE: flip m w1
add v x1 m
times v v 10
flip m w2
add t x2 m
add v v t
# the last move that was not 0 is kept
size z v
jnot z SAME
set u v
SAME: times v v -6
add q q v
# press against what is left over
add j q -2
jnot j NOT
set slot 3
NOT: flip m q
add j m -2
jnot j GO
set slot 1
GO: jpos slot SAVE
# lost, or standing still across the slope: turn against the last move, seven times; if that did not help, the other way
BACK: add n n 1
add j n -7
jnot j TURN
flip u u
set n 0
TURN: set slot 1
jpos u SAVE
set slot 3
SAVE: save x1 w1
save x2 w2
save a3 w3
save u u
save n n
end
"""


def program(o):
    s = PROGRAM if o['still'] else PROGRAM.replace('jpos g BACK\n', '')
    s = s.replace('times v v -6', f'times v v -{o["k"]}').replace('add j q -2\n', f'add j q -{o["d"]}\n').replace('add j m -2\n', f'add j m -{o["d"]}\n')
    s = s.replace('rows 2 2 6 0', f'rows {o["r0"] // 10} {o["r0"] % 10} {o["r1"] // 10} {o["r1"] % 10}')
    return s.replace('add j q -8', f'add j q -{o["cap"]}').replace('set q 8', f'set q {o["cap"]}').replace('LOW: add j q 8', f'LOW: add j q {o["cap"]}').replace('set q -8', f'set q -{o["cap"]}')


def options(text):
    o = dict(k=6, d=2, cap=8, r0=22, r1=60, fav='any', far=.03, none=.05, empty=.69, off=.5, every=8, still=1)
    for x in filter(None, text.split(',')):
        a, b = x.split('=')
        o[a] = b if a == 'fav' else float(b) if a in ('far', 'none', 'empty', 'off') else int(b)
    return o


TRACE, RAM = None, []


def new(seed):
    import ale_py as ale
    ale.ALEInterface.setLoggerMode(ale.LoggerMode.Error)
    e = ale.ALEInterface()
    e.setInt('random_seed', seed); e.setInt('frame_skip', 1); e.setFloat('repeat_action_probability', .25)
    e.loadROM(str(Path(ale.__file__).parent / 'roms' / 'skiing.bin'))
    return e


def things(f):
    """true places by colour, in steps: the skier, and the flags whose middle is on the slope"""
    import numpy as np
    at = lambda a, b, w: min(79, max(0, int((a + b + 1) / 2 / w)))
    y, x = np.where((f[30:72] == RED).all(-1))
    ski, out, m = (at(int(x.min()), int(x.max()), 2), at(int(y.min()) + 30, int(y.max()) + 30, 2.625)) if len(x) else None, [], (f == BLUE).all(-1)
    ys = np.where(m.any(1))[0]
    for g in np.split(ys, np.where(np.diff(ys) > 6)[0] + 1) if len(ys) else []:
        xs = np.where(m[g[0]:g[-1] + 1].any(0))[0]
        out += [(at(int(h[0]), int(h[-1]), 2), at(int(g[0]), int(g[-1]), 2.625)) for h in np.split(xs, np.where(np.diff(xs) > 3)[0] + 1)]
    return ski, out


class Eyes:
    """answers to a look. err: a thing there: `none` 5%, far off 3%, else 1 step off across in half (right four times in five, as exp311's flags). An empty field: `none` 69% (exp307), else a flag outside the field in two of three, else any place"""
    def __init__(self, o, err, rng):
        self.o, self.err, self.rng = o, err, rng

    def __call__(self, words, b):
        r, o = random.Random(f'{self.rng} {self.frame} {words} {b}'), self.o      # the same picture gets the same answer, as from the model
        ski, flags = self.now
        have = [ski] if 'red' in words and ski else [] if 'red' in words else sorted(flags)
        there = [z for z in have if b[0] <= z[1] <= b[1] and b[2] <= z[0] <= b[3]]
        any_place = lambda: (r.randint(b[2], b[3]) if b[2] <= b[3] else b[2], r.randint(b[0], b[1]))
        if not there:
            if not self.err or r.random() < o['empty']:
                return None
            return r.choice(have) if have and r.random() < .67 else any_place()
        z = there[0] if o['fav'] == 'left' else there[-1] if o['fav'] == 'right' else r.choice(there)
        if self.err:
            u = r.random()
            if u < o['none']:
                return None
            if u < o['none'] + o['far']:
                return any_place()
            if r.random() < o['off']:
                z = min(79, max(0, z[0] + (1 if r.random() < .8 else -1))), z[1]
            if r.random() < o['off']:
                z = z[0], min(79, max(0, z[1] + r.choice((-1, 1))))
        return z


def one(arm, seed):
    import exp310_page as T
    kind, _, rest = arm.partition(':')
    o = options(rest)
    e, rng = new(seed), random.Random(f'{seed} {arm}')
    page = T.parse(program(o))[0]
    eyes, held, n, s, t, fined, clock = Eyes(o, kind == 'err', f'{seed} {arm}'), {}, {}, 0, 0, None, time.time()
    for _ in range(random.Random(seed).randrange(31)):
        s += e.act(0); t += 1
    d = 0
    while not e.game_over() and t < 20000:
        slot = dict(nothing=2, left=1, right=3).get(kind)
        if kind == 'random':
            slot = rng.choice((1, 2, 3))
        elif slot is None:
            f = e.getScreenRGB(); eyes.now, eyes.frame = things(f), zlib.crc32(f[30:180].tobytes())
            if kind.startswith('follow'):
                ski, z = eyes.now
                z = sorted(a for a in z if o['r0'] <= a[1] <= o['r1'])
                q = z[0][0] + 8 - ski[0] if ski and z else 0
                slot = 2 if abs(q) <= int(kind[6:]) else 3 if q > 0 else 1
            else:
                cell, saved, _, _ = T.run(page, {c: v for c, (v, at) in held.items() if d - at <= 1}, eyes)
                held |= {c: (v, d) for c, v in saved.items()}
                slot = cell['slot']
                if TRACE is not None:
                    RAM.append((d, e.getRAM().copy(), eyes.now, f.copy()))
                    TRACE.append((d, t, eyes.now[0], eyes.now[1][:4], {k: cell.get(k) for k in ('x1', 'x2', 'a1', 'a2', 'a3', 'b1', 'b2', 'w3', 'q', 'v', 'u', 'n', 'slot')}))
        n[slot] = n.get(slot, 0) + 1
        d += 1
        for _ in range(o['every']):
            r = e.act({1: 4, 3: 3}.get(slot, 0)); s += r; t += 1
            fined = -r // 500 if r <= -500 else fined
            if e.game_over():
                break
    return dict(arm=arm, seed=seed, score=s, frames=t, missed=fined, over=bool(e.game_over()), decisions=d, slots=n, seconds=round(time.time() - clock, 1))


def table(runs):
    for a in dict.fromkeys(r['arm'] for r in runs):
        z = [r for r in runs if r['arm'] == a]
        v, m = [r['score'] for r in z], [r['missed'] or 0 for r in z]
        mean = sum(v) / len(v)
        se = (sum((x - mean) ** 2 for x in v) / max(1, len(v) - 1) / len(v)) ** .5
        print('TABLE', a.ljust(26), 'games', len(z), 'over', sum(r['over'] for r in z), 'score', round(mean), 'se', round(se), 'worst', round(min(v)), 'best', round(max(v)), 'gates missed', round(sum(m) / len(m), 2),
              'frames', round(sum(r['frames'] for r in z) / len(z)), 'decisions', round(sum(r['decisions'] for r in z) / len(z)), flush=True)


def check():
    import lint as N, exp310_page as T
    p = T.parse(PROGRAM)[0]
    prog = []
    for i, (op, a) in enumerate(p['rows']):
        l = [k for k, v in p['at'].items() if v == i]
        prog.append([l, *(('set', 'seen', '0') if op == 'look' else ('set', a[0], 'seen') if op == 'digit' else ('set', 'kept', a[0]) if op == 'save' else (op, *a))])
    out, facts = N.lint_program(json.loads(Path('languages/arcade53.json').read_text()), prog, p['opens'], ['w1', 'w2'])
    looks = sum(op == 'look' for op, _ in p['rows'])
    print('LINT', {k: v for k, v in facts.items() if k != 'furthest_reads'}, 'longest page with the looks', facts['longest_page'] + looks * 82)
    for x in out:
        print('  ', *x)


if __name__ == '__main__':
    what = sys.argv[2]
    if what == 'check':
        check()
    elif what == 'trace':                                          # <run> trace <arm> <seed> <from decision> <decisions>
        TRACE = []
        print({k: v for k, v in one(sys.argv[3], int(sys.argv[4])).items()})
        for x in TRACE[int(sys.argv[5]):][:int(sys.argv[6])]:
            print(*x[:4], ' '.join(f'{k}{v}' for k, v in x[4].items()))
    elif what == 'gates':                                          # <run> gates <arm> <seed>: the byte that counts the gates still to pass (it falls by one, 20 or less in all), and where the skier was when it stayed
        TRACE = []
        print(one(sys.argv[3], int(sys.argv[4])))
        for b in range(128):
            v = [int(r[b]) for _, r, *_ in RAM]
            step = [(RAM[i][0], v[i - 1], v[i], RAM[i][2][0], [z for z in RAM[i - 1][2][1] if z[1] < 30]) for i in range(1, len(v)) if v[i] != v[i - 1]]
            if 15 <= len(step) <= 22 and len({b - a for _, a, b, *_ in step}) <= 3:
                print('BYTE', b)
                for x in step:
                    print('  ', *x)
    elif what == 'sheet':                                          # <run> sheet <arm> <seed> <decision,decision,...>: frames side by side
        import numpy as np
        from PIL import Image
        TRACE = []
        one(sys.argv[3], int(sys.argv[4]))
        Image.fromarray(np.concatenate([RAM[int(k)][3] for k in sys.argv[5].split(',')], 1)).resize((160 * 2 * len(sys.argv[5].split(',')), 420), 0).save(OUT / 'sheet.png')
    elif what == 'write':
        Path(sys.argv[3]).write_text(PROGRAM)
    else:
        name, first, count, arms = sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
        OUT.mkdir(parents=True, exist_ok=True)
        path, runs = OUT / f'{name}.json', []
        for a in arms.split('+'):
            mine = [one(a, s) for s in range(first, first + count)]
            runs += mine
            table(mine)
            path.write_text(json.dumps(runs))
        print('DONE')
