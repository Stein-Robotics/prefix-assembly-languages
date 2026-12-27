"""exp309: Pong played by the model with exp307/step3000.pt. New here: the look line of a played program names a field of view, and the whole frame goes in. No training. Needs a GPU (report: scripts/exp309_report.py).
Args: <run> trial                      the 200 recorded decisions of exp290's choose290 through this file's writer (exp307: 99.0% whole), then 20 turns of 12 games of the new program
      <run> record                     recorded decisions on the whole screen, the program played by Python with the game's colours (exp289_pong.record). No model
      <run> screen <sets>              random name sets on 100 recorded decisions -> results/exp309/screen.json
      <run> choose                     scripts/exp290_play.py's own `choose`: the best 12 on 300 others, the best of them on 200 fresh ones
      <run> play <first> <count> <cap> live games, resumable; result results/exp309/<run>.json
      <run> old <first> <count> <cap>  arm B: pong-save.pal, exp290's names, the screen cut by Python
What Python does: gives the whole frame; swaps the thing's name the model wrote for the field's words and numbers, which are read from the program file's LOOK line; inserts the picture and `Place:`; limits a reading to ten digits
or `none`; opens the next page with what stands in the save lines; turns the slot into a button (no legal slot: nothing). True places are used for scoring only."""
import exp307_machine as M
import json, sys, time
from pathlib import Path
from exp307_machine import H, P, K, KEEP, RULE, np, torch
import exp290_play as Y
import exp289_pong as X
Y.ARGS = M.ARGS
W, OUT = X.W, Path('results/exp309')
PROGRAM = Path('writeup/one-machine/programs/pong-save-whole.pal')
F6, SIDE, SLIPS = M.F6, 210, X.slips


def look_lines(path):
    """thing -> (words, rows, cols), rows and cols None for a plain look"""
    out = {}
    for l in path.read_text().splitlines():
        t = l.split('#')[0].split()
        if t and t[0] == 'LOOK':
            at = t.index('rows') if 'rows' in t else len(t)
            out[t[1]] = dict(words=t[2:at], rows=None, cols=None) if at == len(t) else dict(words=t[2:at], rows=(int(t[at + 1]), int(t[at + 2])), cols=(int(t[at + 4]), int(t[at + 5])))
    return out


class Writer(W.Writer):
    """exp289_page.Writer with fields. `fields`: cell of a thing -> the tokens that stand in place of its name (none: a plain look). The eye's slots end one token before the last digit, as exp307 practised.
    g['told']: place -> the thing's name asked there, where the page now shows the first word of the field"""
    fields = {}

    def propose(self, job, fixed, upto, most=1500):
        cell, reads, s = dict(job['cells']), {}, self.opening(job['cells'])
        fields = job.get('fields', self.fields)
        g = dict(s=s, first=len(s), pics=[], pix=[], asked=[], digit={}, rows=[], want=[], cell=cell, reads=reads, end=None, saved={}, told={})
        f = self.follow(cell, reads, g['saved'] if any(r[0] == 'save' for r in self.p['rows']) else None)
        try:
            x = next(f)
            while len(s) < most:
                if type(x) is tuple and x[0] == 'picture':
                    if fields.get(x[1]):
                        name = s.pop()
                        g['told'][len(s)] = name
                        s += fields[x[1]]
                    g['pics'].append((len(s), None)); g['pix'].append(job['pix'][x[1]])
                    s += self.q.v.block + self.q.place
                    x = next(f)
                    continue
                at = len(s)
                if type(x) is tuple:
                    g['digit'][at] = x[1]
                    guess = job['guess'].get(self.here, W.SEEN)[x[1]]
                    x = self.q.say[(10 if x[1] == 0 else 0) if guess is None else guess]
                    g['pics'][-1] = g['pics'][-1][0], at
                elif at - 1 in g['digit'] and len(g['pics']) == upto:
                    break
                s.append(fixed.get(at, x))
                g['asked'].append(at); g['rows'].append(self.here); g['want'].append(x)
                x = f.send(s[at])
            else:
                g['end'] = 'too long'
        except StopIteration:
            g['end'] = 'done'
        except W.Broken as e:
            g['end'] = str(e)
        return dict(g, pics=[(a, e if e is None else e - 1) for a, e in g['pics']])

    @torch.no_grad()
    def write(self, jobs, feats, room=12000, most=48):
        """exp289_page.Writer.write, the word asked at a place taken from `told` where the page shows something else"""
        out, left, say = [None] * len(jobs), list(range(len(jobs))), lambda t: self.q.v.tok.decode([t])
        st = [dict(fixed={}, sure=0, upto=1, slips=[], lost=[]) for _ in jobs]
        word = lambda g, x: g['told'].get(x, g['s'][x])
        while left:
            made = {i: self.propose(jobs[i], st[i]['fixed'], st[i]['upto']) for i in left}
            left.sort(key=lambda i: len(made[i]['s']))
            again, c = [], 0
            while c < len(left):
                some = left[c:c + most]
                while len(some) > 1 and len(some) * len(made[some[-1]]['s']) > room:
                    some.pop()
                c += len(some)
                self.passes += 1
                ask = {i: [x for x in made[i]['asked'] if x >= st[i]['sure']] for i in some}
                for i in some:
                    made[i]['spots'] = [x - 1 for x in ask[i]]
                pix = [x for i in some for x in made[i]['pix']]
                tops = H.tops(self.q, H.hidden(self.q, [self.p] * len(some), [[made[i]] for i in some], feats[pix] if pix else None, self.rule, self.drop)) if any(ask.values()) else ([],) * 3
                at = 0
                for i in some:
                    g, z, bad = made[i], st[i], None
                    for n, x in enumerate(ask[i]):
                        best, eleven, ten = (t[at + n] for t in tops)
                        got = best
                        if x in g['digit']:
                            got = self.q.say[eleven if g['digit'][x] == 0 else ten]
                            if got != best:
                                z['lost'].append([g['digit'][x], say(best)])
                        if got != word(g, x):
                            bad = x
                            if x not in g['digit']:
                                z['slips'].append([g['rows'][g['asked'].index(x)], say(word(g, x)), say(got), x])
                            break
                    at += len(ask[i])
                    keep = bad if bad is not None else len(g['s'])
                    z['fixed'] = {x: word(g, x) for x in g['asked'] if x < keep} | ({bad: got} if bad is not None else {})
                    z['sure'] = keep + (bad is not None)
                    if bad is None and g['end'] is None:
                        z['upto'] += 1
                    if bad is None and g['end'] is not None or len(z['slips']) >= 40:
                        end = g['end'] if len(z['slips']) < 40 else 'too many slips'
                        out[i] = dict(slot=g['cell'].get(self.p['slot']) if end == 'done' else None, cells=g['cell'], saved=g['saved'], reads=g['reads'], slips=z['slips'], lost=z['lost'], end=end, s=g['s'], first=g['first'])
                    else:
                        again.append(i)
            left = again
        return out


# ---- the whole screen: exp289_pong's functions with 210 rows for 160
def spot(a):
    """true places by the game's colours, in pixels of the whole frame. For scoring and for recorded decisions only"""
    s, n = W.spot(a[34:194])
    return {k: v and (v[0], v[1] + 34) for k, v in s.items()}, n


def digits(xy):
    return W.SEEN if xy is None else P.goal(xy[0] / 160, xy[1] / SIDE)


def off(d, xy):
    return None if xy is None or d[0] is None else max(abs(W.E.value(d[:3]) * 160 - xy[0]), abs(W.E.value(d[3:]) * SIDE - xy[1]))


class True_:
    """stands where the old finder stood in the games' log; X.play wants something there"""
    def __init__(self, v):
        pass

    def __call__(self, frames):
        return [{k: X.digits(x) for k, x in X.spot(a)[0].items()} for a in frames]


def set_up(whole=True):
    """exp289_pong with this checkpoint, this writer, and (whole) the program, pictures and places of the whole screen"""
    Y.set_up('save3000')
    X.OUT, X.Finder = OUT, True_
    X.slips = lambda p, rows, n=12: SLIPS(p, [dict(r, slips=[s[:3] for s in r['slips']]) for r in rows], n)      # here a slip also holds its place on the page

    def load(self, p):
        W.Writer.load(self, p)
        self.fields = {}
        for t, l in LOOKS.items():
            if whole and l['rows']:
                self.fields[p['things'][('ball', 'pad').index(t)]] = M.words(self.q, l)
    Writer.load = load

    def ready():
        q = M.machine('step3000')
        return q, Writer(q, *RULE)
    X.ready = ready
    if whole:
        LOOKS = look_lines(PROGRAM)
        W.SOURCE = PROGRAM
        part = {t: np.concatenate([F6.bag(l['words']), F6.fbag(l['rows'], l['cols']) if l['rows'] else M.NOFIELD]) for t, l in LOOKS.items()}
        X.crop, X.spot, X.digits, X.off = lambda e: e.getScreenRGB().copy(), spot, digits, off
        X.pictures = torch.no_grad()(lambda q, frames: torch.cat(M.features(q, [(a, part[t]) for a in frames for t in ('ball', 'pad')], 16)))

        def cases(self, q, group):
            self.rows = [r for r in json.loads((OUT / 'record.json').read_text()) if r['group'] == group]
            self.frames = np.load(OUT / 'record.npz')['frames']
            self.feats = X.pictures(q, [self.frames[r['frame']] for r in self.rows])
        X.Cases.__init__ = cases
        print('LOOKS', {t: (l['words'], l['rows'], l['cols']) for t, l in LOOKS.items()}, 'whole frame', flush=True)
    else:
        LOOKS = {}
    return X


def paddle(rows, cases):
    """the paddle within 2 pixels on frames where it is whole (16 rows of pixels), and partly hidden"""
    a, b = ([r for r in rows if 0 < cases[r['case']]['seen']['pad'] < 17 and (cases[r['case']]['seen']['pad'] == 16) == w] for w in (True, False))
    ok = lambda z: [X.pc([r['off_pad'] is not None and r['off_pad'] <= 2 for r in z]), len(z)]
    return dict(whole=ok(a), hidden=ok(b))


GROUPS = dict(dev=(28922, 2, 100), wide=(29400, 6, 300), fresh=(29410, 4, 200))


def old_program():
    return X.tuples(json.loads(Path('results/exp290/choose290.json').read_text())['program'])


def trial(run):
    import random
    set_up(False)
    q, w = X.ready()
    p = old_program()
    c = X.Cases.__new__(X.Cases)
    c.rows, c.frames = [r for r in json.loads(Path('results/exp290/record.json').read_text()) if r['group'] == 'fresh'], np.load('results/exp290/record.npz')['frames']
    c.feats = X.pictures(q, [c.frames[r['frame']] for r in c.rows])
    random.seed(0)
    w.load(p)
    jobs = c.jobs(p)
    rows = X.grade(p, jobs, w.write(jobs, c.feats))
    print('TRIAL 200 recorded decisions, cut frames, exp290 names:', X.brief(rows), 'slips', sum(len(r['slips']) for r in rows), 'seconds', X.took(), flush=True)


def trial_games(run):
    import random
    p = W.program(random.Random(0))
    print('program', len(p['rows']), 'rows; names not chosen', flush=True)
    X.GIVEN[0] = p
    X.play(run, 29500, 12, 40, 20)
    d = json.loads((OUT / f'{run}.json').read_text())
    z = [l for r in d['runs'] for l in r['log']]
    print('TRIAL GAMES tokens a page', min(l['length'] for l in z), max(l['length'] for l in z), 'ends', {e: sum(l['end'] == e for l in z) for e in {l['end'] for l in z}})


def screen(run, many):
    import random
    q, w = X.ready()
    out, part, rng = OUT / 'screen.json', OUT / 'screen-part.json', random.Random(28902)      # Y.choose draws its sets from the same seed
    tried = json.loads(part.read_text()) if part.exists() else []
    c, sets = X.Cases(q, 'dev'), [W.program(rng) for _ in range(many)]
    for k in range(len(tried), many):
        w.load(sets[k])
        jobs = c.jobs(sets[k])
        rows = X.grade(sets[k], jobs, w.write(jobs, c.feats))
        tried.append(dict(set=k, whole=X.pc([r['whole'] for r in rows]), brief=X.brief(rows), paddle=paddle(rows, c.rows), slips=X.slips(sets[k], rows, 5)))
        part.write_text(json.dumps(tried, default=float))
        if X.took() > 420 and k + 1 < many:
            print('RESUME')
            return
    x = [t['whole'] for t in tried]
    print('SCREEN sets', many, 'whole: mean', round(float(np.mean(x)), 1), 'sorted', sorted(x)[::-1], 'paddle whole, mean', round(float(np.mean([t['paddle']['whole'][0] for t in tried])), 1), 'ball', round(float(np.mean([t['brief']['ball_2'] for t in tried])), 1))
    out.write_text(json.dumps(dict(tried=tried), default=float))
    print('seconds', X.took(), 'peak', torch.cuda.max_memory_allocated()); print('DONE')


def choose(run):
    X.GROUPS = GROUPS
    Y.OUT, Y.set_up = OUT, lambda ck: X
    Y.choose('choose', 'screen', None)


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    run, what, a = M.ARGS[0], M.ARGS[1], [int(x) for x in M.ARGS[2:]]
    if what == 'trial':
        part = OUT / f'{run}.json'
        trial(run)
        set_up(True)
        trial_games(run)
    elif what == 'old':
        set_up(False)
        X.GIVEN[0] = old_program()
        X.play(run, *a, 20)
    else:
        set_up(True)
        if what == 'record':
            X.EXTRA[0], X.GROUPS = 29440, GROUPS
            X.record('record')
        elif what == 'screen':
            screen(run, *a)
        elif what == 'choose':
            choose(run)
        elif what == 'play':
            X.spot = lambda a: (lambda s, n: (s, dict(n, ball=[n['ball'], n['pad']])))(*spot(a))      # the log keeps both counts of pixels
            X.GIVEN[0] = X.tuples(json.loads((OUT / 'choose.json').read_text())['program'])
            X.play(run, *a, 20)
