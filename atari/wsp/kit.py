"""The kit: the current machine (exp288 `look3000`, exp290 `save3000`) behind one plain interface, so that an experiment is settings and not a new script. notes/kit.md says how to use it.
It WRAPS the proven scripts (exp288_page, exp288_look and what they import); it does not copy them. Where it adds something of its own, the docstring says NEW. First runs: 24 December 2026, see notes/kit.md for what they verified.
Needs a GPU (it loads the model's code on import). Import it before reading sys.argv: the scripts underneath change sys.argv when they are imported; your own arguments are in kit.ARGS.

    q = kit.machine('exp288/look3000')            the frozen model with a checkpoint: book, line slots, reader's slots, look and take (and save, if the checkpoint has it)
    kit.card(q, res, 'fast')                      the scorecard's sections (scripts/scorecard.py is the command)
    kit.train(name, steps, seed, start, folder, ...)      exp288's practice loop with settings; resumes by the same command
    kit.program, kit.page, kit.check, kit.plain   pages (exp288_page)
    kit.readings, kit.settle, kit.ask             the model's own answers at look lines; every word asked on given text

WHAT PYTHON DOES at a look line (the harness; fixed rules, none knows the game; kit.HARNESS has the words that go beside every score):
  1. after the model has written `<line name> look <thing>`, Python inserts the picture (start, 64 image tokens, end) and the word `Place:`;
  2. the picture's 64 tokens come from the image encoder, run on the WHOLE picture it was handed, with the description of <thing> in its slots. Python turns the thing's name into the description by the program's list;
  3. a copy of the reader's 16 slots stands beside the picture, its keys turned to the picture's place on the page;
  4. slot rule of the checkpoint (`apart`, `own`): the 16 front slots are hidden from the picture and its answer; the copy is seen only by the picture and its answer;
  5. `drop`: a new picture replaces the last one (its tokens and slots are no longer seen);
  6. when scoring, the answer's words are chosen among the ten digits (the first among them and `none`); whether another word of the whole vocabulary was ahead is counted (`forced`)."""
import json, os, random, sys, time, traceback
from pathlib import Path
CLOCK, ARGS = time.time(), sys.argv[1:]
_root = Path(__file__).resolve().parents[1]
for _p in (str(_root), str(_root / 'scripts')):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import exp288_page as H                                            # exp284_joint, first in this chain, puts its own words into sys.argv
import exp288_look as L
from exp288_page import P, Q, G, E, R, S, J, KEEP, load, np, torch, F, Pool, A, D
from exp284_joint import errors, fix, split, whole
from exp271_model import ROOT
PROVEN = dict(digits=L.digits, look_score=L.look_score, cases_of=L.cases_of, brief=L.brief, practice=L.practice, score=L.score, chosen=L.chosen, program=H.program, places=H.PLACES, settle=H.settle, weight=H.weight,
              look=H.Look, features=Q.features, shots=G.shots, draw=R.draw)
program, page, check, plain, hidden, tops, pong_look = H.program, H.page, H.check, H.plain, H.hidden, H.tops, H.pong_look
pc = lambda x: round(100 * float(np.mean(x)), 1) if len(x) else None
BUCKETS = (300, 600, 900, 1200)                                    # places on the page: 0-299, 300-599, 600-899, 900-1199, 1200 and beyond
bucket = lambda x: sum(x >= b for b in BUCKETS)

HARNESS = {
    'look line': 'Python inserts the picture and `Place:` after `look <thing>`, turns the thing\'s name into a description by the program\'s list, turns the reader\'s slots to the picture\'s place, hides slots by the checkpoint\'s rule, '
                 'removes the last picture when a new one comes. The model writes each digit; Python lets it choose only among the ten digits (and `none` first).',
    'long': 'Made-up scenes, whole picture. Random programs of 60 to 74 lines with one to three look lines (exp288\'s own cases, seed 28802). Every other word is asked on the text that follows from the model\'s own digits: right text, not free running.',
    'alone': 'Made-up scenes, whole picture, the reader\'s own short page: picture, `Place:`, nothing else; Pong\'s program loaded. Fixed scenes of the scorecard (seed 2412), three things that are there and one that is not.',
    'frames': 'Recorded Pong frames, CUT BY PYTHON to rows 34 to 194 before the model sees them (exp283_look.recorded; a cardinal sin, notes/goal.md: named here, not fixed). pong-ask.pal, one name set, made-up opening cells. '
              'Truth from the game\'s own colours; things the grader did not find count as absent and nobody has looked at them.',
    'decisions': 'No picture on these pages: computing only. The cells at the top were recorded by Python\'s old finder on a cut screen (Pong `VIEW 0 34 160 194`, Freeway `VIEW 8 14 160 196`; all of Freeway\'s places are Python\'s). '
                 'Every word asked on right text; a decision counts only if every word is right. 24 random name sets (seed 28200), the first 10 development decisions each; name sets are not chosen.',
    'tokens': 'Place = number of the written token on its page. Look pages: the pages of the rows above, as the model\'s own digits made them. `digits of a reading`: the digit chosen (among ten digits and `none`) is also the best word of the whole vocabulary.',
}


# ---- the machine
class Machine(H.Look):
    """exp288_page.Look, taking what a checkpoint needs from the checkpoint: the slot rule, whether a new picture replaces the last, whether the `save` part is there.
    PARTS: description parts of the image encoder; those the checkpoint does not have start at zero (NEW). WORD: what Python inserts after a picture in program pages, if not `Place:` (NEW)"""
    PARTS, WORD = 0, None

    def __init__(self, ck):
        H.SAVES[0] = H.SAVES[0] or ('look' in ck and ck['look'].shape[2] == 3)
        have = ck['visp'].shape[0]
        if self.PARTS > have:
            ck = dict(ck, visp=torch.cat([ck['visp'], torch.zeros(self.PARTS - have, *ck['visp'].shape[1:], dtype=ck['visp'].dtype, device=ck['visp'].device)]))
        super().__init__(ck)
        self.rule, self.drop = tuple(ck.get('rule', ('apart', 'own'))), bool(ck.get('drop', True))
        self.about = dict(step=ck.get('step'), planned=ck.get('planned'), start=ck.get('start'), rule=list(self.rule), drop=self.drop, save_part=bool(H.SAVES[0]), parts=int(self.visp.shape[0]))
        if self.WORD:
            self.place = self.v.enc(self.WORD)


def machine(checkpoint, parts=0, word=None):
    """checkpoint: `exp288/look3000` (under work/kept) or a path to a .pt file. Loads the frozen model once; about 1 GB of GPU"""
    path = Path(checkpoint)
    path = path if path.suffix == '.pt' and path.exists() else KEEP / f'{checkpoint}.pt'
    Machine.PARTS, Machine.WORD = parts, word
    q = Machine(load(path))
    q.about['file'] = str(path)
    return q


def features(q, need, few=8):
    """exp283_look.features: [(scene, which description)] -> 64 image tokens each. NEW: a description shorter than the encoder's list of parts is filled with zeros"""
    n = q.visp.shape[0]
    if all(len(s[1][k][0]) == n for s, k in need):
        return PROVEN['features'](q, need, few)
    wide = lambda b: np.concatenate([b, np.zeros(n - len(b), np.float32)])
    return PROVEN['features'](q, [((s[0], {k: (wide(s[1][k][0]),)}), k) for s, k in need], few)


class proven:
    """for a while, the names of exp288 as they were when the kit was imported: the scorecard's rows are always measured with them, whatever an experiment has put in their place.
    (Q.features becomes the kit's, which is exp283's own unless the machine has more description parts than a scene names.)"""
    def __enter__(self):
        names = [(L, 'digits', PROVEN['digits']), (L, 'look_score', PROVEN['look_score']), (L, 'cases_of', PROVEN['cases_of']), (L, 'brief', PROVEN['brief']), (H, 'program', PROVEN['program']),
                 (H, 'PLACES', PROVEN['places']), (H, 'settle', PROVEN['settle']), (G, 'shots', PROVEN['shots']), (Q, 'features', features)]
        self.mine = [(o, k, getattr(o, k)) for o, k, _ in names]
        for o, k, v in names:
            setattr(o, k, v)

    def __exit__(self, *_):
        for o, k, v in self.mine:
            setattr(o, k, v)


# ---- scoring: what the scorecard measures
def words_of(scene, k):
    """the words of a description, e.g. ['white', 'tiny']"""
    return [S.PARTS[j] for j in np.flatnonzero(np.asarray(scene[1][k][0])[:len(S.PARTS)])]


def tally(kept, into=None):
    """kept: what settle gave back, [(page, best word at every asked place, ...)] -> {kind of token: [[right, all] for each bucket of BUCKETS]}. NEW (the counting; the pass is exp288's)"""
    t = {} if into is None else into
    for g, best, *_ in kept:
        for a, x in enumerate(g['spots']):
            c = t.setdefault(str(g['kind'][x - g['first'] + 1]), [[0, 0] for _ in range(len(BUCKETS) + 1)])[bucket(x + 1)]
            c[0] += int(best[a] == g['s'][x + 1]); c[1] += 1
    return t


def spied(fn):
    """runs fn and keeps what every call of exp288_page.settle gave back -> fn's result, [(page, best words, readings, forced)]"""
    kept, real = [], H.settle

    def spy(*a, **k):
        out = real(*a, **k)
        kept.extend(out)
        return out
    H.settle = spy
    try:
        return fn(), kept
    finally:
        H.settle = real


@torch.no_grad()
def looks(q, cases, number=None):
    """exp288_look.look_score, unchanged, on cases [(program, scene, {thing: description}, page seed, opening cells or None)]: the model reads at every look line, digit after digit.
    -> its result (a row a look, a row a page, words by kind), with the description's words on every look and, NEW, every written word by kind and place (`tokens`). number: case -> page number in the result"""
    assert q.place == q.v.enc('Place:'), 'this row is for the look line that answers six digits after `Place:`; a machine with another word there is scored by kit.readings'
    with proven():
        z, kept = spied(lambda: L.look_score(q, cases, q.rule, q.drop))
    for l in z['looks']:
        c = cases[l['page']]
        l['parts'] = words_of(c[1], c[2][l['thing']])
    for x in z['looks'] + z['pages']:
        x['page'] = x['page'] if number is None else number[x['page']]
    z['tokens'] = tally(kept)
    a = [int(sum(v[i] for v in z['words'].values())) for i in (0, 1)]
    b = [sum(c[i] for k, t in z['tokens'].items() if k != 'digit' for c in t) for i in (0, 1)]
    assert a == b, ('the kit counts written words otherwise than exp288_look.look_score', a, b)
    return z


@torch.no_grad()
def reader(q, n, pool, seed=2412):
    """the reader alone on its own short page (exp288_look.alone): n made-up scenes, each asked for three things that are there and one that is not. A longer run holds the shorter one's scenes"""
    game = fix(json.loads((ROOT / 'naming-pong.json').read_text())['program'])
    with proven():
        scenes = list(G.ahead(pool, [(seed * 10 ** 6 + i, i // 40) for i in range(n)]))
        need = [(s, k) for s in scenes for k in range(4)]
        rows = L.alone(q, need, game, q.rule)
    return [dict(r, scene=i // 4, which=i % 4, parts=words_of(*need[i])) for i, r in enumerate(rows)]


@torch.no_grad()
def decisions(q, game, sets=24, each=10):
    """recorded decisions as exp288 scored them (exp284_joint.errors): `sets` random name sets, the first `each` development decisions. -> whole decisions in % a name set, the wrong words, and, NEW, every word by kind and place"""
    r, some = random.Random(28200), split(game)[1][:each]
    out = dict(whole=[], wrong=[], tokens={})
    try:
        for _ in range(sets):
            p, cells = R.real_program(game, r)
            bad = errors(q.w, p, cells, some)
            out['whole'].append(whole(bad, len(some))); out['wrong'].append(bad)
            miss = {(b[0], b[1]) for b in bad}
            for i in some:
                _, first, kind, _ = q.m.page_run(random.Random(0), p, cells[i])
                for a, k in enumerate(kind):
                    c = out['tokens'].setdefault(str(k), [[0, 0] for _ in range(len(BUCKETS) + 1)])[bucket(first + a)]
                    c[0] += int((int(i), a) not in miss); c[1] += 1
    finally:
        q.m.prefix = q.together                                    # exp271's Writer.load puts one program's prefix in its place
    return out


def recorded_frames(q, step=1):
    """exp288's recorded Pong frames in pong-ask.pal (exp283_look.recorded plays 4 starts at random and CUTS rows 34 to 194). -> cases, their numbers in exp288's list"""
    _, c = Q.recorded(q, H.pong_look(random.Random(28304)))
    return c[::step], list(range(0, len(c), step))


def merge(a, b):
    """two results of `looks`, one after the other"""
    if not a:
        return b
    for k in ('looks', 'pages'):
        a[k] += b[k]
    for k, v in b['words'].items():
        a['words'][k] = [x + y for x, y in zip(a['words'].get(k, [0, 0]), v)]
    for k, t in b['tokens'].items():
        a['tokens'][k] = [[x[0] + y[0], x[1] + y[1]] for x, y in zip(a['tokens'].get(k, [[0, 0]] * len(t)), t)]
    return a


SIZES = {'fast': dict(long=100, alone=160, frames=6, sets=24, each=10), 'full': dict(long=300, alone=480, frames=1, sets=24, each=10), 'try': dict(long=6, alone=8, frames=60, sets=3, each=4)}
SECTIONS = ('long', 'alone', 'pong', 'freeway', 'frames')
GUESS = dict(long=60, alone=45, pong=45, freeway=60, frames=70)     # seconds a piece, a cautious first guess (measured on the RTX 3080, fast: 4, 7, 3, 4, 4); afterwards res['seconds'] is used


def card(q, res, mode='fast', sections=SECTIONS, keep=None, limit=470, chunk=50):
    """The scorecard's sections that `res` does not hold yet, as many as fit in this hold of the GPU (the launcher stops a part after 530 seconds). keep(): called after every piece, to write `res` down.
    res['done'] is set when all are there. A section that fails is recorded with its error and the others are still scored. Fixed items for every checkpoint: see SIZES and the seeds in each function"""
    size, spent = SIZES[mode], res.setdefault('seconds', {})
    assert res.setdefault('mode', mode) == mode, 'this result file was begun in another mode'
    res.update(harness=HARNESS, buckets=list(BUCKETS), machine=q.about, sizes=size)
    made, ran = {}, []

    def fits(k):
        """the first piece of a hold always runs, or a slow piece would never be tried"""
        return not ran or time.time() - CLOCK + 1.5 * spent.get(k + ', longest piece', GUESS.get(k, 60)) < limit

    def timed(k, fn):
        t = time.time()
        out = fn()
        t = round(time.time() - t, 1)
        spent[k], spent[k + ', longest piece'] = round(spent.get(k, 0) + t, 1), max(t, spent.get(k + ', longest piece', 0))
        print('CARD', k, 'seconds', t, 'since the start', round(time.time() - CLOCK), 'GPU', round(torch.cuda.max_memory_allocated() / 1e9, 1), flush=True)
        return out

    def piece(k):
        """-> True when the section is complete"""
        random.seed(f'{k} {res.get(k, {}).get("upto", 0)} {res.get("draw", 0)}')       # the order of the line slots in the prefix is drawn from the global `random` at every pass: the same draws for every checkpoint
        if k == 'long':
            z = res.setdefault(k, dict(upto=0, of=size['long']))
            if 'cases' not in made:
                made['cases'] = timed('long, making the cases', lambda: PROVEN['cases_of']('long', size['long'], 28802, pool))
            a, b = z['upto'], min(z['upto'] + chunk, size['long'])
            new = timed(k, lambda: looks(q, made['cases'][a:b], list(range(a, b))))
            res[k] = dict(merge({x: z[x] for x in ('looks', 'pages', 'words', 'tokens')} if a else {}, new), upto=b, of=size['long'])
            return b == size['long']
        if k == 'alone':
            res[k] = dict(rows=timed(k, lambda: reader(q, size['alone'], pool)))
        elif k in ('pong', 'freeway'):
            res[k] = timed(k, lambda: decisions(q, k, size['sets'], size['each']))
        elif k == 'check':                                         # try runs only: the general settle against exp288's
            if 'cases' not in made:
                made['cases'] = PROVEN['cases_of']('long', size['long'], 28802, pool)
            res[k] = timed(k, lambda: same_as_proven(q, made['cases'][:6]))
        elif k == 'frames':
            c, number = recorded_frames(q, size['frames'])
            res[k] = dict(timed(k, lambda: looks(q, c, number)), step=size['frames'])
        return True
    with proven():                                                 # also for the pool: its workers must hold exp283's own scene maker
        pool = Pool(3)
        try:
            for k in sections:
                while not res.get(k, {}).get('done'):
                    if not fits(k):
                        return res
                    try:
                        if piece(k):
                            res[k]['done'] = True
                    except Exception as e:
                        traceback.print_exc()
                        print('SECTION FAILED', k, repr(e)[:300], flush=True)
                        res[k] = dict(res.get(k) or {}, done=True, error=repr(e)[:300])
                    ran.append(k)
                    if keep:
                        keep()
            res['done'] = True
        finally:
            pool.terminate()
    return res


# ---- NEW, for look lines that answer other things than six digits. Check `settle` against exp288's on the old line first: scripts/scorecard.py <checkpoint> try
@torch.no_grad()
def settle(q, jobs, feats, values=tuple(range(10)), size=6, rule=None, drop=None, room=9000):
    """exp288_page.settle for answers of `size` numbers of the book out of `values`; the first may be `none`, then the answer is that one word. With the defaults it must give exactly what exp288's gives.
    jobs: dict(prog, build: {look row: answer} -> page, goal: {look row: answer}, only first guesses). An answer is a list of `size` values, or [None] * size.
    -> for each job (page, best word at every asked place, {look row: answer}, {look row: words of the answer that were not the best word of the whole vocabulary})"""
    rule, drop = q.rule if rule is None else rule, q.drop if drop is None else drop
    values = list(values)
    tok, NONE, at_, zero = [q.m.sym[R.AT[v]] for v in values] + [q.m.none], len(values), {v: i for i, v in enumerate(values)}, values.index(0)
    out, left = [None] * len(jobs), list(range(len(jobs)))
    reads = [{r: list(x) for r, x in j['goal'].items()} for j in jobs]
    sure = [dict.fromkeys(j['goal'], 0) for j in jobs]
    for turn in range(80):
        if not left:
            break
        made = {i: jobs[i]['build'](reads[i]) for i in left}
        left.sort(key=lambda i: len(made[i]['s']))
        c, again = 0, []
        while c < len(left):
            some = left[c:c + 48]
            while len(some) > 1 and len(some) * len(made[some[-1]]['s']) > room:
                some.pop()
            c += len(some)
            pix = [f for i in some for f in made[i]['pix']]
            best, first, later = [], [], []
            for x in H.hidden(q, [jobs[i]['prog'] for i in some], [[made[i]] for i in some], feats[pix] if pix else None, rule, drop).split(1024):
                z = F.linear(x, q.full).float()
                best += z.argmax(-1).tolist()
                z = z[:, tok]
                first += z.argmax(-1).tolist(); later += z[:, :NONE].argmax(-1).tolist()
            at = 0
            for i in some:
                g = made[i]
                n = len(g['spots'])
                b, e, t = best[at:at + n], first[at:at + n], later[at:at + n]
                at += n
                spot, bad, forced = {x: k for k, x in enumerate(g['spots'])}, False, {}
                for r, (_, last) in zip(g['looks'], g.get('asked', g['pics'])):
                    told = reads[i][r]
                    n_ = 1 if told[0] is None else size
                    ks = [spot[last - n_ + j] for j in range(n_)]
                    got = [e[ks[0]]] + [t[k] for k in ks[1:]]
                    have = [NONE if x is None else at_[x] for x in told[:n_]]
                    got[:sure[i][r]] = have[:sure[i][r]]
                    forced[r] = sum(b[k] != tok[y] for k, y in zip(ks, got))
                    if got != have:
                        j = next(j for j in range(n_) if got[j] != have[j])
                        new = have[:j] + got[j:]
                        sure[i][r] = j + 1
                        reads[i][r] = [None] * size if new[0] == NONE else [values[y] for y in (new + [zero] * size)[:size]]
                        bad = True
                        break
                    sure[i][r] = n_
                if bad:
                    again.append(i)
                else:
                    out[i] = g, b, {r: reads[i][r] for r in g['looks']}, forced
        left = again
    assert not left, 'answers did not settle'
    return out


@torch.no_grad()
def same_as_proven(q, cases):
    """`settle` with its defaults against exp288_page.settle, on look pages of the old line. -> looks, how many got the same six digits.
    The line slots stand in the prefix in an order drawn from Python's global `random` at every pass, and near ties fall with it; so the draws are made the same for both.
    `unseeded`: exp288's own settle run once more with other draws, to show how much that order alone moves"""
    state = random.getstate()
    with proven():
        random.seed(288)
        a = L.look_score(q, cases, q.rule, q.drop)
        c = L.look_score(q, cases, q.rule, q.drop)
        H.settle = lambda q_, jobs, feats, rule, drop: settle(q_, jobs, feats, rule=rule, drop=drop)
        random.seed(288)
        b = L.look_score(q, cases, q.rule, q.drop)
    random.setstate(state)
    one, two, three = ({(l['page'], l['row']): l['read'] for l in z['looks']} for z in (a, b, c))
    return dict(looks=len(one), same=sum(two.get(k) == d for k, d in one.items()), other_looks=len(set(two) - set(one)), unseeded_same=sum(three.get(k) == d for k, d in one.items()))


@torch.no_grad()
def readings(q, cases, answer, values, size, piece=100):
    """exp288_look.look_score's reading half, for any look line (NEW). cases: [(program, scene, {thing: description}, page seed, opening cells or None)]; answer(scene, description) -> the right answer, as `settle` takes it.
    -> looks: a row a look (page, row, thing, nth, at: place of the picture, read, true, forced, parts); tokens: every written word by kind and place, on the text that follows from the model's own answers"""
    rows, kept = [], []
    for c in range(0, len(cases), piece):
        some = range(c, min(c + piece, len(cases)))
        need = [(i, k) for i in some for k in sorted(set(cases[i][2].values()))]
        feats, where = features(q, [(cases[i][1], k) for i, k in need]), {x: a for a, x in enumerate(need)}
        jobs = []
        for i in some:
            p, sc, which, seed, cells = cases[i][:5]
            jobs.append(dict(prog=p, goal={r: answer(sc, which[x[2][1]]) for r, x in enumerate(p['rows']) if x[0] == 'look'},
                             build=lambda reads, p=p, seed=seed, cells=cells, px={t: where[i, k] for t, k in which.items()}: H.page(q, random.Random(seed), p, None, values=cells, reads=reads, pix=px)))
        out = settle(q, jobs, feats, values, size)
        kept += out
        for i, (g, _, reads, forced) in zip(some, out):
            p, sc, which = cases[i][:3]
            for nth, (r, d) in enumerate(reads.items()):
                t = p['rows'][r][2][1]
                rows.append(dict(page=i, row=r, thing=t, nth=nth, at=g['pics'][nth][0], read=d, true=answer(sc, which[t]), forced=forced[r], parts=words_of(sc, which[t])))
    return dict(looks=rows, tokens=tally(kept))


@torch.no_grad()
def ask(q, pages, feats=None, room=9000):
    """every word of finished pages asked on the given text, one pass (the packing of exp288_check.lines; NEW as a function). pages: [(program, page)], page as kit.page or kit.plain gives it; feats: features of all pictures, each page's `pix` pointing into them.
    -> tokens by kind and place (as `tally`), and for each page the best word at every asked place"""
    order, best, c = sorted(range(len(pages)), key=lambda i: len(pages[i][1]['s'])), [None] * len(pages), 0
    while c < len(order):
        some = order[c:c + 32]
        while len(some) > 1 and len(some) * len(pages[some[-1]][1]['s']) > room:
            some.pop()
        c += len(some)
        pix = [f for i in some for f in pages[i][1].get('pix', [])]
        b, at = H.tops(q, H.hidden(q, [pages[i][0] for i in some], [[pages[i][1]] for i in some], feats[pix] if pix else None, q.rule, q.drop))[0], 0
        for i in some:
            n = len(pages[i][1]['spots'])
            best[i], at = b[at:at + n], at + n
    return tally([(g, b) for (_, g), b in zip(pages, best)]), best


def fold(prog, answers):
    """a program of exp288_page.program whose take lines ask for place 1 to 4, for a look line that answers `answers` numbers: place n becomes 1 + (n - 1) % answers (NEW)"""
    return dict(prog, rows=[(op, dst, ('n', 1 + (a[1] - 1) % answers), b, t) if op == 'take' else (op, dst, a, b, t) for op, dst, a, b, t in prog['rows']])


# ---- practice
def train(name, steps, seed, start, folder, *, answer=None, answers=None, word=None, parts=0, scene=None, practice=None, draw=None, weights=None, watch=None, score=None, rule=('apart', 'own'), drop=True, readme=''):
    """exp288_look.main, the practice loop of exp288 and exp290, UNCHANGED, with its names set from here (as exp290_save.py did by hand). Launch the same command again and again (ops/launch.sh does):
    practice in holds of 400 seconds, state saved, RESUME; then scoring in holds; then DONE. Per step, as in exp288: program pages without pictures (the old job), 8 readings on the reader's old page (the old job), look pages.
    name steps seed     the run; its checkpoint is work/kept/<folder>/<name>.pt, its result results/<folder>/<name>.json. Under 100 steps is a trial (small scoring). Seeds 1, 2, 11, 12 are used up from look3000 on
    start               checkpoint to begin from, `exp288/look3000`
    answer(scene, k)    what a look at description k of a scene must write: a list of numbers of the book, or [None] * n for `none`. Default: exp288's six digits of the place
    answers             how many numbers that is, if not six: take lines then ask for place 1 to `answers`
    word                what Python inserts after the picture, if not `Place:`
    parts               description parts of the image encoder, if more than the checkpoint has; the new ones start at zero
    scene(arg)          maker of one made-up scene from (seed, group), in place of exp283_page.shots; runs in the worker pool, so it must be a function of the script itself
    practice, draw      in place of exp288_look.practice (look pages of a step) and exp264_run.draw (programs of the pages without pictures)
    weights             {kind of token: weight} over exp288_page.weight (look, thing, take, place, into, taken: 3; values and next lines: 3; answers 5; tests, jumps: 2; others 1). Digits of a reading have a mean of their own
    watch               (make(n, pool) -> cases, measure(q, cases) -> dict): printed every 250 steps as PROGRESS. Default with the old line: exp288's own. With a new line and no watch: only the two games, every 750 steps
    score(q, few)       the experiment's own scoring after practice, one hold of the GPU -> dict, kept as `own`. Then the scorecard's sections follow (all five with the old line; reader alone and both games with a new one)"""
    old_line = answer is None and answers is None and word is None
    out, home = Path('results') / folder, KEEP / folder
    out.mkdir(parents=True, exist_ok=True); home.mkdir(parents=True, exist_ok=True)
    J.MINE[:] = [name, str(steps), str(seed), os.path.relpath(KEEP / start, home)]        # exp288_look looks for the start in its own folder
    L.OUT, L.HOME, L.chosen = out, home, lambda: (tuple(rule), drop)
    Machine.PARTS, Machine.WORD, H.Look = parts, word, Machine
    if answer:
        L.digits = answer
    if answers:
        H.PLACES = tuple(range(answers))
        if answers < 4:
            H.program = lambda rng, *a, **k: fold(PROVEN['program'](rng, *a, **k), answers)
    if parts:
        Q.features = features
    if scene:
        G.shots = scene
    if practice:
        L.practice = practice
    if draw:
        R.draw = draw
    if weights:
        H.weight = lambda k: weights[k] if k in weights else PROVEN['weight'](k)
    if watch:
        L.WATCH, L.cases_of, L.look_score, L.brief = [('watch', 0)], (lambda kind, n, seed_, pool: watch[0](n, pool)), (lambda q, c, rule_, drop_, swap=False: watch[1](q, c)), (lambda z: z)
    elif not old_line:
        L.WATCH = []

    def final(q, _name, res, few):
        res['checkpoint'] = f'{folder}/{name}'
        if score and 'own' not in res:
            res['own'] = score(q, few)
            return res
        return card(q, res, 'try' if few else 'fast', SECTIONS if old_line else ('alone', 'pong', 'freeway'))
    L.score = final
    L.main()
    (home / 'README.md').write_text(readme or f'{folder}: practised by wsp/kit.py train (exp288_look.main) from {start}. See the script that called it and notes/log-visual-language.md.\n')
    res = out / f'{name}.json'
    if res.exists() and 'done' in json.loads(res.read_text()):
        import scorecard
        print(scorecard.table(json.loads(res.read_text()), name), flush=True)
