"""exp307: the machine with two slot sets and the field of view, its pages, its practice cases. Used by exp307_joint.py and exp307_score.py; nothing older is changed.
Look lines, token by token ([ ] is inserted by Python, everything else the model writes):
    <label> look <thing> [picture: start, 64 tokens, end, `Place` `:`] 7 1 0 3 3 0                                     plain
    <label> look [small rows 0 9 1 4 cols 0 0 7 9] [picture ... `Place` `:`] 7 1 0 3 3 0       or ... none              field: Python puts the words and numbers where the thing's name would stand
Text set (`lm`, save3000's own): in front of the text, seen by program text and at the last digit of a reading or `none`. Eye set (`eye`, exp299/enc's): beside each picture, up to the token before that.
The field's numbers also enter the encoder as 72 parts (`fld`), summed into its slots with the words' 23. The whole frame always goes in.
Import this first: it sets sys.argv for the scripts below it; the caller's arguments are in ARGS."""
import json, os, random, sys, time
from collections import deque
from pathlib import Path
clock, ARGS = time.time(), sys.argv[1:]
_here = Path(__file__).resolve().parent
for _p in (str(_here.parent), str(_here)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
sys.argv = [sys.argv[0], 'exp307', '1', '1', '24', 'from=exp299/enc', 'mix=new']       # exp306's practice mix: none=.3, none_near=.7, lines=.4, dark off
import exp306_field as F6
sys.argv = [sys.argv[0]]
import exp290_save as B                                            # switches the `save` part on
from wsp import kit
import exp288_page as H
import exp288_look as L
from exp288_page import P, Q, G, E, R, S, J, KEEP, load, np, torch, F, D
K = F6.K
took = lambda: round(time.time() - clock)
pc = lambda x: round(100 * float(np.mean(x)), 1) if len(x) else None
from pal_work import SCRATCH
HOME, SCR, OUT = KEEP / 'exp307', SCRATCH / 'exp307', Path('results/exp307')
RULE = (('apart', 'own'), True)


# ---- the machine
class Two(kit.Machine):
    def __init__(self, ck):
        super().__init__(ck)
        self.eye, self.fld = (torch.nn.Parameter(ck[k].to(D).float().clone()) for k in ('eye', 'fld'))
        assert self.eye.shape == self.lm.shape and self.fld.shape == (72, *self.visp.shape[1:]) and (self.rule, self.drop) == RULE
        self.w_rows, self.w_cols = self.v.enc(' rows'), self.v.enc(' cols')

    def mine(self):
        return self.ti + self.ts * self.eye

    def together(self, programs, rng=random):
        pre, have = self.base(programs, rng)
        text = (self.ti + self.ts * self.lm)[:, None].expand(-1, len(programs), -1, -1, -1).to(pre.dtype)
        return torch.cat([text, pre], 3), torch.cat([torch.ones(len(programs), text.shape[3], dtype=torch.bool, device=D), have], 1)

    def look(self, x, bag):
        own = self.visp
        if bag.shape[1] > own.shape[0]:                            # 23 words and 72 field parts
            self.visp = torch.cat([own, self.fld])
        try:
            return super().look(x, bag)
        finally:
            self.visp = own

    @property
    def e(self):
        """as exp306_field's scoring takes the encoder's parts"""
        return dict(vis=self.vis, visp=self.visp, fld=self.fld)


def machine(which):
    """`step0`: save3000 with the reader of exp299/enc in its own places; else a path or a name under exp307/"""
    if which == 'step3000':                                        # the released file; no checkpoint is opened
        import atari_load
        return atari_load.machine()
    if which == 'step0':
        ck, new = load(KEEP / 'exp290/save3000.pt'), load(KEEP / 'exp299/enc.pt')
        ck = dict({k: v for k, v in ck.items() if k not in ('opt', 'trace', 'progress')}, vis=new['vis'], visp=new['visp'], eye=new['lm'], fld=new['fld'], step=0, start='exp290/save3000 + exp299/enc')
    else:
        ck = load(which if str(which).endswith('.pt') else HOME / f'{which}.pt')
    return Two(ck)


def features(q, items, few=8):
    """items: (picture, 95 parts) -> 64 image tokens each, in lists of `few`"""
    return [q.look(q.grid([i for i, _ in items[c:c + few]]), torch.tensor(np.stack([b for _, b in items[c:c + few]]), device=D)) for c in range(0, len(items), few)]


NOFIELD = np.zeros(72, np.float32)
plain_item = lambda scene, k: (scene[0], np.concatenate([np.asarray(scene[1][k][0], np.float32), NOFIELD]))
field_item = lambda c: (c['img'], np.concatenate([c['bt'], c['bf']]))
goal = lambda c: H.SEEN if c['t'] is None else P.goal(c['t'][0] / c['W'], c['t'][1] / c['H'])
place = lambda c: (-1, -1) if c['t'] is None else (c['t'][0] / c['W'], c['t'][1] / c['H'])


# ---- pages
def words(q, c):
    two = lambda n: [q.say[n // 10], q.say[n % 10]]
    return [t for w in c['words'] for t in q.v.enc(' ' + w)] + q.w_rows + two(c['rows'][0]) + two(c['rows'][1]) + q.w_cols + two(c['cols'][0]) + two(c['cols'][1])


def splice(q, g, said):
    """exp308_field.splice: for every picture of page g the tokens that stand in place of the thing's name before it, or None (a plain look, untouched). The eye's slots end one token before the last digit.
    `names`: for each picture (place whose next word would be the thing's name, that name); in a field look it is on the page nowhere and never in the loss"""
    s, more, first, pics, names, upto = [], {k: [] for k in ('kind', 'rows', 'uses')}, g['first'], [], [], 0

    def copy(a, b):
        s.extend(g['s'][a:b])
        for k in more:
            more[k].extend(g[k][max(a, first) - first:max(b, first) - first])
    for (at, end), new in zip(g['pics'], said):
        assert at - 1 >= first and g['s'][at] == q.v.block[0]
        copy(upto, at - 1)
        names.append((len(s) - 1, g['s'][at - 1]))
        if new is None:
            copy(at - 1, at)
        else:
            s.extend(new)
            for k, x in (('kind', None), ('rows', g['rows'][at - 1 - first]), ('uses', False)):
                more[k].extend([x] * len(new))
        pics.append((len(s), len(s) + end - at))
        upto = at
    copy(upto, len(g['s']))
    assert len(s) - first == len(more['kind']) == len(more['rows']) == len(more['uses'])
    for (a, b), (x, y) in zip(g['pics'], pics):
        assert g['s'][a:b + 1] == s[x:y + 1]
    return dict(g, s=s, **more, spots=[first - 1 + a for a, k in enumerate(more['kind']) if k], asked=pics, pics=[(a, b - 1) for a, b in pics], names=names)


def notes(m, rng, n):
    s = []
    while len(s) < n:
        s += m.v.enc(rng.choice(['SET', 'note', 'seen', 'GET']) + f' {rng.choice(["gap", "pad", "lane", "speed"])} = {rng.randint(-99, 220)}\n')
    return s


def steps(m, rng, n):
    s = []
    while len(s) < n:
        s += m.page_run(rng, R.random_program(rng, rng.randint(5, 12)))[0][1:-1] + [m.nl]
    return s


FILL = ('before', 'between', 'other')


def fill(m, g, where, x):
    """x: tokens of extra text. before / other: at the top of the page, before the cells; between: before the word that starts the program"""
    at, n = (g['first'] - 2 if where == 'between' else 1), len(x)
    if not n:
        return g
    assert g['s'][g['first'] - 2] == m.go
    move = lambda z: [(a + n, b + n) for a, b in z]
    out = dict(g, s=g['s'][:at] + x + g['s'][at:], first=g['first'] + n, spots=[a + n for a in g['spots']])
    for k in ('pics', 'asked'):
        if k in g:
            out[k] = move(g[k])
    if 'names' in g:
        out['names'] = [(a + n, t) for a, t in g['names']]
    return out


_page = H.page


def shorter(*a, **k):
    """for the old scoring functions, which know one slot set: their pages with the true pictures under `asked` and the eye's slots ending one token earlier"""
    g = _page(*a, **k)
    return dict(g, asked=g['pics'], pics=[(at, last - 1) for at, last in g['pics']])


# ---- practice cases
WORDS4 = (1, 2, 3, 4)


def fields_of_step(arg):
    """the field cases of one step: for each a wish (a band 3 to 5 wide: 40%; one to four words: 25% each), and draws of exp306's mix until every wish is met; a draw nobody wished for is thrown away"""
    seed, step, n = arg
    r, out = random.Random(f'307 fields {seed} {step}'), [None] * n
    wish = [(r.random() < .4, r.choice(WORDS4)) for _ in range(n)]
    for k in range(4000):
        c = F6.one(('train', 3 * 10 ** 9 + seed * 10 ** 8 + step * 4000 + k))
        me = (c['width'] < 6, min(len(c['words']), 4))
        i = next((i for i in range(n) if out[i] is None and wish[i] == me), None)
        if i is not None:
            out[i] = dict(c, draws=k + 1)
            if all(out):
                break
    assert all(out), 'field cases ran out'
    return out


def ahead(pool, fn, jobs, wait=8):
    jobs, line = iter(jobs), deque()
    while True:
        while len(line) < wait and (j := next(jobs, None)) is not None:
            line.append(pool.apply_async(fn, (j,)))
        if not line:
            return
        yield line.popleft().get()
