"""The short-read model: how many rows a program will write wrong, from how close each word came to being wrong on a few thousand of its pages (scripts/crossing_gaps.py). The paper's section 6.4. Its inputs, the scores of every written word, are not in this folder. numpy, no model, no GPU.
Args: check     the instrument, both ways, and the noise of a gap -> err3/check.json      score     the model against play -> err3/score.json
      after     MADE AFTER THE SCORING and not part of the definition: a tail whose shape is fitted too, why the misses missed, the eye's margins, and `Z` as an operand (score's own `Z` looked only at the row's result) -> err3/after.json
DEFINITION, committed before any scoring.
1. A row's gaps in the sample: the smallest gap of its words at each visit (rows after a page's first wrong word are not visits). Lowest tenth, at least 20 of them; fewer than 20 visits: `too thin`, listed with its share of play and given no figure.
   u = the largest of these, q = their share of the row's visits, b = the mean of u minus gap over them. Chance of a slip at a visit: q exp(-u / b). If u is at or below zero: the share of gaps below zero.
2. Wrong rows in play = the sum over rows of chance times the row's visits in play. 95% limit: the 95th percentile of the same sum over 1,000 resamplings of the sample in runs of 50 neighbouring decisions.
Beside it, fixed at the same time:  `values`: the unit is the row with its result (the last of its values; a row without values is one unit), a unit under 20 visits takes its row's chance;
   `normal`: a normal tail with the same q, u and b in place of the exponential; `page`: one tail for the page's smallest gap, times the pages in play;
   `count`: slips in the sample by row over the row's visits, times its visits in play; its limit the exact Poisson one on the sample's slips, times pages in play over pages in the sample.
Arms: `before` (pages that existed before the scored play; against all of it) and `even` (drawn from the scored play; against the play outside the sample). Pong's pages after a page that broke off are in neither side.
The eye (Crossing), by the same rule. A lamp look's gap is how far its side of the cut (green: rows 12 to 14) was from the other side. Green shown: the smallest of three margins, in the order written: a digit over `none`; `1` over every other digit; the best of 2, 3, 4 over the best other digit.
   Red shown: the largest of the margins that keep it red (`none` over the digits; the best other digit over `1`; if `1` was written, the best other digit over 2, 3, 4), so a first digit that turns to `1` counts as a wrong look: a high figure if anything.
   C's walker at the kerb: the larger of `none` over the digits and the best of 0, 6 to 9 over the best of 1 to 5 in the first digit of his row. Conditions as in the second estimator (car under the box, warden at his hut; for the walker the phase); one under 20 looks takes the figure of its colour."""
import gzip, json, math, random, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from places import ROOT, load as load_file
import crossing_slips as S
CP = ROOT / 'results/crossing-pal'; OUT = CP / 'err3'
load = lambda p: json.loads(Path(p).read_text())
SRC = dict(exp317='Skiing, exp317', exp310='Freeway, exp310', exp315='Freeway, exp315', exp309='Pong, exp316')
TIMES, RUN, LEAST = 1000, 50, 20


def upper(k, a=.05):
    """exact Poisson: the mean at which k or fewer is seen with chance a"""
    lo, hi = 0., k + 10 * math.sqrt(k + 1) + 20
    logs = [math.lgamma(i + 1) for i in range(k + 1)]
    for _ in range(80):
        m = (lo + hi) / 2
        s = sum(math.exp(i * math.log(m) - m - logs[i]) for i in range(k + 1)) if m else 1.
        lo, hi = (m, hi) if s > a else (lo, m)
    return hi


def phi(z): return .5 * math.erfc(-z / math.sqrt(2))


def quantile(q):
    lo, hi = -40., 40.
    for _ in range(80):
        m = (lo + hi) / 2; lo, hi = (m, hi) if phi(m) < q else (lo, m)
    return lo


def tails(q, u, b, below, normal=False):
    """chance from the three numbers of a lowest tenth"""
    if u <= 0: return below
    if b <= 0: return 0.
    if not normal: return q * math.exp(-u / b)
    if q > .5: return None                                         # too few visits for a tenth: the caller uses mean and spread
    z = quantile(q); s = b / (math.exp(-z * z / 2) / math.sqrt(2 * math.pi) / q + z)
    return phi(-(u - z * s) / s)


def chance(g, normal=False):
    g = np.sort(np.asarray(g, float)); n = len(g)
    if n < LEAST: return None
    k = max(LEAST, math.ceil(n / 10)); low = g[:k]
    p = tails(k / n, low[-1], float((low[-1] - low).mean()), float((g < 0).mean()), normal)
    if p is None: p = phi(-g.mean() / g.std()) if g.std() > 0 else 0.
    return p


def again(g, run, w):
    """the chance over the resamplings. g: gaps; run: which run each belongs to; w: resamplings x runs, how often each run was drawn"""
    o = np.argsort(g); g, c = np.asarray(g, float)[o], w[:, np.asarray(run)[o]].astype(np.float32)
    n, cum = c.sum(1), np.cumsum(c, 1)
    k = np.maximum(LEAST, np.ceil(n / 10))
    take = np.clip(k[:, None] - (cum - c), 0, c)                   # how much of each gap falls in the lowest tenth
    last = np.minimum((cum < k[:, None]).sum(1), len(g) - 1); u = g[last]
    b = u - (take @ g) / k
    with np.errstate(all='ignore'): p = np.where(u <= 0, (c @ (g < 0)) / n, np.where(b > 0, k / n * np.exp(-u / b), 0.))
    p[n < LEAST] = np.nan
    return p


def rank(a, b):
    """Spearman, ties shared"""
    def r(x):
        x = np.asarray(x, float); o = np.argsort(x); z = np.empty(len(x)); z[o] = np.arange(len(x))
        for v in np.unique(x): z[x == v] = z[x == v].mean()
        return z
    a, b = r(a), r(b)
    return float(np.corrcoef(a, b)[0, 1]) if len(a) > 2 and a.std() and b.std() else None


class Sample:
    """one arm of one program: gaps by row with the row's values, and the run of 50 decisions each visit belongs to"""
    def __init__(self, x, arm, few=None):
        z, self.info = dict(np.load(OUT / f'{x}-{arm}.npz')), json.load(gzip.open(OUT / f'{x}-{arm}.json.gz'))
        self.z, prog = z, load((CP / f'design-{x[-1]}' if x.startswith('crossing') else Path('results') / x) / 'choose.json')['program']
        self.prog = {p.get('name', 'pong'): p for p in (prog if isinstance(prog, list) else [prog])}
        own = sorted({(i['seed'], i['t']) for i in self.info})
        if few: per = len(self.info) / len(own); n = max(1, round(few / per)); own = [own[round(k * (len(own) - 1) / max(1, n - 1))] for k in range(n)] if n < len(own) else own      # so many pages, spread evenly over the sample
        place = {d: k for k, d in enumerate(own)}
        self.at = np.array([place.get((i['seed'], i['t']), -1) for i in self.info]); self.runs = (len(own) + RUN - 1) // RUN
        self.pages, self.slips = Counter(), Counter()
        self.g, self.vs, self.run, self.rival, self.want, self.low = (defaultdict(list) for _ in range(6)); self.page_low = defaultdict(dict)
        vals = {}
        for k, i in enumerate(self.info):
            if self.at[k] < 0: continue
            self.pages[i['name']] += 1
            if i['slip']: self.slips[i['name'], i['slip'][0]] += 1
            p = self.prog[i['name']]
            vals[k] = {r: tuple(v) for r, _, _, v in S.walk(p, dict(zip(p['inputs'], i['cells'])), i['reads'])[0]}
        self.vals = vals
        self.lost = 0
        for k, r, g, w, v in zip(z['page'].tolist(), z['row'].tolist(), z['gap'].tolist(), z['want'].tolist(), z['rival'].tolist()):
            if self.at[k] < 0: continue
            q = self.info[k]['name'], r
            if r not in vals[k]: self.lost += r < len(self.prog[q[0]]['rows']); vals[k][r] = ()      # the page went another way than Python on its digits: only at a wrong row
            self.g[q].append(g); self.vs[q].append(vals[k][r]); self.run[q].append(self.at[k] // RUN); self.want[q].append(w); self.rival[q].append(v)
            if k not in self.page_low[q[0]] or g < self.page_low[q[0]][k]: self.page_low[q[0]][k] = g
        self.n = {q: len(g) for q, g in self.g.items()}
        rng = np.random.default_rng(3); self.w = np.stack([np.bincount(rng.integers(0, self.runs, self.runs), minlength=self.runs) for _ in range(TIMES)])
        self.p = {q: chance(g) for q, g in self.g.items()}

    def predict(self, visits, h=None):
        """visits: {(page, row): {values: times}} of play. -> every form's figure by row"""
        by, thin, total = {}, {}, np.zeros(TIMES)
        for q, vs in visits.items():
            n = sum(vs.values()); f = 1. if h is None else h.get(q[1], 0.)
            if self.p.get(q) is None: thin[q] = n; continue
            unit = defaultdict(list)
            for g, v in zip(self.g[q], self.vs[q]): unit[v[-1:]].append(g)
            pu = {v: chance(g) for v, g in unit.items()}
            by[q] = dict(short=self.p[q] * n * f, normal=chance(self.g[q], True) * n * f, values=sum((self.p[q] if pu.get(v[-1:]) is None else pu[v[-1:]]) * m for v, m in vs.items()) * f, count=self.slips[q] / self.n[q] * n * f)
            a = again(self.g[q], self.run[q], self.w); total += np.where(np.isnan(a), self.p[q], a) * n * f
        return by, thin, float(np.percentile(total, 95))


LOOK = {}


def atari():
    if not LOOK:
        d, n, _ = S.load(); LOOK['d'], LOOK['conf'] = d, S.confusions(d, n)
    return LOOK['d'], LOOK['conf']


def play_of(x, sample=None):
    """scored play: visits by row and values, slips by row, pages; without the pages of the sample if one is given (the best-case arm)"""
    d, _ = atari()
    visits, slips, pages = defaultdict(Counter), Counter(), Counter()
    for s, p, r, vs, k in d['tuples']:
        if s == SRC[x] and p != S.AFTER: visits[p, r][tuple(vs)] += k
    for s in d['slips']:
        if s['src'] == SRC[x] and s['page'] != S.AFTER: slips[s['page'], s['row']] += 1
    for s, p, k in d['pages']:
        if s == SRC[x] and p != S.AFTER: pages[p] += k
    if sample:
        seen = set()
        for k, i in enumerate(sample.info):
            if sample.at[k] < 0: continue
            pages[i['name']] -= 1; key = i['seed'], i['t'], i['name']; assert key not in seen; seen.add(key)
            p, names = sample.prog[i['name']], ['ball', 'pad'] if x == 'exp309' else None
            mine = play_reads(sample.prog, i, x)
            for r, _, _, vs in S.walk(p, dict(zip(p['inputs'], i['cells'])), mine)[0]: visits[i['name'], r][tuple(vs)] -= 1
        mark = Counter()
        for i in {(i['seed'], i['t']): i for k, i in enumerate(sample.info) if sample.at[k] >= 0}.values():
            if i['play_slip']: s = i['play_slip'] if isinstance(i['play_slip'][0], str) else ['pong', *i['play_slip']]; slips[s[0], s[1]] -= 1
        visits = {q: Counter({v: m for v, m in c.items() if m > 0}) for q, c in visits.items()}; visits = {q: c for q, c in visits.items() if c}
    return visits, slips, pages


KIND_OF = dict(hen=('hen',), see=('ahead', 'beside'), decide=(), ski=('skier', 'flag', 'second'), pong=('pad', 'ball'))


def play_reads(prog, i, x):
    """the digits play read on this page, in the order its looks stand"""
    d = dict((k, v) for k, v in i['play'])
    if x == 'exp309':
        own = {c: k for k, c in prog['pong']['names'].items()}
        order = [own[r[2][1]] for r in prog['pong']['rows'] if r[0] == 'look']
    else: order = KIND_OF[i['name']]
    return [d[k] for k in order if k in d]


def check():
    out = {}
    for x in SRC:
        z = dict(slips=0, below_zero_same_word=0, below_zero_there=0, same_digits=0, of_same_digits=0, right_pages=0, right_read_wrong=0, right_same_digits=0, right_same_digits_read_wrong=0); misses, false = [], []
        for arm in ('slips', 'even'):
            i_ = json.load(gzip.open(OUT / f'{x}-{arm}.json.gz')); prog = load(f'results/{x}/choose.json')['program']; prog = {p.get('name', 'pong'): p for p in (prog if isinstance(prog, list) else [prog])}
            if arm == 'even': slipped = {(i['seed'], i['t']) for i in json.load(gzip.open(OUT / f'{x}-slips.json.gz'))}
            for i in i_:
                s = i['play_slip'] and (i['play_slip'] if isinstance(i['play_slip'][0], str) else ['pong', *i['play_slip']])
                if arm == 'even' and s and (i['seed'], i['t']) in slipped: continue
                same = play_reads(prog, i, x)[:len(i['reads'])] == i['reads']
                if s and s[0] == i['name']:
                    hit = i['slip'] is not None and i['slip'][:3] == s[1:4]
                    z['slips'] += 1; z['below_zero_same_word'] += hit; z['below_zero_there'] += i['slip'] is not None and i['slip'][0] == s[1]; z['same_digits'] += same; z['of_same_digits'] += same and hit
                    if not hit: misses.append([i['name'], *s[1:4], i['slip'], same])
                elif not s and arm == 'even':
                    z['right_pages'] += 1; z['right_read_wrong'] += i['slip'] is not None; z['right_same_digits'] += same; z['right_same_digits_read_wrong'] += same and i['slip'] is not None
                    if i['slip']: false.append([i['name'], *i['slip'][:3], same])
        out[x] = dict(z, misses=misses[:40], read_wrong_where_play_was_right=false[:40]); print(x, z); print('   misses', misses[:6]); print('   false', false[:6])
    for f in sorted(OUT.glob('twice-*.json.gz')):
        a, b = json.load(gzip.open(f)); d, low, worst, n, same = [], [], [], 0, 0
        for k in a:
            n += 1; same += a[k]['reads'] == b[k]['reads']
            if a[k]['reads'] != b[k]['reads']: continue
            u, v = ({(r, m): g for r, m, g in y[k]['words']} for y in (a, b)); both = [q for q in u if q in v]
            d += [abs(u[q] - v[q]) for q in both]; low += [abs(u[q] - v[q]) for q in both if u[q] < 3]; worst.append(min(u.values()))
        d = np.array(d); o = dict(pages=n, same_digits=same, words=len(d), median=float(np.median(d)), p95=float(np.percentile(d, 95)), p99=float(np.percentile(d, 99)), largest=float(d.max()), words_under_3=len(low), p95_under_3=float(np.percentile(low, 95)) if low else None, page_smallest_gap_median=float(np.median(worst)), slips=[sum(q['slip'] is not None for q in y.values()) for y in (a, b)])
        out[f.name[:-8]] = o; print(f.name, o)
    (OUT / 'check.json').write_text(json.dumps(out, indent=1))


def judge(x, arm, few=None):
    s = Sample(x, arm, few); visits, slips, pages = play_of(x, s if arm == 'even' else None)
    by, thin, limit = s.predict(visits)
    seen = {q: slips[q] for q in by}
    tot = {k: sum(v[k] for v in by.values()) for k in ('short', 'normal', 'values', 'count')}
    tot['page'] = sum(chance(list(low.values())) * pages[name] for name, low in s.page_low.items())
    wrong, k = sum(seen.values()), sum(s.slips.values()); P = sum(pages.values()) / sum(s.pages.values())
    out = dict(pages=sum(s.pages.values()), slips_in_sample=k, play_pages=sum(pages.values()), seen=wrong, seen_all=sum(slips.values()), predicted=tot, limit=limit, holds=wrong <= limit, times={a: (b / wrong if wrong else None) for a, b in tot.items()}, count_limit=upper(k) * P,
               thin=[[*q, n, slips[q]] for q, n in sorted(thin.items(), key=lambda q: -q[1])], thin_share=sum(thin.values()) / sum(sum(c.values()) for c in visits.values()))
    if few: return out
    q0 = [q for q in by if not s.slips[q]]
    out['rows_without_a_slip_in_the_sample'] = dict(rows=len(q0), seen=sum(seen[q] for q in q0), **{a: sum(by[q][a] for q in q0) for a in tot if a != 'page'}, rank=rank([by[q]['short'] for q in q0], [seen[q] for q in q0]), rows_that_slipped=sum(seen[q] > 0 for q in q0))
    out['rank_by_row'] = {a: rank([by[q][a] for q in by], [seen[q] for q in by]) for a in ('short', 'values', 'normal', 'count')}
    text = lambda q: S.text(s.prog[q[0]], q[1])
    o = sorted(by, key=lambda q: by[q]['short'] - seen[q])
    row = lambda q: dict(page=q[0], row=q[1], text=text(q), visits=sum(visits[q].values()), sample=s.n[q], sample_slips=s.slips[q], predicted=round(by[q]['short'], 2), values=round(by[q]['values'], 2), seen=seen[q], smallest=round(min(s.g[q]), 2))
    out['too_low'], out['too_high'], out['rows'] = [row(q) for q in o[:10]], [row(q) for q in o[::-1][:10]], [row(q) for q in by]
    # values the sample never held
    d, conf = atari()
    met = {(*q, v) for q in s.g for vs in s.vs[q] for v in {*vs, 'words'}}; whole = {(*q, vs) for q in s.g for vs in s.vs[q]}
    mine = [z for z in d['slips'] if z['src'] == SRC[x] and z['page'] != S.AFTER]
    un = Counter((z['page'], z['row'], S.key(z)[0]) for z in mine if (z['page'], z['row'], S.key(z)[0]) not in met)
    out['never_held'] = dict(row_and_value=dict(visits=sum(m for q, c in visits.items() for v, m in c.items() if any((*q, a) not in met for a in v)) / sum(sum(c.values()) for c in visits.values()), slips=sum(un.values()), top=[[str(a), b] for a, b in un.most_common(12)]),
                             row_with_all_values=dict(visits=sum(m for q, c in visits.items() for v, m in c.items() if (*q, v) not in whole) / sum(sum(c.values()) for c in visits.values()), slips=sum(z['vs'] is not None and (z['page'], z['row'], tuple(z['vs'])) not in whole for z in mine)))
    # the repeated confusions
    words, z = load(OUT / 'words.json'), []
    for c in conf:
        if c['src'] != SRC[x] or c['k'] < 3 or c['page'] == S.AFTER: continue
        q = c['page'], c['row']
        g = np.array(s.g.get(q, [])); o = np.argsort(g)[:max(LEAST, math.ceil(len(g) / 10))]
        hit = [g[j] for j in range(len(g)) if words.get(str(s.want[q][j])) == c['want'] and words.get(str(s.rival[q][j])) == c['got']]
        z.append(dict(page=q[0], row=q[1], text=c['text'], want=c['want'], got=c['got'], seen=c['k'], visits=len(g), rival_in=len(hit), smallest=float(min(hit)) if hit else None, median=float(np.median(hit)) if hit else None, row_median=float(np.median(g)) if len(g) else None,
                      in_lowest_tenth=int(sum(words.get(str(s.want[q][j])) == c['want'] and words.get(str(s.rival[q][j])) == c['got'] for j in o)), sample_slips=s.slips[q]))
    w = lambda f: [sum(map(f, z)), sum(c['seen'] for c in z if f(c))]
    out['confusions'] = dict(all=w(lambda c: True), rival_seen=w(lambda c: c['rival_in'] > 0), in_lowest_tenth=w(lambda c: c['in_lowest_tenth'] > 0), no_slip_in_the_row_yet=w(lambda c: not c['sample_slips']), of_them_in_lowest_tenth=w(lambda c: not c['sample_slips'] and c['in_lowest_tenth'] > 0), each=z)
    if x == 'exp309':                                              # -1 written with Z at row 52, and z, its other case
        q = 'pong', 52; j = [j for j, v in enumerate(s.vs[q]) if v[-1:] == (-1,)]; rng, first = random.Random(1), []
        ok = [words.get(str(s.want[q][a])).strip() == 'Z' and words.get(str(s.rival[q][a])).strip() == 'z' for a in j]; g = [s.g[q][a] for a in j]
        for _ in range(200 if j else 0):
            o = rng.sample(range(len(j)), len(j)); m = next((m for m in range(LEAST, len(j) + 1) if any(ok[a] for a in sorted(o[:m], key=lambda a: g[a])[:max(LEAST, math.ceil(m / 10))])), None); first.append(m)
        got = [f for f in first if f]
        out['Z'] = dict(pages_with_minus_1=len(j), z_is_runner_up=sum(ok), smallest=min((g[a] for a in range(len(j)) if ok[a]), default=None), pages_needed_median=float(np.median(got)) if got else None, draws_that_never_show_it=sum(f is None for f in first), play='477 of 50,640')
    return out


def margins(d, shown, kind):
    """how far a look stood from the other side. d: scores of digits 1, 4, 5 among the eleven words (none last)"""
    m = lambda a, b: max(a) - max(b)
    none = d[0][10] - max(d[0][:10])
    first = d[1][:10]
    if any(map(math.isnan, first)): return none if shown != 'green' else -none      # `none` was written: no more digits
    if kind == 'walker': return max(none, m([first[0], *first[6:]], first[1:6]))
    second = d[2][:10]
    one, late = first[1] - max(first[:1] + first[2:]), max(second[2:5]) - max(second[:2] + second[5:])
    if shown == 'green': return next((v for v in (-none, one, late) if v < 0), min(-none, one, late))
    return max(none, -one, -late) if one > 0 else max(none, -one)


def crossing(x):
    s, vis = Sample(f'crossing-{x}', 'trial'), load(CP / f'err2/visits-crossing-{x}.json')
    h = {int(k): v['h'] for k, v in load(CP / f'err2/h-{x}.json').items()}
    visits = defaultdict(Counter)
    for p, r, vs, k in vis['night']: visits['cross', r][tuple(json.loads(vs))] += k
    by, thin, limit = s.predict(visits); red, _, red_limit = s.predict(visits, h)
    out = dict(pages=sum(s.pages.values()), slips_in_sample=sum(s.slips.values()), lost=s.lost, predicted={k: sum(v[k] for v in by.values()) for k in ('short', 'normal', 'values')}, limit=limit, red_steps={k: sum(v[k] for v in red.values()) for k in ('short', 'normal', 'values')}, red_limit=red_limit,
               thin=[[*q, n] for q, n in thin.items()], thin_share=sum(thin.values()) / sum(sum(c.values()) for c in visits.values()))
    out['predicted']['page'] = chance(list(s.page_low['cross'].values())) * sum(visits['cross', 0].values())
    out['rows'] = [dict(row=q[1], text=S.text(s.prog['cross'], q[1]), visits=round(sum(visits[q].values())), sample=s.n[q], predicted=round(by[q]['short'], 5), smallest=round(min(s.g[q]), 2)) for q in sorted(by, key=lambda q: -by[q]['short'])]
    prog = s.prog['cross']; kinds = {i: prog['fields'][str(r[2][1])]['thing'] for i, r in enumerate(prog['rows']) if r[0] == 'look'}
    look = defaultdict(lambda: ([], [], []))
    for k, r, d in zip(s.z['look_page'].tolist(), s.z['look_row'].tolist(), s.z['look_scores'].astype(float).tolist()):
        th, kind = s.info[k]['th'], kinds[r]; run = s.at[k] // RUN
        if kind == 'lamp': shown = 'green' if th['phase'] == 'walk' else 'red'; cond = (shown, 'car' if th['car'] else 'no car', 'warden at the hut' if th['wx'] >= 130 else 'warden out')
        elif kind == 'walker' and th['y'] == 160 and not th['push'] and not th['parked']: shown, cond = 'kerb', ('walker at the kerb', th['phase'])
        else: continue
        g = margins(d, shown, kind)
        for c in (cond, cond[:1]): look[c][0].append(g); look[c][1].append(run); look[c][2].append(g < 0)
    N, bad = Counter(), Counter()
    for night, colour, car, hut, _, _, b, k in vis.get('eye', []):
        if night: N[colour, car, hut] += k; bad[colour, car, hut] += k * bool(b)
    if x == 'c':
        for g in load(CP / 'cross-pal-off-c.json')['runs']:
            for r in g['log']:
                t = r['true']
                for kind, d in r['reads']:
                    if kind == 'walker' and t['y'] == 160 and not t['push'] and not t['parked']: c = 'walker at the kerb', t['phase']; N[c] += 1; bad[c] += d is not None and d[0] is not None and 1 <= d[3] <= 5
                    if kind == 'lamp': shown = 'green' if t['phase'] == 'walk' else 'red'; c = shown, 'car' if t['car'] else 'no car', 'warden at the hut' if t['wx'] >= 130 else 'warden out'; N[c] += 1; bad[c] += (d is not None and d[0] is not None and 12 <= d[3] * 10 + d[4] <= 14) != (shown == 'green')
    eye, total = {}, defaultdict(lambda: [0., 0, 0, np.zeros(TIMES)])
    for c, n in sorted(N.items()):
        use = c if len(look[c][0]) >= LEAST else c[:1]
        g, run, b = look[use]; p = chance(g); a = again(g, run, s.w) if p is not None else None
        t = total[c[0]]
        if p is not None: t[0] += p * n; t[3] += np.where(np.isnan(a), p, a) * n
        t[1] += bad[c]; t[2] += n
        eye[', '.join(c)] = dict(looks=len(look[c][0]), wrong_in_sample=sum(look[c][2]), night=n, seen=bad[c], predicted=None if p is None else p * n, by_count=sum(b) / len(b) * n if b else None, from_its_colour=use != c)
    out['eye'] = eye; out['eye_totals'] = {c: dict(predicted=a, seen=b, looks=n, limit=float(np.percentile(r, 95))) for c, (a, b, n, r) in total.items()}
    return out


def score():
    res = {}
    for x in SRC:
        res[x] = {arm: judge(x, arm) for arm in ('before', 'even')}
        res[x]['before']['fewer_pages'] = {n: judge(x, 'before', n) for n in (300, 1000, 3000)}
        for arm in ('before', 'even'):
            r = res[x][arm]; print(f"\n{SRC[x]} {arm}: pages {r['pages']} slips in them {r['slips_in_sample']}; predicted { {k: round(v, 1) for k, v in r['predicted'].items()} } limit {r['limit']:.1f} (count's {r['count_limit']:.1f}) seen {r['seen']} of {r['seen_all']}; times { {k: v and round(v, 2) for k, v in r['times'].items()} }; thin {r['thin_share']:.4f} {r['thin'][:5]}")
            print('  rank', r['rank_by_row']); print('  rows without a slip in the sample', r['rows_without_a_slip_in_the_sample']); print('  never held', r['never_held']); print('  confusions', {k: v for k, v in r['confusions'].items() if k != 'each'}, r.get('Z'))
            for k in ('too_low', 'too_high'): print('  ', k, *[f"\n      {q['page']} {q['row']} `{q['text']}` predicted {q['predicted']} (values {q['values']}) seen {q['seen']}, visits {q['visits']}, sample {q['sample']} slips {q['sample_slips']} smallest {q['smallest']}" for q in r[k][:6]])
        print('  fewer pages', {n: (round(r['predicted']['short'], 1), round(r['limit'], 1), r['seen'], r['slips_in_sample']) for n, r in res[x]['before']['fewer_pages'].items()})
    for x in 'abec':
        r = res[x] = crossing(x); print(f"\nCROSSING {x.upper()} pages {r['pages']} slips {r['slips_in_sample']} predicted {r['predicted']} limit {r['limit']:.3g}; red steps {r['red_steps']} limit {r['red_limit']:.3g}; thin {r['thin_share']:.4f} {r['thin']}")
        for q in r['rows'][:4]: print('    ', q)
        print('   eye', r['eye_totals']); [print('     ', c, v) for c, v in r['eye'].items()]
    (OUT / 'score.json').write_text(json.dumps(res, indent=1, default=float)); print('DONE')


def bent(g):
    """made after the scoring: the same lowest tenth, its shape fitted as well (generalised Pareto by L-moments), so that a tail may stop short of zero or be heavier than an exponential"""
    g = np.sort(np.asarray(g, float)); n = len(g)
    if n < LEAST: return None
    k = max(LEAST, math.ceil(n / 10)); u = g[k - 1]
    if u <= 0: return float((g < 0).mean())
    y = np.sort(u - g[:k]); one = y.mean(); two = 2 * float((np.arange(k) / (k - 1) * y).mean()) - one
    if two <= 0: return 0.
    xi = 2 - one / two; size = one * (one / two - 1)
    if abs(xi) < 1e-6: return k / n * math.exp(-u / size)
    z = 1 + xi * u / size
    return 0. if z <= 0 else k / n * z ** (-1 / xi)


def after():
    out, words = {}, load(OUT / 'words.json')
    for x in SRC:
        for arm in ('before', 'even'):
            s = Sample(x, arm); visits, slips, _ = play_of(x, s if arm == 'even' else None)
            by = {q: bent(s.g[q]) * sum(c.values()) for q, c in visits.items() if s.p.get(q) is not None}
            by_value = {}
            for q, c in visits.items():
                if q not in by: continue
                unit = defaultdict(list)
                for g, v in zip(s.g[q], s.vs[q]): unit[v[-1:]].append(g)
                pu = {v: bent(g) for v, g in unit.items()}; pr = bent(s.g[q])
                by_value[q] = sum((pr if pu.get(v[-1:]) is None else pu[v[-1:]]) * m for v, m in c.items())
            q0 = [q for q in by if not s.slips[q]]
            o = out[f'{x} {arm}'] = dict(seen=sum(slips[q] for q in by), bent=sum(by.values()), bent_by_value=sum(by_value.values()), without_a_slip=dict(seen=sum(slips[q] for q in q0), bent=sum(by[q] for q in q0), bent_by_value=sum(by_value[q] for q in q0)), rank=rank(list(by.values()), [slips[q] for q in by]))
            # what each large miss of the committed form looks like: does the lowest tenth hold one value of the row, or a bulk and a few?
            z = []
            for q in sorted(by, key=lambda q: -abs(s.p[q] * sum(visits[q].values()) - slips[q]))[:8]:
                g = np.sort(s.g[q]); k = max(LEAST, math.ceil(len(g) / 10)); u = g[k - 1]; o_ = np.argsort(s.g[q])
                z.append(dict(page=q[0], row=q[1], text=S.text(s.prog[q[0]], q[1]), predicted=round(s.p[q] * sum(visits[q].values()), 1), bent=round(by[q], 1), seen=slips[q], sample_slips=s.slips[q], visits=len(g), u=float(u), mean_excess=float((u - g[:k]).mean()), smallest=[float(v) for v in g[:6]], values_of_the_20_smallest=[[str(a), b] for a, b in Counter(s.vs[q][j] for j in o_[:20]).most_common(3)]))
            o['misses'] = z
            if x == 'exp309':
                q = 'pong', 52; j = [j for j, v in enumerate(s.vs[q]) if -1 in v]; g, rng, first = [s.g[q][a] for a in j], random.Random(1), []
                ok = [words.get(str(s.want[q][a]), '').strip() == 'Z' and words.get(str(s.rival[q][a]), '').strip() == 'z' for a in j]
                for _ in range(200 if j else 0):
                    d = rng.sample(range(len(j)), len(j)); first.append(next((m for m in range(LEAST, len(j) + 1) if any(ok[a] for a in sorted(d[:m], key=lambda a: g[a])[:max(LEAST, math.ceil(m / 10))])), None))
                got = [f for f in first if f]; o['Z'] = dict(pages_with_minus_1=len(j), z_is_runner_up=sum(ok), slips_there=sum(v < 0 for v in g), smallest=min((g[a] for a in range(len(j)) if ok[a]), default=None), pages_needed_median=float(np.median(got)) if got else None, draws_that_never_show_it=sum(f is None for f in first), pages_of_sample=len(s.info), rivals=Counter((words.get(str(s.want[q][a])) or '') + '>' + (words.get(str(s.rival[q][a])) or '') for a in j).most_common(6))
            print(f'{x} {arm}', {k: v for k, v in o.items() if k != 'misses'}); [print('    ', v) for v in z]
    for x in 'abec':
        s, vis = Sample(f'crossing-{x}', 'trial'), load(CP / f'err2/visits-crossing-{x}.json'); n = Counter()
        for p, r, vs, k in vis['night']: n[r] += k
        o = out[f'crossing {x}'] = dict(bent=sum(bent(g) * n[q[1]] for q, g in s.g.items()), smallest_gap=min(min(g) for g in s.g.values()), smallest_page_gap_percentiles=np.percentile(list(s.page_low['cross'].values()), [0, 1, 10, 50]).round(2).tolist())
        kinds = {i: s.prog['cross']['fields'][str(r[2][1])]['thing'] for i, r in enumerate(s.prog['cross']['rows']) if r[0] == 'look'}; look = defaultdict(list); wrong = Counter()
        for k, r, d in zip(s.z['look_page'].tolist(), s.z['look_row'].tolist(), s.z['look_scores'].astype(float).tolist()):
            if kinds[r] != 'lamp': continue
            th = s.info[k]['th']; c = 'green' if th['phase'] == 'walk' else 'red'; c = (c, 'car' if th['car'] else 'no car', 'warden at the hut' if th['wx'] >= 130 else 'warden out'); look[c].append(margins(d, c[0], 'lamp'))
        N = Counter()
        for night, colour, car, hut, _, _, b, k in vis.get('eye', []): N[colour, car, hut] += k * bool(night)
        o['eye'] = {', '.join(c): dict(looks=len(g), smallest=float(min(g)), median=float(np.median(g)), bent=(bent(g) or 0) * N[c]) for c, g in sorted(look.items())}
        if x != 'c':
            f = f'cross-pal-long-try{"-" + x if x != "e" else ""}'; kept = {(l['seed'], l['n']): l['reads'][0][1] for l in map(json.loads, open(CP / f'{f}.kept.jsonl')) if 'lamp' in l['why']}
            o['greens_the_trial_misread_in_the_sample'] = [[i['reads'], kept[i['seed'], i['t']]] for i in s.info if (i['seed'], i['t']) in kept]; o['trial'] = {k: load(CP / f'{f}.totals.json')[k] for k in ('green_looks', 'green_read_red')}
        print(x, o)
    (OUT / 'after.json').write_text(json.dumps(out, indent=1, default=float)); print('DONE')


if __name__ == '__main__': dict(check=check, score=score, after=after)[sys.argv[1]]()
