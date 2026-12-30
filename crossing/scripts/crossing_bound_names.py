"""The limits of arm 1 as wrong decisions in 100, against the mean of the 24 unscreened name sets (results/crossing-pal/err3/text/after.json, wrong decisions in 100). A decision is counted wrong if any row is; the bound adds the rows' limits (at most 100). -> results/crossing-pal/bound/rows/names.json"""
import json
from collections import defaultdict
from places import ROOT, load
B = ROOT / 'results/crossing-pal/bound/rows'
a, bound, score, d = load(ROOT / 'results/crossing-pal/err3/text/after.json')['names'], load(B / 'bound.json'), load(B / 'score.json'), load(ROOT / 'results/crossing-pal/err2/slips.json')
first, out = defaultdict(int), {}
for s, page, r, vs, k in d['tuples']:
    if r == 0: first[s, page] += k
SRC = {'exp309': 'Pong, exp316', 'exp310': 'Freeway, exp310', 'exp315': 'Freeway, exp315', 'exp317': 'Skiing, exp317'}
for x, z in a.items():
    if x in SRC: n = max(v for (s, _), v in first.items() if s == SRC[x]); c, b, q = (100 * score[SRC[x]][k] / n for k in ('central', 'bound', 'quantile'))
    else: c, b, q = (100 * bound[x[-1] + '-right']['rows'][k] / 246 for k in ('central', 'bound', 'quantile'))
    m = z['seen_mean_of_24_sets']
    out[x] = dict(central=c, bound=b, quantile=q, seen_mean_of_24_sets=m, seen_middle_set=z['seen_middle_set'], holds=m <= b)
    print(x, {k: round(v, 2) if isinstance(v, float) else v for k, v in out[x].items()})
(B / 'names.json').write_text(json.dumps(out, indent=1))
