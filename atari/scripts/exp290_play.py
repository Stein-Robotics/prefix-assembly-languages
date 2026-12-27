"""exp290 `play`: pong-save.pal, whose save lines carry the four cells; Python opens the next page with what stands in them, in the order written, and knows nothing else. exp289_pong's harness.
Args: names name sets checkpoint              names chosen on 100 recorded decisions, confirmed on 200 others
      python name first count cap             Python with the same program
      play name first count cap checkpoint names-file
      choose name names-file checkpoint       the one more round: 300 new recorded decisions to choose among the best 12 of `names`, 200 new ones, never seen, to confirm
      report name [python name]               on the Mac too: no model"""
import json, sys
ARGS = sys.argv[1:]
from collections import Counter
from pathlib import Path
OUT = Path('results/exp290')


def set_up(checkpoint=None):
    import exp288_page as H
    H.SAVES[0] = True
    import exp289_page as W
    import exp289_pong as X
    W.SOURCE = W.SOURCE.with_name('pong-save.pal')
    old, init = X.OUT, X.Cases.__init__

    def cases(self, q, group):
        X.OUT = old                                                # the recorded decisions of exp289
        init(self, q, group)
        X.OUT = OUT
    X.Cases.__init__, X.OUT, X.ARGS = cases, OUT, ARGS
    if checkpoint:
        X.CK = X.KEEP / f'exp290/{checkpoint}.pt'
    return X


def choose(name, names_file, checkpoint):
    """100 decisions gave ten sets 97 to 100, and the best of them had 91.5 on others: too few to tell them apart. New starts, 29400 on"""
    import random
    X = set_up(checkpoint)
    X.EXTRA[0], X.GROUPS = 29440, dict(wide=(29400, 6, 300), fresh=(29410, 4, 200))
    if not (OUT / 'record.json').exists():
        X.record('record')
    q, w = X.ready()
    tried = json.loads((OUT / f'{names_file}.json').read_text())['tried']
    rng = random.Random(28902)
    sets, best = [X.W.program(rng) for _ in tried], sorted(tried, key=lambda t: (-t['whole'], -t['brief']['same'], t['set']))[:12]

    def run(group, some):
        rows = json.loads((OUT / 'record.json').read_text())
        c = X.Cases.__new__(X.Cases)
        c.rows, c.frames = [r for r in rows if r['group'] == group], X.np.load(OUT / 'record.npz')['frames']
        c.feats = X.pictures(q, [c.frames[r['frame']] for r in c.rows])
        for k in some:
            w.load(sets[k])
            jobs = c.jobs(sets[k])
            yield k, X.grade(sets[k], jobs, w.write(jobs, c.feats))
    out = {}
    for k, rows in run('wide', [t['set'] for t in best]):
        out[k] = X.brief(rows)
        print('WIDE', k, 'on the first 100', tried[k]['whole'], out[k], X.slips(sets[k], rows, 3), flush=True)
    k = max(out, key=lambda k: (out[k]['whole'], out[k]['same'], -k))
    for k, rows in run('fresh', [k]):
        first = next(i for i, r in enumerate(sets[k]['rows']) if r[0] == 'save')
        print('FRESH', k, X.brief(rows), 'save lines wrong', sum(first <= s[0] < len(sets[k]['rows']) for r in rows for s in r['slips']), 'ends', dict(Counter(r['end'] for r in rows)))
        [print('KIND', a, b) for a, b in X.kinds(rows).items()]
        print('SLIPS', X.slips(sets[k], rows))
    (OUT / f'{name}.json').write_text(json.dumps(dict(wide=out, best=k, program=sets[k], fresh=rows), default=float))
    print('seconds', X.took()); print('DONE')


def report(name, python=None):
    d = json.loads((OUT / f'{name}.json').read_text())
    p, runs = d['program'], d['runs']
    own, num = {c: x for x, c in p['names'].items()}, lambda x: x if type(x) in (int, float) else None
    z = [l for r in runs for l in r['log']]
    mean = lambda x: sum(x) / max(1, len(x))
    se = lambda x: (sum((a - mean(x)) ** 2 for a in x) / (len(x) - 1) / len(x)) ** .5
    s = [r['score'] for r in runs]
    print('scores', s, 'mean', round(mean(s), 2), 'se', round(se(s), 2), 'for / against', sum(e[1] > 0 for r in runs for e in r['events']), sum(e[1] < 0 for r in runs for e in r['events']))
    if python:
        for who, q in json.loads((OUT / f'{python}.json').read_text())['runs'].items():
            t = [r['score'] for r in q]
            print('python', who, t, round(mean(t), 2), round(se(t), 2), 'model minus it', round(mean([a - b for a, b in zip(s, t)]), 2), round(se([a - b for a, b in zip(s, t)]), 2))
    for what, g in (('all', z), ('ball there', [l for l in z if l['xy'][0]]), ('no ball', [l for l in z if not l['xy'][0]])):
        print(what, len(g), 'whole', round(100 * mean([not l['slips'] and l['end'] == 'done' for l in g]), 1), 'button as from own digits', round(100 * mean([l['slot'] == l['own'] for l in g]), 2), 'no legal', sum(l['slot'] not in (1, 2, 3) for l in g), 'WAIT', round(100 * mean([l['slot'] == 2 for l in g]), 1),
              'as from true digits', round(100 * mean([l['slot'] == l['colours'] for l in g]), 1), 'all saved cells right', round(100 * mean([l['as_program'] for l in g]), 2), 'saved what stands on the page', round(100 * mean([l['carried'] for l in g]), 2), 'ends', dict(Counter(l['end'] for l in g)))
    print('by game', [round(100 * mean([l['slot'] == l['own'] for l in r['log']]), 1) for r in runs])
    near = lambda l, k: l[('ball', 'pad')[k]] and l[('ball', 'pad')[k]][0] is not None and max(abs(v - w) for v, w in zip(((l[('ball', 'pad')[k]][a] * 10 + l[('ball', 'pad')[k]][a + 1] + (l[("ball", "pad")[k]][a + 2] + .5) / 4) * 2 for a in (0, 3)), l['xy'][k])) <= 2
    for k, t in enumerate(('ball', 'paddle')):
        g = [l for l in z if l['xy'][k]]
        print(t, 'within 2', round(100 * mean([bool(near(l, k)) for l in g]), 1))
    show = lambda i: 'end' if i >= len(p['rows']) else ' '.join([p['rows'][i][0], *(str(own[x[1]] if x[0] == 'c' else x[1]) if type(x) is list else str(own[x]) for x in p['rows'][i][1:4] if x is not None)])
    c, w = Counter(tuple(l['slips'][0]) for l in z if l['slips']), Counter(tuple(l['slips'][0]) for l in z if l['slips'] and l['slot'] != l['own'])
    print('pages with a slip', sum(c.values()), 'wrong buttons', sum(l['slot'] != l['own'] for l in z))
    for k, n in c.most_common(14):
        print('  ', k, show(k[0]), n, 'wrong buttons', w[k])
    first = next(i for i, r in enumerate(p['rows']) if r[0] == 'save')
    print('slips in save lines', sum(n for k, n in c.items() if first <= k[0] < len(p['rows'])), 'of', sum(len(l['saved']) for l in z), 'lines')
    other = Counter({k: n for k, n in c.items() if k[1].strip().isalpha() and len(k[1].strip()) == 1 and k[1] != k[2] and k[1].lower() == k[2].lower()})
    print('the letter in the other case', sum(other.values()), 'pages, wrong buttons', sum(w[k] for k in other))
    times = Counter()
    for l in z:                                                    # how often line 76 had to work out 3 x 2 or 4 x 2, from the digits read
        if l['pad'] and l['pad'][0] is not None and None not in l['was'] and l['ball'] and l['ball'][0] is not None:
            times[(l['pad'][3] - l['was'][2]) * 10 + l['pad'][4] - l['was'][3]] += 1
    print('3 x 2 in the slide line asked', times[3], 'wrong', sum(n for k, n in c.items() if show(k[0]) == 'times slide slide 2' and k[1] == '6'), '| 4 x 2 asked', times[4], 'wrong', sum(n for k, n in c.items() if show(k[0]) == 'times slide slide 2' and k[1] == '8'))


if __name__ == '__main__':
    what, a = ARGS[0], ARGS[1:]
    if what == 'report':
        report(*a)
    elif what == 'choose':
        choose(*a)
    elif what == 'names':
        set_up(a[2]).names(a[0], int(a[1]))
    elif what == 'python':
        set_up().python(a[0], *map(int, a[1:4]))
    else:
        X = set_up(a[4])
        X.GIVEN[0] = X.tuples(json.loads((OUT / f'{a[5]}.json').read_text())['program'])
        X.play(a[0], *map(int, a[1:4]), 20)
