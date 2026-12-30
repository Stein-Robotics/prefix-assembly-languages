"""The retrospective limit on red starts from instruction errors (paper, section 6.3) with the most harmful consequence in place of the average one.
No model, no GPU; standard library; reads result files only. Run: python3 scripts/crossing_err2_worst.py
-> results/crossing-pal/err2/worst.json, and the table printed.
The rule is the one crossing_err2.py scores: 3 * max over covered pairs (instruction, value) of n * h / v, with n the visits in the 3,000 evaluation games and
v the visits in the sample (name screen and short trial). There h is the AVERAGE consequence of an error at that instruction (err2/h-<x>.json: each wrong value and
each wrong name equally likely). Here h is the WORST one (bound/h/<x>-right.json, field `worst`: the most harmful listed substitution, taken anew at every visit
and averaged over the instruction's visits in a game), as in section 6.1. The lamp's part is unchanged and read from err2/score.json."""
import json
from collections import Counter, defaultdict
from places import ROOT, load as load_file

R = ROOT / 'results/crossing-pal'
load = lambda p: load_file(R / p)


def pairs(rows):
    c = Counter()
    for page, r, vs, k in rows:
        for v in {*(json.loads(vs) if isinstance(vs, str) else vs), 'words'}: c[page, r, v] += k
    return c


score, out = load('err2/score.json'), {}
for x in 'abe':
    vis = load(f'err2/visits-crossing-{x}.json')
    mean = {int(k): v['h'] for k, v in load(f'err2/h-{x}.json').items()}
    by = defaultdict(list)
    for r in load(f'bound/h/{x}-right.json')['rows']: by[r['row']].append(r)
    worst = {k: sum(r['worst'] * r['visits'] for r in v) / sum(r['visits'] for r in v) for k, v in by.items() if sum(r['visits'] for r in v)}
    n, v = pairs(vis['night']), pairs(vis['screen'] + vis['screen_about'] + vis['trial'])
    limit = lambda h: max(((3.0 * n[q] * h.get(q[1], 0) / v[q], str(q)) for q in n if v.get(q)), key=lambda z: z[0])
    a, w, red = limit(mean), limit(worst), score[x]['red_steps']
    assert abs(a[0] - score[x]['screen and trial']['red_steps_from_rows'][0]) < 1e-9, 'the average form must give the recorded figure'
    lamp = red['lamp'] if not isinstance(red['lamp'], (list, dict)) else None
    out[x] = dict(instructions_average=a[0], driven_by_average=a[1], instructions_worst=w[0], driven_by_worst=w[1], lamp=lamp, recorded=red)
    print(x.upper(), f'instructions: average {a[0]:.4f} ({a[1]}), worst {w[0]:.4f} ({w[1]}); recorded red_steps {json.dumps(red)[:200]}')
(R / 'err2/worst.json').write_text(json.dumps(out, indent=1))
