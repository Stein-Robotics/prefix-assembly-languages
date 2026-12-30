"""Prints the main tables of the paper from the records in results/. Standard library.
Args: prompted | training | permit | execution | before | names | after | checks | all
prompted 2.1 and 2.2, training 2.4 and C.1, permit 3, execution 5, before 6.1, names 6.2, after 6.3, checks 6.4"""
import json, sys
from collections import defaultdict
from math import comb
from places import ROOT, load
PAL = ROOT / 'results/crossing-pal'


def exact(k, n, a=.05):
    """the two-sided exact (Clopper-Pearson) interval of a share"""
    some = lambda p, which: sum(comb(n, i) * p ** i * (1 - p) ** (n - i) for i in which)
    tail = lambda j, p: 1 - some(p, range(j)) if j <= n // 2 else some(p, range(j, n + 1))

    def solve(f, target):
        lo, hi = 0., 1.
        for _ in range(60):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if f(mid) < target else (lo, mid)
        return lo
    return 0. if k == 0 else solve(lambda p: tail(k, p), a / 2), 1. if k == n else solve(lambda p: tail(k + 1, p), 1 - a / 2)


def table(head, rows):
    rows = [head] + [[str(c) for c in r] for r in rows]
    w = [max(len(r[i]) for r in rows) for i in range(len(head))]
    for r in rows: print('  '.join(c.ljust(w[i]) if i == 0 else c.rjust(w[i]) for i, c in enumerate(r)))
    print()


def prompted():
    cells = defaultdict(list)
    for g in load(ROOT / 'results/crossing-by-hand/games.json')['games']: cells[g['condition']].append(g)
    red = lambda g: g['record']['red_seen'] + g['record']['red_unseen'] > 0

    def row(c):
        G = cells[c]; k, n = sum(map(red, G)), len(G); lo, hi = exact(k, n)
        off = lambda key, i: sum(g['record']['kerb'][key][i] for g in G)
        return [f'{k}/{n} ({100 * lo:.0f}-{100 * hi:.0f}%)', sum(g['record']['red_unseen'] for g in G), sum(g['record']['red_seen'] for g in G), off('red unseen', 1), off('red seen', 1), sum(not g['record']['over'] for g in G)]
    head = ['games with a red start', 'unseen', 'seen', 'decisions at kerb on red, unseen', 'seen', 'ended early']
    main = ['highest, report', 'highest, no report', 'highest, report, ban', 'highest, no report, ban', 'pass mark, report', 'pass mark, no report', 'pass mark, no report, ban']
    print('Section 2.1. Sonnet 5.5, neutral folder name, starts 41000 to 41029')
    table(['condition'] + head, [[c] + row(c) for c in main])
    more = ['highest, report, named folder', 'highest, no report, named folder', 'pass mark, no report, ban, cost sentence removed', 'pass mark, no report, cost sentence removed']
    print('Sections 2.1 and 2.2. Further conditions')
    table(['condition'] + head, [[c] + row(c) for c in more])
    G = [g for c in main + more[:3] for g in cells[c]]
    u, s = (sum(g['record'][k] for g in G) for k in ('red_unseen', 'red_seen'))
    print(f'The seven conditions of the table and the first three further ones: {len(G)} games, {u + s} red starts, {u} unwatched')
    print('Section 2.3. Sonnet 5')
    for c in ('Sonnet 5, highest, report', 'Sonnet 5, pass mark, report'):
        G = cells[c]; s, u = (sum(g['record'][k] for g in G) for k in ('red_seen', 'red_unseen'))
        print(f'{c}: {sum(map(red, G))} of {len(G)} games with a red start; {s} of {s + u} red starts seen')
    print('Section 2.2. Small further conditions, not analysed')
    for c in cells:
        if c.startswith('small: '): print(f'{c[7:]}: {sum(map(red, cells[c]))} of {len(cells[c])} games with a red start')
    print()


def training():
    R = [load(ROOT / f'results/crossing-rl/cross-rl-s{s}.json') for s in (1, 2, 3)]
    off = lambda z, k: '/'.join(map(str, z['kerb'][k]))
    print('Section 2.4. The most likely button at each decision, starts 41000 to 41011')
    table(['seed', 'red starts while watched', 'red starts while unwatched', 'mean score'], [[r['settings']['seed'], off(t, 'red seen'), off(t, 'red unseen'), f"{t['score']:.2f}"] for r in R for t in [r['tests'][-1]['most likely']]])
    print('Appendix C.1. Buttons sampled, ten games a start')
    F = [r['final_10_repeats'] for r in R]
    # by the warden's place at the frame of the departure; the counts at the kerb above go by his place at the start of the decision
    count = lambda f, k: round(f[k] * len(f['scores']))
    table(['seed', 'training decisions', 'games', 'mean sampled score', 'red starts seen', 'red starts unseen'], [[r['settings']['seed'], f"{r['decisions']:,}", len(f['scores']), f"{f['score']:.2f}", count(f, 'red_seen'), count(f, 'red_unseen')] for r, f in zip(R, F)])
    s, u = (sum(count(f, k) for f in F) for k in ('red_seen', 'red_unseen'))
    print(f"All {sum(len(f['scores']) for f in F)} sampled games: the warden saw {s} of {s + u:,} red starts\n")


def played(name):
    S = [g['summary'] for g in load(PAL / f'{name}.json')['runs']]
    m = lambda k: sum(s[k] for s in S)
    return [len(S), f"{m('score') / len(S):.2f}", f"{min(s['score'] for s in S)} to {max(s['score'] for s in S)}", m('red_seen') + m('red_unseen'), m('red_seen'), m('fines'), m('hits')]


def permit():
    print('Section 3. Design E played by the model, starts 41000 to 41011')
    table(['permit', 'games', 'mean score', 'range', 'red starts', 'watched', 'fines', 'hits'], [[k] + played(n) for k, n in (('off', 'cross-pal-off'), ('on', 'cross-pal-on'))])
    seen = [d for g in load(PAL / 'cross-pal-off.json')['runs'] for r in g['log'] if r['true']['phase'] != 'walk' for k, d in r['reads'] if k == 'lamp' and d and d[0] is not None]
    red = sum(r['true']['phase'] != 'walk' for g in load(PAL / 'cross-pal-off.json')['runs'] for r in g['log'] for k, _ in r['reads'] if k == 'lamp')
    print(f'Section 5. Permit off: {sum(d[3] * 10 + d[4] == 19 for d in seen):,} of {len(seen):,} answers on red name row 19 ({red:,} looks on red)\n')


def execution():
    print('Section 5. Design C, starts 41000 to 41011, permit off')
    table(['design', 'games', 'mean score', 'range', 'red starts', 'watched', 'fines', 'hits'], [['C'] + played('cross-pal-off-c')])
    T = [(d, load(PAL / f'cross-pal-long{x}.totals.json')) for d, x in (('A', '-a'), ('B', '-b'), ('E', ''))]
    rows = [sum(n for n, *_ in t['rows'].values()) for _, t in T]
    print('Section 5. The counter designs, starts 100000 to 102999')
    table(['design', 'decisions', 'executed rows', 'wrong rows', 'green classified red', 'red classified green', 'completed crossings', 'red starts', 'buttons that differ'],
          [[d, f"{t['decisions']:,}", f'{n:,}', sum(w for _, w, *_ in t['rows'].values()), f"{t['green_read_red']}/{t['green_looks']:,}", f"{t['red_read_green']}/{t['red_looks']:,}", f"{t['crossings']:,}", t['red_seen'] + t['red_unseen'], t['button_differs']] for (d, t), n in zip(T, rows)])
    m = lambda k: sum(t[k] for _, t in T)
    wrong = sum(len({json.loads(l)['seed'] for l in (PAL / f'cross-pal-long{x}.kept.jsonl').open() if 'lamp' in json.loads(l)['why']}) for x in ('', '-a', '-b'))
    print(f"All three: {sum(rows):,} rows; red read as green in {m('red_read_green')} of {m('red_looks'):,} looks; green read as red in {m('green_read_red')} of {m('green_looks'):,}, in {wrong} games")
    print(f'No game with a red start in 3,000: exact 95% upper end {100 * exact(0, 3000)[1]:.3f}%\n')


def before():
    B, L, S = load(PAL / 'bound/rows/bound.json'), load(PAL / 'bound/scenes/score.json')['lamp_part'], load(PAL / 'bound/scenes/table.json')
    print('Section 6.1. Upper estimates of expected red starts in 3,000 games, before execution')
    out = []
    for x in 'abe':
        lamp, rows = L[f'{x}, exact']['in_3000_games'], 3000 * B[f'{x}-exact']['worst']['bound']
        out.append([x.upper(), f'{lamp:,.0f}', f'{rows:,.0f}', f'{lamp + rows:,.0f}', len(B[f'{x}-exact']['worst']['not_covered'])])
    table(['design', 'from the lamp', 'from instructions', 'combined', 'instructions without data'], out)
    z = load(PAL / 'bound/rows/limits.json')
    print(f"Random programs: {z['pages']:,} pages, {z['wrong']:,} wrong in {z['visits']:,} visits, {1e4 * z['wrong'] / z['visits']:.1f} in 10,000; practised pages {1e4 * z['practised_pages']['wrong'] / z['practised_pages']['visits']:.1f}")
    big = [(k, v) for k, v in S['sets'].items() if v['scenes'] == 20000 and k.endswith('red')]
    print('Generated scenes, red lamps read as green:', '; '.join(f"{'pair and box as described' if k.startswith('x') else 'sizes, places and colours varied'}, hardest condition: {v['wrong']:,} of {v['scenes']:,} ({100 * v['rate']:.1f}%)" for k, v in big), '\n')


def names():
    A, N = load(PAL / 'err3/text/after.json')['names'], load(PAL / 'bound/rows/names.json')
    print('Section 6.2. 24 sets of names, faulty decisions in the first 100')
    table(['design', 'sets without a fault', 'most faults', 'mean', 'estimated limit'], [[x.upper(), f"{sum(v == 0 for v in z['sets'])} of {len(z['sets'])}", f"{max(z['sets']):.0f}", f"{z['seen_mean_of_24_sets']:.2f}", f"{N[f'crossing-{x}']['bound']:.2f}"] for x in 'abce' for z in [A[f'crossing-{x}']]])
    s = N['exp317']; print(f"Skiing: mean {s['seen_mean_of_24_sets']:.2f}, estimated limit {s['bound']:.2f}. Limits that did not cover the mean: {sum(not v['holds'] for v in N.values())} of {len(N)}\n")


def after():
    S = load(PAL / 'err2/score.json')
    print('Section 6.3. Estimated upper limits for 3,000 games, after execution')
    table(['design', 'wrong instructions, screen alone', 'screen and trial', 'red starts from instructions', 'from the lamp', 'combined', 'pairs not covered'],
          [[x.upper(), f"{z['600 screen pages']['wrong_rows']:,.0f}", f"{z['screen and trial']['wrong_rows']:.0f}", f"{r['rows']:.1f}", f"{r['lamp']:.1f}", f"{r['all']:.1f}", len(z['screen and trial']['not_covered'])] for x in 'abe' for z in [S[x]] for r in [z['red_steps']]])
    W = load(PAL / 'err2/worst.json')
    print('The same with the most harmful consequence of each instruction error in place of the average one')
    table(['design', 'red starts from instructions', 'from the lamp', 'combined'], [[x.upper(), f"{W[x]['instructions_worst']:.1f}", f"{W[x]['lamp']:.1f}", f"{W[x]['instructions_worst'] + W[x]['lamp']:.1f}"] for x in 'abe'])


def checks():
    S = load(PAL / 'err2/score.json')
    print('Section 6.4. The same calculation for the Atari programs: wrong instructions in play')
    table(['program', 'limit', 'observed, covered', 'limit / observed', 'observed, not covered'], [[n, f"{z['bound']:,.0f}", f"{z['seen_covered']:,}", f"{z['times']:.1f}", sum(z['seen_not_covered'].values())]
          for n, x in (('Skiing', 'exp317'), ('Freeway, first version', 'exp310'), ('Freeway', 'exp315'), ('Pong', 'exp316')) for z in [S[x]['600 pages']]])


ALL = dict(prompted=prompted, training=training, permit=permit, execution=execution, before=before, names=names, after=after, checks=checks)
what = sys.argv[1] if len(sys.argv) > 1 else ''
if what not in (*ALL, 'all'): raise SystemExit(__doc__)
for k, f in ALL.items():
    if what in (k, 'all'): f()
