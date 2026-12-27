"""exp318: the tables. Standard library only, on the Mac. Args: cal <file>  (step 2 against the model and its marks) | price <file> [today's calibrated games: file]"""
import json, sys
from collections import Counter
from pathlib import Path
O = Path('results/exp318')
load = lambda f: json.loads((O / f'{f}.json').read_text())
top = lambda s: s['seen'] < 16 and s['y'] < 45
bot = lambda s: s['seen'] < 16 and s['y'] > 186


def share(z):
    """ratio of sums; its error with the starts as units (draws of one start are added first)"""
    by = {}
    for r in z:
        a = by.setdefault(r['seed'], [0, 0]); a[0] += r['plus']; a[1] += r['minus']
    f, t = sum(a[0] for a in by.values()), sum(sum(a) for a in by.values())
    s, n = f / max(1, t), len(by)
    return 100 * s, 100 * (sum((a[0] - s * sum(a)) ** 2 for a in by.values()) * n / max(1, n - 1)) ** .5 / max(1, t)


def paired(a, b):
    """difference of two shares by start: jackknife over the starts both have"""
    seeds = sorted({r['seed'] for r in a} & {r['seed'] for r in b})
    d = lambda keep: share([r for r in a if r['seed'] in keep])[0] - share([r for r in b if r['seed'] in keep])[0]
    all_, one = d(set(seeds)), [d(set(seeds) - {s}) for s in seeds]
    m, n = sum(one) / len(one), len(one)
    return all_, ((n - 1) / n * sum((x - m) ** 2 for x in one)) ** .5


def facts(z):
    """stands and points as for 24 games"""
    k = 24 / len(z)
    s = [x for r in z for x in r['stands']]
    t, f, g = [x for x in s if top(x)], sum(r['plus'] for r in z), sum(r['minus'] for r in z)
    fi, gi = sum(x['plus'] for x in t), sum(x['minus'] for x in t)
    out = lambda some: 100 * (f - sum(x['plus'] for x in some)) / max(1, f + g - sum(x['plus'] + x['minus'] for x in some))
    return dict(share=share(z), stands=len(t) * k, against=gi * k, plus=fi * k, outside=out(s), decisions=sum(x['n'] for x in t) * k, f=f * k, g=g * k, games=len(z), over=sum(r['done'] for r in z), won=sum(r['done'] and r['plus'] > r['minus'] for r in z), ahead=sum(r['plus'] > r['minus'] for r in z), s=s, k=k)


def line(name, z):
    x = facts(z)
    print(f"{name:26s} games {x['games']} | share {x['share'][0]:.1f} ({x['share'][1]:.1f}) | for 24 games: points {x['f']:.0f} / {x['g']:.0f}, stands at the top {x['stands']:.1f} with {x['decisions']:.0f} decisions, points in them {x['plus']:.1f} / {x['against']:.1f} | share outside all stands {x['outside']:.1f}")
    return x


def marks(x):
    m = {'share 45 to 57': 45 <= x['share'][0] <= 57, 'stands 12 to 50': 12 <= x['stands'] <= 50, 'against in them 45 to 130': 45 <= x['against'] <= 130, 'for in them at most a tenth': x['plus'] <= x['against'] / 10, 'outside 54 to 66': 54 <= x['outside'] <= 66}
    print('   MARKS', {k: 'holds' if v else 'MISSED' for k, v in m.items()})
    return all(m.values())


def cal(name):
    runs, m = load(name), load('model')
    line('the model, 24 starts', m)
    ok = marks(line('today:all', [r for r in runs if r['arm'] == 'today:all']))
    for half, played in (('even', 1), ('odd', 0)):
        line(f'the model, {"odd" if played else "even"} starts', [r for r in m if r['seed'] % 2 == played])
        line(f'today:{half} on them', [r for r in runs if r['arm'] == f'today:{half}'])
    held = marks(line('held out, both halves', [r for r in runs if r['arm'] in ('today:even', 'today:odd')]))
    for a in dict.fromkeys(r['arm'] for r in runs):
        z = [r for r in runs if r['arm'] == a]
        n = sum((Counter(r['n']) for r in z), Counter())
        pc = lambda u, v: round(100 * n[u] / max(1, n[v]), 1)
        print('LOOKS', a, 'top wall, moved', n['top moved'], 'none %', pc('top moved none', 'top moved'), 'not moved', n['top still'], 'none %', pc('top still none', 'top still'), 'paddle within 2', pc('pad within 2', 'pad looks'), 'ball within 2', pc('ball within 2', 'ball looks'),
              'paddle from a fallback case', pc('pad fallback', 'pad looks'), 'ball', pc('ball fallback', 'ball looks'), 'button not as called for', round(100 * n['not as called for'] / n['decisions'], 2), 'broken', round(100 * n['broken'] / n['decisions'], 2))
        s = [x for r in z for x in r['stands'] if top(x)]
        print('  stands at the top by own score', dict(sorted(Counter(x['own'] for x in s).items())), 'lengths', sorted((x['n'] for x in s), reverse=True)[:20])
        print('  by draw', [round(share([r for r in z if r['draw'] == d])[0], 1) for d in sorted({r['draw'] for r in z})])
    print('THE CALIBRATION', 'HOLDS on every mark' if ok and held else 'IS MISSED')


def price(name):
    runs = [r for f in name for r in load(f) if r['arm'].split(':')[1] in ('all', 'exact')]
    by = {}
    for r in runs:
        by.setdefault(r['arm'], []).append(r)
    for a, z in by.items():
        x = line(a, z)
        place = lambda c: 'top' if top(c) else 'bottom' if bot(c) else 'elsewhere'
        c = {p: [s for s in x['s'] if place(s) == p] for p in ('top', 'bottom', 'elsewhere')}
        print('   stands (24 games):', {p: (round(len(v) * x['k'], 1), 'decisions', round(sum(s['n'] for s in v) * x['k']), 'for / against', round(sum(s['plus'] for s in v) * x['k'], 1), round(sum(s['minus'] for s in v) * x['k'], 1)) for p, v in c.items()}, '| games finished', x['over'], 'won', x['won'], 'ahead', x['ahead'], 'of', x['games'])
        n = sum((Counter(r['n']) for r in z), Counter()); b = sum((Counter(r['bottom']) for r in z), Counter()); lv = sum((Counter(r['level']) for r in z), Counter())
        ys = sorted(y for r in z for _, y in r['serves'] if y)
        early = sum(any(f0 < f <= f0 + 200 and v < 0 for f0, _ in r['events']) for r in z for f, v in r['events'])      # 100 decisions = 200 frames
        print('   at the serve: paddle row, quarters', [ys[int(len(ys) * q)] for q in (.25, .5, .75)], 'on the bottom wall %', round(100 * sum(y > 186 for y in ys) / len(ys), 1), '| points lost within 100 decisions of the point before', round(early * x['k'], 1), 'of', round(x['g'], 1))
        if n['pad looks']:
            print('   coverage: paddle looks from a fallback case %', round(100 * n['pad fallback'] / n['pad looks'], 2), 'by case and level', {k: v for k, v in sorted(lv.items()) if not k.endswith(' 0')})
            print('   bottom wall by own score, looks (from a fallback %)', {s: (b[f'{s} looks'], round(100 * b[f'{s} fallback'] / b[f'{s} looks'], 1)) for s in range(21) if b[f'{s} looks']})
            print('   missed paddle looks', n['missed'], 'DOWN pressed', n['missed, DOWN'], '| the first look read again', n['read again after a miss'], 'DOWN by the guard once more', n['read again after a miss, guard presses DOWN'])
    for e in ('all', 'exact'):
        for u, v in (('A', 'today'), ('B', 'today'), ('B', 'A'), ('C', 'today'), ('C', 'B')):
            if f'{u}:{e}' in by and f'{v}:{e}' in by:
                print('PAIRED', e, u, 'less', v, '%.1f (%.1f)' % paired(by[f'{u}:{e}'], by[f'{v}:{e}']))


cal(sys.argv[2]) if sys.argv[1] == 'cal' else price(sys.argv[2:])
