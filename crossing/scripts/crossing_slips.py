"""Second estimator, stages (a) and (b): the anatomy of the rows the machine (the released Atari prefix vectors) wrote wrong. Reads logs, no model. Standard library.
Args: atari      (CPU, about 5 minutes) every first wrong row in the scored play of Skiing (exp317), Freeway (exp310, exp315) and Pong (exp316, all 463,766 decisions) -> results/crossing-pal/err2/slips.json
      show       the tables of that file
      context    whether the rest of the page's text decides when a confusion fires -> context.json
      screens    the 24 name sets of each Crossing design and of each Atari program: pages written whole, which row and which words -> results/crossing-pal/err2/screens.json
A PAIR is (page, row, value the row holds) or (page, row, 'words') for the row's fixed words: names, operation, next lines, yes and no. A REPEATED CONFUSION is one wanted and one written word at one row of one program, seen 3 times or more; the rest are strays.
Only the first wrong row of a page counts. Which rows ran and with which values: the page run again by Python on the digits the model read."""
import glob, gzip, json, sys
from collections import Counter, defaultdict
from pathlib import Path
from places import ROOT, ATARI, load as load_file
import crossing_rates as R
WORDS = ('red blue green black white gold north south east west river stone cloud fire tree star moon rain snow wind sand lake hill road '
         'door wall lamp book ship horse bird fish bread salt milk iron glass paper king queen child friend winter summer morning night city house').split()      # the 48 cell names, as in exp260_machine.py
OUT = ROOT / 'results/crossing-pal/err2'
AFTER = 'pong, the page after one that broke off'
BINS = (0, 150, 350, 600, 1000, 10 ** 9)
band = lambda at: next(i for i in range(5) if at < BINS[i + 1])
NAMES = set(WORDS[:48])
T = R.T
strip = lambda w: w.strip(' ')


def walk(p, cells, looks):
    """the page on the model's own digits -> [(row, kind, tokens of rows before it, its values in the order they stand)], cells, saved. crossing_rates.rerun with the values kept"""
    cell, saved, i, now, out, at, looks = {c: cells.get(c) for c in p['inputs']}, {}, 0, R.SEEN, [], 0, iter(looks)
    get = lambda x: cell.get(x[1]) if x[0] == 'c' else x[1]
    rows, n = p['rows'], len(p['rows'])
    while i < n:
        op, dst, a, b, to = rows[i]
        row, i = i, i + 1
        if op == 'look': now = next(looks, None) or R.SEEN; vs = ()
        elif op == 'take': cell[dst] = v = now[R.PLACES[a[1] - 1]]; vs = (a[1], v)
        elif op == 'save': saved[dst] = v = get(a); vs = (v,)
        elif op in ('jpos', 'jnot'):
            v = get(a); vs = (v,)
            if (v is not None and v > 0) == (op == 'jpos'): i = to
        else:
            u = [get(x) for x in (a, b) if x is not None]
            cell[dst] = v = None if None in u else T.CALC[op](*u)
            vs = (*u, v)
        out.append((row, op, at, vs))
        at += R.COST[op]
    return out, cell, saved


def atari():
    """(program, page name, program page, rows run, first slip or None, game, was the button wrong)"""
    for source, path, stay in (('Skiing, exp317', 'results/exp317/e317play.json', 1), ('Freeway, exp310', 'results/exp310/e310free.json', 3), ('Freeway, exp315', 'results/exp315/e315play.json', 3)):
        d = json.loads(Path(path).read_text())
        for g in d['runs']:
            held, turn = {}, 0
            for r in g['log']:
                reads, k, slips = [x[2] if isinstance(x[1], list) else x[1] for x in r['reads']], 0, {}
                for s in r['slips']: slips.setdefault(s[0], s[1:])
                for p in d['program']:
                    turn += 1
                    n = sum(x[0] == 'look' for x in p['rows'])
                    had = dict(held)
                    ran, _, saved = walk(p, {c: v for c, (v, t) in held.items() if turn - t <= stay}, reads[k:k + n])
                    n = sum(x[1] == 'look' for x in ran); mine = reads[k:k + n]; k += n
                    held |= {c: (v, turn) for c, v in saved.items()}
                    yield source, p['name'], p, ran, slips.get(p['name']), g['seed'], not r['same'], (tuple(sorted((c, v) for c, (v, t) in had.items() if turn - t <= stay)), str(mine))
    d = json.loads((ATARI / 'results/exp316/e316pong.json').read_text())
    p, K, before = d['program'], {k: i for i, k in enumerate(d['keys'])}, {}
    src, look, things = {}, -1, []
    for x in p['rows']:
        if x[0] == 'look': look += 1; things.append(next(k for k, c in p['names'].items() if c == x[2][1]))
        elif x[0] == 'take': src[x[1]] = look, R.PLACES[x[2][1] - 1]
    for f in sorted(glob.glob(f'{ATARI}/results/exp316/e316pong-log/*.gz')):
        for l in gzip.open(f, 'rt'):
            l = json.loads(l)
            reads, (was, broke), slip = [l[K[t]] for t in things], before.get(l[K['game']], (None, False)), l[K['slips']]
            if broke: was = None                                   # the page before broke off before its save lines: its cells do not stand on this page at all
            cells = {int(c): None if was is None or was[src[s][0]] is None else was[src[s][0]][src[s][1]] for c, s in p['old'].items()}
            yield 'Pong, exp316', AFTER if broke else 'pong', p, walk(p, cells, reads)[0], slip[0] if slip else None, l[K['game']], l[K['slot']] != l[K['own']], (tuple(cells.items()), str(reads))
            before[l[K['game']]] = [None if r is None or r[0] is None else r for r in reads], l[K['end']] != 'done'


def text(p, i):
    """a row in the program's own names"""
    if i >= len(p['rows']): return 'end'
    own = {c: x for x, c in p['names'].items()}
    op, dst, a, b, to = p['rows'][i]
    s = lambda x: str(own.get(x[1], x[1]) if x[0] == 'c' else x[1])
    return ' '.join([op, *([str(own.get(dst, dst))] if dst is not None else []), *(s(x) for x in (a, b) if x is not None), *([f'to row {to}'] if to is not None else [])])


def sort(want, got):
    w, g = strip(want), strip(got)
    side = lambda x: 'value' if x in R.VALUE and x != 'none' else 'none' if x == 'none' else 'name' if x in NAMES else 'operation' if x in R.OPS else 'yes or no' if x in ('yes', 'no') else 'line or other word'
    a, b = side(w), side(g)
    if a == b == 'value':
        n = R.NUM.index(R.VALUE[g]) - R.NUM.index(R.VALUE[w])
        return 'value for value', 'other case of the letter' if w.lower() == g.lower() else f'{n:+d} steps of the book'
    return f'{b} for {a}', ''


def run_atari():
    pages, bands, pair, slips, tuples, lost = Counter(), Counter(), Counter(), [], Counter(), 0
    prog = {}
    for src, name, p, ran, slip, game, bad, _ in atari():
        prog[src, name] = p
        pages[src, name] += 1
        for r, op, at, vs in ran:
            c = 'none' if None in vs else 'large' if any(abs(v) > 10 for v in vs) else 'small'
            bands[src, op, c, band(at)] += 1
            tuples[src, name, r, vs] += 1
        if slip:
            hit = next((x for x in ran if x[0] == slip[0]), None)
            slips.append(dict(src=src, page=name, row=slip[0], text=text(p, slip[0]), want=slip[1], got=slip[2], x=slip[3] if len(slip) > 3 else None, at=hit and hit[2], op=hit and hit[1], vs=hit and hit[3], game=game, bad=bool(bad)))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'slips.json').write_text(json.dumps(dict(pages=[[*k, n] for k, n in pages.items()], bands=[[*k, n] for k, n in bands.items()], tuples=[[*k, n] for k, n in tuples.items()], slips=slips)))
    print('pages', dict(pages), 'slips', len(slips), 'different (row, values)', len(tuples)); print('DONE')


def key(s):
    """slip -> its pair's last part, and whether the rerun has that value in the row"""
    w = strip(s['want'])
    if w not in R.VALUE: return 'words', s['vs'] is not None
    return R.VALUE[w], s['vs'] is not None and R.VALUE[w] in s['vs']


def load():
    d = load_file(OUT / 'slips.json')
    n, rows = Counter(), Counter()
    for src, page, r, vs, k in d['tuples']:
        rows[src, page, r] += k
        for v in set(vs): n[src, page, r, v] += k
        n[src, page, r, 'words'] += k
    return d, n, rows


def confusions(d, n):
    group = defaultdict(list)
    for s in d['slips']: group[s['src'], s['page'], s['row'], s['want'], s['got']].append(s)
    pages = Counter()
    for s, p, k in d['pages']: pages[s] = max(pages[s], k)
    out = []
    for (src, page, row, want, got), z in group.items():
        v, ok = key(z[0])
        o = n[src, page, row, v]
        out.append(dict(src=src, page=page, row=row, text=z[0]['text'], want=want, got=got, pair=v, k=len(z), n=o, there=sum(key(s)[1] for s in z), share=len(z) / o if o else None, at=sorted(s['at'] for s in z if s['at'] is not None), bad=sum(s['bad'] for s in z), games=len({s['game'] for s in z}),
                        kind=sort(want, got), screen=3.0 * pages[src] / len(z), vs=Counter(str(s['vs']) for s in z)))
    return sorted(out, key=lambda c: -c['k'])


def show():
    d, n, rows = load()
    T_ = {(s, p, r, str(tuple(vs))): k for s, p, r, vs, k in d['tuples']}
    c = confusions(d, n)
    for src in dict.fromkeys(s for s, *_ in d['pages']):
        z = [x for x in c if x['src'] == src]
        rep = [x for x in z if x['k'] >= 3]
        print(f"\n{src}: pages {[(p, k) for s, p, k in d['pages'] if s == src]}, first wrong rows {sum(x['k'] for x in z)}; repeated confusions {len(rep)} with {sum(x['k'] for x in rep)} slips, strays {sum(x['k'] for x in z if x['k'] < 3)} (of them {sum(1 for x in z if x['k'] == 1)} seen once); value not in the rerun's row {sum(x['k'] - x['there'] for x in z)}")
        print('  by kind (slips):', Counter({k: v for k, v in sum((Counter({' '.join(x['kind']).strip(): x['k']}) for x in rep), Counter()).items()}).most_common(12))
        w = sum(x['k'] for x in rep)
        for lo, hi in ((0, .001), (.001, .01), (.01, .1), (.1, .5), (.5, .9), (.9, 9)): print(f'    fires on {lo:.1%} to {hi:.1%} of its opportunities:', sum(lo <= (x["share"] or 0) < hi for x in rep), 'confusions,', sum(x['k'] for x in rep if lo <= (x['share'] or 0) < hi), 'slips')
        for x in rep[:14]:
            top = [(a, k, T_.get((src, x['page'], x['row'], a.replace('[', '(').replace(']', ')')), 0)) for a, k in x['vs'].most_common(3)]
            print(f"  {x['k']:4d} of {x['n']:6d} = {100 * (x['share'] or 0):6.2f}%  {x['page']} row {x['row']} `{x['text']}` {x['want']!r}->{x['got']!r} [{x['pair']} {' '.join(x['kind'])}] tokens before {x['at'][0] if x['at'] else None}-{x['at'][-1] if x['at'] else None}; games {x['games']}; wrong button {x['bad']}; screen pages for 95% {x['screen']:.0f}; by the row's values (fired, met): {top}, {len(x['vs'])} different")
    rep = [x for x in c if x['k'] >= 3]
    print('\nALL: slips', sum(x['k'] for x in c), 'repeated', sum(x['k'] for x in rep), 'in', len(rep), 'confusions')
    print('STRAYS by kind of numbers and place (wrong of run)')
    few = {(x['src'], x['page'], x['row'], x['want'], x['got']) for x in rep}
    wrong = defaultdict(lambda: [0, 0])
    for s in d['slips']:
        if s['at'] is None: continue
        cls = 'none' if None in s['vs'] or strip(s['want']) == 'none' else 'large' if any(abs(v) > 10 for v in s['vs']) else 'small'
        wrong[s['src'], cls, band(s['at'])][(s['src'], s['page'], s['row'], s['want'], s['got']) in few] += 1
    run = Counter()
    for s, op, cls, b, k in d['bands']: run[s, cls, b] += k
    for s in dict.fromkeys(s for s, *_ in d['pages']):
        for cls in ('small', 'large', 'none'): print(f'  {s:16s} {cls:6s}', '  '.join(f'{BINS[b]}+: {wrong[s, cls, b][0]} stray, {wrong[s, cls, b][1]} repeated of {run[s, cls, b]:,}' for b in range(5) if run[s, cls, b]))
    (OUT / 'confusions.json').write_text(json.dumps([dict(x, vs=x['vs'].most_common(5), at=[x['at'][0], x['at'][-1]] if x['at'] else None) for x in c], indent=0))


def context():
    """what else decides: for every confusion seen 20 times or more, at the row values it fires on most: do pages with the same text (opening cells and digits read) all slip or all not, and which earlier value on the page splits them best"""
    d, n, _ = load()
    aim = {}
    for c in confusions(d, n):
        if c['k'] >= 20: aim.setdefault((c['src'], c['page'], c['row']), []).append((eval(c['vs'].most_common(1)[0][0]), c['want'], c['got'], c['k']))
    seen = defaultdict(list)
    for src, name, p, ran, slip, game, bad, words in atari():
        for r, op, at, vs in ran:
            for v, w, g, k in aim.get((src, name, r), ()):
                if list(vs) == list(v): seen[src, name, r, w, g].append((slip is not None and slip[0] == r and slip[1:3] == [w, g], words, {q: x[-1] for q, _, _, x in ran if x and q < r} | {'place': at}))
    out = []
    for (src, name, r, w, g), z in seen.items():
        fired, texts = sum(x[0] for x in z), defaultdict(lambda: [0, 0])
        for f, t, _ in z: texts[t][0] += f; texts[t][1] += 1
        many = [(a, b) for a, b in texts.values() if b >= 5 and a]
        best = []
        for q in {q for _, _, e in z for q in e}:
            by = defaultdict(lambda: [0, 0])
            for f, _, e in z: by[e.get(q, 'not run')][0] += f; by[e.get(q, 'not run')][1] += 1
            best.append((sum(a * a / b for a, b in by.values()), str(q), {str(k): v for k, v in sorted(by.items(), key=lambda x: -x[1][0])[:4]}, len(by)))
        best.sort(key=lambda x: -x[0])
        out.append(dict(src=src, page=name, row=r, want=w, got=g, fired=fired, met=len(z), texts=len(texts), texts_met_5_times_that_slipped=len(many), of_them_always=sum(a == b for a, b in many), pages_in_them=sum(b for _, b in many), slips_in_them=sum(a for a, _ in many), best=[(q, round(x / max(1, fired), 3), by, k) for x, q, by, k in best[:3]]))
        print(json.dumps(out[-1]), flush=True)
    (OUT / 'context.json').write_text(json.dumps(out)); print('DONE')


def screens():
    out = {}
    for f in ('crossing-pal/design-a', 'crossing-pal/design-b', 'crossing-pal/design-c', 'crossing-pal/design-e', 'exp317', 'exp310', 'exp315', 'exp309'):
        s, c = (json.loads(((ROOT if f.startswith('crossing') else ATARI) / f'results/{f}/{x}.json').read_text()) for x in ('screen', 'choose'))
        s = s['tried'] if isinstance(s, dict) else s
        whole = lambda t: t.get('whole', t['brief']['whole'])
        z = [(t['set'], whole(t), t['slips']) for t in s]
        out[f] = dict(best=c['best'], sets=z, wide={k: v['whole'] for k, v in c['wide'].items()}, fresh=[sum(r['whole'] for r in c['fresh']), len(c['fresh'])], fresh_slips=[r['slips'][0] for r in c['fresh'] if r['slips']])
        count = lambda x: x[0]
        rep = [k for k, _, l in z if any(count(x) >= 3 for x in l)]
        print(f"\n{f}: 24 sets on 100 pages: all whole {sum(w == 100 for _, w, _ in z)}, 95 to 99 {sum(95 <= w < 100 for _, w, _ in z)}, under 95 {sum(w < 95 for _, w, _ in z)}; sets with a confusion seen 3 times or more: {len(rep)}; chosen {c['best']}: wide {c['wide'][str(c['best'])]['whole']}, fresh {sum(r['whole'] for r in c['fresh'])} of {len(c['fresh'])}")
        for k, w, l in z:
            if l and (f.startswith('crossing') or w < 90): print('  set', k, w, l[:4])
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'screens.json').write_text(json.dumps(out))


if __name__ == '__main__': dict(atari=run_atari, show=show, context=context, screens=screens)[sys.argv[1]]()
