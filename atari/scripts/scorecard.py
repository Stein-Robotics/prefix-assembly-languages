"""The scorecard: one command that scores any checkpoint of the current machine on a fixed table (notes/kit.md; the measuring is in wsp/kit.py, which wraps exp288's scoring).
The same items and seeds for every checkpoint, so two checkpoints can be compared pair by pair. Beside every score stands what the harness did.
On the GPU computer, through our launcher (one GPU hold, or several: the same command goes on, RESUME / DONE):
    bash ops/launch.sh <run> scripts/scorecard.py <checkpoint> [fast|full|try] [name=<name>] [draw=<n>]
        draw         the line slots stand in the prefix in an order drawn at random at every pass, and near ties fall with it. The draws are fixed (0); another number gives other draws, to see how much they move
        checkpoint   exp288/look3000 (under work/kept) or a path to a .pt file
        fast         33 seconds in all, 27 of scoring (measured): 100 long programs, 160 scenes for the reader alone, 24 name sets x 10 decisions a game, 50 recorded frames
        full         300 long programs (exp288's own 490 looks), 480 scenes, the same decisions, 300 recorded frames; result name ends in -full
        try          a few items, and the kit's general `settle` checked against exp288's; result name ends in -try
    -> results/scorecard/<name>.json and the table. A name that is finished only prints its table again.
On the Mac, plain Python, no model:
    python3 scripts/scorecard.py show <name>            the table again
    python3 scripts/scorecard.py compare <a> <b>        two results pair by pair (b less a)
    python3 scripts/scorecard.py from288 <name>         results/exp288/<name>.json in the scorecard's form (exp288-<name>, exp288-<name>-full), to compare a new scoring of the same checkpoint against"""
import json, random, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/scorecard'
BUCKETS = ('0-299', '300-599', '600-899', '900-1199', '1200 on')
GROUPS = [('next line (name of the line)', ('next line', 'jump taken', 'jump not taken', 'stop')), ('operand', ('operand', 'from')), ('value read from a cell', ('value', 'value again')),
          ('answer of a sum or product', ('answer',)), ('test and jump targets', ('test', 'target')), ('destination', ('destination', 'into')), ('look and take words', ('look', 'thing', 'take', 'place', 'save')),
          ('digit a take copies', ('taken', 'taken again')), ('digits of a reading (see harness)', ('digit',)), ('form words (=, +, new line)', ('form', 'op', 'label again'))]
# exp288's own scoring of exp288/look3000 on the same items (results/exp288/look3000.json): things there, within 1, within 2, none when absent; recorded decisions on average
REFERENCE = {'fast': dict(long=(146, 46.6, 78.8, 59.3), frames=(90, 75.6, 98.9, 0.0), pong=93.3, freeway=84.6), 'full': dict(long=(490, 41.2, 76.1, 59.0), frames=(529, 70.7, 97.4, 1.4), pong=93.3, freeway=84.6)}
pc = lambda x: round(100 * sum(x) / len(x), 1) if len(x) else None
show = lambda x, w=9: f'{"-" if x is None else x:>{w}}'


def rows_of(res, k):
    z = res.get(k) or {}
    return None if 'error' in z and not z.get('looks') else z.get('rows', z.get('looks'))


def four(rows):
    """things there, within 1, within 2, none when absent, absent"""
    there, gone = [l for l in rows if l['there']], [l for l in rows if not l['there']]
    return len(there), pc([l['off'] <= 1 for l in there]), pc([l['off'] <= 2 for l in there]), pc([l['read'][0] is None for l in gone]), len(gone)


def by_word(rows):
    there = [l for l in rows if l['there']]
    out = []
    for w in ('tiny', 'small', 'medium', 'large', 'tall', 'wide', 'even'):
        z = [l['off'] <= 2 for l in there if w in l.get('parts', ())]
        out.append(f'{w} {show(pc(z), 1)} ({len(z)})')
    for label, ok in (('one word', lambda n: n == 1), ('two', lambda n: n == 2), ('three or more', lambda n: n > 2)):
        z = [l['off'] <= 2 for l in there if 'parts' in l and ok(len(l['parts']))]
        out.append(f'{label} {show(pc(z), 1)} ({len(z)})')
    return ' | '.join(out)


def cells(tokens, kinds=None, leave=()):
    """[right, all] a bucket, summed over kinds"""
    out = [[0, 0] for _ in BUCKETS]
    for k, t in (tokens or {}).items():
        if (kinds is None or k in kinds) and k not in leave:
            out = [[a[0] + b[0], a[1] + b[1]] for a, b in zip(out, t)]
    return out


def line(label, c):
    return f'  {label:<36}' + ''.join(f'{"-" if not n else f"{100 * r / n:.2f} ({n})":>17}' for r, n in c)


def table(res, name=''):
    m, h, sec = res.get('machine', {}), res.get('harness', {}), res.get('seconds', {})
    t = [f"SCORECARD {name} | {res.get('checkpoint', '')} | step {m.get('step')} of {m.get('planned')} | slot rule {'+'.join(m.get('rule', []))}{', a new picture replaces the last' if m.get('drop') else ''} | {res.get('mode')} | "
         f"{round(sum(v for k, v in sec.items() if 'longest' not in k))} seconds of scoring" + ('' if res.get('done') else ' | NOT FINISHED')]
    t.append(f'READINGS of a place, within pixels (the larger of across and down){"things":>10}{"within 1":>10}{"within 2":>10}   `none` when the thing is absent')
    for k, label in (('long', 'in long programs, made-up scenes'), ('alone', 'reader alone, made-up scenes'), ('frames', 'in pong-ask, recorded Pong frames, CUT BY PYTHON')):
        rows = rows_of(res, k)
        if rows is None:
            t.append(f'  {label:<64}' + (f"FAILED: {res[k]['error']}" if k in res else 'not measured'))
            continue
        n, one, two, none, gone = four(rows)
        t.append(f'  {label:<64}{n:>10}{show(one, 10)}{show(two, 10)}   {show(none, 5)} of {gone}' + (f"   (unfinished: {res[k].get('upto')} of {res[k].get('of')} programs)" if not res[k].get('done') else ''))
        if k != 'frames' and any('parts' in l for l in rows):
            t.append(f'      within 2, by a word of the description: {by_word(rows)}')
        if k == 'long':
            t.append(f"      pages without a wrong word, digits not counted: {pc([p['whole'] for p in res[k]['pages']])} of {len(res[k]['pages'])} | looks where a digit was not the best word of the whole vocabulary: {pc([l['forced'] > 0 for l in rows])}")
        if k == 'frames':
            t.append('      within 2 across, down: ' + ' | '.join(f"{what} {pc([l['across'] <= 2 for l in z])}, {pc([l['down'] <= 2 for l in z])} ({len(z)})" for what, z in (('ball', [l for l in rows if l['there'] and l['pong'] == 0]), ('paddle', [l for l in rows if l['there'] and l['pong'] == 1]))))
        t.append(f"      harness: {h.get(k, '')}")
    t.append(f"      harness, every look line: {h.get('look line', '')}")
    t.append(f'WORDS WRITTEN, % right by place on the page (how many){"":<14}' + ''.join(f'{b:>17}' for b in BUCKETS))
    tokens = (res.get('long') or {}).get('tokens')
    for label, kinds in GROUPS if tokens else ():
        t.append(line(label, cells(tokens, kinds)))
    known = {k for _, kinds in GROUPS for k in kinds}
    if tokens and set(tokens) - known:
        t.append(line('other kinds: ' + ' '.join(sorted(set(tokens) - known))[:22], cells(tokens, set(tokens) - known)))
    for k, label, leave in (('long', 'all but digits, long programs', ('digit',)), ('frames', 'all but digits, pong-ask on frames', ('digit',)), ('pong', 'all, Pong decisions', ()), ('freeway', 'all, Freeway decisions', ())):
        if (res.get(k) or {}).get('tokens'):
            t.append(line(label, cells(res[k]['tokens'], leave=leave)))
    t.append(f"      harness: {h.get('tokens', '')}" if tokens else '  not measured')
    t.append('RECORDED DECISIONS, whole, % (every word right)        average      best     worst   name sets')
    for g in ('pong', 'freeway'):
        x = (res.get(g) or {}).get('whole')
        t.append(f'  {g:<50}' + (f'{sum(x) / len(x):>9.1f}{max(x):>10}{min(x):>10}{len(x):>12}' if x else f"FAILED: {res[g]['error']}" if g in res else 'not measured'))
    t.append(f"      harness: {h.get('decisions', '')}")
    if 'check' in res:
        t.append(f"KIT CHECK, the general `settle` against exp288's on the old look line (must be the same): {res['check']}")
    ref = REFERENCE.get(res.get('mode')) if str(res.get('checkpoint', '')).endswith('exp288/look3000') else None
    if ref:
        t.append('REFERENCE, exp288\'s own scoring of this checkpoint on the same items. The decisions must be the same to the decimal. Readings move with the order of the line slots in the prefix, drawn at random at every pass: measured 76.7 and 80.1 within 2 on these 146 looks (draw=0, draw=1):')
        for k in ('long', 'frames'):
            if rows_of(res, k) is not None and res[k].get('done'):
                t.append(f'  {k:<8} things, within 1, within 2, none when absent: here {four(rows_of(res, k))[:4]}  exp288 {ref[k]}')
        t.append('  recorded decisions, average: ' + ', '.join(f"{g} here {round(sum(res[g]['whole']) / len(res[g]['whole']), 1)} exp288 {ref[g]}" for g in ('pong', 'freeway') if (res.get(g) or {}).get('whole')))
    return '\n'.join(t)


# ---- two results pair by pair
def between(pairs, by):
    """b less a in points, with 95% drawn over groups (pages, scenes); from exp288_report.py"""
    groups, rng = {}, random.Random(0)
    for (a, b), g in zip(pairs, by):
        groups.setdefault(g, []).append(100 * (b - a))
    g, out = list(groups.values()), []
    if not g:
        return 'no pairs'
    for _ in range(2000):
        s = rng.choices(g, k=len(g))
        out.append(sum(map(sum, s)) / sum(map(len, s)))
    out.sort()
    return f'{sum(x for z in g for x in z) / sum(map(len, g)):+.1f} ({out[50]:.1f} to {out[1949]:.1f})'


def paired(label, a, b, ok, group):
    """a, b: {item: row}. Items that both have"""
    both = sorted(set(a) & set(b))
    x = [(ok(a[k]), ok(b[k])) for k in both]
    c = lambda u, v: sum(p == u and q == v for p, q in x)
    return f'  {label:<44} pairs {len(both):>5} (only in one: {len(set(a) ^ set(b))}) | a {pc([p for p, _ in x])}  b {pc([q for _, q in x])} | both right {c(True, True)}, only a {c(True, False)}, only b {c(False, True)}, neither {c(False, False)} | b less a {between(x, [group(k) for k in both])}'


def compare(na, nb):
    a, b = (json.loads((OUT / f'{n}.json').read_text()) for n in (na, nb))
    t = [f"COMPARE a = {na} ({a.get('checkpoint')}), b = {nb} ({b.get('checkpoint')}); the same items, pair by pair"]
    if a.get('mode') != b.get('mode'):
        t.append(f"  NOTE: modes differ ({a.get('mode')}, {b.get('mode')}); only items that both hold are paired")
    for k, label in (('long', 'long programs'), ('alone', 'reader alone'), ('frames', 'recorded Pong frames (cut)')):
        ra, rb = rows_of(a, k), rows_of(b, k)
        if ra is None or rb is None:
            t.append(f'  {label}: not in both')
            continue
        key = (lambda l: (l['scene'], l['which'])) if k == 'alone' else (lambda l: (l['page'], l['row']))
        da, db = ({key(l): l for l in r if l['there']} for r in (ra, rb))
        for px in (2, 1):
            t.append(paired(f'{label}, within {px}', da, db, lambda l: l['off'] <= px, lambda k_: k_[0]))
        da, db = ({key(l): l for l in r if not l['there']} for r in (ra, rb))
        t.append(paired(f'{label}, `none` when absent', da, db, lambda l: l['read'][0] is None, lambda k_: k_[0]))
    for g in ('pong', 'freeway'):
        xa, xb = ((r.get(g) or {}).get('whole') for r in (a, b))
        if not xa or not xb or len(xa) != len(xb):
            t.append(f'  {g} decisions: not in both')
            continue
        bad = lambda r: [{w[0] for w in s} for s in r[g]['wrong']]
        only_a, only_b = (sum(len(q - p) for p, q in zip(bad(u), bad(v))) for u, v in ((a, b), (b, a)))
        t.append(f'  {g + " decisions whole":<44} a {sum(xa) / len(xa):.1f}  b {sum(xb) / len(xb):.1f} | name sets where b is better {sum(q > p for p, q in zip(xa, xb))}, worse {sum(q < p for p, q in zip(xa, xb))}, equal {sum(q == p for p, q in zip(xa, xb))} of {len(xa)}'
                 f' | decisions whole only in a {only_a}, only in b {only_b}')
    ta, tb = ((r.get('long') or {}).get('tokens') for r in (a, b))
    if ta and tb:
        t.append('  words written in long programs, % right, a -> b: all places | from place 900 on')
        for label, kinds in GROUPS:
            ca, cb = cells(ta, kinds), cells(tb, kinds)
            f = lambda c: '-' if not sum(n for _, n in c) else f'{100 * sum(r for r, _ in c) / sum(n for _, n in c):.2f}'
            t.append(f'    {label:<36} {f(ca):>7} -> {f(cb):<7} | {f(ca[3:]):>7} -> {f(cb[3:]):<7} ({sum(n for _, n in ca[3:])}, {sum(n for _, n in cb[3:])} words)')
    return '\n'.join(t)


def from288(name):
    """exp288's own result file as two scorecard results, for `compare`: the reading rows and the decisions; no reader-alone row (other scenes) and no words by place (not kept then)"""
    d = json.loads((ROOT / f'results/exp288/{name}.json').read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    for mode, n, step in (('fast', 100, 6), ('full', 300, 1)):
        res = dict(mode=mode, done=True, checkpoint=f'exp288/{name}', machine=dict(rule=['apart', 'own'], drop=True), seconds={}, harness=dict(long=f'copied from results/exp288/{name}.json by scorecard.py from288'))
        res['long'] = dict(looks=[l for l in d['long']['looks'] if l['page'] < n], pages=[p for p in d['long']['pages'] if p['page'] < n], done=True, upto=n, of=n)
        res['frames'] = dict(looks=[l for l in d['frames']['looks'] if l['page'] % step == 0], pages=[p for p in d['frames']['pages'] if p['page'] % step == 0], done=True, step=step)
        for g in ('pong', 'freeway'):
            res[g] = dict(whole=d[f'games {g}'], wrong=d[f'games {g}, wrong'], done=True)
        out = OUT / (f'exp288-{name}' + ('' if mode == 'fast' else '-full') + '.json')
        out.write_text(json.dumps(res))
        print('wrote', out)


def run(args):
    ck = args[0]
    mode = next((a for a in args[1:] if a in ('fast', 'full', 'try')), 'fast')
    name = next((a[5:] for a in args if a.startswith('name=')), Path(ck).stem) + ('' if mode == 'fast' else '-' + mode)
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / f'{name}.json'
    res = json.loads(out.read_text()) if out.exists() else {}
    assert res.get('checkpoint', ck) == ck, f'{out} holds another checkpoint ({res.get("checkpoint")}): give name=<a new name>'
    if not res.get('done'):
        sys.path.insert(0, str(ROOT))
        from wsp import kit as K                                   # loads the model's code; needs a GPU
        q = K.machine(ck)
        res['checkpoint'], res['draw'] = ck, res.get('draw', next((int(a[5:]) for a in args if a.startswith('draw=')), 0))
        keep = lambda: out.write_text(json.dumps(res, default=lambda x: x.item() if hasattr(x, 'item') else list(x)))
        K.card(q, res, mode, K.SECTIONS + (('check',) if mode == 'try' else ()), keep=keep)
        keep()
        print('peak GPU', round(K.torch.cuda.max_memory_allocated() / 1e9, 2), 'seconds in this part', round(K.time.time() - K.CLOCK), flush=True)
        res = json.loads(out.read_text())
    if res.get('done'):
        print(table(res, name))
        print('DONE')
    else:
        print('RESUME')


if __name__ == '__main__':
    a = sys.argv[1:]
    if a[:1] == ['show']:
        print(table(json.loads((OUT / f'{a[1]}.json').read_text()), a[1]))
    elif a[:1] == ['compare']:
        print(compare(a[1], a[2]))
    elif a[:1] == ['from288']:
        from288(a[1])
    else:
        run(a)
