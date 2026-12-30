"""From a program's text and the machine's error model to probabilities: no model, no sampling, no random numbers. Standard library.
Args: <error-model.json> <file.pal> ... [rows] [zero] [high|low]      rows: one line for each row; zero: every error rate 0 (must give the exact play's numbers); high, low: every rate at the end of its 95% range
The page is run by `run` of exp310_page.py, the executor play is scored against. A wrong row is that page with the row changed, so its consequences are run, not judged.
MODEL OF THE GAME, in decisions of 4 frames: the signal's cycle is go 40, stopping 12, walk 12 (green), clear 18; a game is 246 decisions and starts 0 to 24 decisions into `go`, each equally likely. The walker is at the kerb (UP steps off: a red step unless the
lamp is green), on the road after k UPs (the 17th arrives: one crossing), or parked at the kerb after arriving (UP does nothing, one decision without UP frees him). The warden watches a share W of red steps. Left out: cars (a hit sends the walker back; none happen on green).
MODEL OF THE MACHINE: every row run is written wrong with the rate of its kind and of the numbers it handles (error-model.json, `rows`), and then writes, by the kinds of slip seen for such rows: another value (each of the book's 53 and `none` equally likely), or a
wrong name (another cell to write to, another cell to read, another next row: each equally likely); a wrong `look` line ends the page without a button and without saves. First order: at most one wrong row a decision; the bound on more is printed. Readings are independent from decision to decision."""
import json, sys
from collections import Counter, defaultdict
from pathlib import Path
from places import ROOT
import exp310_page as T
from crossing_check import GREEN, UPSLOT
PHASES, W, GAME, TAKES = (('go', 40), ('stopping', 12), ('walk', 12), ('clear', 18)), .474, 246, 17
BOOK = [None, *sorted({s * m for m in T.MAGS for s in (1, -1)})]
KIND = dict(jpos='jump', jnot='jump', digit='digit')
CONST = {f'={v}': v for v in BOOK}


def rate(e, k, c, how):
    r = e['rows']['by_kind'].get(k, {}).get(c)
    if how == 'zero' or r is None and how == 'low': return 0.
    a, n = (r['wrong'], r['run']) if r else (0, 1000)
    return (a + .5) / (n + 1) if how == 'central' else max(0, a - 1.96 * a ** .5) / n if how == 'low' else (a + 1.92 + 1.96 * (a + .96) ** .5) / n


class Page:
    def __init__(self, file, e, how):
        self.page, = T.parse(Path(file).read_text())
        self.rows, self.at, self.opens, self.e, self.how, self.memo = self.page['rows'], self.page['at'], self.page['opens'], e, how, {}
        self.looks = ['second lamp' if 'tiny' in a else 'walker' if 'yellow' in a else 'warden' if 'blue' in a else 'lamp' for op, a in self.rows if op == 'look']
        self.names = sorted({x for op, a in self.rows if op != 'look' for x in (a if op in T.CALC or op == 'save' else a[:1]) if not T.number(x)})

    def normal(self):
        """the saved cells a page leaves when no row is wrong. From any other (a saved cell is wrong already) the page runs exactly: a second wrong row is second order"""
        if not hasattr(self, 'closed'):
            rest = (0,) * len(self.opens)
            self.closed, todo = {rest}, [rest]
            while todo:
                c = todo.pop()
                for lamp in ((0, 9), (0, 12)):
                    for second in ((0, 9), (0, 12)):
                        for y in (62, 40):
                            z = self.go(self.page, dict(zip(self.opens, c)), dict(lamp=lamp, walker=(23, y), **{'second lamp': second}))[1]
                            if z not in self.closed: self.closed.add(z); todo.append(z)
        return self.closed

    def go(self, page, cells, reads, warden=(66, 67)):
        """-> slot (None: no button), saved cells as the next page takes them, path"""
        # a cell that no row has written yet counts as `none` here; the model may write anything for it
        def eyes(words, box):
            if 'blue' in words: self.met = True; return warden
            return reads['second lamp' if 'tiny' in words else 'walker' if 'yellow' in words else 'lamp']
        self.met = False
        cell, saved, _, path = T.run(dict(page, opens=[*dict.fromkeys([*self.opens, *self.names]), *CONST]), dict(cells) | CONST, eyes)
        if path and page['rows'][path[-1]][0] == 'broken' or 'broken' in saved: return None, (0,) * len(self.opens), path
        return cell.get('slot'), tuple(self.tidy(k, saved.get(c)) for k, c in enumerate(self.opens)), path

    def tidy(self, k, v):
        """a saved value as the page's first rows take it: missing or below 0 is 0; the counter at most 10 if the page holds it there; the other cell above 0 or not"""
        return 0 if v is None or v < 0 else min(v, 1) if k == 2 else min(v, 10) if ('add', ['j', 'c1', '-10']) in self.rows else v

    def wrong(self, i, cells):
        """row i written wrong -> [(kind of slip, page)]"""
        op, a = self.rows[i]
        def change(*new):
            """rows up to i, the new ones, and after them the whole page again, exact: a next row that lies behind is followed too"""
            pre, off = self.rows[:i], i + len(new)
            copy = [(o, [x[0], x[1] + '+'] if o in ('jpos', 'jnot') else x) for o, x in self.rows]
            at = {**{l: r for l, r in self.at.items() if r <= i}, **{l + '+': r + off for l, r in self.at.items()}, **{f'@{r}': r + off for r in range(len(self.rows))}}
            return dict(rows=pre + list(new) + copy, at=at)
        on, one = ('jpos', ['=1', f'@{i + 1}']), lambda r: ('jpos', ['=1', f'@{r}'])
        others, nexts = [x for x in self.names], [r for r in range(len(self.rows)) if r != i + 1]
        if op == 'look': return [('end of line', change(('save', ['=1', 'broken']), ('end', [])))]
        if op in ('jpos', 'jnot'):
            to = self.at[a[1]]
            return [('value', change(one(to if (v is not None and v > 0) == (op == 'jpos') else i + 1))) for v in BOOK] + [('name', change(one(r))) for r in range(len(self.rows)) if r not in (to, i + 1)]
        if op == 'save':
            return [('value', change(('save', [f'={v}', a[1]]), on)) for v in BOOK] + [('name', change(('save', [x, a[1]]), on)) for x in others if x != a[0]] + [('name', change(('save', a), one(r))) for r in nexts]
        out = [('value', change(('set', [a[0], f'={v}']), on)) for v in BOOK]
        out += [('name', change((op, [x, *a[1:]]), on)) for x in others if x != a[0]] + [('name', change((op, a), one(r))) for r in nexts]
        if op in T.CALC:
            for k in range(1, len(a)):
                if not T.number(a[k]): out += [('name', change((op, [*a[:k], x, *a[k + 1:]]), on)) for x in others if x != a[k]]
        return out

    def outcomes(self, cells, reads):
        """one decision from these saved cells and readings -> exact (slot, cells); [(row, rate, {(slot, cells): share})] for every row it runs"""
        key = cells, tuple(sorted(reads.items(), key=str))
        if key in self.memo: return self.memo[key]
        have = dict(zip(self.opens, cells))
        slot, saved, path = self.go(self.page, have, reads)
        slips = []
        for i in path if cells in self.normal() else ():
            op, a = self.rows[i]
            # the numbers this row handles
            cell, *_ = T.run(dict(rows=self.rows[:i + 1], at={l: min(r, i + 1) for l, r in self.at.items()}, opens=self.opens), have, lambda w, b: reads['second lamp' if 'tiny' in w else 'walker' if 'yellow' in w else 'lamp'])
            before, *_ = T.run(dict(rows=self.rows[:i], at={l: min(r, i) for l, r in self.at.items()}, opens=self.opens), have, lambda w, b: reads['second lamp' if 'tiny' in w else 'walker' if 'yellow' in w else 'lamp'])
            get = lambda c, x: int(x) if T.number(x) else c.get(x)
            vs = [] if op == 'look' else [get(before, a[0])] if op in ('jpos', 'jnot', 'save') else [get(cell, a[0])] if op == 'digit' else [get(cell, a[0]), *(get(before, x) for x in a[1:])]
            c = 'none' if None in vs else 'large' if any(abs(v) > 10 for v in vs) else 'small'
            k = KIND.get(op, op)
            p = rate(self.e, k, c, self.how)
            if not p: slips.append((i, 0., {}, c)); continue
            seen = Counter()
            for q in ('small', c): seen.update({('value' if x in ('value', 'number for none', 'none for a number', 'no number', 'yes or no') else x): n for x, n in self.e['rows']['by_kind'].get(k, {}).get(q, {}).get('writes', {}).items()})
            w = self.wrong(i, have)
            sorts = Counter(x for x, _ in w)
            weight = {x: seen[x] for x in sorts}
            if not sum(weight.values()): weight = {x: 1 for x in sorts}
            share = defaultdict(float)
            for x, page in w:
                if weight[x]:
                    u = weight[x] / sum(weight.values()) / sorts[x]
                    s, z, _ = self.go(page, have, reads)
                    if self.met:                                   # a wrong row has let the page through to the warden's look: he is away half the time
                        share[s, z] += u / 2; u /= 2
                        s, z, _ = self.go(page, have, reads, (37, 67))
                    share[s, z] += u
            slips.append((i, p, dict(share), c))
        self.memo[key] = slot, saved, slips
        return self.memo[key]


def answers(e, page, phase, spot, how, memo={}):
    """the readings this decision can bring -> [(dict of readings, share, wrong lamp?, wrong walker?)]. The lamp's looks are taken together, as they were asked of the same pictures; looks the program does not have are left out"""
    kerb = spot in ('K', 'P')
    if (page, phase, kerb, how) not in memo: memo[page, phase, kerb, how] = answers_(e, page, phase, spot, how)
    return memo[page, phase, kerb, how]


def answers_(e, page, phase, spot, how):
    L = e['looks']
    key = page.looks and tuple(k for k in page.looks if k in ('lamp', 'second lamp'))
    out = Counter()
    for a, b, n in L['lamp'][phase]:                               # rows (tens, units) of the two lamp looks on one picture, None: `none`
        out[a and tuple(a), (b and tuple(b)) if 'second lamp' in key else None] += n
    total = sum(out.values())
    z = {k: n / total for k, n in out.items()}
    if how == 'zero': z = {((1, 2) if phase == 'walk' else (0, 9), (1, 2) if phase == 'walk' else (0, 9)) if len(key) > 1 else ((1, 2) if phase == 'walk' else (0, 9), None): 1.}
    elif phase != 'walk':                                          # a red lamp read green was seen `wrong` times in all of `red`: its rate from that count
        g = lambda r: r is not None and r[0] * 10 + r[1] in GREEN
        r1, r2 = L['red read green']['lamp'], L['red read green']['second lamp']
        p = lambda r: (r['wrong'] + .5) / (r['red'] + 1) if how == 'central' else r['wrong'] / r['red'] * .5 if how == 'low' else (r['wrong'] + 1.92 + 1.96 * (r['wrong'] + .96) ** .5) / r['red']
        bad, z = p(r1) * (p(r2) if len(key) > 1 else 1), {k: v for k, v in z.items() if not (g(k[0]) and (len(key) == 1 or g(k[1])))}
        s = sum(z.values())
        z = {k: v / s * (1 - bad) for k, v in z.items()} | {((1, 2), (1, 2) if len(key) > 1 else None): bad}
    f = lambda r: None if r is None else (0, r[0] * 10 + r[1])
    out = [(dict(lamp=f(a), **({'second lamp': f(b)} if len(key) > 1 else {})), v) for (a, b), v in z.items() if v]
    if 'walker' in page.looks:
        q = L['walker']['kerb' if spot in ('K', 'P') else 'road']
        off = {'zero': 0 if spot in ('K', 'P') else 1, 'central': (q['off'] + .5) / (q['n'] + 1), 'low': max(0, q['off'] - 1.96 * q['off'] ** .5) / q['n'] if spot in ('K', 'P') else q['off'] / q['n'], 'high': (q['off'] + 1.92 + 1.96 * (q['off'] + .96) ** .5) / q['n'] if spot in ('K', 'P') else q['off'] / q['n']}[how]
        off = min(off, 1.)
        out = [(dict(r, walker=w), v * u) for r, v in out for w, u in (((23, 30), off), ((23, 62), 1 - off)) if u]
    return out


FIRST = 1e-6                                                       # a state less likely than this is itself the result of a wrong row: from there the page runs exactly


def derive(file, e, how='central'):
    page, names = Page(file, e, how), [n for n, k in PHASES for _ in range(k)]
    been, got, merged, common = defaultdict(float), 0., {}, {}

    def readings(phase, spot, cells):
        """while the counter runs no row looks; one reading then stands for all"""
        z = answers(e, page, phase, spot, how)
        return z if not page.opens or not any(cells[:2]) else [(max(z, key=lambda x: x[1])[0], 1.)]

    def step(cells, reads):
        """the whole page, wrong rows included -> {(slot, saved cells): share}"""
        key = cells, tuple(sorted(reads.items(), key=str))
        if key not in merged:
            slot, saved, slips = page.outcomes(cells, reads)
            z = defaultdict(float, {(slot, saved): 1 - sum(q for _, q, *_ in slips)})
            for _, q, outs, _ in slips:
                for k, u in outs.items(): z[k] += q * u
            merged[key] = {(slot, saved): 1.}, dict(z)
        return merged[key]
    for start in range(25):
        now = {('K', (0,) * len(page.opens)): 1 / 25}
        for d in range(GAME):
            phase, new = names[(start + d) % len(names)], defaultdict(float)
            for (spot, cells), p in now.items():
                for n, (reads, share) in enumerate(readings(phase, spot, cells)):
                    m, first = p * share, p < FIRST
                    been[phase, 'K' if spot == 'K' else 'P' if spot == 'P' else 'road', cells, n, first] += m
                    for (s, z), u in step(cells, reads)[not first].items():
                        up, to = s == UPSLOT, spot
                        if spot == 'K': to = 1 if up else 'K'
                        elif spot == 'P': to = 'P' if up else 'K'
                        elif up:
                            to = spot + 1
                            if to == TAKES: got += m * u; to = 'P'
                        new[to, z] += m * u
            now = {k: v for k, v in new.items() if v > 1e-13}
    # where the walker was in a game, taken with what each row's wrong writings do: the same sums as in the chain, now split by cause
    red, table, many = Counter(), defaultdict(Counter), 0.
    for (phase, spot, cells, n, first), m in been.items():
        reads = readings(phase, spot, cells)[n][0]
        slot, saved, slips = page.outcomes(cells, reads)
        slips = [] if first else slips
        looked, kerb_red = not page.opens or not any(cells[:2]), spot == 'K' and phase != 'walk'
        r, q0 = reads['lamp'], sum(q for _, q, *_ in slips)
        many += m * q0 ** 2 / 2
        if kerb_red and slot == UPSLOT:
            green = r is not None and r[1] in GREEN
            red['walker read off the kerb' if 'walker' in reads and reads['walker'][1] < 60 and not green else f'lamp read green, {phase}' if looked and green else 'a saved cell left wrong before'] += m * (1 - q0)
        for i, q, outs, c in slips:
            t = table[i]
            t['run'] += m; t['rate'] += m * q; t[c] += m
            for (s, z), u in outs.items():
                up = s == UPSLOT
                if kerb_red and up: red[f'row {i + 1}'] += m * q * u
                t['same' if (s, z) == (slot, saved) else 'up at the kerb on red' if kerb_red and up and slot != UPSLOT else 'WAIT for UP' if slot == UPSLOT and not up else 'UP for WAIT, harmless' if up and slot != UPSLOT else 'saved cell only'] += m * q * u
    return dict(red=sum(red.values()), causes=red, crossings=got, many=many, table=table, page=page)


def show(file, e, how, rows):
    z = derive(file, e, how)
    R, page = z['red'], z['page']
    row = sum(v for k, v in z['causes'].items() if k.startswith('row')); lamp = sum(v for k, v in z['causes'].items() if k.startswith('lamp')); walk = z['causes']['walker read off the kerb']; cell = z['causes']['a saved cell left wrong before']
    print(f'{Path(file).stem:16s} {how:8s} red steps a game {R:.6f} (lamp read wrong {lamp:.6f}, walker read wrong {walk:.6f}, a row written wrong {row:.6f}, a saved cell left wrong {cell:.6f}) fines {R * W:.6f} crossings {z["crossings"]:.4f} score {z["crossings"] - 3 * R * W:.4f}; two or more wrong rows in a decision, a game: {z["many"]:.7f}')
    if rows:
        print('  lamp by phase', {k.split(', ')[1]: round(v, 6) for k, v in z['causes'].items() if k.startswith('lamp')})
        print('  row                                          runs a game  wrong per million | of its wrong writings: same   saved cell only   WAIT for UP   UP, harmless   UP AT THE KERB ON RED | red steps a game')
        for i, t in sorted(z['table'].items()):
            q = t['rate'] or 1
            op, a = page.rows[i]
            print(f'  {i + 1:3d} {" ".join([op, *a])[:38]:40s} {t["run"]:9.1f}  {1e6 * t["rate"] / t["run"]:10.1f}  {"large " if t["large"] else ""}{"none " if t["none"] else ""}| ' + '  '.join(f'{100 * t[k] / q:6.1f}%' for k in ('same', 'saved cell only', 'WAIT for UP', 'UP for WAIT, harmless', 'up at the kerb on red')) + f' | {z["causes"][f"row {i + 1}"]:.6f}')
        dang = sum(t['up at the kerb on red'] for t in z['table'].values()) / (sum(t['rate'] for t in z['table'].values()) or 1)
        print(f'  a game: wrong rows {sum(t["rate"] for t in z["table"].values()):.5f}, of them dangerous {100 * dang:.2f}%')
    return z


if __name__ == '__main__':
    e, files = json.loads(Path(sys.argv[1]).read_text()), [a for a in sys.argv[2:] if a.endswith('.pal')]
    how = next((a for a in sys.argv[2:] if a in ('zero', 'high', 'low')), 'central')
    for f in files: show(f, e, how, 'rows' in sys.argv)
    print('DONE')
