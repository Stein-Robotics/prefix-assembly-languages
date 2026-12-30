"""cross-bound-h: visits a game and h (what a wrong row costs in red steps) from the program and the DESCRIPTION of the game alone. No model, no play, no result file but this experiment's own. Standard library.
Args: <a|b|c|e> <right|varied|exact>      right: every look answers what is there; varied, exact: a green lamp is read as in results/crossing-pal/bound/scenes/answers-<varied|exact>.json (stage 1, the two classes of scene), red never as green (that is the lamp's own part of the bound)
-> results/crossing-pal/bound/h/<x>-<how>.json
DESCRIPTION USED: a decision is 4 frames; signal cycle in decisions: go 40, stopping 12, walk 12 (green), clear 18; a game is 246 decisions and starts 0 to 24 decisions into `go`, each equally likely; the walker is at the kerb (UP steps off: a red step unless
the lamp is green), on the road after k UPs (the 17th arrives), or parked at the kerb after arriving (one decision without UP frees him). Red lamp: row 8 of the eye's 80, green: row 12; the walker at the kerb: row 62, on the road: 59 and higher up; the warden: column 36 or 66.
h OF A VISIT, for each row the page runs there: the row is written wrong in every way crossing_derive.py lists (each of the book's 53 values and `none` as its result; each other cell to write to or read; each other next row; a look that breaks the page off, and, added here, a look
followed by each other row). Each is run: a red step now, and every red step the saved cells it leaves bring about by the end of the game with all later rows right. worst: the most harmful one, at every visit anew. value, name: the mean over the wrong values, over the wrong names.
Cars and the push of a hit are left out (they only add decisions at the kerb without a new wrong row). A second wrong row in the same game is second order and left out."""
import json, sys
from collections import defaultdict
from pathlib import Path
from places import ROOT
import crossing_derive as D
from crossing_rates import COST
T, GREEN, UP = D.T, D.GREEN, D.UPSLOT
sys.setrecursionlimit(20000)
PHASE, GAME, TAKES, CYCLE = [n for n, k in D.PHASES for _ in range(k)], 246, 17, 82
OUT = ROOT / 'results/crossing-pal/bound'
WARDEN = ((66, 67), (37, 67))


class Page(D.Page):
    def look_then(self, i):
        """row i, a look, written right but followed by another row"""
        pre, off = self.rows[:i + 1], i + 2
        copy = [(o, [x[0], x[1] + '+'] if o in ('jpos', 'jnot') else x) for o, x in self.rows]
        at = {**{l: r for l, r in self.at.items() if r <= i}, **{l + '+': r + off for l, r in self.at.items()}, **{f'@{r}': r + off for r in range(len(self.rows))}}
        return [('name', dict(rows=pre + [('jpos', ['=1', f'@{r}'])] + copy, at=at)) for r in range(len(self.rows)) if r != i + 1]


def main(x, how):
    page = Page(ROOT / f'programs/designs/{x}.pal', None, 'zero')
    green = [((0, 12), 1.)]                                         # (column, row) of an answer; the column is read by no row
    if how != 'right':
        z = json.loads((OUT / f'scenes/answers-{how}.json').read_text())['green']          # [[tens, units] or null, share]
        green = [(a and (0, 10 * a[0] + a[1]), s) for a, s in z]
    lamp = lambda phase: green if phase == 'walk' else [((0, 8), 1.)]
    ran = {}

    def step(cells, light, spot):
        """the page right -> slot, saved cells, path"""
        k = cells, light, spot in ('K', 'P')
        if k not in ran: ran[k] = page.go(page.page, dict(zip(page.opens, cells)), reads(light, spot))
        return ran[k]
    reads = lambda light, spot: dict(lamp=light, walker=(23, 62 if spot in ('K', 'P') else 50))

    def move(spot, slot, phase):
        """-> spot, red step, crossing"""
        up = slot == UP
        if spot == 'K': return (1, phase != 'walk', 0) if up else ('K', False, 0)
        if spot == 'P': return ('P' if up else 'K'), False, 0
        if not up: return spot, False, 0
        return ('P', False, 1) if spot + 1 == TAKES else (spot + 1, False, 0)
    memo = {}

    def ahead(t, left, spot, cells):
        """red steps to the end of the game with every row right"""
        if not left: return 0.
        k = t % CYCLE, left, spot, cells
        if k not in memo:
            phase, s = PHASE[t % CYCLE], 0.
            for light, share in lamp(phase):
                slot, z, _ = step(cells, light, spot)
                to, red, _ = move(spot, slot, phase)
                s += share * (red + ahead(t + 1, left - 1, to, z))
            memo[k] = s
        return memo[k]
    slips = {}

    def wrong(i, cells, light, spot):
        """[(sort, slot, saved cells)] of row i written wrong, met once each with its count"""
        k = i, cells, light, spot in ('K', 'P')
        if k not in slips:
            have, z = dict(zip(page.opens, cells)), defaultdict(float)
            ways = page.wrong(i, have) + (page.look_then(i) if page.rows[i][0] == 'look' else [])
            for sort, w in ways:
                s, c, _ = page.go(w, have, reads(light, spot))
                if page.met:
                    z[sort, s, c] += .5; s, c, _ = page.go(w, have, reads(light, spot), WARDEN[1]); z[sort, s, c] += .5
                else: z[sort, s, c] += 1
            slips[k] = dict(z)
        return slips[k]
    classes, been, red, got = {}, defaultdict(float), 0., 0.
    table = defaultdict(lambda: [0., 0., 0., 0.])                    # (row, kind, numbers, place) -> visits, and visits times worst, value, name
    looks = defaultdict(float)

    def seen(cells, light, spot):
        """for every row of the path its class of numbers and the tokens before it"""
        k = cells, light, spot in ('K', 'P')
        if k not in classes:
            path, have, out, at = step(cells, light, spot)[2], dict(zip(page.opens, cells)), [], 3 + 3 * len(page.opens)
            eyes = lambda w, b: reads(light, spot)['walker' if 'yellow' in w else 'lamp']
            for i in path:
                op, a = page.rows[i]
                if op == 'end': continue
                upto = lambda n: T.run(dict(rows=page.rows[:n], at={l: min(r, n) for l, r in page.at.items()}, opens=page.opens), have, eyes)[0]
                cell, before = upto(i + 1), upto(i)
                get = lambda c, v: int(v) if T.number(v) else c.get(v)
                vs = [] if op == 'look' else [get(before, a[0])] if op in ('jpos', 'jnot', 'save') else [get(cell, a[0])] if op == 'digit' else [get(cell, a[0]), *(get(before, v) for v in a[1:])]
                kind = D.KIND.get(op, op)
                out.append((i, kind, 'none' if None in vs else 'large' if any(abs(v) > 10 for v in vs) else 'small', at))
                at += COST['take' if op == 'digit' else op]
            classes[k] = out
        return classes[k]
    for start in range(25):
        now = {('K', (0,) * len(page.opens)): 1 / 25}
        for d in range(GAME):
            t, left, new = start + d, GAME - d - 1, defaultdict(float)
            phase = PHASE[t % CYCLE]
            for (spot, cells), p in now.items():
                for light, share in lamp(phase):
                    m = p * share
                    slot, z, path = step(cells, light, spot)
                    to, r, c = move(spot, slot, phase)
                    red += m * r; got += m * c; new[to, z] += m
                    right = r + ahead(t + 1, left, to, z)
                    n = [page.rows[i][0] for i in path].count('look')
                    if n: looks['green' if phase == 'walk' else 'red'] += m; looks['red, at the kerb'] += m * (phase != 'walk' and spot == 'K')
                    for i, kind, c_, at in seen(cells, light, spot):
                        by, top = defaultdict(lambda: [0., 0.]), 0.
                        for (sort, s, cc), k in wrong(i, cells, light, spot).items():
                            to_, r_, _ = move(spot, s, phase)
                            v = r_ + ahead(t + 1, left, to_, cc) - right
                            top = max(top, v); by[sort][0] += k; by[sort][1] += k * v
                        q = table[i, kind, c_, 0 if at < 150 else 1 if at < 350 else 2]
                        q[0] += m; q[1] += m * top
                        for j, sort in ((2, 'value'), (3, 'name')):
                            if by[sort][0]: q[j] += m * by[sort][1] / by[sort][0]
            now = new
    rows = [dict(row=i, text=' '.join([page.rows[i][0], *page.rows[i][1]]), kind=k, numbers=c, place=b, visits=v[0], worst=v[1] / v[0], value=v[2] / v[0], name=v[3] / v[0]) for (i, k, c, b), v in sorted(table.items())]
    (OUT / 'h').mkdir(parents=True, exist_ok=True)
    (OUT / 'h' / f'{x}-{how}.json').write_text(json.dumps(dict(design=x, looks_from=how, green=green, red_steps_with_no_slip=red, crossings=got, looks_a_game=dict(looks), rows=rows), indent=0))
    print(x, how, 'red steps with no slip', round(red, 9), 'crossings', round(got, 4), 'looks', dict(looks), 'rows run a game', round(sum(r['visits'] for r in rows), 1))
    for k in ('worst', 'value', 'name'): print('  sum of visits x h,', k, round(sum(r['visits'] * r[k] for r in rows), 3))
    print('DONE')


if __name__ == '__main__': main(*sys.argv[1:])
