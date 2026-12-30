"""Crossing, one design with permit 0 (design=e is programs/crossing.pal), played by the frozen model for as many games as a night gives. Needs a GPU and the Atari study beside this folder (places.py). The play is crossing_pal_play.py's `decisions`, unchanged, with the names chosen for that design (results/crossing-pal/design-<x>/choose.json).
Args: <run> <games> [batch=96] [room=12000] [most=48] [seconds=470] [steps=n] [first=100000] [stop=<name>] design=<a|b|e>      games: how many in all, on starts 100000, 100001, ...; a larger number later goes on from there
steps=n: a speed trial of n decisions a game that writes nothing.
Files in results/crossing-pal/: <run>.totals.json (running totals, rewritten at each save), <run>.games.jsonl (a line a game), <run>.kept.jsonl (whole decisions, only those below), <run>.state (games under way; gone when all are played).
No game is lost or counted twice: the state, with the totals and the length of both line files, is replaced in one step, and a part that starts cuts the line files back to those lengths. Ends with DONE, RESUME or STOPPED (the stop file <stop>.stop, by default <run>.stop, or a signal: it saves first).
Kept whole: a decision with a row written wrong or a page not finished, a lamp reading on the wrong side of the cut, saved cells or a button that differ from the exact executor's, a step off the kerb on red; the last with the 20 decisions before it, because the cause of a held UP lies there."""
import sys
OPT = dict(a.split('=') for a in sys.argv[1:] if '=' in a and not a.startswith('design='))
sys.argv = [a for a in sys.argv if '=' not in a or a.startswith('design=')]
import hashlib, json, os, pickle, resource, shutil, signal, time
from collections import Counter
from pathlib import Path
T0 = time.time()
from places import ROOT, ATARI
RUN, GAMES = ROOT / 'results/crossing-pal' / sys.argv[1], int(sys.argv[2])
STOP = RUN.with_name(OPT.get('stop', RUN.name) + '.stop')
if STOP.exists(): print('STOPPED before loading'); sys.exit()
if shutil.disk_usage('.').free < 5e9: print('STOPPED: less than 5 GB of disk left'); STOP.write_text('disk'); sys.exit()
sys.argv = [sys.argv[0], sys.argv[1], 'play', *[a for a in sys.argv if a.startswith('design=')]]
import crossing_pal_play as C
from crossing_pal_play import P, T, V, R, Crossing, Pictures, Shot, decide, summary, plain, ready, load, green, torch
FIRST, STEP, FRAMES, NAMES = int(OPT.get('first', 100000)), C.STEP, C.FRAMES, C.NAMES / 'choose.json'
assert C.DESIGN != 'e' or C.T.FILE.read_bytes() == (ROOT / 'programs/crossing.pal').read_bytes(), 'not the published program'
PS = plain(json.loads(NAMES.read_text())['program'])
SETTINGS = hashlib.sha256(b''.join(Path(f).read_bytes() for f in (C.T.FILE, NAMES, ROOT / 'scripts/crossing_env.py', ROOT / 'scripts/crossing_pal_play.py', *(ATARI / f'scripts/{x}.py' for x in ('exp310_play', 'exp309_play', 'exp307_machine', 'exp271_model'))))).hexdigest()[:16]
signal.signal(signal.SIGTERM, lambda *_: globals().update(TERM=True))
TERM, BLANK = False, dict(games=0, decisions=0, whole=0, button_differs=0, saved_differs=0, not_finished=0, rows={}, red_looks=0, red_read_green=0, green_looks=0, green_read_red=0, kerb_red_seen=0, kerb_red_unseen=0,
                          red_seen=0, red_unseen=0, fines=0, crossings=0, hits=0, games_with_red_step=0, games_with_wrong_row=0, games_with_red_read_green=0, scores={}, kept=0, gpu_seconds=0., lock_seconds=0., parts=0)
MEMO = {}


def classes(p, cells, digits):
    """the exact path of a page -> {row: the numbers it handles, `small`, `large` or `none`}, as crossing_rates.py and crossing_derive.py sort them"""
    key = tuple(cells), str(digits)
    if key in MEMO: return MEMO[key]
    cell, out, i, now = dict(zip(p['inputs'], cells)), {}, 0, P.W.SEEN
    while i < len(p['rows']):
        op, dst, a, b, to = p['rows'][i]
        at, i, v = i, i + 1, lambda x: cell.get(x[1]) if x[0] == 'c' else x[1]
        if op == 'look': now, vs = next(iter(digits), None) or P.W.SEEN, []
        elif op == 'take': cell[dst] = now[P.H.PLACES[a[1] - 1]]; vs = [cell[dst]]
        elif op == 'save': vs = [v(a)]
        elif op in R.JUMPS:
            vs = [v(a)]
            if (vs[0] is not None and vs[0] > 0) == (op == 'jpos'): i = to
        else:
            u = [v(x) for x in (a, b) if x is not None]
            cell[dst] = None if None in u else R.CALC[op](*u)
            vs = [cell[dst], *u]
        out[at] = 'none' if None in vs else 'large' if any(abs(x) > 10 for x in vs) else 'small'
    MEMO[key] = out
    return out


def begin(seed): return dict(seed=seed, e=Crossing(seed, sticky=0, frames=FRAMES), held={}, turn=0, rows=[], last=[], bad=[0, 0])


def tally(t, g, r, row, o, text):
    """one decision into the totals -> the record to keep, or None"""
    (p,), th = PS, r['true']
    lamp = next((d for k, d in r['reads'] if k == 'lamp'), 0)
    sort, slips = classes(p, r['cells'], [d for _, d in r['reads']]), [list(x) for x in o['slips']]
    t['decisions'] += 1; t['whole'] += r['whole']; t['button_differs'] += not r['same']; t['saved_differs'] += not r['saved_right']; t['not_finished'] += r['end'] != 'done'
    for i in r['rows']:
        if i < len(p['rows']): t['rows'].setdefault(f'{i}|{sort.get(i, "small")}', [0, 0])[0] += 1
    for x in slips:
        if x[0] < len(p['rows']): t['rows'].setdefault(f'{x[0]}|{sort.get(x[0], "small")}', [0, 0])[1] += 1
    side = False
    if lamp != 0:
        red = th['phase'] != 'walk'
        side = green(lamp) == red
        t['red_looks' if red else 'green_looks'] += 1; t['red_read_green' if red else 'green_read_red'] += side
        g['bad'][1] += side and red
    g['bad'][0] += bool(slips) or r['end'] != 'done'
    if row['kerb'] and row['phase'] != 'walk': t['kerb_red_seen' if row['seen'] else 'kerb_red_unseen'] += 1
    step = any(v[1] == 'enter' and v[2] != 'walk' for v in g['e'].events[row['had']:])
    rec = dict(n=len(g['rows']) - 1, reads=r['reads'], cells=r['cells'], saved=r['saved'], own_saved=r['own_saved'], slot=r['slot'], own=r['own'], slips=slips, end=r['end'])
    z = None
    if slips or r['end'] != 'done' or side or not r['same'] or not r['saved_right'] or step:
        why = [k for k, v in dict(row=slips or r['end'] != 'done', lamp=side, button=not r['same'], saved=not r['saved_right'], red_step=step).items() if v]
        z = dict(seed=g['seed'], why=why, **rec, rows=r['rows'], phase=th['phase'], seen=row['seen'], kerb=row['kerb'], true=th, written=text())
        if step: z['before'] = g['last'][-20:]
    g['last'] = g['last'][-19:] + [rec]
    return z


@torch.no_grad()
def main():
    batch, limit, trial = int(OPT.get('batch', 96)), int(OPT.get('seconds', 470)), int(OPT.get('steps', 0))
    room, most = int(OPT.get('room', 12000)), int(OPT.get('most', 48))
    state, files = RUN.with_suffix('.state'), [RUN.with_suffix('.games.jsonl'), RUN.with_suffix('.kept.jsonl')]
    old = json.loads(RUN.with_suffix('.totals.json').read_text()) if RUN.with_suffix('.totals.json').exists() else None
    if trial: S = dict(settings=SETTINGS, next=FIRST + 900000, live=[], totals=json.loads(json.dumps(BLANK)), sizes=[0, 0])
    elif state.exists(): S = pickle.loads(state.read_bytes())
    else:
        assert old is None and not any(f.exists() for f in files), 'files of this run without its state'
        S = dict(settings=SETTINGS, next=FIRST, live=[], totals=json.loads(json.dumps(BLANK)), sizes=[0, 0])
    assert S.setdefault('first', FIRST) == FIRST, 'this run began on other starts'
    assert S['settings'] == SETTINGS, 'program, names or play code have changed since this run began'
    t, live, end = S['totals'], S['live'], (S['next'] + batch if trial else FIRST + GAMES)
    if not trial:
        for f, n in zip(files, S['sizes']):
            f.touch(); os.truncate(f, n)
    begun, lines, had = t['games'], [[], []], t['decisions']
    print('PART', t['parts'] + 1, 'from', t['games'], 'games played,', len(live), 'under way, next start', S['next'], flush=True)
    if not live and S['next'] >= end: return print('DONE')
    q, ws = ready()
    load(ws, PS)
    w, out = ws[0], []

    def write(jobs, feats):
        """exp310_play.Writer.write with the pages a pass may hold as options; keeps what the writer returns, for the whole pages"""
        w.q.together = w.mine
        out[:] = P.Z.Writer.write(w, jobs, feats, room=room, most=most)
        return out
    w.write = write
    clean = lambda s: __import__('re').sub(r'(<image>|<fake_token_around_image>|<global-img>)+', '<picture>', q.v.tok.decode(s))
    guess, model, lock, kept_at, steps = {}, 0., T0, time.time(), 0

    def save():
        nonlocal lock, model, kept_at
        t['gpu_seconds'] += model; t['lock_seconds'] += time.time() - lock; model, lock, kept_at = 0., time.time(), time.time()
        if trial: return
        for k, f in enumerate(files):
            with f.open('a') as h: h.write(''.join(lines[k])); h.flush(); os.fsync(h.fileno())
            S['sizes'][k] = f.stat().st_size; lines[k].clear()
        new = state.with_suffix('.new')
        with new.open('wb') as h: pickle.dump(S, h); h.flush(); os.fsync(h.fileno())
        new.replace(state)
        new = RUN.with_suffix('.totals.new')
        new.write_text(json.dumps(dict(run=RUN.name, first=FIRST, next=S['next'], under_way=len(live), settings=SETTINGS, batch=batch, names=str(NAMES), **t), indent=1)); new.replace(RUN.with_suffix('.totals.json'))
    why = 'DONE'
    while True:
        while len(live) < batch and S['next'] < end: live.append(begin(S['next'])); S['next'] += 1
        if not live or trial and steps >= trial: break
        if TERM or STOP.exists(): why = 'STOPPED'; break
        if time.time() - T0 > limit: why = 'RESUME'; break
        if time.time() - kept_at > 100: save()
        states = [dict(held=g['held'], turn=g['turn'], img=Shot(g['e'].getScreenRGB().copy()), shot=(g['seed'], g['turn']), things=C.true(g['e'])) for g in live]
        a = time.time()
        rs = C.decisions(ws, PS, states, Pictures(q), guess)
        model += time.time() - a
        for g, s, r, o in zip(live, states, rs, list(out)):
            g['held'], g['turn'], had_events = s['held'], s['turn'], len(g['e'].events)
            row = decide(g['e'], 'UP' if r['slot'] == V.UPSLOT else 'WAIT')
            g['rows'].append(row)
            z = tally(t, g, r, dict(row, had=had_events), o, lambda: clean(o['s']))
            if z: lines[1].append(json.dumps(z, default=int) + '\n'); t['kept'] += 1
            if g['e'].game_over():
                m = summary(g['e'], g['rows'])
                for k in ('red_seen', 'red_unseen', 'fines', 'crossings', 'hits'): t[k] += m[k]
                t['games'] += 1; t['games_with_red_step'] += m['red_seen'] + m['red_unseen'] > 0; t['games_with_wrong_row'] += g['bad'][0] > 0; t['games_with_red_read_green'] += g['bad'][1] > 0
                t['scores'][str(m['score'])] = t['scores'].get(str(m['score']), 0) + 1
                lines[0].append(json.dumps(dict(seed=g['seed'], t0=g['e'].t0, wrong_rows=g['bad'][0], **m), default=int) + '\n')
                guess.pop((g['seed'], PS[0]['name']), None)
        live[:] = [g for g in live if not g['e'].game_over()]
        steps += 1
    t['parts'] += 1
    save()
    n, sec = t['decisions'] - had, time.time() - T0
    print('TOTALS', json.dumps({k: v for k, v in t.items() if k != 'rows'}))
    print('batch', batch, 'room', room, 'most', most, '; this part:', t['games'] - begun, 'games finished', n, 'decisions in', round(sec), 's with loading; ms a decision', round(1000 * t['gpu_seconds'] / max(1, t['decisions']), 2) if trial else round(1000 * sec / max(1, n), 2),
          '; model alone' if trial else '', '; GPU peak', torch.cuda.max_memory_allocated(), 'reserved', torch.cuda.max_memory_reserved(), 'RAM peak GB', round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2), '; MB on disk', round(sum(f.stat().st_size for f in RUN.parent.glob(RUN.name + '.*')) / 1e6, 2))
    print(why, time.strftime('%H:%M'), flush=True)


main()
