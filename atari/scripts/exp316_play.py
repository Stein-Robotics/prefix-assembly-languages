"""exp316, step 4: Pong played by the model for hours: exp309_play.py's machine, program, names and pictures unchanged; new is only how the run is kept. Needs a GPU (report: scripts/exp316_report.py).
Args: <run> play <first> <count> <cap> <last turn> [stop at this turn once]     live games side by side, resumable; ends at <last turn>, fixed before the launch, whatever the score. results/exp316/<run>.json
      <run> late                      the recorded decisions of scripts/exp316_late.py (own score 10 to 20, and 0 to 9 beside them), each written once by the model
The log of decisions leaves the memory at every save: results/exp316/<run>-log/<turn>.jsonl.gz, one line a decision (KEYS below). It is written before the state, and named by the turn of the save before: a part that dies between the two writes the
same file again after the restore, so no decision can stand twice or be missing. The state (<run>.partial) holds the turn, the emulators, cells, events and counters.
What Python does: as in exp309_play.py. True places are used for scoring only."""
import exp309_play as Z
from exp309_play import M, W, np, torch
import faulthandler, gzip, json, pickle, resource, shutil, sys, time
from collections import Counter
from pathlib import Path
OUT, FROM = Path('results/exp316'), Path('results/exp309')
KEYS = ('turn', 'game', 'frame', 'slot', 'own', 'colours', 'ball', 'pad', 'ball_xy', 'pad_xy', 'seen', 'whole', 'as_program', 'length', 'slips', 'lost', 'end')


def play(X, run, first, count, cap, last, halt=0, stop=430):
    path, part, logs, p = OUT / f'{run}.json', OUT / f'{run}.partial', OUT / f'{run}-log', X.GIVEN[0]
    assert not path.exists(), 'give every run a new name'
    logs.mkdir(exist_ok=True)
    q, w = X.ready()
    w.load(p)
    env = [X.begin(s) for s in range(first, first + count)]
    held, log = {}, []
    if part.exists():
        rows, turn = pickle.loads(part.read_bytes())
        assert [r['seed'] for r in rows] == list(range(first, first + count))
        for e, r in zip(env, rows):
            e.restoreState(r['emulator'])
            r['saves'].append(turn)
        print('RESTORED at turn', turn, 'saves so far', len(rows[0]['saves']), 'pixels unlike the screen that was saved', [int((X.crop(e) != r['shot']).any(-1).sum()) for e, r in zip(env, rows)], flush=True)
        held = {i: r['shot'] for i, r in enumerate(rows)}
    else:
        turn, rows = 0, [dict(seed=s, score=0, frames=0, done=False, events=[], cells=X.fresh(p), true=X.fresh(p), guess={}, saves=[], n=Counter()) for s in range(first, first + count)]
    t0, turn0, kept, since = time.time(), turn, time.time(), turn

    def save():
        nonlocal since
        new = logs / 'new'
        with gzip.open(new, 'wt') as f:
            f.writelines(json.dumps(l, default=float, separators=(',', ':')) + '\n' for l in log)
        new.replace(logs / f'{since:06d}.jsonl.gz')
        for e, r in zip(env, rows):
            r['emulator'], r['shot'] = e.cloneState(include_rng=True), X.crop(e)       # never called before the first decision after a restore
        new = part.with_suffix('.new')
        new.write_bytes(pickle.dumps((rows, turn)))
        new.replace(part)
        since = turn
        log.clear()

    def say():
        n = sum((r['n'] for r in rows), Counter())
        pts = [sum(x > 0 for r in rows for _, x in r['events']), sum(x < 0 for r in rows for _, x in r['events'])]
        print('turn', turn, 'scores', [r['score'] for r in rows], 'over', sum(r['done'] for r in rows), 'points', *pts, 'decisions', n['decisions'], 'whole', round(100 * n['whole'] / max(1, n['decisions']), 1), 'button as from its own digits', round(100 * n['own'] / max(1, n['decisions']), 2),
              'as from the true digits', round(100 * n['true'] / max(1, n['decisions']), 1), 'no legal button', n['illegal'], 'free disk GB', shutil.disk_usage('.').free >> 30, 'peak RAM MB', resource.getrusage(resource.RUSAGE_SELF).ru_maxrss >> 10, 'seconds', X.took(), flush=True)
    while turn < last and (live := [i for i, r in enumerate(rows) if not r['done'] and r['frames'] < cap]):
        if (turn - turn0) % 100 == 0:
            say()
        if turn > turn0 and time.time() - kept > stop / 4:
            save()
            kept = time.time()
        if turn > turn0 and (time.time() - X.clock > stop or turn == halt):
            faulthandler.cancel_dump_traceback_later()
            if since < turn:
                save()
            print('turns', turn - turn0, 'ms a turn', round(1000 * (time.time() - t0) / (turn - turn0)), 'passes', w.passes)
            print('RESUME')
            return
        faulthandler.dump_traceback_later(80, exit=True)
        shots = [held[i] if i in held else X.crop(env[i]) for i in live]
        held = {}
        feats = X.pictures(q, shots)
        jobs = [dict(cells=rows[i]['cells'], pix=dict(zip(p['things'], (2 * j, 2 * j + 1))), guess=rows[i]['guess']) for j, i in enumerate(live)]
        for i, a, o in zip(live, shots, w.write(jobs, feats)):
            r = rows[i]
            looks = {p['rows'][k][2][1]: d for k, d in o['reads'].items()}
            looks = {t: looks.get(t, W.SEEN) for t in p['things']}
            now, n = X.spot(a)
            own, should, _ = X.right(p, X.fresh(p) | r['cells'], looks)
            true, end, _ = X.right(p, r['true'], X.things(p, {k: X.digits(x) for k, x in now.items()}))
            whole, ok = not o['slips'] and o['end'] == 'done', o['saved'] == X.carry(p, should)
            xy = [v and [round(float(x), 2) for x in v] for v in (now['ball'], now['pad'])]
            log.append([turn, i, r['frames'], o['slot'], own, true, *(looks[t] for t in p['things']), *xy, [n['ball'], n['pad']], int(whole), int(ok), len(o['s']), o['slips'], o['lost'], o['end']])
            r['n'].update(decisions=1, whole=whole, own=o['slot'] == own, true=o['slot'] == true, illegal=o['slot'] not in X.BUTTON)
            r['cells'], r['true'], r['guess'] = dict(o['saved']), X.carry(p, end), o['reads']
            X.step(env[i], r, o['slot'], cap)
        turn += 1
    faulthandler.cancel_dump_traceback_later()
    say()
    if log:
        save()                                                     # if this part dies before the result is written, the next one finds nothing left to play
    keep = [{k: v for k, v in r.items() if k in ('seed', 'score', 'frames', 'done', 'events', 'saves', 'n')} for r in rows]
    path.write_text(json.dumps(dict(args=M.ARGS, program=p, keys=KEYS, turns=turn, last=last, runs=keep), default=float))
    part.unlink(missing_ok=True)
    for r in keep:
        print(r['seed'], 'score', r['score'], 'frames', r['frames'], 'over', r['done'], dict(r['n']))
    print('ms a turn', round(1000 * (time.time() - t0) / max(1, turn - turn0)), 'peak GPU', torch.cuda.max_memory_allocated())
    print('DONE')


def late(X, run):
    p = X.GIVEN[0]
    q, w = X.ready()
    w.load(p)
    c = X.Cases.__new__(X.Cases)
    c.rows, c.frames = json.loads((OUT / 'late.json').read_text()), np.load(OUT / 'late.npz')['frames']
    c.feats = X.pictures(q, [c.frames[r['frame']] for r in c.rows])
    jobs = c.jobs(p)
    rows = X.grade(p, jobs, w.write(jobs, c.feats))
    out = {}
    for g in dict.fromkeys(r['group'] for r in c.rows):
        some = [r for r in rows if c.rows[r['case']]['group'] == g]
        b = X.brief(some)
        out[g] = dict(b, paddle=Z.paddle(some, c.rows), slips=X.slips(p, some, 5))
        print('LATE', g, 'decisions', len(some), 'paddle whole / hidden within 2 pixels', out[g]['paddle'], 'ball', b['ball_2'], 'button as from its own digits', b['same'], 'page whole', b['whole'], 'as from the true digits', b['as_true'], out[g]['slips'])
    z = [r for r in rows if c.rows[r['case']]['group'] == 'late']
    for s in range(10, 21):
        some = [r for r in z if c.rows[r['case']]['own'] == s]
        print('  own score', s, len(some), 'paddle', Z.paddle(some, c.rows)['whole'], 'ball', X.brief(some)['ball_2'])
    far = [(c.rows[r['case']]['own'], c.rows[r['case']]['other'], k, r[k], c.rows[r['case']]['now'][k]) for r in z for k in ('ball', 'pad') if c.rows[r['case']]['now'][k] and (r['off_' + k] is None or r['off_' + k] > 8)]
    print('  farther than 8 pixels or none', len(far), far[:12])
    (OUT / f'{run}.json').write_text(json.dumps(dict(groups=out, rows=rows), default=float))
    print('seconds', X.took()); print('DONE')


if __name__ == '__main__':
    run, what, a = M.ARGS[0], M.ARGS[1], [int(x) for x in M.ARGS[2:]]
    OUT.mkdir(parents=True, exist_ok=True)
    X = Z.set_up(True)
    X.GIVEN[0] = X.tuples(json.loads((FROM / 'choose.json').read_text())['program'])
    if what == 'late':
        late(X, run)
    else:
        X.spot = lambda a: (lambda s, n: (s, n))(*Z.spot(a))
        play(X, run, *a)
