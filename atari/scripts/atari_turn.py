"""The model's output text for the web page: decisions of two kept games written again by exp307/step3000.pt, every token kept. The kept logs hold the readings, the page lengths and the buttons, not the text; each page here is compared with them.
A few minutes on the GPU: python scripts/atari_turn.py myturn
In: results/atari/turn-input.npz (scripts/atari_replay.py: the frames of these decisions, replayed exactly). Freeway: e315play.json, start 32101. Pong: e316pong.json and its log, start 34000.
The cells a page opens with are those the model's save lines had written in the game: Freeway, from the kept readings by the program run in Python, compared at every decision with the lane cells in the log; Pong, the digits of the decision before.
As in play, the draft of a reading is the answer of the decision before. Out: results/atari/turns.json: a page = its tokens in order as [text, who, row of the program, draft where the model's word differed]
who: opening (Python: the cells carried over and the start word), model, digit (model, held to ten digits or `none`), field (Python: words and four numbers in place of the thing's name), picture (Python: the 64 image tokens with the marks around them, 67 in all), thing (the name the model wrote after `look`; it does not stand on the page), place (Python: `Place:`)"""
import sys
sys.path[:0] = ['scripts', '.']
import exp315_play                                                 # freeway-way.pal in exp310_play's machine
import exp310_play as F
import exp309_play as Z
from exp309_play import M, W, X, np, torch
import exp298_free as C
import gzip, json
from pathlib import Path
OUT = Path('results/atari')


def trace(w, job, o):
    """the finished page once more: which token came from where"""
    look = w.m.look
    g = w.propose(job, {i: t for i, t in enumerate(o['s']) if o['s'][i - 1] != look}, 99)      # the thing's name is no longer on the page: the draft's name; the next line fails if the model named another
    assert g['s'] == o['s'] and g['end'] == o['end']
    text = lambda t: w.q.v.tok.decode([t])
    asked, row, out = set(g['asked']), dict(zip(g['asked'], g['rows'])), []
    slips = {s[3]: s[1] for s in o['slips'] if len(s) > 3}
    block, place, i, s = w.q.v.block, w.q.place, 0, g['s']
    field = False
    while i < len(s):
        if i < g['first']:
            out.append([text(s[i]), 'opening', None, None])
        elif s[i:i + len(block)] == block:
            out.append([f'<{len(block)} tokens>', 'picture', None, None])
            i += len(block)
            out += [[text(t), 'place', None, None] for t in place]
            i += len(place)
            field = False
            continue
        elif i in g['told']:
            out.append([text(g['told'][i]), 'thing', row[i], slips.get(i)])       # the model wrote this name; it does not stand on the page
            out.append([text(s[i]), 'field', None, None])
            field = True
        elif field:
            out.append([text(s[i]), 'field', None, None])
        elif i in g['digit']:
            d = job['guess'].get(row[i], W.SEEN)[g['digit'][i]]
            out.append([text(s[i]), 'digit', row[i], text(w.q.say[(10 if g['digit'][i] == 0 else 0) if d is None else d])])
        else:
            assert i in asked
            out.append([text(s[i]), 'model', row[i], slips.get(i)])
        i += 1
    return dict(tokens=out, length=len(s), slips=o['slips'], lost=o['lost'], end=o['end'], page=w.q.v.tok.decode(s[:g['pics'][0][0]] if g['pics'] else s), cells=[[c, v] for c, v in job['cells'].items()], saved=[[c, v] for c, v in o['saved'].items()], reads={str(k): v for k, v in o['reads'].items()}, slot=o['slot'])


def called(q, p):
    """random name -> what the program calls it; the line names by row"""
    t = lambda x: q.v.tok.decode([x])
    return dict(cells={t(q.m.word[c]): x for x, c in p['names'].items()}, lines=[t(q.m.lab[l]) for l in p['labels']], end=t(q.m.stop), go=t(q.m.go))


@torch.no_grad()
def freeway(frames):
    kept = json.loads(Path('results/exp315/e315play.json').read_text())
    ps = F.plain(json.loads(Path('results/exp315/choose.json').read_text())['program'])
    assert json.dumps(kept['program']) == json.dumps(ps, default=int), 'not the program that was played'
    log = next(r for r in kept['runs'] if r['seed'] == 32101)['log']
    want = {int(k.split('_')[1]): v for k, v in frames.items() if k.startswith('freeway')}
    held, turn, states, unlike, guess = {}, 0, [], [], {}
    for i, l in enumerate(log):
        if l['frame'] > max(want):
            break
        if l['frame'] in want:
            a, j = want[l['frame']], len(states)
            states.append(dict(held=dict(held), turn=turn, img=F.Shot(a), shot=(j,), things=C.label(a), decision=i))
            before = {k: d for k, _, d in log[i - 1]['reads']}
            for p in ps:
                rows = [k for k, r in enumerate(p['rows']) if r[0] == 'look']
                guess[j, p['name']] = {k: before[p['fields'][p['rows'][k][2][1]]['thing']] for k in rows if p['fields'][p['rows'][k][2][1]]['thing'] in before}
        d = {k: x for k, _, x in l['reads']}
        for p in ps:
            turn += 1
            have = F.alive(held, turn)
            _, saved = F.python(p, {c: have.get(c) for c in p['inputs']}, {c: d[f['thing']] for c, f in p['fields'].items() if f['thing'] in d})
            held |= {c: (v, turn) for c, v in saved.items()}
        c = [held.get(ps[0]['names'][k], (None,))[0] for k in ('kt', 'ku')]
        if (None if None in c else c[0] * 10 + c[1]) != l['c'] or not all(x['saved_right'] for x in l['pages'].values()):
            unlike.append(i)
    print('FREEWAY cells worked out for', i, 'decisions; not as in the log, or a save line wrong, at', unlike, flush=True)
    q, ws = F.ready()
    F.load(ws, ps)
    got = []
    for w in ws:
        def write(jobs, feats, w=w, orig=w.write):
            out = orig(jobs, feats)
            got.append((w, jobs, out))
            return out
        w.write = write
    rows, out = F.decisions(ws, ps, states, F.Pictures(q), guess), []
    for j, (s, r) in enumerate(zip(states, rows)):
        l = log[s['decision']]
        same = dict(reads=json.loads(json.dumps(r['reads'], default=int)) == l['reads'], slot=r['slot'] == l['slot'], lengths=[x['length'] for x in r['pages'].values()] == [x['length'] for x in l['pages'].values()], slips=len(r['slips']) == len(l['slips']))
        print('FREEWAY decision', s['decision'], 'frame', l['frame'], 'button', r['slot'], 'as in the log', same, flush=True)
        out.append(dict(decision=s['decision'], frame=l['frame'], same=same, slot=r['slot'], own=r['own'], looks=r['looks'], reads=r['reads'], things=s['things'], pages={p['name']: trace(w, jobs[j], o[j]) for p, (w, jobs, o) in zip(ps, got)}))
    return dict(start=32101, unlike=unlike, names={p['name']: called(q, p) for p in ps}, decisions=out)


@torch.no_grad()
def pong(frames):
    Z.set_up(True)
    kept = json.loads(Path('results/exp316/e316pong.json').read_text())
    p, K = X.tuples(kept['program']), {k: i for i, k in enumerate(kept['keys'])}
    assert json.dumps(p) == json.dumps(X.tuples(json.loads(Path('results/exp309/choose.json').read_text())['program'])), 'not the program that was chosen'
    n = [r['seed'] for r in kept['runs']].index(34000)
    want = {int(k.split('_')[1]): v for k, v in frames.items() if k.startswith('pong')}
    log = []
    for f in sorted(Path('results/exp316/e316pong-log').glob('*.jsonl.gz')):
        if int(f.name[:6]) > max(want):
            break
        with gzip.open(f, 'rt') as z:
            log += [l for l in map(json.loads, z) if l[1] == n]
    q, w = X.ready()
    w.load(p)
    at = sorted(want)
    feats = X.pictures(q, [want[f] for f in at])
    look = {r[2][1]: k for k, r in enumerate(p['rows']) if r[0] == 'look'}
    digits = lambda l: dict(zip(p['things'], (l[K['ball']], l[K['pad']])))
    jobs, lines = [], []
    for j, f in enumerate(at):
        l, b = log[f // 2], log[f // 2 - 1]
        assert l[K['frame']] == f
        _, end, _ = X.right(p, X.fresh(p), digits(b))
        jobs.append(dict(cells=X.carry(p, end), pix=dict(zip(p['things'], (2 * j, 2 * j + 1))), guess={look[t]: d for t, d in digits(b).items()}))
        lines.append((l, b))
    out = []
    for f, a, (l, b), job, o in zip(at, (want[f] for f in at), lines, jobs, w.write(jobs, feats)):
        d = {p['rows'][k][2][1]: x for k, x in o['reads'].items()}
        same = dict(reads=[d.get(t) for t in p['things']] == [l[K['ball']], l[K['pad']]], slot=o['slot'] == l[K['slot']], length=len(o['s']) == l[K['length']], slips=len(o['slips']) == len(l[K['slips']]), saves_before=bool(b[K['as_program']]))
        now, _ = Z.spot(a)
        print('PONG decision', l[0], 'frame', f, 'button', o['slot'], 'as in the log', same, flush=True)
        out.append(dict(decision=l[0], frame=f, same=same, slot=o['slot'], own=l[K['own']], colours=l[K['colours']], places=now, page=trace(w, job, o)))
    return dict(start=34000, names=called(q, p), program_names=p['names'], rows=len(p['rows']), decisions=out)


if __name__ == '__main__':
    z = np.load(OUT / 'turn-input.npz')
    z = {k: z[k] for k in z.files}
    r = dict(freeway=freeway(z))
    r['pong'] = pong(z)
    (OUT / 'turns.json').write_text(json.dumps(r, default=float))
    print('seconds', M.took(), 'peak GPU', torch.cuda.max_memory_allocated())
    print('DONE')
