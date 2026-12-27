"""Recordings of play for the web page: kept games of the model pressed again, button by button, on the CPU. No model. Python presses the buttons the model chose; nothing is drawn on a frame.
Args: <run>      (start: python scripts/atari_replay.py myreplay)
Freeway: results/exp315/e315play.json, start 32101, the whole game, its save points followed (as scripts/exp315_cause.py). Pong: results/exp316/e316pong.json and e316pong-log/, start 34000, the whole game, its save points followed (as scripts/exp289_pong.py replay).
Checks, at every decision of the whole game: Freeway, the frame number and the chicken's true row; Pong, the frame number and the true places of ball and paddle; for both every score event and the final score.
Writes writeup/atari/artifacts/{freeway-play,pong-play,pong-lock}.gif, results/atari/replay.json (checks, file sizes, score at both ends), results/atari/turn-input.npz (the frames of the decisions scripts/atari_turn.py writes again), and pong-rows.txt.
GIF: every second frame of the emulator (30 a second; delays 3, 3, 4 hundredths), each pixel three by three, exact colours. Every GIF is read back and compared with the frames."""
import sys
RUN = sys.argv[1]
sys.argv = ['exp298_free.py', 'x', '1', '1', 'record']              # the game's colours; `record` = no model
sys.path[:0] = ['scripts', '.']
import exp298_free as C
from exp310_edge import sy, mid
import exp309_play as Z
from exp309_play import W, np
import gzip, json, pickle, random, time
from pathlib import Path
from PIL import Image
from exp246_env import start
X, OUT, ART, clock = Z.X, Path('results/atari'), Path('writeup/atari/artifacts'), time.time()
FREE, PONG = 32101, 34000
CLIPS = {'freeway-play': ('freeway', 808, 2308), 'pong-play': ('pong', 1488, 2168), 'pong-lock': ('pong', 34400, 34880)}      # frames from, to (the last not shown)
TURNS = dict(freeway=range(1840, 1896, 4), pong=range(1680, 1724, 2))
report, turns = {}, {}


def freeway():
    g = next(r for r in json.loads(Path('results/exp315/e315play.json').read_text())['runs'] if r['seed'] == FREE)
    random.seed(FREE)
    e, saves, frames, events, shots, unlike = start('freeway', FREE), set(g['saves']), 0, [], {}, []
    keep = {f for n, a, b in CLIPS.values() if n == 'freeway' for f in range(a, b)}
    for i, d in enumerate(g['log']):
        a = e.getScreenRGB().copy()
        if i in saves:                                             # the kept game went on in a new process here
            s = pickle.dumps(e.cloneState(include_rng=True))
            random.seed(FREE)
            e = start('freeway', FREE)
            e.restoreState(pickle.loads(s))
        hen = next((sy(mid(t['box'])[1]) for t in C.label(a) if t['kind'] == 'chicken'), None)
        if hen != d['hen'] or frames != d['frame']:
            unlike.append(i)
        for k in range(4):
            if frames in keep:
                shots[frames] = a if k == 0 else e.getScreenRGB().copy()
            if k == 0 and frames in TURNS['freeway']:
                turns[f'freeway_{frames}'] = a
            x = e.act(2 if d['slot'] == 4 else 0)
            if x:
                events.append([frames, x])
            frames += 1
            if e.game_over():
                break
    return shots, events, dict(start=FREE, decisions=len(g['log']), decisions_unlike_the_log=unlike[:5], events=len(events), events_same=events == g['events'], score=sum(x for _, x in events), kept_score=g['score'], frames=frames, kept_frames=g['frames'], over=bool(e.game_over()), saves=sorted(saves))


def pong():
    d = json.loads(Path('results/exp316/e316pong.json').read_text())
    n = [r['seed'] for r in d['runs']].index(PONG)
    g, K, log = d['runs'][n], {k: i for i, k in enumerate(d['keys'])}, []
    for f in sorted(Path('results/exp316/e316pong-log').glob('*.jsonl.gz')):
        with gzip.open(f, 'rt') as z:
            log += [l for l in map(json.loads, z) if l[1] == n]
    assert [l[0] for l in log] == list(range(len(log)))
    e, saves, frames, events, shots, unlike = X.begin(PONG), set(g['saves']), 0, [], {}, []
    keep = {f for m, a, b in CLIPS.values() if m == 'pong' for f in range(a, b)}
    for i, l in enumerate(log):
        a = e.getScreenRGB().copy()
        if i in saves:
            s = pickle.dumps(e.cloneState(include_rng=True))
            e = X.begin(PONG)
            e.restoreState(pickle.loads(s))
        now, _ = Z.spot(a)
        xy = [now[k] and [round(float(v), 2) for v in now[k]] for k in ('ball', 'pad')]
        if xy != [l[K['ball_xy']], l[K['pad_xy']]] or frames != l[K['frame']]:
            unlike.append(i)
        for k in range(2):
            if frames in keep:
                shots[frames] = a if k == 0 else e.getScreenRGB().copy()
            if k == 0 and frames in TURNS['pong']:
                turns[f'pong_{frames}'] = a
            x = e.act(X.BUTTON.get(l[K['slot']], 0))
            if x:
                events.append([frames, x])
            frames += 1
            if e.game_over():
                break
    return shots, events, dict(start=PONG, decisions=len(log), decisions_unlike_the_log=unlike[:5], events=len(events), events_same=events == g['events'], score=sum(x for _, x in events), kept_score=g['score'], frames=frames, kept_frames=g['frames'], over=bool(e.game_over()), saves=sorted(saves))


def gif(name, shots, a, b):
    z = [shots[f] for f in range(a, b, 2)]
    code = lambda x: (x[..., 0].astype(np.int32) << 16) | (x[..., 1].astype(np.int32) << 8) | x[..., 2]
    colours = np.unique(np.stack([code(x) for x in z]))
    assert len(colours) < 255
    pal = [int(c) >> s & 255 for c in colours for s in (16, 8, 0)]
    big = []
    for x in z:
        im = Image.fromarray(np.searchsorted(colours, code(x)).astype(np.uint8).repeat(3, 0).repeat(3, 1), 'P')
        im.putpalette(pal)
        big.append(im)
    wait = [(30, 30, 40)[i % 3] for i in range(len(z))]
    path = ART / f'{name}.gif'
    big[0].save(path, save_all=True, append_images=big[1:], duration=wait, loop=0, optimize=False, disposal=1)
    got, t = Image.open(path), 0                                   # read back: what is on show at the time of every frame (equal neighbours are stored once, with their times added)
    ends, seen = np.cumsum(wait), []
    for i in range(got.n_frames):
        got.seek(i)
        t += got.info['duration']
        seen.append((t, np.asarray(got.convert('RGB'))))
    k, same = 0, 0
    for i, x in enumerate(z):
        while seen[k][0] < ends[i]:
            k += 1
        same += bool((seen[k][1] == x.repeat(3, 0).repeat(3, 1)).all())
    return dict(file=str(path), frames=[a, b - 2], shown=len(z), seconds=round(sum(wait) / 1000, 2), megabytes=round(path.stat().st_size / 1e6, 2), stored=got.n_frames, stored_seconds=t / 1000, shown_exactly=same, size=list(got.size), colours=len(colours))


def rows():
    """the 92 rows Python lowers pong-save-whole.pal to, by the code that makes them for play (exp289_page.program), under the program's own names"""
    W.SOURCE = Z.PROGRAM
    p = W.program(random.Random(0))
    kept = X.tuples(json.loads(Path('results/exp316/e316pong.json').read_text())['program'])
    own = lambda p: {c: x for x, c in p['names'].items()}

    def text(p):
        o, out = own(p), []
        w = lambda x: o[x[1]] if x[0] == 'c' else str(x[1])
        for i, (op, dst, a, b, to) in enumerate(p['rows']):
            s = [op, w(a), o[dst]] if op == 'save' else [op] + ([o[dst]] if dst is not None else []) + [w(x) for x in (a, b) if x is not None]      # a save line names the cell first and its name on the next page second, as in the program and on the page
            if to is not None:
                s.append(f'{to + 1}' if to < len(p['rows']) else 'end')
            out.append(f'{i + 1:3d}  ' + ' '.join(s))
        return out
    a, b = text(p), text(kept)
    assert a == b, 'the rows played are not the rows made now'
    (ART / 'pong-rows.txt').write_text('\n'.join(a) + '\n')
    return dict(rows=len(a), same_as_played=a == b, things=[own(kept)[t] for t in kept['things']], names=len(kept['names']))


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True); ART.mkdir(parents=True, exist_ok=True)
    report['rows'] = rows()
    print(report['rows'], flush=True)
    got = {}
    for n, f in (('freeway', freeway), ('pong', pong)):
        got[n] = f()
        report[n] = got[n][2]
        print(n, report[n], 'seconds', round(time.time() - clock), flush=True)
    np.savez_compressed(OUT / 'turn-input.npz', **turns)
    for k, name in (('freeway_1864', 'freeway-turn-frame'), ('pong_1696', 'pong-turn-frame')):      # the frames of the two decisions whose text is shown (scripts/atari_key.py), three by three
        Image.fromarray(turns[k].repeat(3, 0).repeat(3, 1)).save(ART / f'{name}.png', optimize=True)
    for name, (n, a, b) in CLIPS.items():
        shots, ev, _ = got[n]
        at = lambda f: [sum(x > 0 for t, x in ev if t < f), sum(x < 0 for t, x in ev if t < f)]
        report[name] = dict(gif(name, shots, a, b), score_before=at(a), score_after=at(b), events=[x for x in ev if a <= x[0] < b])
        print(name, report[name], 'seconds', round(time.time() - clock), flush=True)
    (OUT / 'replay.json').write_text(json.dumps(report, indent=1))
    print('DONE')
