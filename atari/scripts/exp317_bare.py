"""exp317, step 6: the bare SmolVLM-256M-Instruct asked for Skiing's button. exp316_bare.py's class and reading, unedited, with this game's questions, words and start. No prefix, no book, no slots. Needs a GPU.
Args: <run> frames                             the 200 `fresh` recorded frames, every arm -> results/exp317/<run>.json
      <run> play <first> <count> <arm+arm+..>  whole games to 800 decisions of 8 frames, resumable -> results/exp317/<run>.json
Arm = picture, phrasing, reading, as in exp316_bare.py (one or tiles; A to D; free or forced). What Python does: gives the frame and the question, turns the word into a button."""
import sys
sys.path[:0] = ['scripts', 'wsp']
import exp316_bare as B
from exp316_bare import ARGS, Counter, Path, json, np, pickle, time, took, torch
import random
import exp317_count as C
OUT, CUT, EVERY = Path('results/exp317'), 800, 8
B.WORDS = WORDS = ('LEFT', 'RIGHT', 'WAIT')
HEAD = 'This is the Atari game Skiing. You control the red skier at the top. Pass between the two blue flags of each gate.'
LAST = ' Which button do you press now: LEFT, RIGHT or WAIT? Answer with one word.'
B.ASK['skiing'] = dict(A=HEAD + LAST,
                       B='Look at the red skier and the two nearest blue flags below. To pass between the flags, should the skier turn LEFT, turn RIGHT or WAIT? Answer with one word.',
                       C='You are playing Skiing with the red skier. Choose the best action. 1. WAIT 2. RIGHT 3. LEFT. Answer with the word only.',
                       D=HEAD + ' Press LEFT if the gate is to the left of the skier, RIGHT if it is to the right, otherwise WAIT.' + LAST)
PRESS = dict(LEFT=4, RIGHT=3)


@torch.no_grad()
def frames(run):
    b, res = B.Bare(), {}
    rows = [r for r in json.loads((OUT / 'record.json').read_text()) if r['group'] == 'fresh']
    now = np.load(OUT / 'record.npz')['frames'][[r['frame'] for r in rows]]
    i = b.v.chat('What is in this picture?')[0]
    print('WHAT', b.ask([(i, x[None]) for x in b.see(b.grid(now[::40]))], 40)[0], flush=True)
    seen = b.see(b.grid(now))
    for kind in ('one', 'tiles'):
        for phrase in 'ABCD':
            t0, text, word = time.time(), [], []
            for c in range(0, len(now), 20):
                a, w = b.ask(b.items(kind, 'skiing', phrase, seen[c:c + 20] if kind == 'one' else now[c:c + 20]), 8)
                text += a; word += w
            free = [B.first(x) for x in text]
            r = res[f'{kind}-{phrase}'] = dict(free=dict(Counter(str(x) for x in free)), forced=dict(Counter(word)), other=Counter(x.strip() for x, y in zip(text, free) if y is None).most_common(6))
            print('ARM', f'{kind}-{phrase}', r, 'ms a frame', round(1000 * (time.time() - t0) / len(now)), flush=True)
            (OUT / f'{run}.json').write_text(json.dumps(res))
    print('peak', torch.cuda.max_memory_allocated(), 'seconds', took()); print('DONE')


@torch.no_grad()
def play(run, first, count, arms, stop=420):
    path, part = OUT / f'{run}.json', OUT / f'{run}.partial'
    assert not path.exists(), 'give every run a new name'
    env, rows, held = [], [], {}
    if any(a.startswith('tiles') for a in arms) and hasattr(B, 'ThreadPool'):
        B.Bare.pool = B.ThreadPool(4)                              # exp316_bare.py's own faster cutting: the same pixels
    for a in arms:
        for seed in range(first, first + count):
            e, s, t = C.new(seed), 0, 0
            for _ in range(random.Random(seed).randrange(31)):
                s += e.act(0); t += 1
            env.append(e)
            rows.append(dict(arm=a, seed=seed, score=s, frames=t, decisions=0, done=False, n=Counter(), other=Counter()))
    if part.exists():
        rows = pickle.loads(part.read_bytes())
        for i, (e, r) in enumerate(zip(env, rows)):
            if not r['done']:
                e.restoreState(r['emulator']); held[i] = r['shot']
    b, t0, turn = B.Bare(), time.time(), 0
    while live := [i for i, r in enumerate(rows) if not r['done'] and r['decisions'] < CUT]:
        if turn and turn % 50 == 0:
            print('turn', max(r['decisions'] for r in rows), 'live', len(live), 'ms a turn', round(1000 * (time.time() - t0) / turn), 'seconds', took(), flush=True)
        if took() > stop:
            for e, r in zip(env, rows):
                if not r['done']:
                    r['emulator'], r['shot'] = e.cloneState(include_rng=True), e.getScreenRGB().copy()
            new = part.with_suffix('.new'); new.write_bytes(pickle.dumps(rows)); new.replace(part)
            return print('RESUME')
        shots, say = {i: held.pop(i) if i in held else env[i].getScreenRGB().copy() for i in live}, {}
        for a in arms:
            mine = [i for i in live if rows[i]['arm'] == a]
            if mine:
                kind, phrase, how = a.split('-')
                text, word = b.ask(b.items(kind, 'skiing', phrase, [shots[i] for i in mine]), 8 if how == 'free' else 0)
                for k, i in enumerate(mine):
                    say[i] = B.first(text[k]) if how == 'free' else word[k]
                    if say[i] is None:
                        rows[i]['other'][text[k].strip()] += 1
        for i in live:
            r = rows[i]
            r['n'][str(say[i])] += 1; r['decisions'] += 1
            for _ in range(EVERY):
                r['score'] += env[i].act(PRESS.get(say[i], 0)); r['frames'] += 1
                if env[i].game_over():
                    r['done'] = True
                    break
        turn += 1
    out = [{k: v for k, v in r.items() if k not in ('emulator', 'shot')} | dict(other=r['other'].most_common(5), counted=r['score'] if r['done'] else -30000) for r in rows]
    path.write_text(json.dumps(dict(args=ARGS, runs=out)))
    part.unlink(missing_ok=True)
    for a in arms:
        z = [r for r in out if r['arm'] == a]
        x, n = np.array([r['counted'] for r in z], float), sum((Counter(r['n']) for r in z), Counter())
        print('BARE', a, 'games', len(z), 'over', sum(r['done'] for r in z), 'mean', round(x.mean()), 'se', round(x.std(ddof=1) / len(z) ** .5), 'median', np.median(x), 'scores', x.astype(int).tolist(), 'buttons', dict(n), 'other', z[0]['other'][:3])
    print('seconds', took(), 'peak', torch.cuda.max_memory_allocated()); print('DONE')


if __name__ == '__main__':
    if ARGS[1] == 'frames':
        frames(ARGS[0])
    else:
        play(ARGS[0], int(ARGS[2]), int(ARGS[3]), ARGS[4].split('+'))
