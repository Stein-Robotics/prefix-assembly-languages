"""Freeway played turn by turn by an outside player (Claude), the game paused between turns. CPU only.
The starts, the sticky buttons (0.25) and four frames a decision are those of PAL's own games (exp246_env.start, exp316).
Args: turn <run> <seed> <frames> [UP|DOWN|WAIT ...]   adds up to 10 decisions, prints what is left, then the picture as base64 PNG
      score <run>                                     crossings of a finished run, and of always UP on the same start
      up <first seed> <count> <frames>                always UP: crossings within <frames> and in the full game
No state is kept but the list of buttons: each turn replays the game from its seed, which is exact."""
import base64, io, json, sys
from pathlib import Path
from exp246_env import start, np, Image
OUT, CODE, STEP, MOST = Path('results/freeway-by-hand'), dict(UP=2, DOWN=5, WAIT=0), 4, 10


def play(seed, buttons, cap):
    e = start('freeway', seed)
    shots, at, n = [e.getScreenRGB().copy()], [], 0
    for b in buttons:
        for _ in range(STEP):
            if n >= cap or e.game_over():
                break
            if e.act(CODE[b]) > 0:
                at.append(n)
            n += 1
        shots = (shots + [e.getScreenRGB().copy()])[-3:]
    return shots, at, n, n >= cap or e.game_over()


what, a = sys.argv[1], sys.argv[2:]
if what == 'turn':
    path, seed, cap, new = OUT / f'{a[0]}.json', int(a[1]), int(a[2]), a[3:]
    assert len(new) <= MOST and all(b in CODE for b in new), f'at most {MOST} buttons, each UP, DOWN or WAIT'
    d = json.loads(path.read_text()) if path.exists() else dict(seed=seed, cap=cap, turns=[])
    assert (d['seed'], d['cap']) == (seed, cap), 'another run has this name'
    if new:
        assert not play(seed, sum(d['turns'], []), cap)[3], 'the game is over'
        d['turns'].append(new)
    shots, at, n, over = play(seed, sum(d['turns'], []), cap)
    OUT.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(d))
    shots = [shots[0]] * (3 - len(shots)) + shots
    gap = np.full((210, 6, 3), 255, np.uint8)
    im = Image.fromarray(np.hstack([shots[0], gap, shots[1], gap, shots[2]]))
    f = io.BytesIO(); im.resize((im.width * 3, im.height * 3), Image.NEAREST).save(f, 'PNG')
    print('GAME OVER' if over else f'{-(-(cap - n) // STEP)} decisions left')
    print(base64.b64encode(f.getvalue()).decode())
elif what == 'score':
    d = json.loads((OUT / f'{a[0]}.json').read_text())
    b = sum(d['turns'], [])
    _, at, n, over = play(d['seed'], b, d['cap'])
    print(json.dumps(dict(seed=d['seed'], frames=n, over=over, turns=len(d['turns']), buttons={k: b.count(k) for k in CODE}, crossings=len(at), at=at, always_up=len(play(d['seed'], ['UP'] * 3000, d['cap'])[1]))))
else:
    for s in range(int(a[0]), int(a[0]) + int(a[1])):
        _, at, n, _ = play(s, ['UP'] * 3000, 10 ** 6)
        print(s, 'within', a[2], sum(t < int(a[2]) for t in at), 'full', len(at), 'frames', n)
