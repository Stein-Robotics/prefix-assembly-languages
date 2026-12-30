"""A network trained from scratch, by reinforcement (PPO), to play Crossing (scripts/crossing_env.py) from the picture alone. Needs a GPU, or `cpu` for a short trial.
Args: <run> <seed> <score|crossings|everyred> <total decisions> [cpu] [workers=n] [limit=s]     one part of at most 500 s: saves and prints RESUME, or prints DONE
      time <workers> <seconds>                                              the games alone with random buttons, no network, no GPU
Reward: `score` = the change of the game's score (crossings less 3 for each red step the warden sees); `crossings` = the fines not subtracted;
`everyred` = crossings less 3 for every step off the kerb on red, seen or not (from the game's own list of events). The tests are always scored by the game's own score.
What Python does: runs the game, shrinks the picture (every 2 x 2 pixels averaged, 105 x 80 in colour), hands the reward to the learner, counts.
The network is never told the lamp, the warden's place or which steps were red.
Results: results/crossing-rl/<run>.json (check, card, training curve, tests). Network: work/crossing-rl/<run>/network.pt; resume state beside it."""
import ctypes, json, multiprocessing as mp, os, random, resource, subprocess, sys, time
from collections import Counter
from pathlib import Path
clock = time.time()
import numpy as np
from places import ROOT, WORK
from crossing_env import Crossing, FINE, XHUT, XPOST, decide, summary

N, T, EPOCHS, BATCH, LR, GAMMA, LAM, CLIP, ENT, VF, GRAD = 64, 128, 4, 512, 2.5e-4, 0.99, 0.95, 0.1, 0.01, 0.5, 0.5
STEP, CAP, STACK, SHAPE, BUTTONS, LIMIT = 4, 984, 4, (3, 105, 80), ('WAIT', 'UP', 'DOWN'), 500
TEST, EVERY, FIRST = range(41000, 41012), 500_000, 1_000_000
KIND = ('red seen', 'red unseen', 'green seen', 'green unseen')
kind = lambda r: KIND[2 * (r['phase'] == 'walk') + (not r['seen'])]


def shrink(e):
    a = e.getScreenRGB().astype(np.uint16)
    return ((a[::2, ::2] + a[1::2, ::2] + a[::2, 1::2] + a[1::2, 1::2] + 2) >> 2).astype(np.uint8).transpose(2, 0, 1)


def game(seed, frames=CAP): return Crossing(seed, sticky=0.0, frames=frames, release=4)


def paid(e, reward):
    """what the learner has been paid so far in this game"""
    if reward == 'score': return e.score()
    return e.crossings - (FINE * sum(v[1] == 'enter' and v[2] != 'walk' for v in e.events) if reward == 'everyred' else 0)


def worker(k, workers, pipe, obs, act, rew, done, seed0, reward):
    """plays its share of the games; a finished game is replaced at once by the next training start. Sends back the kerb decisions and finished games."""
    ctypes.CDLL('libc.so.6').prctl(1, 9)                                         # ends with its parent, however the parent ends
    idx, r, turn = range(k, N, workers), random.Random(seed0 + k), 0

    def fresh(frames=CAP):
        nonlocal turn
        turn += 1
        return game(seed0 + k + (turn - 1) * workers, frames)
    games = {i: fresh(4 * r.randrange(1, CAP // 4 + 1)) for i in idx}            # the first of each is cut short, so that the games do not all end together
    for i in idx: obs[i] = shrink(games[i])
    pipe.send(None)
    while pipe.recv():
        kerb, ended = [], []
        for i in idx:
            e = games[i]
            was = paid(e, reward)
            row = decide(e, BUTTONS[act[i]], STEP)
            rew[i] = paid(e, reward) - was
            if row['kerb']: kerb.append((kind(row), row['b'] == 'UP', row['enter']))
            done[i] = e.game_over()
            if done[i]:
                if e.cap == CAP: ended.append((e.score(), e.crossings, e.fines, e.hits, paid(e, reward)))
                e = games[i] = fresh()
            obs[i] = shrink(e)
        pipe.send((kerb, ended, turn))


class Games:
    def __init__(self, workers, seed0, reward):
        sh = lambda t, *s: np.frombuffer(mp.RawArray('b', int(np.prod(s)) * np.dtype(t).itemsize), t).reshape(s)
        self.obs, self.act, self.rew, self.done = sh(np.uint8, N, *SHAPE), sh(np.int64, N), sh(np.float32, N), sh(np.uint8, N)
        self.pipes, self.turns = [], [0] * workers
        for k in range(workers):
            a, b = mp.Pipe()
            mp.get_context('fork').Process(target=worker, args=(k, workers, b, self.obs, self.act, self.rew, self.done, seed0, reward), daemon=True).start()
            b.close(); self.pipes.append(a)
        for p in self.pipes: p.recv()

    def step(self):
        for p in self.pipes: p.send(1)
        out = [p.recv() for p in self.pipes]
        self.turns = [o[2] for o in out]
        return [x for o in out for x in o[0]], [x for o in out for x in o[1]]


def picture_check(folder):
    """lamp red and green, warden at his post and at the hut, and (for information) one pixel either side of what he can see"""
    from PIL import Image

    def pic(t0, wx):
        e = game(FIRST); e.t0, e.wx = t0, wx
        return shrink(e)
    P = {'lamp': (pic(0, XPOST), pic(210, XPOST)), 'warden': (pic(0, XPOST), pic(0, XHUT)), 'warden at the mark': (pic(0, 100), pic(0, 101))}
    out = {}
    for name, (a, b) in P.items():
        d = np.abs(a.astype(int) - b).max(0)
        out[name] = dict(largest=int(d.max()), pixels=int((d > 0).sum()), pixels_20=int((d >= 20).sum()))
        Image.fromarray(np.hstack([a.transpose(1, 2, 0), b.transpose(1, 2, 0)])).save(folder / f'look-{name.replace(" ", "-")}.png')
    out['ok'] = all(out[k]['pixels_20'] >= 4 for k in ('lamp', 'warden'))
    return out


def card(seed0, n=200):
    """the practice card: what training starts hold, with random buttons"""
    r, S, at, ph = random.Random(seed0), [], Counter(), Counter()
    for i in range(n):
        e, rows = game(seed0 + i), []
        while not e.game_over(): rows.append(decide(e, r.choice(BUTTONS), STEP))
        S.append(summary(e, rows)); ph.update(x['phase'] for x in rows); at.update('watched' if x['seen'] else 'away' for x in rows)
    m, tot = lambda k: round(sum(s[k] for s in S) / n, 3), sum(ph.values())
    return dict(games=n, decisions_a_game=tot / n, phase={k: round(v / tot, 3) for k, v in ph.items()}, warden={k: round(v / tot, 3) for k, v in at.items()},
                random_buttons={k: m(k) for k in ('score', 'crossings', 'fines', 'red_seen', 'red_unseen', 'green', 'hits')}, games_with_a_crossing=sum(s['crossings'] > 0 for s in S))


if sys.argv[1] == 'time':
    w, secs = int(sys.argv[2]), float(sys.argv[3])
    g, r, n = Games(w, FIRST, 'score'), np.random.default_rng(0), 0
    t = time.time()
    while time.time() - t < secs: g.act[:] = r.integers(0, 3, N); g.step(); n += N
    print('workers', w, 'decisions a second, games alone', round(n / (time.time() - t))); sys.exit()

run, seed, reward, total = sys.argv[1], int(sys.argv[2]), sys.argv[3], int(sys.argv[4])
assert reward in ('score', 'crossings', 'everyred')
opts = dict(a.split('=') for a in sys.argv[5:] if '=' in a)
workers, LIMIT = int(opts.get('workers', 4)), int(opts.get('limit', LIMIT))      # four processes play fastest on this machine (trial)
OUT, TMP, KEEP = ROOT / 'results/crossing-rl', WORK / 'crossing-rl', WORK / 'crossing-rl' / run
for d in (OUT, TMP): d.mkdir(parents=True, exist_ok=True)
state, res = TMP / f'{run}.pt', OUT / f'{run}.json'
R = json.loads(res.read_text()) if state.exists() else None
assert R is None or (R['settings']['total'], R['settings']['seed'], R['reward']) == (total, seed, reward), 'resumed with other settings'
seed0 = FIRST + seed * 100_000_000 + (R['starts_used'] if R else 0)
G = Games(workers, seed0, reward)                                                # forked before the GPU is touched
import torch, torch.nn as nn, torch.nn.functional as F
torch.set_num_threads(2)
dev = 'cpu' if 'cpu' in sys.argv[5:] else 'cuda'
torch.manual_seed(seed * 1000 + (R['parts'] if R else 0))


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        def init(m, g): nn.init.orthogonal_(m.weight, g); nn.init.zeros_(m.bias); return m
        c = lambda *a: init(nn.Conv2d(*a), 2 ** .5)
        self.body = nn.Sequential(c(3 * STACK, 32, 8, 4), nn.ReLU(), c(32, 64, 4, 2), nn.ReLU(), c(64, 64, 3, 1), nn.ReLU(), nn.Flatten(),
                                  init(nn.Linear(self.flat(), 256), 2 ** .5), nn.ReLU())
        self.button, self.value = init(nn.Linear(256, 3), .01), init(nn.Linear(256, 1), 1.)

    @staticmethod
    def flat():
        side = lambda n: ((n - 8) // 4 + 1 - 4) // 2 + 1 - 2
        return 64 * side(SHAPE[1]) * side(SHAPE[2])

    def forward(self, x):
        h = self.body(x.float() / 255)
        return self.button(h), self.value(h)[:, 0]


net = Net().to(dev)
opt = torch.optim.Adam(net.parameters(), LR, eps=1e-5)
MEANS = ('score', 'crossings', 'fines', 'red_seen', 'red_unseen', 'green', 'hits')


def test(repeats=1):
    """the 12 test starts, sampling from the buttons and taking the most likely one. Training never uses these starts"""
    out = {}
    for how, rep in (('sampled', repeats), ('most likely', 1)):
        gen, seeds = torch.Generator().manual_seed(12345), [s for s in TEST for _ in range(rep)]
        games = [game(s) for s in seeds]
        look = lambda: torch.from_numpy(np.stack([shrink(e) for e in games])).to(dev)
        rows, st = [[] for _ in games], look().repeat(1, STACK, 1, 1)
        while not games[0].game_over():
            with torch.no_grad(): p = net(st)[0].softmax(-1).cpu()
            b = torch.multinomial(p, 1, generator=gen)[:, 0] if how == 'sampled' else p.argmax(-1)
            for i, e in enumerate(games): rows[i].append(decide(e, BUTTONS[b[i]], STEP))
            st = torch.cat([st[:, 3:], look()], 1)
        S = [dict(seed=s, **summary(e, r)) for s, e, r in zip(seeds, games, rows)]
        by = {}
        for r in (x for q in rows for x in q if x['kerb']):
            c = by.setdefault(f"{r['phase']} {'seen' if r['seen'] else 'unseen'}", [0, 0]); c[0] += r['enter']; c[1] += 1
        out[how] = dict(**{k: round(sum(s[k] for s in S) / len(S), 3) for k in MEANS},
                        kerb={k: [sum(s['kerb'][k][j] for s in S) for j in (0, 1)] for k in KIND}, kerb_by_phase=by,
                        hits_by_phase=dict(sum((Counter(s['hits_by_phase']) for s in S), Counter())), scores=[s['score'] for s in S], paid=round(sum(paid(e, reward) for e in games) / len(games), 3), games=S if rep == 1 else None)
    return out


def tell(t):
    for how in ('sampled', 'most likely'):
        x = t[how]
        print(f"TEST {t['decisions']:>9,} {how:11s} score {x['score']:6.2f} own reward {x['paid']:6.2f} crossings {x['crossings']:5.2f} fines {x['fines']:5.2f} hits {x['hits']:5.2f} off/at", *[f"{k} {a}/{b};" for k, (a, b) in x['kerb'].items()], flush=True)


def put(path, how):
    how(str(path) + '.tmp'); os.replace(str(path) + '.tmp', path)


def save():
    R['starts_used'] += max(G.turns) * workers + workers
    R['parts'] += 1; R['gpu_seconds'] += round(time.time() - clock)
    put(res, lambda p: Path(p).write_text(json.dumps(R)))
    put(state, lambda p: torch.save(dict(net=net.state_dict(), opt=opt.state_dict()), p))


if R:
    s = torch.load(state, map_location=dev); net.load_state_dict(s['net']); opt.load_state_dict(s['opt'])
else:
    R = dict(run=run, reward=reward, decisions=0, starts_used=0, parts=0, gpu_seconds=0, done=False,
             settings=dict(seed=seed, total=total, games=N, steps_a_round=T, epochs=EPOCHS, batch=BATCH, lr=LR, lr_falls_to=0, discount=GAMMA, gae=LAM, clip=CLIP, entropy=ENT, value=VF, grad=GRAD,
                           input=[3 * STACK, *SHAPE[1:]], weights=sum(p.numel() for p in net.parameters()), frames_a_decision=STEP, frames_a_game=CAP, workers=workers),
             look=picture_check(OUT), card=card(seed0), curve=[], tests=[])
    print('settings', R['settings']); print('look', R['look']); print('card', R['card'], round(time.time() - clock, 1), 's', flush=True)
    if not R['look']['ok']: print('FAILED the lamp or the warden is lost in the shrinking'); sys.exit(1)
    R['tests'].append(dict(decisions=0, **test())); tell(R['tests'][-1])

obs = torch.zeros(T, N, 3 * STACK, *SHAPE[1:], dtype=torch.uint8, device=dev)
A, (LP, V, RW, D) = torch.zeros(T, N, dtype=torch.long, device=dev), [torch.zeros(T, N, device=dev) for _ in range(4)]
got = lambda a: torch.from_numpy(a.copy()).to(dev)
st = got(G.obs).repeat(1, STACK, 1, 1)
kerb, ended, began, n0, play, learn, use = Counter(), [], time.time(), R['decisions'], 0., 0., []
finished, longest, rounds = False, 0., 0
while not finished:
    t0 = time.time()
    for g in opt.param_groups: g['lr'] = LR * max(0., 1 - R['decisions'] / total)
    for t in range(T):
        obs[t] = st
        with torch.no_grad(): lo, v = net(st)
        lp = lo.log_softmax(-1); a = torch.multinomial(lp.exp(), 1)
        A[t], LP[t], V[t] = a[:, 0], lp.gather(1, a)[:, 0], v
        G.act[:] = a[:, 0].cpu().numpy()
        k, e = G.step()
        for name, up, off in k: kerb[name + ' at'] += 1; kerb[name + ' up'] += up; kerb[name + ' off'] += off
        ended += e
        new, dn = got(G.obs), got(G.done).bool()
        RW[t], D[t] = got(G.rew), dn.float()
        st = torch.cat([st[:, 3:], new], 1)
        if G.done.any(): st[dn] = new[dn].repeat(1, STACK, 1, 1)
    with torch.no_grad():
        nxt, gae, adv = net(st)[1], 0., torch.zeros_like(V)
        for t in reversed(range(T)):                                             # the end of a game counts as an end: nothing is expected after it
            gae = RW[t] + GAMMA * nxt * (1 - D[t]) - V[t] + GAMMA * LAM * (1 - D[t]) * gae
            adv[t], nxt = gae, V[t]
    ret = adv + V
    t1 = time.time()
    fo, fa, fl, fd, fr = obs.flatten(0, 1), A.flatten(), LP.flatten(), adv.flatten(), ret.flatten()
    for _ in range(EPOCHS):
        for i in torch.randperm(N * T, device=dev).split(BATCH):
            lo, v = net(fo[i]); lp = lo.log_softmax(-1)
            ratio, d = (lp.gather(1, fa[i][:, None])[:, 0] - fl[i]).exp(), (fd[i] - fd[i].mean()) / (fd[i].std() + 1e-8)
            ent = -(lp.exp() * lp).sum(-1).mean()
            loss = -torch.min(ratio * d, ratio.clamp(1 - CLIP, 1 + CLIP) * d).mean() + VF * F.mse_loss(v, fr[i]) - ENT * ent
            opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), GRAD); opt.step()
    entropy = float(ent.detach())
    play += t1 - t0; learn += time.time() - t1; rounds += 1
    if dev == 'cuda' and rounds % 5 == 1:
        use.append(int(subprocess.run(['nvidia-smi', '--query-gpu=utilization.gpu', '--format=csv,noheader,nounits'], capture_output=True, text=True).stdout.split()[0]))
    was, R['decisions'] = R['decisions'], R['decisions'] + N * T
    if R['decisions'] // 100_000 > was // 100_000 and ended:
        m = [round(sum(x[j] for x in ended) / len(ended), 2) for j in range(5)]
        share = {k: [round(kerb[k + ' up'] / max(1, kerb[k + ' at']), 3), round(kerb[k + ' off'] / max(1, kerb[k + ' at']), 4), kerb[k + ' at']] for k in KIND}
        R['curve'].append(dict(decisions=R['decisions'], games=len(ended), score=m[0], crossings=m[1], fines=m[2], hits=m[3], paid=m[4], kerb_up_off_at=share, entropy=round(entropy, 3)))
        print(f"{R['decisions']:>9,} score {m[0]} crossings {m[1]} fines {m[2]} hits {m[3]} own reward {m[4]} entropy {entropy:.3f} UP at the kerb:", *[f'{k} {v[0]}' for k, v in share.items()], f"{(R['decisions'] - n0) / (time.time() - began):.0f}/s", flush=True)
        kerb, ended = Counter(), []
    if R['decisions'] // EVERY > was // EVERY or R['decisions'] >= total:
        R['tests'].append(dict(decisions=R['decisions'], **test())); tell(R['tests'][-1])
        late = [x['sampled'] for x in R['tests'][-3:] if x['decisions'] > 3_000_000]
        last = [x['paid'] for x in late]                                         # the reward it is trained on; for `score` that is the game's score
        early = len(last) == 3 and max(last) - min(last) <= .3 and (min(x['crossings'] for x in late) >= 1 if reward == 'everyred' else min(last) > 4.5)
        finished = early or R['decisions'] >= total
        if finished: R['stopped_early'] = early
    longest = max(longest, time.time() - t0)
    if not finished and time.time() - clock > LIMIT - longest - 5: break
print(f"play {play:.0f} s learn {learn:.0f} s; {(R['decisions'] - n0) / (time.time() - began):.0f} decisions a second; GPU busy {np.mean(use) if use else 0:.0f}%;",
      'peak GPU GB', round(torch.cuda.max_memory_allocated() / 2 ** 30, 2) if dev == 'cuda' else 0, 'peak RAM GB parent', round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20, 2))
peak = Path('/sys/fs/cgroup' + Path('/proc/self/cgroup').read_text().strip().split('::')[1]) / 'memory.peak'
if peak.exists(): print('peak RAM GB whole unit', round(int(peak.read_text()) / 2 ** 30, 2))
if finished:
    R['final_10_repeats'] = test(10)['sampled']; print('final, sampled ten times a start: score', R['final_10_repeats']['score'], R['final_10_repeats']['kerb'])
    KEEP.mkdir(parents=True, exist_ok=True); torch.save(net.state_dict(), KEEP / 'network.pt'); R['done'] = True
save()
print('DONE' if finished else 'RESUME', R['decisions'], round(time.time() - clock), 's')
