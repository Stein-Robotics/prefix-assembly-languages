"""exp275: one general finder. FIND <any mix of colour, shape, size, form> -> place, or "none". Practised on made-up scenes only; then tried on Pong and Freeway frames.
Args: name steps seed [scenes per step] [layers, as 1,3,6] [touch] [cut] [map] [zoom] [near] [level] [edges]      touch: a third of things are placed against another one, and 30% of descriptions (not 15%) match nothing
      cut: 15% of things are cut by the picture's edge (place and size are those of the part in view)      map: every patch on a fitting thing must say yes and every other patch no; without it one right patch is enough
      zoom: look at overlapping quarters of the picture, not at all of it at once, so a patch covers about 2.7 pixels and not 5
      near: a fifth of things touch another one, nothing else changed      level: first take away what each patch position looks like on average, so that the encoder's own marks of position cannot pass for a thing
      edges: each patch gives the four edges of its thing and how sure it is of each (Laplace), not one middle and size; patches near an edge know that edge
A description is a sum of named parts. Each frozen-encoder patch (layers 3 and 6) is scored against it, with a "none" score beside them. The best patch then gives the exact centre and size through one small shared net.
A diagnostic outside the language model, like exp274. Game colours are used only to grade.
Ranges are wide on purpose: sides 2 to 40 pixels, loose colours, several picture heights. 12 of 60 colour and shape pairs never appear in practice."""
import colorsys, json, resource, sys, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wsp.scenes import SHAPES, mask, background, quarters
HUE = dict(red=0, orange=.075, yellow=.155, green=.34, cyan=.5, blue=.62, purple=.77, pink=.9)
C, S, Z, G = [*HUE, 'white', 'grey'], SHAPES, ['tiny', 'small', 'medium', 'large'], ['tall', 'wide', 'even']
PARTS = C + S + Z + G
AT = {p: i for i, p in enumerate(PARTS)}
HELD = {(c, s) for c in range(10) for s in range(6) if (c + 2 * s) % 5 == 0}
EDGES = 'edges' in sys.argv
ZOOM, NEAR, LEVEL = ('zoom' in sys.argv), ('near' in sys.argv), ('level' in sys.argv)
TOUCH, CUT, MAP = ('touch' in sys.argv), ('cut' in sys.argv), ('map' in sys.argv)
N, LAYERS, SIZES = 32, tuple(map(int, sys.argv[5].split(','))) if len(sys.argv) > 5 else (3, 6), ((160, 160), (176, 160), (192, 152), (210, 160))

if ZOOM:
    SIZES = tuple((h // 2 + 8, w // 2 + 8) for h, w in SIZES)


def tint(r, c):
    if C[c] == 'white':
        return np.full(3, r.uniform(215, 255)) + r.uniform(-8, 8, 3)
    if C[c] == 'grey':
        return np.full(3, r.uniform(80, 180)) + r.uniform(-8, 8, 3)
    return np.array(colorsys.hsv_to_rgb((HUE[C[c]] + r.uniform(-.025, .025)) % 1, r.uniform(.45, 1), r.uniform(.6, 1))) * 255


def kinds(c, s, w, h):
    z = (w * h) ** .5
    return {AT[C[c]], AT[S[s]], AT[Z[int(z >= 5) + int(z >= 11) + int(z >= 20)]], AT['tall' if h > 1.5 * w else 'wide' if w > 1.5 * h else 'even']}


def scene(arg):
    seed, group, unseen = arg
    r = np.random.default_rng(seed)
    H, W = SIZES[group % len(SIZES)]
    img, _ = background(r, H, W)
    things, used = [], np.zeros((H, W), bool)
    for i in range(int(r.integers(1, 10))):
        for _ in range(60):
            if things and r.random() < .25:
                c, s, x, y, w, h, m, rgb = things[int(r.integers(len(things)))]
            else:
                h, w = (int(round(np.exp(r.uniform(np.log(2), np.log(40))))) for _ in 'hw')
                c, s = int(r.integers(10)), int(r.integers(6)) if min(h, w) >= 5 else 0
                m, rgb = mask(r, S[s], h, w), tint(r, c)
            if (unseen and i == 0) != ((c, s) in HELD) or unseen and i == 0 and min(h, w) < 5:
                if not (unseen and i):
                    continue
            y, x = int(r.integers(0, H - h + 1)), int(r.integers(0, W - w + 1))
            if CUT and not (unseen and i == 0) and r.random() < .15:
                side = int(r.integers(4))
                keep = max(2, int((h if side < 2 else w) * r.uniform(.3, .9)))
                part = [m[-keep:], m[:keep], m[:, -keep:], m[:, :keep]][side]
                if part.any(0).sum() >= 2 and part.any(1).sum() >= 2:
                    m, (h, w) = part, part.shape
                    y, x = min(y, H - h), min(x, W - w)
                    y, x = (0, x) if side == 0 else (H - h, x) if side == 1 else (y, 0) if side == 2 else (y, W - w)
            gap = 1
            if (TOUCH or NEAR) and things and r.random() < (.33 if TOUCH else .2):
                _, _, a, b, aw, ah, _, _ = things[int(r.integers(len(things)))]
                gap = 0
                if r.random() < .5:
                    x, y = a - w if r.random() < .5 else a + aw, int(r.integers(b - h + 1, b + ah))
                else:
                    x, y = int(r.integers(a - w + 1, a + aw)), b - h if r.random() < .5 else b + ah
                if x < 0 or y < 0 or x + w > W or y + h > H:
                    continue
            if used[max(y - gap, 0):y + h + gap, max(x - gap, 0):x + w + gap].any() or abs(img[max(y - 2, 0):y + h + 2, max(x - 2, 0):x + w + 2] - rgb).max(-1).min() < 40:
                continue
            img[y:y + h, x:x + w][m] = rgb
            used[y:y + h, x:x + w] = True
            things.append((c, s, x, y, w, h, m, rgb))
            break
        else:
            if unseen and i == 0:
                return scene((seed + 10 ** 12, group, unseen))
    have = [kinds(c, s, w, h) for c, s, _, _, w, h, _, _ in things]
    want = set()
    if have and (unseen or r.random() > (.3 if TOUCH else .15)):                      # describe something that is there
        k = 0 if unseen else int(r.integers(len(have)))
        want = {p for p in have[k] if r.random() < .55} or {sorted(have[k])[int(r.integers(4))]}
        if unseen:
            want |= {AT[C[things[0][0]]], AT[S[things[0][1]]]}
    else:                                                          # or something that is not, often one part away
        for _ in range(50):
            near = set(have[int(r.integers(len(have)))]) if have and r.random() < .6 else set()
            for g in (C, S, Z, G) if not near else [(C, S, Z, G)[int(r.integers(4))]]:
                near = {p for p in near if PARTS[p] not in g} | {AT[g[int(r.integers(len(g)))]]}
            near = {p for p in near if r.random() < .75}
            if near and not any(near <= z for z in have) and not any((c, s) in HELD for c in range(10) for s in range(6) if {AT[C[c]], AT[S[s]]} <= near):
                want = near
                break
        else:
            want = {AT[C[0]]}
    img = np.clip(img + r.normal(0, r.uniform(0, 6), img.shape), 0, 255).astype(np.uint8)
    cy, cx = np.meshgrid((np.arange(N) + .5) * H / N, (np.arange(N) + .5) * W / N, indexing='ij')
    ok, box = np.zeros((N, N), bool), np.zeros((N, N, 4), np.float32)
    for t, z in zip(things, have):
        if want <= z:
            _, _, x, y, w, h, _, _ = t
            on = (cx >= x - W / N / 2) & (cx <= x + w + W / N / 2) & (cy >= y - H / N / 2) & (cy <= y + h + H / N / 2)
            ok |= on
            box[on] = np.stack([x + w / 2 - cx, y + h / 2 - cy, np.full_like(cx, w), np.full_like(cx, h)], -1)[on]
    bag = np.zeros(len(PARTS), np.float32)
    bag[list(want)] = 1
    return img, bag, ok.reshape(-1), box.reshape(-1, 4), min([(w * h) ** .5 for (_, _, _, _, w, h, _, _), z in zip(things, have) if want <= z] or [0.])


def frames(start, buttons, game, n):
    """Development frames under random play, with the truth from the game's own colours, used only for grading."""
    import random
    out = []
    for k in range(4):
        e, r = start(game, 26000 + k), random.Random(k)
        while len(out) < (k + 1) * n // 4:
            b = r.choice(buttons)
            for _ in range(12):
                e.act(b)
            a = e.getScreenRGB().copy()
            if game == 'pong':
                a = a[34:194]
                y, x = np.nonzero(a[:, :, 0] == 236)
                bar = np.flatnonzero(a[:, 141, 0] == 92)
                if len(y) == 8 and len(bar) >= 8:
                    out.append((a, dict(ball=(x.mean() + .5, y.mean() + .5), pad=(142., bar.mean() + .5))))
            else:
                yel = (a[:, :, 0] > 240) & (a[:, :, 1] > 240) & (a[:, :, 2] < 120)
                yel[yel.sum(1) > 20] = False
                spots = []
                for lo, hi in ((36, 60), (96, 124)):
                    y, x = np.nonzero(yel[:, lo:hi])
                    if len(y) >= 12 and np.ptp(y) <= 10:
                        spots.append((x.mean() + lo + .5, y.mean() + .5))
                if len(spots) == 2:
                    out.append((a, dict(hen=spots)))
    return out


def ahead(pool, jobs, n=1200):
    """Scenes in order, never more than n waiting. pool.imap alone runs far ahead of training and fills the memory."""
    from collections import deque
    from itertools import islice
    jobs, wait = iter(jobs), deque()
    while True:
        while len(wait) < n // 20 and (part := list(islice(jobs, 20))):
            wait.append(pool.map_async(scene, part))
        if not wait:
            return
        yield from wait.popleft().get()


def main():
    clock = time.time()
    name, steps, seed, B = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 40
    out = Path(f'results/exp275/{name}.json')
    out.parent.mkdir(parents=True, exist_ok=True)
    assert not out.exists(), 'give every run a new name'
    from pal_work import KEPT
    keep = KEPT / 'exp275'
    keep.mkdir(exist_ok=True)
    half = keep / f'{name}.half'
    begin = int((keep / f'{name}.step').read_text()) if half.exists() else 0
    pool = Pool(4)
    train = ahead(pool, ((seed * 10 ** 7 + i, i // B, False) for i in range(begin * B, (steps + (16 if LEVEL and not begin else 0)) * B)))
    tests = {t: ahead(pool, [(k * 10 ** 9 + i, i // 40, u) for i in range(800)]) for t, k, u in (('practised', 9, False), ('unseen', 8, True))}
    from exp252_query import start
    import exp185_vision as X, torch, torch.nn as nn, torch.nn.functional as F
    X.C._g.cancel()
    D, v, got = 'cuda', X.VLM(), {}
    for l in LAYERS:
        v.vision.encoder.layers[l - 1].register_forward_hook(lambda m, i, o, l=l: got.__setitem__(l, (o[0] if isinstance(o, tuple) else o).float()))

    @torch.no_grad()
    def see(imgs):
        x = F.interpolate(torch.tensor(np.stack(imgs), device=D).permute(0, 3, 1, 2).float() / 127.5 - 1, size=(512, 512), mode='nearest')
        v.vision(pixel_values=x.to(v.dtype))
        return torch.cat([got[l] for l in LAYERS], -1)

    def batch(it, n):
        img, bag, ok, box, z = zip(*[next(it) for _ in range(n)])
        return see(img), *(torch.tensor(np.stack(a), device=D) for a in (bag, ok, box)), z
    first = batch(train, B)
    level = None
    if LEVEL and not begin:
        level = torch.stack([batch(train, B)[0].mean(0) for _ in range(15)]).mean(0)
    torch.manual_seed(seed)
    d = first[0].shape[-1]

    class Finder(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer('mean', first[0].mean((0, 1)) if not LEVEL else level if level is not None else torch.zeros(N * N, d, device=D)); self.register_buffer('sd', first[0].std((0, 1)) + 1e-4)
            self.part = nn.Parameter(torch.randn(len(PARTS), d) * .01)
            self.none = nn.Parameter(torch.zeros(len(PARTS))); self.base = nn.Parameter(torch.zeros(1))
            self.place = nn.Sequential(nn.Linear(d, 256), nn.GELU(), nn.Linear(256, 8 if EDGES else 4))

        def forward(self, f, bag, own=None):
            f = (f - (self.mean if own is None or not LEVEL else self.mean[own])) / self.sd
            z = torch.einsum('bnd,bd->bn', f, bag @ self.part)
            p = self.place(f)
            if EDGES:                                              # x, y, width, height as before, then the four edges and their log spreads
                l, t, r, b = p[..., :4].unbind(-1)
                p = torch.cat([torch.stack([(l + r) / 2, (t + b) / 2, r - l, b - t], -1), p[..., :4], p[..., 4:].clamp(-3, 4)], -1)
            return torch.cat([z, (bag @ self.none + self.base)[:, None]], 1), p
    m = Finder().to(D)
    opt = torch.optim.Adam(m.parameters(), lr=.002)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1, 2.5 * (1 - i / steps) + .03))
    if begin:
        ck = torch.load(half, map_location=D, weights_only=True)
        m.load_state_dict(ck['state']); opt.load_state_dict(ck['opt']); sched.load_state_dict(ck['sched'])
    for i in range(begin, steps):
        if time.time() - clock > 400:
            torch.save(dict(state=m.state_dict(), opt=opt.state_dict(), sched=sched.state_dict()), half)
            (keep / f'{name}.step').write_text(str(i))
            print('stopped before step', i); print('RESUME')
            pool.terminate()
            return
        f, bag, ok, box, _ = first if i == begin else batch(train, B)
        z, p = m(f, bag)
        good = torch.cat([ok, ~ok.any(1, keepdim=True)], 1)
        a = -z.log_softmax(-1).masked_fill(~good, -1e9).logsumexp(-1).mean()
        if MAP:                                                    # patches that only graze a thing count for neither side
            q, half = z[:, :-1] - z[:, -1:], torch.tensor([5., 5.], device=D) / 2
            yes = ok & (box[..., :2].abs() <= torch.maximum(box[..., 2:] / 2, half)).all(-1)
            e = F.binary_cross_entropy_with_logits(q, yes.float(), reduction='none')
            sure = torch.where(yes, q, -q).sigmoid()
            a = ((1 - sure) ** 2 * e)[yes | ~ok].sum() / yes.sum().clamp_min(1)
        if EDGES and ok.any():
            x, y, w, h = box[ok].unbind(-1)
            e = p[ok][:, 4:8] - torch.stack([x - w / 2, y - h / 2, x + w / 2, y + h / 2], -1)
            b = (e.abs() * (-p[ok][:, 8:]).exp() + p[ok][:, 8:]).mean()
        else:
            b = F.smooth_l1_loss(p[ok], box[ok], beta=1.) if ok.any() else 0 * a
        opt.zero_grad(); (a + .3 * b).backward(); opt.step(); sched.step()
        if i % 100 == 0 or i == steps - 1:
            print(i, 'pick', round(a.item(), 3), 'place', round(b.item(), 3), 'seconds', round(time.time() - clock), flush=True)
    (keep / 'README.md').write_text('General finder read off frozen SmolVLM encoder layers 3 and 6. scripts/exp275_find.py <name> <steps> <seed>. See notes/log-visual-language.md.\n')
    torch.save(dict(state=m.state_dict(), parts=PARTS, layers=LAYERS, zoom=ZOOM, edges=EDGES), keep / f'{name}.pt')

    def grid(H, W):
        cy, cx = torch.meshgrid((torch.arange(N, device=D) + .5) * H / N, (torch.arange(N, device=D) + .5) * W / N, indexing='ij')
        return torch.stack([cx, cy], -1).reshape(-1, 2)
    res = {}
    with torch.no_grad():
        for t, it in tests.items():
            rows = []
            for _ in range(20):
                f, bag, ok, box, size = batch(it, 40)
                z, p = m(f, bag)
                k = z.argmax(1)
                for j in range(40):
                    there, said = bool(ok[j].any()), int(k[j]) < N * N
                    on = there and said and bool(ok[j, k[j]])
                    rows.append((there, said, on, *((p[j, k[j], :2] - box[j, k[j], :2]).abs().tolist() if on else (99., 99.)), float(size[j])))
            res[t] = rows
        for game, buttons, asks in (('pong', (3, 0, 4), dict(ball=['white tiny', 'white'], pad=['green tall', 'green'])), ('freeway', (2, 0, 5), dict(hen=['yellow small', 'yellow small even']))):
            fr = frames(start, buttons, game, 120)
            H, W = fr[0][0].shape[:2]
            for i in range(0, len(fr), 20):                        # a few frames at a time: the features of all of them do not fit in memory
                some, fs, gs, owns = fr[i:i + 20], [], [], []
                for t, l, h, w, low, right in (quarters(H, W) if ZOOM else [(0, 0, H, W, None, None)]):
                    at = grid(h, w) + torch.tensor([l, t], device=D)
                    own = torch.ones(len(at), dtype=torch.bool, device=D) if low is None else ((at[:, 0] >= W / 2) == bool(right)) & ((at[:, 1] >= H / 2) == bool(low))
                    fs.append(see([a[t:t + h, l:l + w] for a, _ in some])[:, own])
                    gs.append(at[own]); owns.append(own.nonzero()[:, 0])
                f, g, owns = torch.cat(fs, 1), torch.cat(gs), torch.cat(owns)
                for thing, says in asks.items():
                    for say in says:
                        bag = torch.zeros(len(some), len(PARTS), device=D)
                        bag[:, [AT[w] for w in say.split()]] = 1
                        z, p = m(f, bag, owns)
                        k = z.argmax(1)
                        rows = res.setdefault(f'{game} {thing}: {say}', [])
                        for j, (_, truth) in enumerate(some):
                            if int(k[j]) == len(g):
                                rows.append(('none', 99., 99.)); continue
                            x, y = (g[k[j]] + p[j, k[j], :2]).tolist()
                            aim = min(truth[thing] if isinstance(truth[thing], list) else [truth[thing]], key=lambda q: abs(q[0] - x) + abs(q[1] - y))
                            rows.append(('some', x - aim[0], y - aim[1]))
    out.write_text(json.dumps(dict(args=sys.argv[1:], rows=res)))
    pc = lambda q: f'{100 * np.mean(q) if len(q) else float("nan"):5.1f}'
    for t in ('practised', 'unseen'):
        there = [r for r in res[t] if r[0]]
        print(t, 'on the thing', pc([r[2] for r in there]), ' within 1 / 2 pixels both ways', pc([max(r[3:5]) <= 1 for r in there]), pc([max(r[3:5]) <= 2 for r in there]), ' says none when absent', pc([not r[1] for r in res[t] if not r[0]]), 'of', sum(not r[0] for r in res[t]))
        for a, lo, hi in (('tiny', 0, 5), ('small', 5, 11), ('medium', 11, 20), ('large', 20, 99)):
            q = [r for r in there if lo <= r[5] < hi]
            print('   ', a.ljust(7), len(q), 'on it', pc([r[2] for r in q]), 'within 1 / 2', pc([max(r[3:5]) <= 1 for r in q]), pc([max(r[3:5]) <= 2 for r in q]))
    for t, rows in res.items():
        if ':' in t:
            e = [max(abs(r[1]), abs(r[2])) for r in rows]
            print(t.ljust(36), len(rows), 'within 1 / 2 / 5 pixels', pc([q <= 1 for q in e]), pc([q <= 2 for q in e]), pc([q <= 5 for q in e]), ' none', pc([r[0] == 'none' for r in rows]))
    print('peak', resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, torch.cuda.max_memory_allocated(), round(time.time() - clock, 1))
    print('DONE')


if __name__ == '__main__':
    main()
