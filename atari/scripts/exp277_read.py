"""exp277: the frozen model itself reads the picture. A description (a plain sum of named parts) goes into prefix slots, and the model writes the place.
Args, in exp275's order because its scenes are used: name steps seed batch 3,6 zoom cut near [arm=both|enc|lm] [stage=see | stage=read from=<name>]
With `zoom` the picture is one closer view (a quarter of a screen); without it, the whole screen, and each direction gets a third digit. The answer is four of the model's own digits, x then y, each 00 to 99 across the view; or `none`.
stage (exp219, 221: what worked before): see = train only the encoder's slots, with a throwaway head on the 64 image tokens that says which token holds the thing's middle and where inside it;
read = keep those slots fixed and train only the language model's slots to write the place. Without a stage both are trained at once, which learned nothing (`both`).
With a stage the digits run to 79: the first is the column or row of the image token (0 to 7), the second is the place inside it.
stage=tune from=<a finished read run>: go on from it, encoder and language model slots together, at a third of the rates. stage=more: the same steps and rates, language model slots only (the comparison).
stage=try from=<a finished read run>: no training. Pong and Freeway frames under random play, each as four closer views; every view is asked. The games' own colours grade the answers only.
arm: where the description goes. enc = slots in the image encoder, lm = slots in the language model, both.
All weights are frozen. Trained: slots that are the same for every question, and 23 parts. Scenes are made up; descriptions fit one thing or none. Greedy answers, nothing given."""
import json, resource, sys, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import exp275_find as S
ARM = next((a[4:] for a in sys.argv if a.startswith('arm=')), 'both')
BAND, K, T, TK = range(2, 7), 10, 12, 4            # encoder layers with slots, slots there; shared slots and description slots in the language model
ROOT = Path('results/exp277')
STAGE = next((a[6:] for a in sys.argv if a.startswith('stage=')), '')
FROM = next((a[5:] for a in sys.argv if a.startswith('from=')), '')
WHOLE = 'zoom' not in sys.argv                                     # the whole screen in one look (23 December 2026): then a third digit, quarters of a step, since a step is 2 pixels
FULL, A = 80 if STAGE else 100, 3 if WHOLE else 2                  # steps across the picture, digits for each direction


def spell(q):
    n = np.clip((q * FULL * 4).astype(int), 0, FULL * 4 - 1)
    return [n // 40, n // 4 % 10, n % 4][:A]


def value(d):
    return (d[0] * 10 + d[1] + ((d[2] + .5) / 4 if A == 3 else .5)) / FULL


def one(arg):
    """A scene whose description fits exactly one thing, or nothing -> picture, parts, x, y in 0..1 (or -1), width, height, size in pixels."""
    seed, group, unseen = arg
    for t in range(200):
        img, bag, ok, box, _ = S.scene((seed + t * 10 ** 13, group, unseen))
        H, W = img.shape[:2]
        if not ok.any():
            if unseen:
                continue
            return img, bag, -1., -1., 0., 0.
        cy, cx = np.meshgrid((np.arange(S.N) + .5) * H / S.N, (np.arange(S.N) + .5) * W / S.N, indexing='ij')
        b = box[ok]
        at = np.stack([cx.reshape(-1)[ok] + b[:, 0], cy.reshape(-1)[ok] + b[:, 1]], 1)
        if np.ptp(at, 0).max() < .6 and np.ptp(b[:, 2:], 0).max() < .6:
            return img, bag, at[0, 0] / W, at[0, 1] / H, b[0, 2], b[0, 3]
    raise RuntimeError('no such scene')


def ahead(pool, jobs, n=600):
    from collections import deque
    from itertools import islice
    jobs, wait = iter(jobs), deque()
    while True:
        while len(wait) < n // 20 and (part := list(islice(jobs, 20))):
            wait.append(pool.map_async(one, part))
        if not wait:
            return
        yield from wait.popleft().get()


def main():
    clock = time.time()
    name, steps, seed, B = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    ROOT.mkdir(parents=True, exist_ok=True)
    out = ROOT / f'{name}.json'
    assert not out.exists(), 'give every run a new name'
    from pal_work import KEPT
    keep = KEPT / 'exp277'
    keep.mkdir(exist_ok=True)
    (keep / 'README.md').write_text('Prefix slots with which frozen SmolVLM reads a place from a picture. scripts/exp277_read.py. See notes/log-visual-language.md.\n')
    ck = keep / f'{name}.pt'
    if STAGE == 'try':
        steps = 0
    pool = Pool(4)
    import torch, torch.nn as nn, torch.nn.functional as F
    import exp215_siglip as L
    D = 'cuda'
    done = torch.load(ck, map_location=D, weights_only=True) if ck.exists() else None
    begin = done['step'] if done else 0
    train = ahead(pool, ((seed * 10 ** 7 + i, i // B, False) for i in range(begin * B, steps * B)))
    v = L.X.VLM()
    v.model.to(torch.bfloat16)
    v.dtype = torch.bfloat16
    vi, vs, ti, ts, mu, sd = L.calibrate(v)
    digit = [v.enc(str(d)) for d in range(10)]
    assert all(len(d) == 1 for d in digit)
    digit, NONE = [d[0] for d in digit], v.enc(' none')[0]
    say = [*digit, NONE]
    head = v.dec.head.weight[say].float()
    ask = [v.bos] + v.block + v.enc('Place:')
    spot = [i for i, t in enumerate(ask) if t == v.IMG]
    assert len(spot) == 64
    enc, lm = ARM in ('both', 'enc'), ARM in ('both', 'lm')
    ti = torch.cat([ti, ti[:, :, :TK]], 2)

    class Slots(nn.Module):
        def __init__(self):
            super().__init__()
            P = len(S.PARTS)
            self.vis = nn.Parameter(torch.randn(len(BAND), 2, K, 768, device=D) * .01)
            self.visp = nn.Parameter(torch.randn(P, len(BAND), 2, K, 768, device=D) * .01)
            self.lm = nn.Parameter(torch.randn(2, 30, T + TK, 192, device=D) * .01)
            self.lmp = nn.Parameter(torch.randn(P, 2, 30, TK, 192, device=D) * .01)
            if STAGE == 'see':
                self.point = nn.Linear(576, 3).to(D)              # thrown away after this stage
                self.gone = nn.Parameter(torch.zeros(1, device=D))

        def look(self, img, bag):
            x = F.interpolate(torch.tensor(np.stack(img), device=D).permute(0, 3, 1, 2).float() / 127.5 - 1, size=(512, 512), mode='nearest').to(v.dtype)
            pre = {}
            if enc:
                w = self.vis[None] + torch.einsum('bp,pakld->bakld', bag, self.visp)
                pre = {l: tuple((vi[l, j] + vs[l, j] * w[:, a, j]) for j in (0, 1)) for a, l in enumerate(BAND)}
            return visual(x, pre)

        def aim(self, seen):
            f = (seen.float() - mu) / sd
            a = self.point(f)
            return torch.cat([a[..., 0], self.gone.expand(len(f), 1)], 1), a[..., 1:]

        def slots(self, bag):
            w = self.lm[None].expand(len(bag), -1, -1, -1, -1)
            if lm:
                d = torch.einsum('bp,pjlkd->bjlkd', bag, self.lmp)
                w = torch.cat([w[:, :, :, :T], w[:, :, :, T:] + d], 3)
            return ti + ts * w

        def forward(self, seen, bag, told):
            """told [B, n] digits already written -> scores of the 11 possible next tokens at the last n + 1 places"""
            b, n = told.shape
            ids = torch.cat([torch.tensor(ask, device=D).expand(b, -1), torch.tensor(say, device=D)[told]], 1)
            e = v.dec.emb(ids).clone()
            e[:, spot] = seen.to(e.dtype)
            pos = torch.arange(ids.shape[1], device=D).expand(b, -1)
            h, _ = v.dec.run(e, pos, self.slots(bag), torch.ones_like(ids, dtype=torch.bool))
            return F.linear(h[:, -(n + 1):].float(), head)

    def visual(px, pre):
        """L.visual, but every picture may have its own slots."""
        net, b = v.vision, len(px)
        h = net.embeddings(pixel_values=px, patch_attention_mask=torch.ones(b, 32, 32, dtype=torch.bool, device=D))
        for i, layer in enumerate(net.encoder.layers):
            if i not in pre:
                h = layer(h, attention_mask=None)
                continue
            a, z = layer.self_attn, layer.layer_norm1(h)
            q, k, u = a.q_proj(z), torch.cat([pre[i][0].to(z.dtype), a.k_proj(z)], 1), torch.cat([pre[i][1].to(z.dtype), a.v_proj(z)], 1)
            q, k, u = (t.reshape(b, -1, 12, 64).transpose(1, 2) for t in (q, k, u))
            h = h + a.out_proj(F.scaled_dot_product_attention(q, k, u).transpose(1, 2).reshape(b, -1, 768))
            h = h + layer.mlp(layer.layer_norm2(h))
        return v.conn(net.post_layernorm(h))

    def batch(it, n):
        img, bag, x, y, w, h = zip(*[next(it) for _ in range(n)])
        x, y = np.array(x), np.array(y)
        goal = np.stack(spell(x) + spell(y), 1)
        goal[x < 0] = 10
        return img, torch.tensor(np.stack(bag), device=D), torch.tensor(goal, device=D), dict(x=x, y=y, w=np.array(w), h=np.array(h), H=np.array([i.shape[0] for i in img]), W=np.array([i.shape[1] for i in img]))
    torch.manual_seed(seed)
    m = Slots()
    groups = [dict(params=[m.vis, m.visp], lr=.03), dict(params=[m.lm, m.lmp], lr=.012)]
    if STAGE == 'see':
        groups = [groups[0], dict(params=[*m.point.parameters(), m.gone], lr=.004)]
    if STAGE == 'read':
        old = torch.load(keep / f'{FROM}.pt', map_location=D, weights_only=True)['state']
        m.vis.data, m.visp.data = old['vis'], old['visp']
        m.vis.requires_grad_(False); m.visp.requires_grad_(False)
        groups = [groups[1]]
    if STAGE in ('tune', 'more'):
        m.load_state_dict(torch.load(keep / f'{FROM}.pt', map_location=D, weights_only=True)['state'])
        m.lmp.requires_grad_(False)                               # unused with arm=enc
        groups = [dict(params=[m.lm], lr=.004)] + ([dict(params=[m.vis, m.visp], lr=.01)] if STAGE == 'tune' else [])
        if STAGE == 'more':
            m.vis.requires_grad_(False); m.visp.requires_grad_(False)
    opt = torch.optim.Adam(groups)
    rate = lambda i: min(1, (i + 1) / 30) * min(1, 2.5 * (1 - i / max(steps, 1)) + .03)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, rate)
    trace = []
    if done:
        m.load_state_dict(done['state']); opt.load_state_dict(done['opt']); sched.load_state_dict(done['sched']); trace = done['trace']

    @torch.no_grad()
    def write(img, bag):
        seen, told = m.look(img, bag), torch.zeros(len(img), 0, dtype=torch.long, device=D)
        for _ in range(2 * A):
            z = m(seen, bag, told)[:, -1]
            told = torch.cat([told, (z.argmax(-1) if told.shape[1] == 0 else z[:, :10].argmax(-1))[:, None]], 1)
        return told.tolist()
    if STAGE == 'try':
        from exp254_play import start
        old = torch.load(keep / f'{FROM}.pt', map_location=D, weights_only=True)
        assert old['parts'] == S.PARTS
        m.load_state_dict(old['state'])
        res = {}
        for game, buttons, asks in (('pong', (3, 0, 4), dict(ball=['white tiny', 'white'], pad=['green tall', 'green'])), ('freeway', (2, 0, 5), dict(hen=['yellow small', 'yellow']))):
            views = []
            for a, truth in S.frames(start, buttons, game, 120):
                for t, l, h, w, *_ in ([(0, 0, *a.shape[:2])] if WHOLE else S.quarters(*a.shape[:2])):
                    views.append((a[t:t + h, l:l + w], truth, t, l, h, w))
            for thing, says in asks.items():
                for words in says:
                    rows = res.setdefault(f'{game} {thing}: {words}', [])
                    for i in range(0, len(views), 24):
                        some = views[i:i + 24]
                        bag = torch.zeros(len(some), len(S.PARTS), device=D)
                        bag[:, [S.AT[q] for q in words.split()]] = 1
                        for (_, truth, t, l, h, w), d in zip(some, write([q[0] for q in some], bag)):
                            spots = truth[thing] if isinstance(truth[thing], list) else [truth[thing]]
                            spots = [(x - l, y - t) for x, y in spots]
                            half = 8 if thing == 'pad' else 4
                            whole = [q for q in spots if 2 <= q[0] <= w - 2 and half <= q[1] <= h - half]
                            part = [q for q in spots if -4 < q[0] < w + 4 and -half - 1 < q[1] < h + half + 1]
                            x, y = value(d[:A]) * w, value(d[A:]) * h
                            if whole:
                                q = min(whole, key=lambda q: abs(q[0] - x) + abs(q[1] - y))
                                rows.append(('there', d[0] < 10, x - q[0], y - q[1]))
                            elif not part:
                                rows.append(('absent', d[0] < 10, 0., 0.))
        out.write_text(json.dumps(dict(args=sys.argv[1:], rows=res)))
        for k, rows in res.items():
            there, gone = [q for q in rows if q[0] == 'there'], [q for q in rows if q[0] == 'absent']
            e = [max(abs(q[2]), abs(q[3])) if q[1] else 99 for q in there]
            close = [q for q, d in zip(there, e) if d <= 8]
            print(k.ljust(30), len(there), 'within 1 / 2 / 5 pixels', *[f'{100 * np.mean([d <= g for d in e]):5.1f}' for g in (1, 2, 5)], ' says none when there', f'{100 * np.mean([not q[1] for q in there]):5.1f}', ' says none when absent', f'{100 * np.mean([not q[1] for q in gone]) if gone else float("nan"):5.1f} of {len(gone)}',
                  ' mean error x, y', *([np.mean([q[c] for q in close]).round(2) for c in (2, 3)] if close else ['-']))
        print('peak', resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, torch.cuda.max_memory_allocated(), round(time.time() - clock, 1))
        print('DONE')
        return

    def save(i):
        torch.save(dict(state=m.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), step=i, trace=trace, parts=S.PARTS, arm=ARM), ck.with_suffix('.tmp'))
        ck.with_suffix('.tmp').replace(ck)
    for i in range(begin, steps):
        img, bag, goal, at = batch(train, B)
        inside = torch.tensor(np.stack([at['x'] * 8 % 1, at['y'] * 8 % 1], 1), device=D, dtype=torch.float32)
        there = goal[:, 0] < 10
        opt.zero_grad(set_to_none=True)
        got = 0
        for part in torch.arange(B).split(8):
            seen = m.look([img[j] for j in part], bag[part])
            if STAGE == 'see':
                z, off = m.aim(seen)
                k = torch.where(there[part], goal[part, A] * 8 + goal[part, 0], 64)
                e = (off[torch.arange(len(part)), k.clamp(max=63)] - inside[part]).abs().mean(-1) * there[part]
                (F.cross_entropy(z, k, reduction='sum') / B + 2 * e.sum() / B).backward()
                hit = z.argmax(-1) == k
                n, some = 2 * A, there[part].sum().item()
                got = got + torch.tensor([F.cross_entropy(z, k).item() * len(part), e.sum().item()] + [0] * (n - 2) + [(hit & there[part]).sum().item(), (hit & ~there[part]).sum().item()] + [0] * (n - 2) + [len(part), some] + [1] * (n - 2), device=D)
                continue
            z = m(seen, bag[part], goal[part, :-1])
            ce = F.cross_entropy(z.flatten(0, 1), goal[part].flatten(), reduction='none').view(-1, 2 * A)
            on = torch.cat([torch.ones_like(there[part, None]), there[part, None].expand(-1, 2 * A - 1)], 1)
            loss = (ce * on).sum() / B / (2.5 if A == 2 else 3.5)
            loss.backward()
            got = got + torch.cat([ce.detach() * on, (z.argmax(-1) == goal[part]).float() * on, on.float()], 1).sum(0)
        nn.utils.clip_grad_norm_([p for p in m.parameters() if p.grad is not None], 1., error_if_nonfinite=True)
        opt.step(); sched.step()
        got = got.tolist()
        trace.append([a / max(b, 1) for a, b in zip(got[:4 * A], got[4 * A:] * 2)])
        if (i + 1) % 50 == 0 or i == begin:
            t = np.mean(trace[-50:], 0)
            print(i + 1, 'loss', np.round(t[:2 * A], 2).tolist(), 'right token, right none' if STAGE == 'see' else 'right, digit by digit, x then y', np.round(100 * t[2 * A:]).astype(int).tolist(), 'seconds', round(time.time() - clock), 'GPU', round(torch.cuda.max_memory_allocated() / 1e9, 1), flush=True)
        if time.time() - clock > 420:
            save(i + 1)
            print('stopped after step', i + 1); print('RESUME'); pool.terminate()
            return
    save(steps)
    res = {}
    with torch.no_grad():
        for t, k, u in (('practised', 9, False), ('unseen', 8, True)):
            it, rows = ahead(pool, [(k * 10 ** 9 + i, i // 40, u) for i in range(400)]), []
            for _ in range(10):
                img, bag, goal, at = batch(it, 40)
                seen, told = m.look(img, bag), torch.zeros(40, 0, dtype=torch.long, device=D)
                if STAGE == 'see':
                    z, off = m.aim(seen)
                    k = z.argmax(-1)
                    off = off[torch.arange(40), k.clamp(max=63)]
                    for j in range(40):
                        x, y = (float(k[j] % 8) + float(off[j, 0])) / 8 * at['W'][j], (float(k[j] // 8) + float(off[j, 1])) / 8 * at['H'][j]
                        rows.append((bool(at['x'][j] >= 0), int(k[j]) < 64, abs(x - at['x'][j] * at['W'][j]), abs(y - at['y'][j] * at['H'][j]), at['w'][j], at['h'][j]))
                    continue
                for _ in range(2 * A):
                    z = m(seen, bag, told)[:, -1]
                    told = torch.cat([told, (z.argmax(-1) if told.shape[1] == 0 else z[:, :10].argmax(-1))[:, None]], 1)
                for j, w in enumerate(told.tolist()):
                    said = w[0] < 10
                    x, y = value(w[:A]) * at['W'][j], value(w[A:]) * at['H'][j]
                    rows.append((bool(at['x'][j] >= 0), said, abs(x - at['x'][j] * at['W'][j]), abs(y - at['y'][j] * at['H'][j]), at['w'][j], at['h'][j]))
            res[t] = [[float(q) for q in r] for r in rows]
    out.write_text(json.dumps(dict(args=sys.argv[1:], rows=res, trace=trace)))
    pc = lambda q: f'{100 * np.mean(q) if len(q) else float("nan"):5.1f}'
    for t, rows in res.items():
        there = [r for r in rows if r[0]]
        miss = lambda r: max(r[2:4]) if r[1] else 99
        on = lambda r: r[1] and r[2] <= r[4] / 2 + 1 and r[3] <= r[5] / 2 + 1
        print(t, len(there), 'on the thing', pc([on(r) for r in there]), ' within 1 / 2 / 5 pixels', *[pc([miss(r) <= q for r in there]) for q in (1, 2, 5)], ' says none when absent', pc([not r[1] for r in rows if not r[0]]), 'when there', pc([not r[1] for r in there]))
        for a, lo, hi in (('tiny', 0, 5), ('small', 5, 11), ('medium', 11, 20), ('large', 20, 99)):
            q = [r for r in there if lo <= (r[4] * r[5]) ** .5 < hi]
            print('   ', a.ljust(7), len(q), 'on it', pc([on(r) for r in q]), 'within 1 / 2', pc([miss(r) <= 1 for r in q]), pc([miss(r) <= 2 for r in q]))
    print('peak', resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, torch.cuda.max_memory_allocated(), round(time.time() - clock, 1))
    print('DONE')


if __name__ == '__main__':
    main()
