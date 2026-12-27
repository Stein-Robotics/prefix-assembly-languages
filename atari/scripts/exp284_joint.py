"""exp284: joint practice goes on from joint1 (exp282), so that both games' recorded decisions come back. A copy of exp282_joint.py; what differs:
- starts from joint1's trained parts with a fresh optimiser at step 0;
- loss weights and room for pages as for checkpoint j (exp264_run.py main, flags table say heavy busy one even far mix). joint1 had lower weights and 1,850 tokens a row, not 2,400;
- a share of program pages can be clean: no notes, no clutter, from line 1 (`page_run(busy=False)`);
- progress every 1,000 steps: whole recorded decisions over 24 sets of names, 10 decisions each, everything loaded. For watching only.
Args: name steps seed clean-share [batch of scenes] [start=<folder/name>]      runs: same (0), clean (.3). start: exp282/joint1 unless given (exp301)"""
import json, math, random, resource, sys, time
from multiprocessing import Pool
from pathlib import Path
MINE = sys.argv[1:]
sys.argv = ['x', 'none', '0', '9', '24', '3,6', 'cut', 'near', 'stage=read']
import exp277_read as E
sys.argv = ['x', 'live', '1', *'table say heavy busy one even far mix'.split()]
import exp264_run as R
import numpy as np, torch, torch.nn.functional as F
from exp271_model import Writer, cells_of, fix, ROOT
import exp215_siglip as L
D, A = 'cuda', E.A
from pal_work import KEPT
KEEP = KEPT
assert R.HEAVY and R.EVEN and R.MIX and R.BUSY and R.FAR and R.TABLE and R.ONE and not (R.PUSH or R.FLAT or R.TRACK or R.HOP)


def weight(kind):
    """how much a token counts: the expression in exp264_run.main"""
    return 10. if R.PUSH and kind == 'far value' else 1. if R.FLAT else 5. if R.MIX and kind == 'answer' else (2. if R.EVEN else 5.) if kind in ('book', 'answer', 'test') or R.BUSY and kind[:4] in ('jump', 'dril', 'targ') else 3. if R.FAR and kind in ('value', 'far value', 'next line') else 1.


def split(game):
    """the 300 decisions joint1 was scored on (never used to choose), and the 100 others (development)"""
    n = len(json.loads((R.OUT / f'cells-{game}.json').read_text())['cells'])
    o = np.random.default_rng(282).permutation(n)
    return o[:300], o[300:]


@torch.no_grad()
def errors(w, p, cells, some, batch=8):
    """Wrong tokens on the right pages: [decision, place in the writing, page position, kind, line it is on (-1: before the first), line before, wanted, given, sure by]. From exp282_why.py"""
    w.load(p)
    m, bad = w.m, []
    line, show = {m.lab[l]: i for i, l in enumerate(p['labels'])}, lambda t: m.v.tok.decode([t])
    for c in range(0, len(some), batch):
        pages, kinds = [], []
        for i in some[c:c + batch]:
            s, first, _ = w.propose(cells[i], {})
            s2, first2, kind, _ = m.page_run(random.Random(0), p, cells[i])
            assert s[first:] == s2[first2:]
            pages.append((s, first)); kinds.append(kind)
        g, want, _ = m.forward([p] * len(pages), [[(s, f, ['x'] * (len(s) - f), None)] for s, f in pages])
        at = 0
        for i, (s, f), kind in zip(some[c:c + batch], pages, kinds):
            here = before = -1
            z = g[at:at + len(kind)]
            top, y = z.max(-1), want[at:at + len(kind)]
            sure = (top.values - z.gather(1, y[:, None])[:, 0]).tolist()
            for q, (k, a, b) in enumerate(zip(kind, y.tolist(), top.indices.tolist())):
                if q == 0 or k in ('next line', 'jump taken', 'jump not taken'):
                    before, here = here, line.get(a, -2)
                if a != b:
                    bad.append([int(i), q, f + q, k, here, before, show(a), show(b), round(sure[q], 2)])
            at += len(kind)
    return bad


def whole(bad, n):
    return round(100 * (1 - len({b[0] for b in bad}) / n), 1)


def main():
    clock = time.time()
    START = next((a[6:] for a in MINE if a.startswith('start=')), 'exp282/joint1')     # exp301: the joined checkpoint to go on from, under work/kept
    args = [a for a in MINE if not a.startswith('start=')]
    name, steps, seed, CLEAN = args[0], int(args[1]), int(args[2]), float(args[3])
    B = int(args[4]) if len(args) > 4 else 24
    out, keep = Path('results/exp284') / f'{name}.json', KEEP / 'exp284'
    out.parent.mkdir(parents=True, exist_ok=True); keep.mkdir(exist_ok=True)
    assert not out.exists(), 'give every run a new name'
    (keep / 'README.md').write_text('One prefix that reads places from pictures and runs programs, on frozen SmolVLM, 3,000 steps on from exp282/joint1.pt. scripts/exp284_joint.py. See notes/log-visual-language.md, exp284.\n')
    path = keep / f'{name}.pt'
    done = torch.load(path, map_location='cpu', weights_only=True) if path.exists() else None
    begin = done['step'] if done else 0
    pool = Pool(3)                                                 # before anything touches the GPU
    train = E.ahead(pool, ((seed * 10 ** 7 + i, i // B, False) for i in range(begin * B, steps * B)), 200)
    w = Writer('j')
    m, v = w.m, w.m.v
    vi, vs, ti, ts, *_ = L.calibrate(v)
    old = torch.load(KEEP / f'{START}.pt', map_location=D, weights_only=True)
    assert old['step'] == 3000
    m.p.data.copy_(old['p']); m.head.data.copy_(old['head'])
    vis, visp, ti = torch.nn.Parameter(old['vis'].clone()), torch.nn.Parameter(old['visp'].clone()), torch.cat([ti, ti[:, :, :E.TK]], 2)
    lm = torch.nn.Parameter(old['lm'].clone())
    base = m.prefix                                                # the book and the lines, as exp264 builds them

    def together(programs, rng=random):
        pre, have = base(programs, rng)
        mine = (ti + ts * lm)[:, None].expand(-1, len(programs), -1, -1, -1).to(pre.dtype)
        return torch.cat([mine, pre], 3), torch.cat([torch.ones(len(programs), lm.shape[2], dtype=torch.bool, device=D), have], 1)
    m.prefix = w.shuffled = together
    say = [v.enc(str(d))[0] for d in range(10)] + [v.enc(' none')[0]]
    head, ask = v.dec.head.weight[say].float(), [v.bos] + v.block + v.enc('Place:')
    spot = [i for i, t in enumerate(ask) if t == v.IMG]

    def look(img, bag):
        x = F.interpolate(torch.tensor(np.stack(img), device=D).permute(0, 3, 1, 2).float() / 127.5 - 1, size=(512, 512), mode='nearest').to(v.dtype)
        z, net, b = vis[None] + torch.einsum('bp,pakld->bakld', bag, visp), v.vision, len(x)
        h = net.embeddings(pixel_values=x, patch_attention_mask=torch.ones(b, 32, 32, dtype=torch.bool, device=D))
        for i, layer in enumerate(net.encoder.layers):
            if i not in E.BAND:
                h = layer(h, attention_mask=None)
                continue
            n = i - E.BAND[0]
            a, y = layer.self_attn, layer.layer_norm1(h)
            k, u = (torch.cat([(vi[i, j] + vs[i, j] * z[:, n, j]).to(y.dtype), f(y)], 1) for j, f in enumerate((a.k_proj, a.v_proj)))
            q, k, u = (t.reshape(b, -1, 12, 64).transpose(1, 2) for t in (a.q_proj(y), k, u))
            h = h + a.out_proj(F.scaled_dot_product_attention(q, k, u).transpose(1, 2).reshape(b, -1, 768))
            h = h + layer.mlp(layer.layer_norm2(h))
        return v.conn(net.post_layernorm(h))

    def read(seen, told, program):
        """Scores of the 11 possible next tokens at the last n + 1 places, with everything loaded"""
        b, n = told.shape
        ids = torch.cat([torch.tensor(ask, device=D).expand(b, -1), torch.tensor(say, device=D)[told]], 1)
        e = v.dec.emb(ids).clone()
        e[:, spot] = seen.to(e.dtype)
        pre, have = together([program])
        assert bool(have.all())
        h, _ = v.dec.run(e, torch.arange(ids.shape[1], device=D).expand(b, -1), pre.transpose(0, 1).expand(b, -1, -1, -1, -1), torch.ones_like(ids, dtype=torch.bool))
        return F.linear(h[:, -(n + 1):].float(), head)

    def scenes(it, n):
        img, bag, x, y, tw, th = zip(*[next(it) for _ in range(n)])
        x, y = np.array(x), np.array(y)
        goal = np.stack(E.spell(x) + E.spell(y), 1)
        goal[x < 0] = 10
        return img, torch.tensor(np.stack(bag), device=D), torch.tensor(goal, device=D), x, y

    @torch.no_grad()
    def score(few):
        res, games = {}, {}
        for game in ('pong', 'freeway'):
            pick = json.loads((ROOT / f'naming-{game}.json').read_text())
            p = games[game] = fix(pick['program'])
            cells, truth = cells_of(game, p), json.loads((R.OUT / f'cells-{game}.json').read_text())['cells']
            some = np.random.default_rng(282).permutation(len(cells))[:8 if few else 300]
            w.load(p)
            got = w.decide([cells[i] for i in some])
            res[game] = dict(whole=100 * np.mean([e == 0 for _, e in got]), move=100 * np.mean([s == truth[i][1] for (s, _), i in zip(got, some)]))
        m.prefix = together
        rng = random.Random(2820)
        res['new programs'] = R.score(m, [(p, [m.page_run(rng, p) for _ in range(4)]) for p in (R.random_program(rng, 60) for _ in range(2 if few else 15))])[0]
        for what, unseen, k in (('practised words', False, 9), ('new words', True, 8)):
            it, miss, none = E.ahead(pool, [(k * 10 ** 9 + i, i // 40, unseen) for i in range(40 if few else 400)], 200), [], []
            for _ in range(1 if few else 10):
                img, bag, goal, x, y = scenes(it, 40)
                seen, told = look(img, bag), torch.zeros(40, 0, dtype=torch.long, device=D)
                for _ in range(2 * A):
                    z = read(seen, told, games['pong'])[:, -1]
                    told = torch.cat([told, (z.argmax(-1) if told.shape[1] == 0 else z[:, :10].argmax(-1))[:, None]], 1)
                for j, d in enumerate(told.tolist()):
                    if x[j] < 0:
                        none.append(d[0] == 10)
                    else:
                        miss.append(max(abs(E.value(d[:A]) - x[j]) * img[j].shape[1], abs(E.value(d[A:]) - y[j]) * img[j].shape[0]) if d[0] < 10 else 99)
            res[what] = {f'within {g}': 100 * np.mean([q <= g for q in miss]) for g in (1, 2, 5)} | {'none when absent': 100 * np.mean(none) if none else None}
        for k, r in res.items():
            print(k.ljust(16), {a: round(float(b), 1) for a, b in r.items() if b is not None}, flush=True)
        return {k: {a: None if b is None else float(b) for a, b in r.items()} for k, r in res.items()}

    def progress(few):
        """whole decisions, mean over sets of names (the first sets of exp284_names.py), development decisions only"""
        res = {}
        for game in ('pong', 'freeway'):
            rng, some = random.Random(28200), split(game)[1][:4 if few else 10]
            sets = [R.real_program(game, rng) for _ in range(3 if few else 24)]
            res[game] = [whole(errors(w, p, cells, some), len(some)) for p, cells in sets]
            print('PROGRESS', game, 'whole, mean', round(float(np.mean(res[game])), 1), 'sets', sorted(res[game], reverse=True), 'seconds', round(time.time() - clock), flush=True)
        m.prefix = together
        return res

    # smaller rates than from scratch: every part begins from slots that work alone
    opt = torch.optim.Adam([dict(params=[m.p], lr=.006, top=.006), dict(params=[m.head], lr=.003, top=.003), dict(params=[lm], lr=.006, top=.006), dict(params=[vis, visp], lr=.01, top=.01)])
    trace, seen_at = [], {}
    if done:
        m.p.data.copy_(done['p']); m.head.data.copy_(done['head']); lm.data.copy_(done['lm']); vis.data.copy_(done['vis']); visp.data.copy_(done['visp'])
        opt.load_state_dict(done['opt'])
        trace, seen_at = done['trace'], done['progress']
    else:
        print('before practice', flush=True)
        seen_at['0'] = progress(steps < 100)
    few = [f for f in m.facts if abs(R.NUM[f[2]]) <= 10]
    save = lambda i: torch.save(dict(p=m.p.data, head=m.head.data, lm=lm.data, vis=vis.data, visp=visp.data, opt=opt.state_dict(), step=i, trace=trace, progress=seen_at, start=START, clean=CLEAN, parts=old['parts']), path)
    for i in range(begin, steps):
        rng = random.Random(282 * 10 ** 6 + i + seed * 10 ** 9)
        for q in opt.param_groups:
            q['lr'] = q['top'] * min(1, (i + 1) / 50) * (.05 + .95 * (1 + math.cos(math.pi * i / steps)) / 2)
        opt.zero_grad(set_to_none=True)
        run_loss = read_loss = 0.
        ok, clean = [0, 0], [0, 0]
        for _ in range(2):                                         # running, as in exp264
            progs, rows = [], []
            for _ in range(2):
                p, room = R.draw(rng, 90), 2400
                row = [m.page_book(rng, rng.sample(rng.sample(m.facts, 25) + rng.sample(few, 25), 50))]
                runs = 0
                while len(row) < 14:
                    plain = CLEAN > 0 and rng.random() < CLEAN
                    g = m.page_run(rng, p, busy=not plain)
                    room -= len(g[0])
                    if room < 0 and runs:
                        break
                    row.append(g); runs += 1; clean[0] += plain; clean[1] += 1
                progs.append(p); rows.append(row)
            g, want, tags = m.forward(progs, rows)
            k = torch.tensor([weight(x[2]) for x in tags], device=D)
            part = (F.cross_entropy(g, want, reduction='none') * k).sum() / k.sum() / 2
            part.backward()
            run_loss += part.item()
            ok[0] += (g.argmax(-1) == want).float().mean().item() / 2
            del g, want, part
        img, bag, goal, *_ = scenes(train, B)                      # reading, with a random program's lines loaded
        there = goal[:, 0] < 10
        for part in torch.arange(B).split(8):
            z = read(look([img[j] for j in part], bag[part]), goal[part, :-1], R.draw(rng, 90))
            on = torch.cat([torch.ones_like(there[part, None]), there[part, None].expand(-1, 2 * A - 1)], 1).float()
            loss = (F.cross_entropy(z.flatten(0, 1), goal[part].flatten(), reduction='none').view(-1, 2 * A) * on).sum() / B / (2.5 if A == 2 else 3.5)
            loss.backward()
            read_loss += loss.item()
            ok[1] += (((z.argmax(-1) == goal[part]) * on).sum() / on.sum()).item() * len(part) / B
        torch.nn.utils.clip_grad_norm_([m.p, m.head, lm, vis, visp], 1., error_if_nonfinite=True)
        opt.step()
        trace.append([run_loss, read_loss, *ok, *clean])
        if (i + 1) % 50 == 0 or i == begin:
            t = np.mean(trace[-50:], 0)
            print(i + 1, 'loss running, reading', *t[:2].round(3), 'tokens right', *(100 * t[2:4]).round(1), 'clean pages, all pages', *t[4:].round(1), 'seconds', round(time.time() - clock), 'GPU', round(torch.cuda.max_memory_allocated() / 1e9, 1), flush=True)
        if (i + 1) % 1000 == 0 or i + 1 == steps:
            seen_at[str(i + 1)] = progress(steps < 100)
        if time.time() - clock > 380 and i + 1 < steps:
            save(i + 1)
            pool.terminate(); print('RESUME')
            return
    save(steps)
    if time.time() - clock > 200:
        pool.terminate(); print('RESUME')
        return
    print('after practice', flush=True)
    after = score(steps < 100)
    out.write_text(json.dumps(dict(args=MINE, progress=seen_at, after=after, trace=trace)))
    print('peak', resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, torch.cuda.max_memory_allocated(), round(time.time() - clock, 1))
    pool.terminate(); print('DONE')


if __name__ == '__main__':
    main()
