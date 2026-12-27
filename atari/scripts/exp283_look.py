"""exp283: a program line that looks, practised beside both old jobs, from exp284 `clean`. Practice is exp284_joint's loop with one more part: two programs a step whose lines look at pictures (exp283_page.py).
Look pages: weights as for program pages. The digits read from a picture are about 1% of a page, so they have a mean of their own, as in the reader's practice.
Args: name steps seed [batch of scenes]     The same command goes on where it stopped: practice, then scoring (`score`), then the recorded games over 96 sets of names (exp284_names.py).
      pages                                 no practice: finished pages, their labels worked out again, reach beside pong-look.pal, a few pictures"""
import json, math, random, resource, sys, time
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path
import exp283_page as G
from exp283_page import J, E, R, S, np
import torch, torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from exp284_joint import Writer, L, D, A, KEEP, cells_of, errors, fix, split, whole, weight
from exp271_model import ROOT
OUT, HOME, CLEAN = Path('results/exp283'), KEEP / 'exp283', .3
EVERY = 8                                                          # pictures made for look pages in a step; two rows of up to four pages


class Pictures:
    """stands where the decoder looks up its words, and puts image features at the image places"""
    def __init__(self, emb, img):
        self.emb, self.img, self.weight, self.feats = emb, img, emb.weight, None

    def __call__(self, ids):
        e, at = self.emb(ids), ids == self.img
        if self.feats is None:
            assert not at.any()
            return e
        assert int(at.sum()) == self.feats.shape[0] * 64
        e = e.clone()
        e[at] = self.feats.flatten(0, 1).to(e.dtype)
        return e


class Joint:
    """the frozen model with the book, the lines and the reader's slots loaded"""
    def __init__(self, ck):
        self.w = w = Writer('j')
        self.m = m = w.m
        self.v = v = m.v
        self.vi, self.vs, ti, self.ts, *_ = L.calibrate(v)
        self.ti = torch.cat([ti, ti[:, :, :E.TK]], 2)
        self.n0 = n0 = G.words(m)
        old, g = ck['p'].to(D), torch.Generator('cuda').manual_seed(283)
        fresh = torch.randn(2, old.shape[1], G.NEW, old.shape[3], device=D, generator=g) * .05
        if 'look' in ck:
            fresh = ck['look'].to(D)
        else:                                                      # begin near parts that do something alike
            fresh[:, :, :1] += old[:, :, m.at['op']:m.at['op'] + len(R.OPS)].mean(2, keepdim=True)
            fresh[:, :, 3:] += old[:, :, m.at['b']:m.at['b'] + R.NC]
        m.p = torch.nn.Parameter(torch.cat([old, fresh], 2))
        m.head.data.copy_(ck['head'])
        self.lm, self.vis, self.visp = (torch.nn.Parameter(ck[k].to(D).clone()) for k in ('lm', 'vis', 'visp'))
        self.base = m.prefix                                       # the class's own; Writer.load puts another in its place
        m.prefix = w.shuffled = self.together
        self.words = v.dec.emb = Pictures(v.dec.emb, v.IMG)
        self.say = [v.enc(str(d))[0] for d in range(10)] + [m.none]
        assert self.say[:10] == [m.sym[R.AT[d]] for d in range(10)]
        self.head = v.dec.head.weight[self.say].float()
        self.ask = [v.bos] + v.block + v.enc('Place:')

    def together(self, programs, rng=random):
        pre, have = self.base(programs, rng)
        mine = (self.ti + self.ts * self.lm)[:, None].expand(-1, len(programs), -1, -1, -1).to(pre.dtype)
        return torch.cat([mine, pre], 3), torch.cat([torch.ones(len(programs), mine.shape[3], dtype=torch.bool, device=D), have], 1)

    def grid(self, imgs):
        return torch.cat([F.interpolate(torch.tensor(i, device=D).permute(2, 0, 1)[None].float() / 127.5 - 1, size=(512, 512), mode='nearest') for i in imgs]).to(self.v.dtype)

    def look(self, x, bag):
        """pictures (grid) and parts of a description -> 64 image tokens each. As in exp284_joint"""
        z, net, b = self.vis[None] + torch.einsum('bp,pakld->bakld', bag, self.visp), self.v.vision, len(x)
        with torch.no_grad():
            h = net.embeddings(pixel_values=x, patch_attention_mask=torch.ones(b, 32, 32, dtype=torch.bool, device=D))

        def one(h, z, i, layer):
            if i not in E.BAND:
                return layer(h, attention_mask=None)
            n, a, y = i - E.BAND[0], layer.self_attn, layer.layer_norm1(h)
            k, u = (torch.cat([(self.vi[i, j] + self.vs[i, j] * z[:, n, j]).to(y.dtype), f(y)], 1) for j, f in enumerate((a.k_proj, a.v_proj)))
            q, k, u = (t.reshape(b, -1, 12, 64).transpose(1, 2) for t in (a.q_proj(y), k, u))
            h = h + a.out_proj(F.scaled_dot_product_attention(q, k, u).transpose(1, 2).reshape(b, -1, 768))
            return h + layer.mlp(layer.layer_norm2(h))
        for i, layer in enumerate(net.encoder.layers):
            h = checkpoint(one, h, z, i, layer, use_reentrant=False) if torch.is_grad_enabled() and i >= E.BAND[0] else one(h, z, i, layer)
        return self.v.conn(net.post_layernorm(h))

    def read(self, seen, told, prog):
        """the reader's own page: scores of the 11 possible next tokens at the last n + 1 places"""
        v, (b, n) = self.v, told.shape
        ids = torch.cat([torch.tensor(self.ask, device=D).expand(b, -1), torch.tensor(self.say, device=D)[told]], 1)
        self.words.feats = seen
        e = self.words(ids)
        self.words.feats = None
        pre, have = self.together([prog])
        h, _ = v.dec.run(e, torch.arange(ids.shape[1], device=D).expand(b, -1), pre.transpose(0, 1).expand(b, -1, -1, -1, -1), torch.ones_like(ids, dtype=torch.bool))
        return F.linear(h[:, -(n + 1):].float(), self.head)

    def alone(self, seen, prog):
        """-> six digits each, x then y; the first is 10 for `none`"""
        told = torch.zeros(len(seen), 0, dtype=torch.long, device=D)
        for _ in range(2 * A):
            z = self.read(seen, told, prog)[:, -1]
            told = torch.cat([told, (z.argmax(-1) if told.shape[1] == 0 else z[:, :10].argmax(-1))[:, None]], 1)
        return told.tolist()

    def run(self, progs, rows, feats):
        """rows[b]: pages of program b: dicts from G.page, or tuples as in exp264. feats: one set of image tokens for every picture, in page order"""
        self.words.feats = feats
        try:
            return self.m.forward(progs, [[(g['s'], g['first'], g['kind'], None) if isinstance(g, dict) else g for g in row] for row in rows])
        finally:
            self.words.feats = None


def pick(rng, things, absent=None):
    """which of a scene's descriptions each thing of the program gets; in one page of six one of them is not there"""
    k = rng.sample(range(3), len(things))
    if rng.random() < 1 / 6 if absent is None else absent:
        k[rng.randrange(len(k))] = 3
    return dict(zip(things, k))


def shown(scene, which):
    return {t: (G.digits(scene[1][k][1]), G.digits(scene[1][k][2])) for t, k in which.items()}


def look_rows(m, rng, scenes, room0=2400):
    """two programs with their pages -> programs, rows, [(scene, description)] in page order, clean pages"""
    progs, rows, need, clean, scenes = [], [], [], 0, list(scenes)
    for _ in range(2):
        p, room, row = G.program(rng), room0, []
        for scene in [scenes.pop() for _ in range(EVERY // 2)]:
            which, plain = pick(rng, p['things']), rng.random() < CLEAN
            g = G.page(m, rng, p, shown(scene, which), busy=not plain)
            room -= len(g['s'])
            if room < 0 and row:
                break
            row.append(g); clean += plain
            need += [(scene, which[t]) for t in g['order']]
        progs.append(p); rows.append(row)
    return progs, rows, need, clean


def features(q, need, few=8):
    out = []
    for c in range(0, len(need), few):
        part = need[c:c + few]
        out.append(q.look(q.grid([s[0] for s, _ in part]), torch.tensor(np.stack([s[1][k][0] for s, k in part]), device=D)))
    return torch.cat(out)


def far(d, true, side):
    """pixels between a reading of two digits and the place, one direction"""
    return 99. if d[0] is None else abs(G.place(d) - true) * side


@torch.no_grad()
def look_score(q, cases, batch=8, swap=False):
    """cases: [(program, scene, which description each thing gets, page seed, values or None)]. The model reads its own digits at every look line, one at a time; what follows is worked out from what it read,
    and then every other written token is checked. swap: each page shows the pictures of the next case, everything else unchanged. -> a row for each look, a row for each page"""
    m, looks, pages = q.m, [], []
    order = sorted(range(len(cases)), key=lambda i: len(cases[i][0]['rows']))
    feats = {}
    for c in range(0, len(cases), 24):
        need = [(i, t, k) for i in range(c, min(c + 24, len(cases))) for t, k in cases[i][2].items()]
        for (i, t, _), f in zip(need, features(q, [(cases[i][1], k) for i, _, k in need])):
            feats[i, t] = f
    for c in range(0, len(order), batch):
        some = order[c:c + batch]
        see = {i: (order[(c + j + batch) % len(order)] if swap else i) for j, i in enumerate(some)}
        view = {}
        for i in some:                                             # thing of page i -> (scene, description) it really shows
            o = cases[see[i]]
            theirs = [t for t in o[2] if o[2][t] < 3] or list(o[2])
            view[i] = {t: (see[i], theirs[a % len(theirs)] if swap else t) for a, t in enumerate(cases[i][0]['things'])}
        reads, forced = {i: {} for i in some}, defaultdict(int)
        build = lambda i: G.page(m, random.Random(cases[i][3]), cases[i][0], None, values=cases[i][4], reads=reads[i])
        while True:
            now = [(i, build(i)) for i in some]
            now = [(i, g) for i, g in now if g['ask'] is not None]
            if not now:
                break
            z, _, tags = q.run([cases[i][0] for i, _ in now], [[g] for _, g in now], torch.stack([feats[view[i][t]] for i, g in now for t in g['order']]))
            z = z[[a for a, x in enumerate(tags) if x[2] == 'ask']]          # every written token has scores; only the one asked for counts here
            assert len(z) == len(now)
            for (i, g), z in zip(now, z):
                d = reads[i].setdefault(g['ask'], [])
                z, free = z[q.say], int(z.argmax())
                a = int(z.argmax()) if not d else int(z[:10].argmax())
                forced[i, g['ask']] += free != q.say[a]
                d.append(None if a == 10 else a)
                if a == 10:
                    d.append(None)
        done = [build(i) for i in some]
        z, want, _ = q.run([cases[i][0] for i in some], [[g] for g in done], torch.stack([feats[view[i][t]] for i, g in zip(some, done) for t in g['order']]))
        got, at = z.argmax(-1).tolist(), 0
        for i, g in zip(some, done):
            p, scene = cases[i][0], cases[i][1]
            for r, d in reads[i].items():
                _, _, (_, t), way, _ = p['rows'][r]
                j, u = view[i][t]
                sc, k = cases[j][1], cases[j][2][u]
                x, own = sc[1][k][1 + way], scene[1][cases[i][2][t]][1 + way]
                side = lambda s: s[0].shape[0 if way else 1]
                looks.append(dict(page=i, row=r, thing=t, way=way, read=d, there=x >= 0, off=far(d, x, side(sc)) if x >= 0 else None, off_own=far(d, own, side(scene)) if own >= 0 else None, forced=forced[i, r]))
            wrong, lines, first = [], {}, None
            for a, (k, r, use) in enumerate(zip(g['kind'], g['rows'], g['uses'])):
                if not k:
                    continue
                y = want[at].item()
                if p['rows'][r][0] == 'look' if r < len(p['rows']) else False:
                    first = r if first is None else first
                if k != 'digit':
                    ok = got[at] == y
                    lines[r] = [lines.get(r, [True])[0] and ok, use, first is not None and r != first, k[:4] == 'jump' or lines.get(r, [0] * 4)[3]]
                    if not ok:
                        wrong.append([a, k, r, m.v.tok.decode([y]), m.v.tok.decode([got[at]])])
                at += 1
            after = [l for l in lines.values() if l[2]]
            pages.append(dict(page=i, size=len(p['rows']), tokens=len(g['s']), after=len(after), after_right=sum(l[0] for l in after), use=sum(l[1] for l in after), use_right=sum(l[0] and l[1] for l in after),
                              whole=not wrong, wrong=wrong[:20], slot=g['cell'].get(p.get('slot')), gone=3 in cases[i][2].values()))
        assert at == len(got)
    return looks, pages


def short(looks, pages):
    pc = lambda x: round(100 * float(np.mean(x)), 1) if len(x) else None
    there = [l for l in looks if l['there']]
    return {'looks': len(looks), 'within 2': pc([l['off'] <= 2 for l in there]), 'within 1 / 5': (pc([l['off'] <= 1 for l in there]), pc([l['off'] <= 5 for l in there])),
            'within 2 of the page\'s own scene': pc([l['off_own'] <= 2 for l in looks if l['off_own'] is not None]), 'missed': pc([l['read'][0] is None for l in there]),
            'none when absent': pc([l['read'][0] is None for l in looks if not l['there']]), 'not a digit first': pc([l['forced'] > 0 for l in looks]),
            'pages': len(pages), 'lines after a look right': pc(np.repeat([1, 0], [sum(p['after_right'] for p in pages), sum(p['after'] - p['after_right'] for p in pages)])),
            'of those that use a reading': pc(np.repeat([1, 0], [sum(p['use_right'] for p in pages), sum(p['use'] - p['use_right'] for p in pages)])),
            'pages whole': pc([p['whole'] for p in pages])}


def cases_of(kind, n, seed, pool):
    """short: 3 to 45 lines; long: as long as Pong's program; pong: pong-look.pal itself under random names"""
    rng, out = random.Random(seed), []
    it = G.ahead(pool, [(seed * 10 ** 6 + i, i // 40) for i in range(n)])
    p = None
    for i in range(n):
        if kind != 'pong' or i % 4 == 0:
            p = G.pong_look(rng) if kind == 'pong' else G.program(rng, size=rng.randint(3, 45) if kind == 'short' else rng.randint(68, 78))
        values = None
        if kind == 'pong':
            values = {c: rng.randrange(8 if a % 2 == 0 else 10) for a, c in enumerate(p['inputs'])}
        out.append((p, next(it), pick(rng, p['things'], absent=False if kind == 'pong' else None), rng.randrange(10 ** 9), values))
    return out


def recorded(q, prog):
    """Pong under random play, one decision every two frames, four starts. The games' own colours grade only. Reader alone, and pong-look's three look lines"""
    from exp254_play import start
    bags = {k: G.bagged({S.AT[x] for x in s.split()}) for k, s in dict(ball='white tiny', pad='green tall').items()}
    out, ball, pad = [], *prog['things']
    for k in range(4):
        e, r, seq = start('pong', 28300 + k), random.Random(k), []
        b = 0
        for t in range(400):
            if t % 6 == 0:
                b = r.choice((3, 0, 4))
            for _ in range(2):
                e.act(b)
            a = e.getScreenRGB().copy()[34:194]
            y, x = np.nonzero(a[:, :, 0] == 236)
            bar = np.flatnonzero(a[:, 141, 0] == 92)
            seq.append((a, (x.mean() + .5, y.mean() + .5) if len(y) == 8 else None, (142., bar.mean() + .5) if len(bar) >= 8 else None))
        # the first 75 decisions in a row after the ball has come into play
        go = next((t for t in range(len(seq) - 75) if seq[t][1] and seq[t + 1][1]), 0)
        for t in range(go, go + 75):
            a, b1, p1 = seq[t]
            out.append((k, t - go, a, b1, p1))
    cases = [(prog, (a, [(bags['ball'], *((b1[0] / 160, b1[1] / 160) if b1 else (-1., -1.))), (bags['pad'], *((p1[0] / 160, p1[1] / 160) if p1 else (-1., -1.)))]), {ball: 0, pad: 1}, 283 + i,
              {c: random.Random(i * 7 + j).randrange(8) for j, c in enumerate(prog['inputs'])}) for i, (_, _, a, b1, p1) in enumerate(out)]
    return [(k, t) for k, t, *_ in out], cases


@torch.no_grad()
def alone_on(q, need, prog):
    """need: [(scene, description)] -> for each: digits, off across, off down (two digits a direction), off by the reader's own three digits (the larger)"""
    out = []
    for c in range(0, len(need), 24):
        part = need[c:c + 24]
        for (s, k), d in zip(part, q.alone(features(q, part), prog)):
            x, y = s[1][k][1:]
            H, W = s[0].shape[:2]
            two = [None, None] if d[0] == 10 else None
            a, b = two or d[:2], two or d[A:A + 2]
            out.append(dict(d=d, there=x >= 0, across=far(a, x, W), down=far(b, y, H), three=99. if two else max(abs(E.value(d[:A]) - x) * W, abs(E.value(d[A:]) - y) * H)))
    return out


def load(path):
    return torch.load(path, map_location=D, weights_only=True)


def score(name, few=False):
    clock, out = time.time(), OUT / f'{name}.json'
    pool = Pool(3)
    sets = {k: cases_of(k, 16 if few else n, seed, pool) for k, n, seed in (('short', 500, 28301), ('long', 500, 28302), ('pong', 96, 28303))}
    old = {what: list(E.ahead(pool, [(k * 10 ** 9 + i, i // 40, u) for i in range(24 if few else 400)], 200)) for what, u, k in (('practised words', False, 9), ('new words', True, 8))}
    pool.terminate()
    old = {k: [((img, [(bag, x, y)]), 0) for img, bag, x, y, *_ in v] for k, v in old.items()}
    game = fix(json.loads((ROOT / 'naming-pong.json').read_text())['program'])
    res = {}
    for ck, path in ((name, HOME / f'{name}.pt'), ('clean', KEEP / 'exp284/clean.pt')):
        q = Joint(load(path))
        r = res[ck] = {}
        for k, c in sets.items():
            if ck == name:
                r[k] = dict(zip(('looks', 'pages'), look_score(q, c)))
                print(ck, k, short(**r[k]), 'seconds', round(time.time() - clock), flush=True)
                if k != 'pong':
                    few_cases = c[:len(c) // 2]
                    r[k + ' swapped'] = dict(zip(('looks', 'pages'), look_score(q, few_cases, swap=True)))
                    print(ck, k, 'with another scene\'s picture', short(**r[k + ' swapped']), flush=True)
            who = [(i, t) for i, x in enumerate(c) for t in x[0]['things']]
            r[k + ' alone'] = [dict(z, page=i, thing=t) for (i, t), z in zip(who, alone_on(q, [(c[i][1], c[i][2][t]) for i, t in who], game))]
        for k, need in old.items():
            r[k] = alone_on(q, need, game)
            print(ck, 'reader alone,', k, 'within 2', round(100 * np.mean([z['three'] <= 2 for z in r[k] if z['there']]), 1), 'seconds', round(time.time() - clock), flush=True)
        prog = G.pong_look(random.Random(28304))
        r['when'], c = recorded(q, prog)
        c = c[:24] if few else c
        r['frames alone'] = [dict(z, thing=t) for t in (0, 1) for z in alone_on(q, [(x[1], t) for x in c], game)]
        if ck == name:
            r['frames'] = dict(zip(('looks', 'pages'), look_score(q, c)))
            print(ck, 'recorded Pong frames, pong-look', short(**r['frames']), flush=True)
        for t, what in enumerate(('ball', 'paddle')):
            z = [x for x in r['frames alone'] if x['thing'] == t and x['there']]
            print(ck, 'recorded frames, reader alone,', what, len(z), 'within 2 across, down', *(round(100 * np.mean([x[a] <= 2 for x in z]), 1) for a in ('across', 'down')), 'missed', round(100 * np.mean([x['d'][0] == 10 for x in z]), 1), flush=True)
        del q
        torch.cuda.empty_cache()
    out.write_text(json.dumps(res, default=lambda x: x.item()))
    print('scored in', round(time.time() - clock), 'peak', torch.cuda.max_memory_allocated(), flush=True)


def pages(name):
    """no practice"""
    pool = Pool(3)
    q = Joint(load(KEEP / 'exp284/clean.pt'))
    m, rng = q.m, random.Random(28310)
    scenes = list(G.ahead(pool, [(77 * 10 ** 7 + i, i // 40) for i in range(400)]))
    made, count = [], dict(labels=0, looks=0, absent=0, front=0, uses=0, lines=0, tests=0)
    for i in range(1200):
        if i % 3 == 0:
            p = G.program(rng)
        scene = scenes[i % 400]
        which = pick(rng, p['things'])
        g = G.page(m, rng, p, shown(scene, which), busy=rng.random() > CLEAN)
        count['labels'] += G.check(m, p, g, {t: scene[1][k][1:] for t, k in which.items()})
        count['looks'] += g['s'].count(m.look); count['absent'] += 3 in which.values(); count['front'] += p['front']
        used = {r: u for r, u in zip(g['rows'], g['uses'])}
        count['lines'] += len(used); count['uses'] += sum(used.values())
        made.append((g, p, which, scene))
    print('checked by a second reading of the page, all right:', count, 'pages', len(made))
    print('practice', G.reach(m, [g for g, *_ in made]))
    print('practice, clean pages', G.reach(m, [G.page(m, rng, p, shown(s, w)) for _, p, w, s in made[:400]]))
    pong = []
    for i in range(200):
        p = G.pong_look(rng) if i % 4 == 0 else p
        which = pick(rng, p['things'], absent=False)
        g = G.page(m, rng, p, shown(scenes[i], which), values={c: rng.randrange(8) for c in p['inputs']})
        G.check(m, p, g, {t: scenes[i][1][k][1:] for t, k in which.items()})
        pong.append(g)
    print('pong-look', G.reach(m, pong))
    from PIL import Image
    show = OUT / f'{name}-pictures'
    show.mkdir(parents=True, exist_ok=True)
    say = lambda t: '<pic>' if t == m.v.IMG else m.v.tok.decode([t])
    small = [x for x in made if len(x[1]['rows']) < 14 and len(x[0]['s']) < 500][:4]
    for i, (g, p, which, scene) in enumerate(small):
        text = ''.join(say(t) for t in g['s']).replace('<pic>' * 64, '<64 image tokens>')
        im = scene[0].copy()
        for t, k in which.items():
            bag, x, y = scene[1][k]
            print('PAGE', i, 'thing', m.v.tok.decode([m.word[t]]), '=', [S.PARTS[a] for a in np.flatnonzero(bag)], 'at', (round(x, 3), round(y, 3)), 'digits', G.digits(x), G.digits(y))
            if x >= 0:
                h, w = im.shape[:2]
                a, b = int(G.place(G.digits(y)) * h), int(G.place(G.digits(x)) * w)
                im[a, max(0, b - 6):b + 7] = (255, 0, 255); im[max(0, a - 6):a + 7, b] = (255, 0, 255)
        Image.fromarray(im).resize((im.shape[1] * 3, im.shape[0] * 3), 0).save(show / f'{i}.png')
        print(text, flush=True)
    pool.terminate()
    print('DONE')


def main():
    clock = time.time()
    if J.MINE[0] == 'pages':
        OUT.mkdir(parents=True, exist_ok=True)
        return pages(J.MINE[1])
    name, steps, seed = J.MINE[0], int(J.MINE[1]), int(J.MINE[2])
    B = int(J.MINE[3]) if len(J.MINE) > 3 else 24
    path, few_steps = HOME / f'{name}.pt', steps < 100
    OUT.mkdir(parents=True, exist_ok=True); HOME.mkdir(exist_ok=True)
    (HOME / 'README.md').write_text('exp283: one prefix on frozen SmolVLM that reads places, runs programs, and runs programs whose lines look at pictures. From exp284/clean.pt. `look` holds the new parts. scripts/exp283_look.py. See notes/log-visual-language.md.\n')
    begin = 0
    if path.exists():
        begin = torch.load(path, map_location='cpu', weights_only=True)['step']
    if begin == steps:
        if not (OUT / f'{name}.json').exists():
            score(name, few_steps)
            print('RESUME')
            return
        import exp284_names                                        # the recorded games, the same sets of names and decisions as `clean`
        sets, each = (3, 10) if few_steps else (96, 100)
        if not (Path('results/exp284') / f'{name}.json').exists():
            J.MINE[:] = [name, str(sets), str(each), f'exp283/{name}']
            return exp284_names.main()
        print('DONE')
        return
    pool = Pool(3)
    read_it = E.ahead(pool, (((seed + 50) * 10 ** 7 + i, i // B, False) for i in range(begin * B, steps * B)), 200)
    look_it = G.ahead(pool, (((seed + 60) * 10 ** 7 + i, i // EVERY) for i in range(begin * EVERY, steps * EVERY)))
    watch = {k: cases_of(k, 8 if few_steps else 60, s, pool) for k, s in (('short', 28305), ('long', 28306))}
    done = load(path) if begin else None
    q = Joint(done or load(KEEP / 'exp284/clean.pt'))
    m, w = q.m, q.w
    few = [f for f in m.facts if abs(R.NUM[f[2]]) <= 10]
    opt = torch.optim.Adam([dict(params=[m.p], lr=.006, top=.006), dict(params=[m.head], lr=.003, top=.003), dict(params=[q.lm], lr=.006, top=.006), dict(params=[q.vis, q.visp], lr=.01, top=.01)])
    trace, seen_at = [], {}
    if done:
        opt.load_state_dict(done['opt'])
        trace, seen_at = done['trace'], done['progress']
    del done
    every = [m.p, m.head, q.lm, q.vis, q.visp]

    def progress():
        res = {}
        for game in ('pong', 'freeway'):
            rng, some = random.Random(28200), split(game)[1][:4 if few_steps else 10]
            res[game] = [whole(errors(w, p, cells, some), len(some)) for p, cells in (R.real_program(game, rng) for _ in range(3 if few_steps else 24))]
            print('PROGRESS', game, 'whole, mean', round(float(np.mean(res[game])), 1), flush=True)
        m.prefix = q.together
        for k, c in watch.items():
            res[k] = short(*look_score(q, c))
            print('PROGRESS', k, res[k], 'seconds', round(time.time() - clock), flush=True)
        return res

    def save(i):
        torch.save(dict(p=m.p.data[:, :, :q.n0].clone(), look=m.p.data[:, :, q.n0:].clone(), head=m.head.data, lm=q.lm.data, vis=q.vis.data, visp=q.visp.data, opt=opt.state_dict(), step=i, trace=trace, progress=seen_at, start='exp284/clean', parts=S.PARTS), path)
    for i in range(begin, steps):
        rng = random.Random(283 * 10 ** 6 + i + seed * 10 ** 9)
        for g in opt.param_groups:
            g['lr'] = g['top'] * min(1, (i + 1) / 50) * (.05 + .95 * (1 + math.cos(math.pi * i / steps)) / 2)
        opt.zero_grad(set_to_none=True)
        run_loss = read_loss = 0.
        ok = [0, 0, 0, 0]
        for _ in range(2):                                         # running, as exp284 `clean`
            progs, rows = [], []
            for _ in range(2):
                p, room = R.draw(rng, 90), 2400
                row = [m.page_book(rng, rng.sample(rng.sample(m.facts, 25) + rng.sample(few, 25), 50))]
                runs = 0
                while len(row) < 14:
                    g = m.page_run(rng, p, busy=not rng.random() < CLEAN)
                    room -= len(g[0])
                    if room < 0 and runs:
                        break
                    row.append(g); runs += 1
                progs.append(p); rows.append(row)
            g, want, tags = q.run(progs, rows, None)
            k = torch.tensor([weight(x[2]) for x in tags], device=D)
            part = (F.cross_entropy(g, want, reduction='none') * k).sum() / k.sum() / 2
            part.backward()
            run_loss += part.item()
            ok[0] += (g.argmax(-1) == want).float().mean().item() / 2
            del g, want, part
        img, bag, x, y, *_ = zip(*[next(read_it) for _ in range(B)])       # reading, with a random program's lines loaded
        x, y = np.array(x), np.array(y)
        goal = np.stack(E.spell(x) + E.spell(y), 1)
        goal[x < 0] = 10
        goal, bag = torch.tensor(goal, device=D), torch.tensor(np.stack(bag), device=D)
        there = goal[:, 0] < 10
        for part in torch.arange(B).split(8):
            z = q.read(q.look(q.grid([img[j] for j in part]), bag[part]), goal[part, :-1], R.draw(rng, 90))
            on = torch.cat([torch.ones_like(there[part, None]), there[part, None].expand(-1, 2 * A - 1)], 1).float()
            loss = (F.cross_entropy(z.flatten(0, 1), goal[part].flatten(), reduction='none').view(-1, 2 * A) * on).sum() / B / 3.5
            loss.backward()
            read_loss += loss.item()
            ok[1] += (((z.argmax(-1) == goal[part]) * on).sum() / on.sum()).item() * len(part) / B
        progs, rows, need, clean = look_rows(m, rng, [next(look_it) for _ in range(EVERY)])        # programs that look
        g, want, tags = q.run(progs, rows, features(q, need))
        digit = torch.tensor([x[2] == 'digit' for x in tags], device=D)
        k = torch.tensor([weight(x[2]) for x in tags], device=D) * ~digit
        ce = F.cross_entropy(g, want, reduction='none')
        page_loss, digit_loss = (ce * k).sum() / k.sum(), (ce * digit).sum() / digit.sum().clamp(min=1)
        (page_loss + digit_loss).backward()
        right = g.argmax(-1) == want
        ok[2], ok[3] = right[~digit].float().mean().item(), right[digit].float().mean().item() if digit.any() else float('nan')
        torch.nn.utils.clip_grad_norm_(every, 1., error_if_nonfinite=True)
        opt.step()
        trace.append([run_loss, read_loss, page_loss.item(), digit_loss.item(), *ok, sum(map(len, rows)), clean, len(need), int(digit.sum())])
        del g, want, ce, page_loss, digit_loss
        if (i + 1) % 50 == 0 or i == begin:
            t = np.nanmean(trace[-50:], 0)
            print(i + 1, 'loss running, reading, look pages, their digits', *t[:4].round(3), 'tokens right', *(100 * t[4:8]).round(1), 'look pages, clean, pictures, digits a step', *t[8:].round(1), 'seconds', round(time.time() - clock), 'GPU', round(torch.cuda.max_memory_allocated() / 1e9, 1), flush=True)
        if (i + 1) % 1000 == 0 or i + 1 == steps:
            seen_at[str(i + 1)] = progress()
        if time.time() - clock > 385 and i + 1 < steps:
            save(i + 1)
            break
    else:
        save(steps)
    print('peak', resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, torch.cuda.max_memory_allocated(), round(time.time() - clock, 1))
    pool.terminate()
    print('RESUME')


if __name__ == '__main__':
    main()
