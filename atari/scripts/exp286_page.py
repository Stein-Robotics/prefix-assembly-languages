"""exp286: four ways of using the page numbers. The same pages for every arm; only the numbering and the place of the reader's 16 slots differ.
natural   (clean, untrained) every token carries its place on the page; the reader's slots stand in the prefix
restart   picture, question and digits always carry the numbers they had in practice: picture 1 to 67, the question's words 68, its colon 69, digits from 70. The two name words carry fixed numbers (NAMES). The rest of the page keeps its own
beside    the reader's slots stand beside each picture and turn with it (by its number less 1), and are seen by everything on the page from the picture on. A page without a picture has them at their old place,
          as in `clean`: programs of `clean` fall to 0% without them (e286check e)
widen     as natural; the numbers of short pages spread out during practice (also in `beside` and `slow`)
slow      as widen, and the reader's keys are averaged by formula over the range practised at that moment (notes/position-explained.md, idea 4)
A short page: first token at number 0, name, picture (up to three), question, answer; the places are only numbers. A real page: 1 to 40 pieces of text before and between, numbers as they fall."""
import math, random
import exp285_page as P
from exp285_page import Q, G, E, R, S, J, KEEP, Joint, load, np, torch, F, Pool, A, D, checkpoint
ARMS, FAR = ('natural', 'restart', 'beside', 'widen', 'slow'), 1500
NAMES = ['shared']                                                 # chosen in e286check: shared, half, own, far
FULL = 600                                                         # step by which the whole range is practised


def width(i):
    """how far the numbers of short pages spread at step i: 8 at first, 1,500 from step 600"""
    return min(FAR, 8 * (FAR / 8) ** min(1, i / FULL))


class Arm(Joint):
    def __init__(self, ck, arm, spread=FAR):
        assert arm in ARMS
        self.arm, self.spread = arm, spread
        super().__init__(ck)

    def mine(self):
        """the reader's slots as they are matched, [2, layers, 16, 192]"""
        x = self.ti + self.ts * self.lm
        if self.arm != 'slow' or not self.spread:
            return x
        d, half = self.v.dec, self.spread / 2                      # the mean over places 0 to spread: turned to the middle, each pair shrunk by sin(a) / a
        k = x[0].reshape(len(x[0]), -1, d.KH, d.hd).transpose(1, 2).float()
        a = d.inv.to(D) * half
        k = d.rot(k, torch.full((len(k), k.shape[2]), half, device=D)) * torch.cat([torch.sin(a) / a] * 2)
        return torch.stack([k.transpose(1, 2).reshape(x[0].shape).to(x.dtype), x[1]])

    def together(self, programs, rng=random):
        pre, have = self.base(programs, rng)
        mine = self.mine()[:, None].expand(-1, len(programs), -1, -1, -1).to(pre.dtype)
        return torch.cat([mine, pre], 3), torch.cat([torch.ones(len(programs), mine.shape[3], dtype=torch.bool, device=D), have], 1)


def blocks(v, s):
    return [i for i in range(len(s) - 1) if s[i] == v.FAKE and s[i + 1] == v.GLOB]


def dress(q, s, ask, base=None, answer=None):
    """-> page numbers, [(first token of a picture, how far its slots are turned)] for the arm. ask: first token of the question; answer: first token of the answer, if it is on the page"""
    v, B = q.v, len(q.v.block)
    at, there = list(range(len(s)) if base is None else base), blocks(v, s)
    if q.arm == 'restart':
        end, word = len(s) if answer is None else answer, set(q.m.word)
        last, how = list(at), NAMES[0]
        name = lambda i, before: {'shared': before, 'half': before + .5, 'own': last[i], 'far': 2000}[how]
        for i in there:
            at[i:i + B] = range(1, 1 + B)
            if s[i - 1] in word:
                at[i - 1] = name(i - 1, 0)
        for i in range(ask, end):
            at[i] = 2 + B if i == end - 1 else name(i, 1 + B) if s[i] in word else 1 + B
        if answer is not None:
            for j in range(min(2 * A, len(s) - end)):
                at[end + j] = 3 + B + j
    slots = [(i, at[i] - 1) for i in there] or [(0, 0)] if q.arm == 'beside' else []
    if getattr(q, 'tags', None) is not None:                       # exp287: the word right before a picture is its name; none at the start of a page
        slots = [(i, L, s[i - 1] if there and s[i - 1] != v.bos else -1) for i, L in slots]
    return at, slots


def hidden(q, progs, rows, feats=None, turn=None, early=False, blind=None):
    """exp285_page.hidden, with slots that stand on the page. rows[b]: pages (ids, page numbers or None, places asked for, [(token, turn)] slots). early: a page's slots are seen by all of its tokens.
    blind[b]: (from this token of row b on, picture tokens a to b, number of the slots beside it) not seen, or None; one page a row; for tests only"""
    m, d, B = q.m, q.v.dec, len(progs)
    T = max(sum(len(p[0]) for p in row) for row in rows)
    ids, pos, owner = torch.full((B, T), q.v.pad), torch.zeros(B, T), torch.full((B, T), -1)
    spots, stand, marks = [], [[] for _ in rows], []              # marks: pictures with a name (row, first token, name), exp287 only
    for b, row in enumerate(rows):
        o = 0
        for j, (s, at, ask, slots) in enumerate(row):
            n = len(s)
            ids[b, o:o + n], owner[b, o:o + n] = torch.tensor(s), j
            pos[b, o:o + n] = torch.arange(n).float() if at is None else torch.tensor(at, dtype=torch.float32)
            spots += [(b, o + i) for i in ask]
            stand[b] += [(j, o if early else o + i, L, *(name or [-1])) for i, L, *name in slots]
            marks += [(b, o + i, name[0]) for i, _, *name in slots if name and name[0] >= 0]
            o += n
    ids, pos, owner = ids.to(D), pos.to(D), owner.to(D)
    pre, have = (q.base if q.arm == 'beside' else m.prefix)(progs)
    n, C, W = d.H // d.KH, max(map(len, stand)), pre.shape[4]
    if turn is not None:
        k = pre[0].reshape(len(d.layers) * B, pre.shape[3], d.KH, d.hd).transpose(1, 2)
        k = d.rot(k.float(), turn.to(D).float()[None].expand(len(k), -1)).transpose(1, 2).reshape(pre[0].shape)
        pre = torch.stack([k, pre[1].float()])
    see = (owner[:, :, None] == owner[:, None]) & torch.ones(T, T, dtype=torch.bool, device=D).tril()
    see = torch.cat([have[:, None].expand(-1, T, -1), see], 2)
    if C:
        mine = q.mine()
        N = mine.shape[2]
        x = mine[:, None, :, None].expand(-1, B, -1, C, -1, -1).reshape(2, B, len(d.layers), C * N, W).transpose(1, 2)      # 2, layers, rows, slots
        L = torch.tensor([[z[2] for z in r] + [0] * (C - len(r)) for r in stand], device=D).float().repeat_interleave(N, 1)
        if marks:
            t = torch.tensor([[z[3] for z in r] + [-1] * (C - len(r)) for r in stand], device=D)
            add = (q.tag(t.clamp_min(0), 1) * (t >= 0)[..., None, None]).permute(2, 0, 1, 3)                                    # layers, rows, pictures, 192
            x = torch.stack([x[0].float() + add.repeat_interleave(N, 2), x[1].float()])
        k = x[0].reshape(len(d.layers) * B, C * N, d.KH, d.hd).transpose(1, 2).float()
        k = d.rot(k, L.repeat(len(d.layers), 1)).transpose(1, 2).reshape(x[0].shape)
        x = torch.stack([k, x[1].float()]).transpose(1, 2)         # 2, rows, layers, slots
        whose, since = (torch.tensor([[z[i] for z in r] + [none] * (C - len(r)) for r in stand], device=D).repeat_interleave(N, 1) for i, none in ((0, -2), (1, 0)))
        seen = (owner[:, :, None] == whose[:, None]) & (torch.arange(T, device=D)[None, :, None] >= since[:, None])
        pre, see = torch.cat([x.to(pre.dtype), pre], 3), torch.cat([seen, see], 2)
    K = pre.shape[3]
    for b, x in enumerate(blind or []):
        if x:
            since, lo, hi, copy = x
            see[b, since:, K + lo:K + hi] = False
            if C and copy is not None:
                see[b, since:, copy * N:(copy + 1) * N] = False
    pre, whole = pre.to(d.emb.weight.dtype), see.repeat(1, n, 1)[:, None]

    def block(x, i, L):
        a, h = L.self_attn, L.input_layernorm(x)
        u = d.rot(a.q_proj(h).view(B, T, d.H, d.hd).transpose(1, 2), pos).reshape(B, d.KH, n * T, d.hd)
        k = d.rot(a.k_proj(h).view(B, T, d.KH, d.hd).transpose(1, 2), pos)
        w = a.v_proj(h).view(B, T, d.KH, d.hd).transpose(1, 2)
        pk, pw = (pre[s, :, i].view(B, K, d.KH, d.hd).transpose(1, 2) for s in (0, 1))
        o = F.scaled_dot_product_attention(u, torch.cat([pk, k], 2), torch.cat([pw, w], 2), attn_mask=whole)
        x = x + a.o_proj(o.reshape(B, d.H, T, d.hd).transpose(1, 2).reshape(B, T, -1))
        return x + L.mlp(L.post_attention_layernorm(x))
    q.words.feats = feats
    try:
        x = d.emb(ids)
    finally:
        q.words.feats = None
    if marks:
        z, size = torch.tensor(marks, device=D), len(q.v.block)
        x = x.index_put((z[:, :1].expand(-1, size), z[:, 1:2] + torch.arange(size, device=D)), q.tag(z[:, 2], 0)[:, None].expand(-1, size, -1).to(x.dtype), accumulate=True)
    for i, L in enumerate(d.layers):
        x = checkpoint(block, x, i, L, use_reentrant=False) if torch.is_grad_enabled() else block(x, i, L)
    s = torch.tensor(spots, device=D)
    return d.norm(x[s[:, 0], s[:, 1]])


def asked_name(q, p):
    """exp287, `again`: the name in the question of a page, which the answer writes once more before its second direction; None on pages without names"""
    if not getattr(q, 'again', False):
        return None
    names = {p['s'][i - 1] for i in blocks(q.v, p['s'])} - {q.v.bos}
    return next((t for t in p['s'][p['ask']:] if t in names), None)


@torch.no_grad()
def answers(q, prog, pages, feats, turn=None, early=False, room=14000):
    """exp285_page.answers with the arm's numbers. pages: dict(s: ids up to the question's last token, ask, pics, goal, base: numbers or None). Greedy; `goal` and the name are only first guesses that save passes.
    With `again` the fourth token is a name, chosen from the whole vocabulary; q.wrote holds it"""
    out, todo = [None] * len(pages), sorted(range(len(pages)), key=lambda i: len(pages[i]['s']))
    name = [asked_name(q, p) for p in pages]
    q.wrote = [None] * len(pages)
    told = [[q.say[t] for t in ([0] * (2 * A) if p['goal'][0] > 9 else p['goal'][:2 * A])] for p in pages]
    told = [t if w is None else t[:A] + [w] + t[A:] for t, w in zip(told, name)]
    say = torch.tensor(q.say, device=D)
    worn = [dress(q, p['s'], p['ask'], p.get('base')) for p in pages]
    while todo:
        left, c = [], 0
        while c < len(todo):
            some = todo[c:c + 64]
            while len(some) > 1 and len(some) * (len(pages[some[-1]]['s']) + 2 * A + 1) > room:
                some.pop()
            c += len(some)
            rows = []
            for i in some:
                s, n = pages[i]['s'] + told[i][:-1], len(pages[i]['s'])
                at, slots = worn[i]
                rows.append([(s, at + [at[-1] + 1 + j for j in range(len(told[i]) - 1)], range(n - 1, len(s)), slots)])
            h = hidden(q, [prog] * len(some), rows, feats[[f for i in some for f in pages[i]['pics']]], turn, early, [pages[i].get('blind') for i in some])
            z = F.linear(h.float(), q.head)
            first = torch.zeros(len(z), dtype=torch.bool, device=D)
            size = [len(told[i]) for i in some]
            start = [sum(size[:k]) for k in range(len(size))]
            first[start] = True
            z[~first, 10] = -1e9
            pick = say[z.argmax(-1)]
            spot = [a + A for a, i in zip(start, some) if name[i] is not None]
            if spot:
                pick[spot] = F.linear(h[spot], q.v.dec.head.weight).argmax(-1)
            pick = pick.tolist()
            for i, a in zip(some, start):
                y = pick[a:a + len(told[i])]
                if y[0] == q.say[10]:
                    out[i] = [10] * (2 * A)
                elif y == told[i]:
                    if name[i] is not None:
                        q.wrote[i] = y.pop(A)
                    out[i] = [q.say.index(t) for t in y]
                else:
                    j = next(j for j in range(len(y)) if y[j] != told[i][j])
                    told[i] = told[i][:j] + y[j:]
                    left.append(i)
        todo = left
    return out


@torch.no_grad()
def grade(q, prog, pages, sc, feats, **k):
    """one row a page; what was read, what stood there, and what stood in the other pictures, so that the KIND of error can be counted afterwards"""
    out = []
    for p, d in zip(pages, answers(q, prog, pages, feats, **k)):
        i = p['of']
        side = sc[i][0].shape[:2]
        far = P.off(d, sc[i][2], sc[i][3], side) if sc[i][2] >= 0 else None
        ok = d[0] == 10 if far is None else far <= 2
        rest = [P.goal(sc[j][2], sc[j][3]) for j in p['pics'] if j != i]
        other = any(sc[j][2] >= 0 and P.off(d, sc[j][2], sc[j][3], side) <= 3 for j in p['pics'] if j != i)
        out.append(dict(ok=ok, there=far is not None, off=far, pic=p['pic'], ask=p['ask'] if p.get('base') is None else p['base'][p['ask']], length=len(p['s']), many=len(p['pics']), read=d, of=i, other=other and not (far is not None and far <= 2),
                        goal=P.goal(sc[i][2], sc[i][3]), rest=rest, first=p['pics'].index(i)))
    if getattr(q, 'again', False):
        for x, p, w in zip(out, pages, q.wrote):
            x['name'] = None if w is None else w == asked_name(q, p)
    return out


# ---- pages
def forms(rng):
    return P.FORMS[0] if rng.random() < .55 else rng.choice(P.FORMS[1:])


def short(q, rng, read, extra=(), spread=FAR, form=None, slack=None, gap=True):
    """read: (number of its features, digits). -> dict(s, base, pics, ask, answer, pic); with the answer still to be written as ('say', digit)"""
    m, B = q.m, len(q.v.block)
    pics, names = [read[0], *extra], rng.sample(range(R.NC), 1 + len(extra))
    order = rng.sample(range(len(pics)), len(pics))
    k, line = len(pics), P.question(m, names[0], form or forms(rng))
    room = FAR - (B + 2) * k - 2 - len(line) - 2 * A
    for _ in range(10000):
        z = slack or sorted(rng.randint(0, int(min(room, spread))) for _ in range(k + 1))
        put, b = [2 + (B + 2) * j + z[j] for j in range(k)], 2 + (B + 2) * k + z[k]
        if not gap or all(P.outside(a, B + 1) for a in put) and P.outside(b, len(line) + 2 * A):
            break
    else:
        raise RuntimeError('no places')
    s, base = [q.v.bos], [0]
    for a, j in zip(put, order):
        s += [m.word[names[j]]] + q.v.block + [m.nl]
        base += range(a - 1, a + B + 1)
    ask = len(s)
    s, base = s + line, base + [b + i for i in range(len(line))]
    return dict(s=s, base=base, pics=[pics[j] for j in order], ask=ask, answer=len(s), pic=put[order.index(0)], goal=read[1], of=read[0])


def pieces(rng):
    """1 to 40 pieces of text; half the time near ones are as common as far ones"""
    return rng.randint(1, 40) if rng.random() < .5 else min(40, int(math.exp(rng.uniform(0, math.log(41)))))


def real(q, rng, prog, read, extra=(), form=None, before=None, between=None, gap=True):
    m, B = q.m, len(q.v.block)
    pics = [read[0], *extra]
    for _ in range(200):
        names = P.page_names(rng, prog, len(pics))
        order, text, line = rng.sample(range(len(pics)), len(pics)), P.stream(m, rng, prog, names), P.question(m, names[0], form or forms(rng))
        s, at = [q.v.bos], []
        for j in order:
            for _ in range((pieces(rng) if before is None else before) if not at else rng.choice([0, 0, 1, 2, 5, 10])):
                s += next(text)
            at.append(len(s) + 1)
            s += [m.word[names[j]]] + q.v.block + [m.nl]
        for _ in range(pieces(rng) if between is None else between):
            s += next(text)
        if not gap or all(P.outside(a, B + 1) for a in at) and P.outside(len(s), len(line) + 2 * A):
            break
    else:
        raise RuntimeError('no page outside the gap')
    ask = len(s)
    return dict(s=s + line, base=None, pics=[pics[j] for j in order], ask=ask, answer=ask + len(line), pic=at[order.index(0)], goal=read[1], of=read[0])


def old(q, i, d):
    p = P.old_page(q, i, d)
    return dict(p, base=None, answer=len(p['s']), of=i)


def write(q, p):
    """the page with its answer, dressed for the arm -> (ids, numbers, places asked for, slots)"""
    d = p['goal']
    say = [q.say[t] for t in d] if d[0] < 10 else [q.say[10]]
    name = asked_name(q, p)
    if name is not None and len(say) > 1:
        say = say[:A] + [name] + say[A:]
    s, n = p['s'] + say + [q.m.nl], len(p['s'])
    base = p['base'] and p['base'] + [p['base'][-1] + 1 + j for j in range(len(say) + 1)]
    at, slots = dress(q, s, p['ask'], base, n)
    return s, at, list(range(n - 1, n - 1 + len(say))), slots


def practice(q, rng, single, shared, spread, room=2600):
    """one step: 5 readings on the old page, 13 + 4 to 8 moved ones, one a page; half the moved pages short, about a third with two or three pictures. -> readings, rows [(program, pages)]"""
    reads, moved = [s[:4] for s in single], []
    for i in range(P.OLD, len(single)):
        moved.append((i, rng.sample([j for j in range(len(single)) if j != i], rng.randint(1, 2)) if rng.random() < .2 else []))
    for img, things in shared:                                     # the same picture looked at for different things: only the name tells them apart
        ids = list(range(len(reads), len(reads) + rng.randint(2, 4)))
        reads += [(img, *t) for t in rng.sample(things, len(ids))]
        moved += [(i, rng.sample([j for j in ids if j != i], min(len(ids) - 1, rng.randint(1, 2))) if rng.random() < .6 else []) for i in ids]
    d = [P.goal(x, y) for _, _, x, y in reads]
    rows, p, now, used = [], R.draw(rng, 90), [], 0
    for i, extra in moved:
        g = short(q, rng, (i, d[i]), extra, spread) if rng.random() < .5 else real(q, rng, p, (i, d[i]), extra)
        if used + len(g['s']) > room and now:
            rows.append((p, now))
            p, now, used = R.draw(rng, 90), [], 0
        now.append(g); used += len(g['s'])
    rows.append((p, now))
    size = lambda r: sum(len(x['s']) for x in r[1])
    for i in range(P.OLD):
        min(rows, key=size)[1].append(dict(old(q, i, d[i]), old=True))
    return reads, sorted(rows, key=size)


def inspect(q, reads, rows, show=0):
    """works labels, names and places out again from the finished ids; fails if one is wrong. -> counts"""
    m, v, B, n, shown = q.m, q.v, len(q.v.block), dict(pages=0, short=0, several=0, digits=0), 0
    for _, row in rows:
        for g in row:
            s, at, ask, slots = write(q, g)
            there, a = blocks(v, s), g['ask']
            assert len(there) == len(g['pics']) and len(s) == len(at)
            want = P.goal(*reads[g['of']][2:4])
            want = [q.say[t] for t in (want if want[0] < 10 else [10])]
            if getattr(q, 'again', False) and not g.get('old') and len(want) > 1:
                want = want[:A] + [s[there[g['pics'].index(g['of'])] - 1]] + want[A:]
            assert [s[i + 1] for i in ask] == want
            n['digits'] += len(ask)
            if g.get('old'):
                assert at[:len(g['s'])] == list(range(len(g['s'])))
                continue
            word = set(m.word)
            asked = [t for t in s[a:g['answer']] if t in word]
            mine = [i for i in there if s[i - 1] == asked[0]]
            assert len(asked) == 1 and len(mine) == 1 and g['pics'][there.index(mine[0])] == g['of'] and max(there) < a
            real_at = g['base'] or list(range(len(s)))
            assert real_at[mine[0]] == g['pic'] and all(P.outside(real_at[i], B) for i in there) and P.outside(real_at[a], g['answer'] - a + 2 * A)
            if q.arm == 'restart':
                assert all(at[i:i + B] == list(range(1, B + 1)) for i in there) and at[g['answer']] == 3 + B and at[g['answer'] - 1] == 2 + B
            elif g['base'] is None:
                assert at == list(range(len(s)))
            assert [z[:2] for z in slots] == ([(i, at[i] - 1) for i in there] if q.arm == 'beside' else [])
            n['pages'] += 1; n['short'] += g['base'] is not None; n['several'] += len(there) > 1
            if shown < show and len(s) < 420:
                shown += 1
                print('PAGE', [f'{v.tok.decode([t])!r}@{round(x, 1)}' for t, x in zip(s, at) if t != v.IMG], 'slots', slots, flush=True)
    return n
