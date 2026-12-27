"""exp306: the field of view finished. exp299_field.py (copied; its page, practice, scoring and draw unchanged) going on from a kept checkpoint, with a practice mix that holds empty fields, thin lines and, if step 0 asks for it, dark things.
    <text by the piece> <label> look small rows 0 9 1 4 cols 0 0 7 9 [picture: start, 64 tokens, end] Place: 4 1 2 1 1 0        nothing with the words inside the field: ... Place: none
Trained, as in exp299: the reader's 16 slots (.004), the encoder's slots and parts and the field's 72 parts (.01), 24 cases a step; the rates of exp299's second stage, stretched over all the steps.
Python adds up the parts, inserts picture and question, and grades. Nothing is cropped, painted or masked: on game frames the model gets the whole frame and the band's numbers, which are fixed constants.
Args: name steps seed batch from=<checkpoint under work/kept> mix=<old|new|newdark> [commit=<id>] [few]     the same command goes on: practice, scoring at SCORE_AT, at the end the game frames
    steps 0      no practice: the checkpoint on exp299's 2,000 cases (must give results/exp299/enc.json's answers again) and on the new ones
    mix  old     exp299's practice (the control for the steps). new: `none` 30% (seven in ten empty fields with a twin next to the field, the others with none), lines across the field in 40%. newdark: and dark things on light ground in 25%
Tests: exp299's own 2,000 cases, and 1,000 new ones (NEWGROUPS) with 600 controls (the same cases with their lines not painted). Cases: wsp/looks.py field(). Tables: scripts/exp306_table.py (on the Mac)."""
import json, pickle, random, resource, sys, time
from multiprocessing import Pool
from pathlib import Path
ARGS = sys.argv[1:]
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import wsp.looks as K
name, STEPS, SEED, B = ARGS[0], int(ARGS[1]), int(ARGS[2]), int(ARGS[3])
FROM, MIX, COMMIT = (next((a[len(k):] for a in ARGS if a.startswith(k)), None) for k in ('from=', 'mix=', 'commit='))
FEW, TRY = 'few' in ARGS, 'try' in name
assert FROM and (STEPS == 0 or MIX in ('old', 'new', 'newdark'))
PRACTICE = dict(old={}, new=dict(none=.3, none_near=.7, lines=.4), newdark=dict(none=.3, none_near=.7, lines=.4, dark=.25)).get(MIX)
from pal_work import KEPT, SCRATCH
OUT, SCR, KEEP = Path('results/exp306'), SCRATCH / 'exp306', KEPT
GEN = __import__('hashlib').md5(Path(K.__file__).read_bytes()).hexdigest()[:8]      # the generator's own hash: test cases made by another wsp/looks.py are never taken for these
TEST, DRAW = SCR / f'{"few" if FEW else "test"}-{GEN}.pkl', 0             # DRAW: the one seed set before every scoring pass (the order of the program's slots is drawn from `random`), the same for every arm, step and for look3000
READ = 2000 if STEPS == 6000 else STEPS // 3
SCORE_AT = [2000, 4000, 6000] if STEPS == 6000 else [READ, STEPS]
BEFORE, ROWS = [0, 2, 5, 10, 10, 15, 25, 40], 8                    # pieces of text before the look in practice (scored at 10); programs a step
GROUPS = [('field', 'practised', 1000, dict(plain=0., pairs='practised')), ('field', 'unseen', 400, dict(plain=0., pairs='unseen')),
          ('plain wide', 'practised', 200, dict(plain=1., wide=1., pairs='practised')), ('plain wide', 'unseen', 100, dict(plain=1., wide=1., pairs='unseen')),
          ('plain old', 'practised', 200, dict(plain=1., wide=0., pairs='practised')), ('plain old', 'unseen', 100, dict(plain=1., wide=0., pairs='unseen'))]
NEWKNOBS = dict(pairs='practised', plain=0., none=.3, none_near=.7)
NEWGROUPS = [('line', 'new', 300, dict(NEWKNOBS, lines=1.)), ('held line', 'new', 300, dict(NEWKNOBS, lines=1., line_set='held')), ('dark', 'new', 200, dict(NEWKNOBS, dark=1.)), ('neither', 'new', 200, NEWKNOBS)]
CONTROLS = [(g + ' hidden', 'new', n, dict(k, hide=True)) for g, s, n, k in NEWGROUPS[:2]]                  # the same seeds with the lines not painted, in the same order as their group
# The bands on game frames: constants a program would hold, from the games' layout, never from the place of the thing asked for.
WHOLE = (0, 79)
LANES = [(K.code(24 + 16 * i, 210), K.code(39 + 16 * i, 210)) for i in range(10)]      # Freeway: lane i is rows 24 + 16 i to 39 + 16 i (its car's ten rows start at 27 + 16 i, exp298_free.TOPS)
CHICKEN = (K.code(40, 160), K.code(55, 160))                       # Freeway: the player's chicken walks up columns 40 to 55 (exp298_free.label)
PADDLE = (K.code(138, 160), K.code(147, 160))                      # Pong: the player's paddle stands at columns 140 to 143
clock = time.time()
took = lambda: round(time.time() - clock)
pc = lambda x: round(100 * float(np.mean(x)), 1) if len(x) else None


# ---- cases
def bag(words):
    b = np.zeros(len(K.PARTS), np.float32)
    b[[K.PARTS.index(w) for w in words]] = 1
    return b


def fbag(rows, cols):
    """the field's 72 parts: for each side (top, bottom, left, right) one of 8 for the image token and one of 10 for the step inside it"""
    b = np.zeros(72, np.float32)
    for s, n in enumerate((*rows, *cols)):
        b[18 * s + n // 10] = b[18 * s + 8 + n % 10] = 1
    return b


def pack(c, **more):
    q, tr, th = c['q'], c['truth'], {t['id']: t for t in c['things']}
    H, W = c['info']['H'], c['info']['W']
    T = th[tr['target']] if tr['target'] is not None else None
    cell = lambda b: int((b[1] + b[3]) / 2 * 8 / H) * 8 + int((b[0] + b[2]) / 2 * 8 / W)
    return dict(img=c['now'], bt=bag(q['target']), bf=fbag(q['rows'], q['cols']), H=H, W=W, words=q['target'], rows=q['rows'], cols=q['cols'], line=c['line'], seed=c['info']['seed'],
                t=T and [float(T['box'][0] + T['box'][2]) / 2, float(T['box'][1] + T['box'][3]) / 2], ts=T and [float(T['box'][2] - T['box'][0]), float(T['box'][3] - T['box'][1])],
                twins=[[float(v) for v in th[i]['box']] for i in tr['twins']], cells=sorted({cell(th[i]['box']) for i in tr['twins']} | ({cell(T['box'])} if T else set())),
                twin_off=tr['twin_off'], depth=tr['depth'], others=[[float(v) for v in t['box']] for t in c['things'] if not t['gone'] and t['id'] != tr['target'] and t['id'] not in tr['twins'] and t['role'] != 'line'],      # for sorting wrong answers
                thrown=c['info'].get('line_fits', 0), **{k: v for k, v in c['flags'].items() if k != 'twins'}, **more)


def one(arg):
    g, seed = arg
    if g == 'train':
        return pack(K.field(seed, pairs='practised', **PRACTICE), set='practised', group='train')
    group, kind, _, knobs = (GROUPS + NEWGROUPS + CONTROLS)[g]
    return pack(K.field(seed, **knobs), set=kind, group=group)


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


meta = lambda c: {k: v for k, v in c.items() if k not in ('img', 'bt', 'bf')}
on = lambda p, m, s: p is not None and abs(p[0] - m[0]) <= s[0] / 2 + 1 and abs(p[1] - m[1]) <= s[1] / 2 + 1
on_box = lambda p, b: on(p, [(b[0] + b[2]) / 2, (b[1] + b[3]) / 2], [b[2] - b[0], b[3] - b[1]])


def brief(rows):
    """a few figures to watch (cases joined with their answers); the tables are exp299_table.py's"""
    f = [r for r in rows if not r['group'].startswith('plain')]
    tw = [r for r in f if r['t'] and r['twins']]
    out = dict(n=len(rows), twinned=len(tw), on_target=pc([on(r['st'], r['t'], r['ts']) for r in tw]), within_2=pc([r['st'] is not None and max(abs(r['st'][0] - r['t'][0]), abs(r['st'][1] - r['t'][1])) <= 2 for r in tw]),
               on_a_twin=pc([not on(r['st'], r['t'], r['ts']) and any(on_box(r['st'], b) for b in r['twins']) for r in tw]), none_with_target=pc([r['st'] is None for r in tw]),
               none_when_empty=pc([r['st'] is None for r in f if not r['t']]), forced=pc([r['forced'] > 0 for r in rows]))
    for g in ('plain wide', 'plain old'):
        z = [r for r in rows if r['group'] == g and r['t']]
        out[g + ' within 2'] = pc([r['st'] is not None and max(abs(r['st'][0] - r['t'][0]), abs(r['st'][1] - r['t'][1])) <= 2 for r in z])
    return out


def test_cases():
    SCR.mkdir(parents=True, exist_ok=True)
    if not TEST.exists():
        pool = Pool(3)
        cases = pool.map(one, [(g, (299000000 if g < 6 else 306000000) + (g if g < 10 else g - 4) * 100000 + i) for g, x in enumerate(GROUPS + NEWGROUPS + CONTROLS) for i in range(x[2] // (25 if FEW else 1))], 20)
        pool.terminate()
        TEST.write_bytes(pickle.dumps(cases))
        print('test cases made', len(cases), 'seconds', took(), flush=True)
    TEST.touch()
    return pickle.loads(TEST.read_bytes())


def games():
    """whole recorded frames of two games as cases, each with the words and the fixed band of what is asked. The truth stays in the records (results/exp298/free-record.json, results/exp291/whole-record.json)"""
    n = 12 if FEW else 600
    free, frames = json.loads(Path('results/exp298/free-record.json').read_text())['rows'][:n], np.load('results/exp298/free-frames.npz')['frames']
    pong, pics = json.loads(Path('results/exp291/whole-record.json').read_text())[:n], np.load('results/exp291/whole-frames.npz')['frames']
    case = lambda img, words, rows, cols, **more: dict(img=img, bt=bag(words), bf=fbag(rows, cols), H=img.shape[0], W=img.shape[1], words=words, rows=rows, cols=cols, **more)
    return {'freeway car': [case(frames[r['frame']], ['small'], LANES[l], WHOLE, frame=r['frame'], lane=l) for r in free for l in range(10)],
            'freeway chicken': [case(frames[r['frame']], ['yellow', 'small'], WHOLE, CHICKEN, frame=r['frame']) for r in free],
            'pong paddle': [case(pics[r['frame']], ['green', 'tall'], WHOLE, PADDLE, frame=r['frame']) for r in pong]}


# ---- the model (exp294_gap's, with one group of encoder slots and the field's parts)
import exp288_page as H
from exp288_page import P, R, E, J, torch, F, D, load
from torch.utils.checkpoint import checkpoint
from exp284_joint import fix
from exp271_model import ROOT
BAND, CK = E.BAND, KEEP / 'exp288/look3000.pt'


def encoder():
    """the checkpoint this run goes on from -> vis, visp (shared slots and the 23 parts), fld (the field's 72 parts), and the reader's slots"""
    old = load(KEEP / f'{FROM}.pt')
    return {k: old[k].float() for k in ('vis', 'visp', 'fld')}, old['lm'].float()


def look1(q, e, cs, words=True):
    """the pictures of cases cs through the encoder with the parts their words name and, if the arm has them, the parts of their field. words=False: the shared slots only. -> 64 image tokens each"""
    T = lambda k: torch.tensor(np.array([c[k] for c in cs]), device=D)
    x, net, b = q.grid([c['img'] for c in cs]), q.v.vision, len(cs)
    w = e['vis'][None].expand(b, *e['vis'].shape)
    if words:
        w = w + torch.einsum('bp,pakld->bakld', T('bt'), e['visp'])
        if e['fld'] is not None:
            w = w + torch.einsum('bp,pakld->bakld', T('bf'), e['fld'])
    with torch.no_grad():
        h = net.embeddings(pixel_values=x, patch_attention_mask=torch.ones(b, 32, 32, dtype=torch.bool, device=D))

    def one_layer(h, i, layer, w):
        if i not in BAND:
            return layer(h, attention_mask=None)
        n, a, y = i - BAND[0], layer.self_attn, layer.layer_norm1(h)
        k, u = (torch.cat([(q.vi[i, j] + q.vs[i, j] * w[:, n, j]).to(y.dtype), f(y)], 1) for j, f in enumerate((a.k_proj, a.v_proj)))
        qq, k, u = (t.reshape(b, -1, 12, 64).transpose(1, 2) for t in (a.q_proj(y), k, u))
        h = h + a.out_proj(F.scaled_dot_product_attention(qq, k, u).transpose(1, 2).reshape(b, -1, 768))
        return h + layer.mlp(layer.layer_norm2(h))
    for i, layer in enumerate(net.encoder.layers):
        h = checkpoint(one_layer, h, i, layer, w, use_reentrant=False) if torch.is_grad_enabled() and i >= BAND[0] else one_layer(h, i, layer, w)
    return q.v.conn(net.post_layernorm(h))


@torch.no_grad()
def seen(q, e, cases, **how):
    return torch.cat([look1(q, e, cases[c:c + 16], **how) for c in range(0, len(cases), 16)])


def head(q, rng, prog, c, before, numbers=True):
    """the page up to the question: pieces of text, a label, the look line (words, then the four numbers), the picture, `Place:` -> tokens, first token of the picture"""
    m, v = q.m, q.v
    text, s = P.stream(m, rng, prog, []), [v.bos]
    for _ in range(before):
        s += next(text)
    s += [m.lab[rng.choice([l for l in range(R.NL) if l not in prog['labels']])], m.look] + [t for w in c['words'] for t in v.enc(' ' + w)]
    if numbers:
        two = lambda n: [q.say[n // 10], q.say[n % 10]]
        s += q.w_rows + two(c['rows'][0]) + two(c['rows'][1]) + q.w_cols + two(c['cols'][0]) + two(c['cols'][1])
    return s + v.block + q.place, len(s)


def wanted(q, c):
    return [q.m.none] if c['t'] is None else [q.say[d] for d in P.goal(c['t'][0] / c['W'], c['t'][1] / c['H'])]


def allowed(q, told):
    """the tokens the next word of an answer is chosen from; None when the answer is finished (`none`, or six digits)"""
    return None if told[:1] == [q.m.none] or len(told) == 6 else q.say if not told else q.say[:10]


def packs(order, size, room=9000):
    """batches of up to 48 pages, shortest first, of at most `room` tokens with the padding (exp288_page.settle's rule)"""
    c = 0
    while c < len(order):
        some = order[c:c + 48]
        while len(some) > 1 and len(some) * size(some[-1]) > room:
            some.pop()
        c += len(some)
        yield some


@torch.no_grad()
def write(q, heads, feats, prog, rule):
    """greedy answers, a word at a time, each the best of the allowed ones -> tokens, how many of them were not the best word of the whole vocabulary"""
    n = len(heads)
    told, forced, live = [[] for _ in range(n)], [0] * n, list(range(n))
    while live:
        live.sort(key=lambda i: len(heads[i][0]))
        for some in packs(live, lambda i: len(heads[i][0]) + 6):
            pages = [dict(s=heads[i][0] + told[i], pics=[(heads[i][1], len(heads[i][0]) + len(told[i]) - 1)], spots=[len(heads[i][0]) + len(told[i]) - 1]) for i in some]
            z = F.linear(H.hidden(q, [prog] * len(some), [[g] for g in pages], feats[some], rule, False), q.full).float()
            best = z.argmax(-1).tolist()
            for j, i in enumerate(some):
                al = allowed(q, told[i])
                pick = al[int(z[j, al].argmax())]
                forced[i] += pick != best[j]
                told[i].append(pick)
        live = [i for i in live if allowed(q, told[i]) is not None]
    return told, forced


def parse(q, c, t):
    if t[0] == q.m.none:
        return dict(st=None, digits=None)
    d = [q.say.index(x) for x in t]
    val = lambda d: (d[0] * 10 + d[1] + (d[2] + .5) / 4) / 80
    return dict(st=[val(d[:3]) * c['W'], val(d[3:]) * c['H']], digits=d)


def ready():
    q = H.Look(load(CK))
    ck = torch.load(CK, map_location='cpu', weights_only=True)
    q.w_rows, q.w_cols = q.v.enc(' rows'), q.v.enc(' cols')
    assert len(q.say) == 11 and q.say[10] == q.m.none and len(set(q.say)) == 11
    return q, tuple(ck['rule']), fix(json.loads((ROOT / 'naming-pong.json').read_text())['program'])


def answers(q, e, cs, game, rule, before=10, first=0, own=False, **how):
    """the model's answers on cases cs, on exp294's page with `before` pieces of text (own: on look3000's own page, the question alone, as exp291 and exp298 asked)"""
    out = []
    random.seed(DRAW)
    for c0 in range(0, len(cs), 1500):
        part = cs[c0:c0 + 1500]
        heads = [(q.ask, 1)] * len(part) if own else [head(q, random.Random(2990000 + first + c0 + i), game, c, before, **how) for i, c in enumerate(part)]
        told, forced = write(q, heads, seen(q, e, part, words=True), game, rule)
        out += [dict(parse(q, c, t), forced=f) for c, t, f in zip(part, told, forced)]
    return out


# ---- practice
def main():
    OUT.mkdir(parents=True, exist_ok=True); SCR.mkdir(parents=True, exist_ok=True)
    out, home = OUT / f'{name}.json', SCR if TRY else KEEP / 'exp306'
    home.mkdir(exist_ok=True)
    if not TRY:
        (home / 'README.md').write_text('exp306: the field of view finished. The reader\'s 16 slots in the language model, the encoder\'s slots and parts and the field\'s 72 parts (lm, vis, visp, fld) on frozen SmolVLM, gone on from '
                                        'exp299/enc.pt for 6,000 steps. field.pt: practice with 30% `none`, thin lines across the field and perhaps dark things (args and mix in the file); old.pt: the control, exp299\'s practice. '
                                        'Everything else is exp288/look3000.pt. scripts/exp306_field.py. See notes/log-two-languages.md, exp306.\n')
    ck = home / f'{name}.pt'
    res = json.loads(out.read_text()) if out.exists() else dict(args=ARGS, arm='enc', start=FROM, mix=MIX, practice=PRACTICE, commit=COMMIT, draw=DRAW, generator=GEN, at={}, watch={}, text={}, games={}, bands=dict(lanes=LANES, chicken=CHICKEN, paddle=PADDLE))
    assert res['draw'] == DRAW and res['generator'] == GEN and res['args'][:4] == ARGS[:4] and res['start'] == FROM and res['mix'] == MIX, 'this name was scored with another draw, generator or arguments: use a new name'
    if res.get('done'):
        return print('DONE')
    done = torch.load(ck, map_location=D, weights_only=True) if ck.exists() else None
    begin = done['step'] if done else 0
    cases = test_cases()
    q, rule, game = ready()
    e, reader = encoder()
    q.lm.data.copy_(reader)
    tune = [torch.nn.Parameter(e[k]) for k in ('vis', 'visp', 'fld') if e[k] is not None]
    e.update(zip(('vis', 'visp', 'fld'), tune))
    trace = []
    if done:
        q.lm.data.copy_(done['lm'])
        for k in ('vis', 'visp', 'fld'):
            if e[k] is not None:
                e[k].data.copy_(done[k])
        trace = done['trace']
    if 'cases' not in res:
        res['cases'] = [meta(c) for c in cases]

    def optimiser(stage):
        return torch.optim.Adam([dict(params=[q.lm], top=.004 if stage else .006, lr=0.), dict(params=tune, top=.01, lr=0.)])
    rate = lambda j, n: min(1, (j + 1) / 30) * min(1, 2.5 * (1 - j / max(n, 1)) + .03)

    def save(i, stage, opt):
        torch.save(dict(lm=q.lm.data, opt=opt.state_dict() if opt else None, stage=stage, step=i, trace=trace, args=ARGS, start=FROM, mix=MIX, practice=PRACTICE, **{k: e[k].data for k in ('vis', 'visp', 'fld') if e[k] is not None}), ck.with_suffix('.tmp'))
        ck.with_suffix('.tmp').replace(ck)
        out.write_text(json.dumps(res, default=float))
    if (begin in SCORE_AT or STEPS == 0) and str(begin) not in res['at']:
        res['at'][str(begin)] = answers(q, e, cases, game, rule)
        for s in ('practised', 'unseen', 'new'):
            print('BRIEF', begin, s, brief([dict(c, **r) for c, r in zip(cases, res['at'][str(begin)]) if c['set'] == s]), 'seconds', took(), flush=True)
        out.write_text(json.dumps(res, default=float))
    last = begin == STEPS
    if STEPS == 0:
        res['done'] = True
        if not FEW:
            kept = json.loads(Path('results/exp299/enc.json').read_text())
            print('AGAIN exp299: cases the same', [c['line'] for c in kept['cases']] == [c['line'] for c in cases[:2000]], '| answers the same', sum(a['st'] == b['st'] for a, b in zip(res['at']['0'], kept['at']['6000'])), 'of 2000')
        out.write_text(json.dumps(res, default=float))
        return print('DONE')
    if begin == READ == 2000 and 'rule' not in res:               # the stop rule, read at step 2,000 on exp299's practised field cases: `none` on an empty field under 60 or on the thing meant under 70. Not for the control, which starts below it
        b = brief([dict(c, **r) for c, r in zip(cases, res['at']['2000']) if c['set'] == 'practised'])
        res['rule'] = dict(on_target=b['on_target'], none=b['none_when_empty'], stopped=MIX != 'old' and (b['on_target'] < 70 or b['none_when_empty'] < 60))
        print('STOP RULE at 2,000: on the thing meant', b['on_target'], 'none on an empty field', b['none_when_empty'], '-> stopped' if res['rule']['stopped'] else '-> goes on', flush=True)
    if last or res.get('rule', {}).get('stopped'):
        if last:                                                   # the end: a piece a time, saved, the same command goes on
            some = [c for c in cases if c['group'] == 'field' and c['set'] == 'practised'][:40 if FEW else 400]
            for before in (0, 40):
                if str(before) not in res['text']:
                    res['text'][str(before)] = answers(q, e, some, game, rule, before=before)
                    print('TEXT', before, 'pieces', brief([dict(c, **r) for c, r in zip(some, res['text'][str(before)])]), 'seconds', took(), flush=True)
            if 'bare' not in res:                                  # the old line, no numbers on the page and none in the encoder: is a plain look still read?
                plain = [dict(c, bf=np.zeros(72, np.float32)) for c in cases if c['group'].startswith('plain')]
                res['bare'] = answers(q, e, plain, game, rule, numbers=False)
                print('BARE', brief([dict(c, **r) for c, r in zip(plain, res['bare'])]), 'seconds', took(), flush=True)
            out.write_text(json.dumps(res, default=float))
            for what, cs in games().items():
                got = res['games'].setdefault(what, [])
                while len(got) < len(cs):
                    if took() > 300:
                        out.write_text(json.dumps(res, default=float))
                        return print('RESUME')
                    part = cs[len(got):len(got) + 1500]
                    got += [dict(r, **{k: c[k] for k in ('frame', 'lane') if k in c}) for c, r in zip(part, answers(q, e, part, game, rule, first=len(got)))]
                    print('GAME', what, len(got), 'of', len(cs), 'none', sum(r['st'] is None for r in got), 'seconds', took(), 'GPU', round(torch.cuda.max_memory_allocated() / 1e9, 1), flush=True)
        res['done'] = True
        save(begin, done['stage'], None)                           # the kept checkpoint, without the optimiser's state
        print('peak', resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, torch.cuda.max_memory_allocated(), took())
        return print('DONE')
    pool = Pool(3)
    train = ahead(pool, (('train', (SEED + 1) * 10 ** 7 + 6 * 10 ** 6 + i) for i in range(begin * B, STEPS * B)))
    cur, opt, per = None, None, B // ROWS
    kinds = ['first digit', 'the rest', 'none']
    for i in range(begin, STEPS):
        stage = 1                                                  # exp299's second stage, over all the steps
        if stage != cur:
            opt, cur = optimiser(stage), stage
            if done and i == begin and done['stage'] == stage and done['opt']:
                opt.load_state_dict(done['opt'])
        for g in opt.param_groups:
            g['lr'] = g['top'] * rate(i, STEPS)
        rng = random.Random(306 * 10 ** 6 + i + SEED * 10 ** 9)
        cs = [next(train) for _ in range(B)]
        opt.zero_grad(set_to_none=True)
        made = [look1(q, e, cs[c:c + 8]) for c in range(0, B, 8)]
        leaf = torch.cat(made).detach().requires_grad_()
        progs, rows, want, kind = [R.draw(rng, 90) for _ in range(ROWS)], [[] for _ in range(ROWS)], [], []
        for j, c in enumerate(cs):
            s, at = head(q, rng, progs[j // per], c, rng.choice(BEFORE))
            a = wanted(q, c)
            rows[j // per].append(dict(s=s + a, pics=[(at, len(s) + len(a) - 1)], spots=[len(s) - 1 + k for k in range(len(a))]))
            want += a
            kind += [2] if c['t'] is None else [0] + [1] * 5
        want, kind = torch.tensor(want, device=D), torch.tensor(kind, device=D)
        z = F.linear(H.hidden(q, progs, rows, leaf, rule, False), q.full).float()
        ce = F.cross_entropy(z, want, reduction='none')
        loss = ce.sum() / B / (6 / 1.7)
        loss.backward()
        torch.autograd.backward(made, list(leaf.grad.split([len(x) for x in made])))
        torch.nn.utils.clip_grad_norm_([q.lm] + tune, 1., error_if_nonfinite=True)
        opt.step()
        hit = (z.argmax(-1) == want).float()
        trace.append([ce.mean().item()] + [(hit[kind == k].mean().item() if (kind == k).any() else float('nan')) for k in range(len(kinds))] + [sum(len(g['s']) for r in rows for g in r)])
        del z, ce, loss
        if (i + 1) % 50 == 0 or i == begin:
            t = np.nanmean(np.array(trace[-50:]), 0)
            print(i + 1, 'stage', stage, 'loss a word', round(float(t[0]), 3), '| right %:', ', '.join(f'{k} {100 * x:.0f}' for k, x in zip(kinds, t[1:-1])), '| tokens a step', int(t[-1]),
                  'seconds', took(), 'GPU', round(torch.cuda.max_memory_allocated() / 1e9, 1), flush=True)
        if (i + 1) % 500 == 0 and (i + 1) not in SCORE_AT:
            some = [c for c in cases if c['group'] == 'field' and c['set'] == 'practised'][:40 if FEW else 300]
            res['watch'][str(i + 1)] = brief([dict(c, **r) for c, r in zip(some, answers(q, e, some, game, rule))])
            print('WATCH', i + 1, res['watch'][str(i + 1)], flush=True)
        if (i + 1) in SCORE_AT or time.time() - clock > 400:
            save(i + 1, stage, opt)
            print('stopped after step', i + 1); print('RESUME'); pool.terminate()
            return
    pool.terminate()


if __name__ == '__main__':
    main()
