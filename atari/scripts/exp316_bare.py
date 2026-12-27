"""exp316, step 3: the bare SmolVLM-256M-Instruct, as downloaded, is asked for the button. No prefix, no book, no slots; its own chat template, greedy. exp185_vision.py's class. Needs a GPU.
Args: <run> frames                        200 recorded frames a game (scripts/exp316_prep.py): every arm; results/exp316/<run>.json
      <run> play <game> <first> <count> <cap> <arm+arm+..>     live games, resumable; results/exp316/<run>.json
Arm = picture, phrasing, reading: `one-A-free`. Picture: one = the whole frame stretched to 512 by 512, as the PAL machine gets it; two = the frame of the decision before in front of it; tiles = the model's own processor (the frame cut into tiles, and the whole).
Reading: free = up to 8 new tokens, the first word without case and punctuation is the button if it is UP, DOWN or WAIT, else nothing is pressed; forced = the most probable of the three words at the answer's first place (first token, with and without a space, upper, capital and lower case).
What Python does: gives the frame and the question, turns the word into a button."""
import sys, time
clock, ARGS = time.time(), sys.argv[1:]
sys.argv = [sys.argv[0], 'budget=430']
import exp185_vision as V
from exp185_vision import torch, F, Image
from exp246_env import start
import json, pickle, re
from collections import Counter
from multiprocessing.pool import ThreadPool
from pathlib import Path
import numpy as np
OUT, WORDS = Path('results/exp316'), ('UP', 'DOWN', 'WAIT')
took = lambda: round(time.time() - clock)
HEAD = dict(pong='This is the Atari game Pong. You control the green paddle on the right. The ball is the small white square.',
            freeway='This is the Atari game Freeway. You control the yellow chicken on the left. Bring it to the top of the road without being hit by a car.')
ASK = dict(
    pong=dict(A=HEAD['pong'] + ' Which button do you press now: UP, DOWN or WAIT? Answer with one word.',
              B='Look at the small white ball and the green paddle on the right. To hit the ball, should the paddle move UP, move DOWN or WAIT? Answer with one word.',
              C='You are playing Pong with the green paddle on the right. Choose the best action. 1. WAIT 2. DOWN 3. UP. Answer with the word only.',
              D='This is the Atari game Pong. You control the green paddle on the right. Press UP if the ball is higher than your paddle, DOWN if it is lower, otherwise WAIT. Which button do you press now: UP, DOWN or WAIT? Answer with one word.'),
    freeway=dict(A=HEAD['freeway'] + ' Which button do you press now: UP, DOWN or WAIT? Answer with one word.',
                 B='Look at the yellow chicken on the left and the cars near it. To cross the road safely, should the chicken move UP, move DOWN or WAIT? Answer with one word.',
                 C='You are playing Freeway with the yellow chicken on the left. Choose the best action. 1. WAIT 2. DOWN 3. UP. Answer with the word only.',
                 D='This is the Atari game Freeway. You control the yellow chicken on the left. Press UP unless a car is about to hit the chicken; then WAIT. Which button do you press now: UP, DOWN or WAIT? Answer with one word.'))
TWO = 'The first picture is a moment earlier. '
PRESS = dict(pong=dict(UP=3, DOWN=4), freeway=dict(UP=2, DOWN=5))  # anything else: nothing


class Bare:
    pool = None

    def __init__(self):
        from transformers import AutoProcessor
        self.v = V.VLM()
        self.cid = [sorted({self.v.enc(s + w)[0] for s in ('', ' ') for w in (x, x.capitalize(), x.lower())}) for x in WORDS]
        assert not set(self.cid[0]) & set(self.cid[1]) | set(self.cid[1]) & set(self.cid[2]) | set(self.cid[0]) & set(self.cid[2])
        self.proc = AutoProcessor.from_pretrained(V.MODEL, revision=V.REVISION)
        self.end = self.v.tok.convert_tokens_to_ids('<end_of_utterance>')
        self.know, self.kept = {}, {}

    def grid(self, a):
        """exp283_look.Look.grid: nearest pixel, -1 to 1"""
        x = torch.tensor(np.stack(a), device=self.v.dev).permute(0, 3, 1, 2).float() / 127.5 - 1
        return F.interpolate(x, size=(512, 512), mode='nearest').to(self.v.dtype)

    @torch.no_grad()
    def see(self, x, few=48):
        out = []
        for c in range(0, len(x), few):
            y = x[c:c + few].to(self.v.dev, self.v.dtype)
            out.append(self.v.conn(self.v.vision(pixel_values=y, patch_attention_mask=torch.ones(len(y), 32, 32, dtype=torch.bool, device=self.v.dev)).last_hidden_state))
        return torch.cat(out)

    def cut(self, a, s):
        """as `tiles`, but the pixels stay whole numbers and are scaled to -1 .. 1 on the GPU: the same pixels in a fraction of the time (exp316_time.py)"""
        z = self.proc(text=s, images=[Image.fromarray(a)], return_tensors='pt', do_rescale=False, do_normalize=False)
        return z['input_ids'][0].tolist(), z['pixel_values'][0].to(torch.uint8).to(self.v.dev).float() / 127.5 - 1

    def tiles(self, a, q):
        """the model's own processor: ids with tiles, and the tiles' pixels"""
        s = self.proc.apply_chat_template([{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': q}]}], add_generation_prompt=True)
        z = self.proc(text=s, images=[Image.fromarray(a)], return_tensors='pt')
        assert bool(z.get('pixel_attention_mask', torch.ones(1)).all())
        return z['input_ids'][0].tolist(), z['pixel_values'][0]

    def ask(self, items, new, most=16000):
        """items: (ids, picture tokens [n, 64, 576]) -> text (new > 0) and forced word of each"""
        text, word, c = [], [], 0
        while c < len(items):
            some = items[c:c + max(1, most // max(len(i) for i, _ in items[c:]))]
            c += len(some)
            ids, feats = [i for i, _ in some], torch.cat([f for _, f in some])
            t, att, pos = self.v.batch(ids, 'left')                # exp185_vision's generate, its first pass used for both readings
            h, cache = self.v.dec.run(self.v.embed(t, feats), pos, None, att)
            p = self.v.dec.head(h[:, -1]).float().log_softmax(-1)
            word += [WORDS[k] for k in torch.stack([p[:, t].logsumexp(-1) for t in self.cid], 1).argmax(-1).tolist()]
            if new:
                nxt, out = p.argmax(-1), []
                for k in range(new):
                    out.append(nxt)
                    if k == new - 1 or bool(torch.stack([o == self.end for o in out]).any(0).all()):
                        break
                    att = torch.cat([att, torch.ones_like(att[:, :1])], 1)
                    h, cache = self.v.dec.run(self.v.dec.emb(nxt[:, None]), pos[:, -1:] + 1 + k, None, att, cache)
                    nxt = self.v.dec.head(h[:, -1]).float().argmax(-1)
                for o in torch.stack(out, 1).tolist():
                    s = self.v.tok.decode(o)
                    text.append(s.split('<end_of_utterance>')[0].split('<|im_end|>')[0])
        return text, word

    def items(self, kind, game, phrase, now, before=None, keep=None):
        q = (TWO if kind == 'two' else '') + ASK[game][phrase]
        if kind == 'tiles':
            if self.pool:
                s = self.proc.apply_chat_template([{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': q}]}], add_generation_prompt=True)
                z = self.pool.map(lambda a: self.cut(a, s), now)
            else:
                z = [self.tiles(a, q) for a in now]
            if keep is not None and keep in self.kept:
                f = self.kept[keep]
            else:
                f = self.see(torch.cat([p for _, p in z]))
                if keep is not None:
                    self.kept[keep] = f
            at, out = 0, []
            for i, p in z:
                out.append((i, f[at:at + len(p)])); at += len(p)
            return out
        ids = self.know.get((kind, game, phrase)) or self.know.setdefault((kind, game, phrase), self.v.chat(q, 2 if kind == 'two' else 1)[0])
        f = self.see(self.grid(now)) if type(now) is not torch.Tensor else now
        if kind == 'two':
            f = torch.stack([self.see(self.grid(before)), f], 1)
            return [(ids, x) for x in f]
        return [(ids, x[None]) for x in f]


def first(s):
    w = re.findall(r"[A-Za-z0-9']+", s)
    return w[0].upper() if w and w[0].upper() in WORDS else None


def frames(run):
    b, res, part = Bare(), {}, OUT / f'{run}.partial.json'
    if part.exists():
        res = json.loads(part.read_text())
    for game in ('pong', 'freeway'):
        rows, z = json.loads((OUT / f'bare-{game}.json').read_text()), np.load(OUT / f'bare-{game}.npz')
        now, before, right = z['now'], z['before'], [r['button'] for r in rows]
        if f'{game} tiles-D' in res:
            continue
        five = list(range(0, 200, 40))
        what = 'What is in this picture?'
        i = b.v.chat(what)[0]
        print(game, 'WHAT', [t for t in b.ask([(i, x[None]) for x in b.see(b.grid(now[five]))], 40)[0]], flush=True)
        s = b.proc.apply_chat_template([{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': what}]}], add_generation_prompt=True)
        print(game, 'our ids as the processor makes them without tiles', b.proc(text=s, images=[Image.fromarray(now[0])], do_image_splitting=False, return_tensors='pt')['input_ids'][0].tolist() == i)
        t = [b.tiles(a, what) for a in now[five[:2]]]
        print(game, 'WHAT, tiles', [len(p) for _, p in t], 'tokens', len(t[0][0]), b.ask([(i, b.see(p)) for i, p in t], 40)[0], flush=True)
        seen = b.see(b.grid(now))
        for kind, phrase in [('one', x) for x in 'ABCD'] + [('two', 'A')] + [('tiles', x) for x in 'ABCD']:
            if f'{game} {kind}-{phrase}' in res:
                continue
            if took() > 330:
                print('RESUME')
                return
            t0, text, word = time.time(), [], []
            for c in range(0, 200, 20):
                k = slice(c, c + 20)
                a, w = b.ask(b.items(kind, game, phrase, seen[k] if kind == 'one' else now[k], before[k], (game, c)), 8)
                text += a; word += w
            free = [first(x) for x in text]
            other = Counter(x.strip() for x, y in zip(text, free) if y is None).most_common(10)
            r = dict(legal=sum(x is not None for x in free) / 2, free=dict(Counter(map(str, free))), forced=dict(Counter(word)), free_right=sum(x == y or x is None and y == 'WAIT' for x, y in zip(free, right)) / 2, forced_right=sum(x == y for x, y in zip(word, right)) / 2, other=other,
                     buttons=dict(free=[x or 'nothing' for x in free], forced=word))
            res[f'{game} {kind}-{phrase}'] = r
            print('ARM', game, f'{kind}-{phrase}', {k: v for k, v in r.items() if k != 'buttons'}, 'ms a frame', round(5 * (time.time() - t0)), flush=True)
            part.write_text(json.dumps(res))
        print(game, 'our program, exact eyes', dict(Counter(right)), 'the best constant button agrees in', max(Counter(right).values()) / 2, flush=True)
        (OUT / f'{run}.json').write_text(json.dumps(res))
    part.unlink(missing_ok=True)
    print('peak', torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0, 'seconds', took()); print('DONE')


def play(run, game, seed0, count, cap, arms, last=0, stop=420):
    if arms[0].startswith('tiles'):
        Bare.pool = ThreadPool(4)
    name = f'{run}-{game}-{arms[0].split("-")[0]}'
    path, part, step = OUT / f'{name}.json', OUT / f'{name}.partial', dict(pong=2, freeway=4)[game]
    assert not path.exists(), 'give every run a new name'
    jobs = [(a, s) for a in arms for s in range(seed0, seed0 + count)]
    env = [start(game, s) for _, s in jobs]
    b, held, turn = Bare(), {}, 0
    if part.exists():
        rows, turn = pickle.loads(part.read_bytes())
        for i, (e, r) in enumerate(zip(env, rows)):
            if not r['done']:
                e.restoreState(r['emulator']); held[i] = r['shot']
    else:
        rows = [dict(arm=a, seed=s, score=0, plus=0, minus=0, frames=0, done=False, n=Counter(), other=Counter(), before=None) for a, s in jobs]

    def save():
        for e, r in zip(env, rows):
            if not r['done']:
                r['emulator'], r['shot'] = e.cloneState(include_rng=True), e.getScreenRGB().copy()
        new = part.with_suffix('.new'); new.write_bytes(pickle.dumps((rows, turn))); new.replace(part)
    turn0, t0, kept = turn, time.time(), time.time()
    while live := [i for i, r in enumerate(rows) if not r['done'] and r['frames'] < cap and (not last or turn < last)]:
        if turn == turn0 + 40 or turn % 250 == 0 and turn > turn0:
            print('turn', turn, 'ms a turn', round(1000 * (time.time() - t0) / (turn - turn0)), 'live', len(live), {a: [sum(r['plus'] for r in rows if r['arm'] == a), sum(r['minus'] for r in rows if r['arm'] == a)] for a in arms}, 'frames', max(r['frames'] for r in rows), 'seconds', took(), flush=True)
        if turn > turn0 and time.time() - clock > stop:
            save(); print('ms a turn', round(1000 * (time.time() - t0) / (turn - turn0))); print('RESUME'); return
        if turn > turn0 and time.time() - kept > 100:
            save(); kept = time.time()
        shots = {i: held.pop(i) if i in held else env[i].getScreenRGB().copy() for i in live}
        say = {}
        one = [i for i in live if not rows[i]['arm'].startswith('tiles')]
        seen = dict(zip(one, b.see(b.grid([shots[i] for i in one])))) if one else {}
        for a in arms:
            mine = [i for i in live if rows[i]['arm'] == a]
            if not mine:
                continue
            kind, phrase, how = a.split('-')
            was = [shots[i] if rows[i]['before'] is None else rows[i]['before'] for i in mine]
            z = b.items(kind, game, phrase, torch.stack([seen[i] for i in mine]) if kind != 'tiles' else [shots[i] for i in mine], was)
            text, word = b.ask(z, 8 if how == 'free' else 0)
            for k, i in enumerate(mine):
                say[i] = first(text[k]) if how == 'free' else word[k]
                if say[i] is None:
                    rows[i]['other'][text[k].strip()] += 1
        for i in live:
            r = rows[i]
            r['n'][str(say[i])] += 1
            if r['arm'].startswith('two'):
                r['before'] = shots[i]
            for _ in range(min(step, cap - r['frames'])):
                x = env[i].act(PRESS[game].get(say[i], 0))
                r['score'] += x; r['plus'] += x > 0; r['minus'] += x < 0; r['frames'] += 1
                if env[i].game_over():
                    r['done'] = True
                    break
        turn += 1
    out = [{k: v for k, v in r.items() if k not in ('emulator', 'shot', 'before')} | dict(other=r['other'].most_common(5)) for r in rows]
    path.write_text(json.dumps(dict(args=ARGS, runs=out)))
    part.unlink(missing_ok=True)
    for a in arms:
        z = [r for r in out if r['arm'] == a]
        n = sum((Counter(r['n']) for r in z), Counter())
        x = np.array([r['score'] for r in z], float)
        f, g = np.array([r['plus'] for r in z]), np.array([r['minus'] for r in z])
        s = f.sum() / max(1, (f + g).sum())
        print('BARE', game, a, 'games', len(z), 'over', sum(r['done'] for r in z), 'mean score', round(x.mean(), 2), 'se', round(x.std(ddof=1) / len(z) ** .5, 2), 'points', int(f.sum()), int(g.sum()), 'share', round(100 * s, 1), 'se', round(100 * float(np.sqrt(((f - s * (f + g)) ** 2).sum() * len(z) / (len(z) - 1)) / max(1, (f + g).sum())), 1),
              'buttons', {k: round(100 * v / sum(n.values()), 1) for k, v in n.most_common()}, 'other', z[0]['other'][:3])
    print('ms a turn', round(1000 * (time.time() - t0) / max(1, turn - turn0)), 'seconds', took(), 'peak', torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0); print('DONE')


if __name__ == '__main__':
    run, what, a = ARGS[0], ARGS[1], ARGS[2:]
    if what == 'frames':
        frames(run)
    else:
        play(run, a[0], int(a[1]), int(a[2]), int(a[3]), a[4].split('+'), int(a[5]) if len(a) > 5 else 0)
