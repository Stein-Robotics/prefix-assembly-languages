"""Skill mnemonics (exp100 onward; Mike's idea of 2026-12-14, notes/language.md follow-up 16).

A skill mnemonic is a few placeholder tokens in front of the question whose keys and values (the outputs
of k_proj and v_proj, before the rotary position step, as in wsp/cache.py) are loaded from outside the
model. The model's weights are not touched. Here the stored numbers can also be TRAINED by gradient
descent with the weights frozen.

A mnemonic is a dict:
  {"mode": "kv", "layers": [l, ...], "k": [len(layers), n, 192], "v": same}     keys and values per layer
  {"mode": "emb", "e": [n, 576]}                                               input embeddings only (the simpler variant)
In "kv" mode the placeholders are hidden (by attention mask) in every layer not listed.

  work-line data      test_sets (exp066's held-out pairs, same draw), dev_sets, make_seqs, score_work
  layout              rows = [padding][placeholders][filler][text]
  inject, make_masks  put a mnemonic on the placeholders for one forward pass
  generate            greedy decoding with a mnemonic loaded (own loop, cached)
  Live, train         a trainable mnemonic (start values + scale * delta) and its training loop
  nested truncation   train(nest=...), generate(keep=...), keep_mask, nest_draw, cut: one mnemonic usable at any length (exp129)
  from_text           start values: the keys and values (or embeddings) of real tokens
  random_like         control: random numbers with the same mean and spread per layer
Runs on gpu-server only.
"""
import contextlib
import math
import os
import random
import re
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))

KEEP = os.path.expanduser("~/models/wsp-keep/skill")
MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"
DEVICE = os.environ.get("WSP_DEVICE", "cuda")  # "cpu" only for the tiny smoke tests of exp108


# ---------------------------------------------------------------- work-line data (exp066's, same tests)

def _x66():
    import exp066_broad_workline as x
    return x


def rn(r, d):
    return r.randint(10 ** (d - 1) if d > 1 else 2, 10 ** d - 1)


def test_sets():
    """exp066's held-out number pairs: the same random draw (seed 62), 100 pairs per row."""
    r = random.Random(62)
    T = {"add 2-digit": [(rn(r, 2), rn(r, 2)) for _ in range(100)], "add 3-digit": [(rn(r, 3), rn(r, 3)) for _ in range(100)],
         "add 4-digit": [(rn(r, 4), rn(r, 4)) for _ in range(100)], "add 3 + 2 digits": [(rn(r, 3), rn(r, 2)) for _ in range(100)],
         "add 2 + 1 digits": [(rn(r, 2), rn(r, 1)) for _ in range(100)]}
    for k in ("sub 2-digit", "sub 3-digit", "sub 3 - 2 digits"):
        da, db = (2, 2) if "2-digit" in k else (3, 3) if "3-digit" in k else (3, 2)
        prs = []
        for _ in range(100000):
            if len(prs) == 100:
                break
            a, b = rn(r, da), rn(r, db)
            if a > b:
                prs.append((a, b))
        T[k] = prs
    return T


def dev_sets(T, seed=1001, n=100):
    """Our own development pairs (for sweeps), disjoint from exp066's test pairs."""
    r = random.Random(seed)
    held = {p for v in T.values() for p in v}
    D = {}
    for k, (da, db, sub) in {"add 2-digit": (2, 2, 0), "add 3-digit": (3, 3, 0), "add 4-digit": (4, 4, 0), "add 3 + 2 digits": (3, 2, 0),
                             "sub 2-digit": (2, 2, 1), "sub 3-digit": (3, 3, 1)}.items():
        prs = []
        for _ in range(100000):
            if len(prs) == n:
                break
            a, b = rn(r, da), rn(r, db)
            if (a, b) not in held and (a, b) not in prs and (not sub or a > b):
                prs.append((a, b))
        D[k] = prs
    return D


def bench_used(bench):
    return {it["prompt"] for t in ("add_2digit", "add_3digit") for part in bench[t].values() if isinstance(part, list) for it in part}


def make_seqs(tok, n, kind, seed, avoid, used=(), cue="half", work=None):
    """n training sequences as exp066 makes them. kind 'add' or 'sub'. Returns [(token ids of the whole sequence,
    number of prompt tokens)]. cue: "half" = the model writes "Work:" itself in every second sequence; "given" = never.
    work: another work-line format for additions, a function (a, b) -> text; the numbers and wordings drawn stay the same (exp128)."""
    x = _x66()
    r = random.Random(seed)
    seqs = []
    for i in range(n):
        for _ in range(100):
            if kind == "add":
                a, b = rn(r, r.choice([1, 2, 2, 3, 3, 4])), rn(r, r.choice([1, 2, 2, 3, 3, 4]))
                tmpl, wk, ans = (x.ADD_TRAIN[0] if r.random() < 0.4 else r.choice(x.ADD_TRAIN)), (work or x.work_add), a + b
            else:
                a, b = rn(r, r.choice([2, 2, 3, 3])), rn(r, r.choice([1, 2, 2, 3]))
                a, b = max(a, b), min(a, b)
                tmpl, wk, ans = (x.SUB_TRAIN[0] if r.random() < 0.4 else r.choice(x.SUB_TRAIN)), x.work_sub, a - b
            if (a, b) not in avoid and (kind == "add" or a > b) and f"What is {a} + {b}?" not in used:
                break
        qn = tmpl.format(a=a, b=b)
        p = qn + ("\n" if (i % 2 and cue == "half") else "\nWork:")
        full = qn + "\nWork: " + wk(a, b) + f"\nA: {ans}\n\n"
        ip, il = tok(p)["input_ids"], tok(full)["input_ids"]
        assert il[:len(ip)] == ip, (p, full)
        seqs.append((il, len(ip)))
    return seqs


def score_work(outs, prs, sub=False, work=None):
    """exp066's two measures: answer right (the output up to the first blank line ends in "A: <value>"), whole work exact."""
    x = _x66()
    wk, val = (x.work_sub, lambda a, b: a - b) if sub else ((work or x.work_add), lambda a, b: a + b)
    outs = [o.split("\n\n")[0] for o in outs]
    ans = sum(bool(re.search(r"\nA:\s*" + str(val(a, b)) + r"\s*$", o)) for o, (a, b) in zip(outs, prs)) / len(prs)
    work = sum(o.split("\nA:")[0].strip() == wk(a, b) for o, (a, b) in zip(outs, prs)) / len(prs)
    return ans, work


# ---------------------------------------------------------------- a non-arithmetic skill: reverse a list step by step

REV_TRAIN = ["Q: Reverse the list {x}.", "Q: Write {x} backwards.", "Q: What is {x} in reverse order?", "Q: Reverse: {x}"]
REV_HELD = ["Q: Turn the list {x} around.", "Q: Give the items {x} from last to first."]
REV_POOL = list("ABCDEFGHJKLMNPRSTUVWXYZ") + list("23456789")


def work_rev(items):
    """The loop notation for reversing: per line "what is left | the reversed part so far".
        Q: Reverse the list K 4 T 9.
        Work: K 4 T 9 | 9
        K 4 T | 9 T
        K 4 | 9 T 4
        K | 9 T 4 K
        A: 9 T 4 K"""
    lines, far = [], []
    for i in range(len(items), 0, -1):
        far.append(items[i - 1])
        lines.append(" ".join(items[:i]) + " | " + " ".join(far))
    return "\n".join(lines)


def rev_items(n, seed, lengths=(3, 4, 4, 5, 5, 6), avoid=()):
    """n distinct lists of single letters and digits (no repeats inside a list)."""
    r = random.Random(seed)
    res, seen = [], set(avoid)
    for _ in range(100 * n):
        if len(res) == n:
            break
        it = tuple(r.sample(REV_POOL, r.choice(lengths)))
        if it not in seen:
            seen.add(it)
            res.append(it)
    return res


def rev_seqs(tok, items, seed, cue="half"):
    r = random.Random(seed)
    seqs = []
    for i, it in enumerate(items):
        qn = (REV_TRAIN[0] if r.random() < 0.4 else r.choice(REV_TRAIN)).format(x=" ".join(it))
        p = qn + ("\n" if (i % 2 and cue == "half") else "\nWork:")
        full = qn + "\nWork: " + work_rev(it) + "\nA: " + " ".join(it[::-1]) + "\n\n"
        ip, il = tok(p)["input_ids"], tok(full)["input_ids"]
        assert il[:len(ip)] == ip, (p, full)
        seqs.append((il, len(ip)))
    return seqs


def score_rev(outs, items):
    outs = [o.split("\n\n")[0] for o in outs]
    ans = sum(bool(re.search(r"\nA:\s*" + re.escape(" ".join(it[::-1])) + r"\s*$", o)) for o, it in zip(outs, items)) / len(items)
    work = sum(o.split("\nA:")[0].strip() == work_rev(it) for o, it in zip(outs, items)) / len(items)
    return ans, work


# ---------------------------------------------------------------- loading a mnemonic

def n_tok(mn):
    return 0 if mn is None else (mn["k"].shape[-2] if mn["mode"] == "kv" else mn["e"].shape[-2])


def layout(tok, seqs, n_m, fill=(), device=None):
    """Left-padded batch. Each row: [padding][n_m placeholder tokens][filler tokens][the sequence].
    Returns ids, attention mask, mm (bool, True at placeholders), starts (index where each sequence begins)."""
    full = [[tok.pad_token_id] * n_m + list(fill) + list(s) for s in seqs]
    L = max(len(f) for f in full)
    ids = torch.full((len(full), L), tok.pad_token_id)
    att = torch.zeros((len(full), L), dtype=torch.long)
    mm = torch.zeros((len(full), L), dtype=torch.bool)
    starts = []
    for j, (f, s) in enumerate(zip(full, seqs)):
        ids[j, L - len(f):] = torch.tensor(f)
        att[j, L - len(f):] = 1
        mm[j, L - len(f):L - len(f) + n_m] = True
        starts.append(L - len(s))
    device = device or DEVICE
    return ids.to(device), att.to(device), mm.to(device), starts


@contextlib.contextmanager
def inject(model, mn, mm):
    """For the forward passes inside: the placeholders (mm) carry the mnemonic. Gradients reach mn's tensors."""
    hooks = []
    if mn is not None:
        rows, cols = mm.nonzero(as_tuple=True)
        B = mm.shape[0]

        def post(src):
            def f(m, a, out):
                out = out.clone()
                # src [n, W]: the same mnemonic for every row; src [B, n, W]: one mnemonic per row (exp106)
                out[rows, cols] = src.to(out.dtype).repeat(B, 1) if src.dim() == 2 else src.to(out.dtype).reshape(-1, src.shape[-1])
                return out
            return f
        if mn["mode"] == "kv":
            for i, l in enumerate(mn["layers"]):
                att = model.model.layers[l].self_attn
                hooks.append(att.k_proj.register_forward_hook(post(mn["k"][i])))
                hooks.append(att.v_proj.register_forward_hook(post(mn["v"][i])))
        else:
            hooks.append(model.model.embed_tokens.register_forward_hook(post(mn["e"])))
    try:
        yield
    finally:
        for h in hooks:
            h.remove()


def make_masks(model, att, mm, mn, last_only=False):
    """{layer: additive attention mask}. Causal, padding hidden; in "kv" mode the placeholders are hidden in the
    layers the mnemonic does not cover. last_only: the mask for one new token (cached decoding), [B, 1, 1, T]."""
    NL = model.config.num_hidden_layers
    dtype = next(model.parameters()).dtype
    B, T = att.shape
    if last_only:
        allow = att.bool()[:, None, :]
    else:
        eye = torch.eye(T, dtype=torch.bool, device=att.device)[None]
        allow = (torch.tril(torch.ones(T, T, dtype=torch.bool, device=att.device))[None] & att.bool()[:, None, :]) | eye

    def additive(al):
        m = torch.zeros(al.shape, dtype=dtype, device=al.device)
        m.masked_fill_(~al, torch.finfo(dtype).min)
        return m[:, None]
    on = additive(allow)
    if mn["mode"] == "emb" or len(mn["layers"]) == NL:
        return {l: on for l in range(NL)}
    hid = allow & ~mm[:, None, :]
    if not last_only:
        hid = hid | eye
    off = additive(hid)
    return {l: (on if l in mn["layers"] else off) for l in range(NL)}


@contextlib.contextmanager
def mask_hooks(model, state):
    """Every layer's attention uses state["m"][layer] when state["m"] is set (else the model's own mask)."""
    hooks = []
    for l, layer in enumerate(model.model.layers):
        def pre(mod, args, kwargs, l=l):
            if state.get("m") is not None:
                kwargs["attention_mask"] = state["m"][l]
            return args, kwargs
        hooks.append(layer.self_attn.register_forward_pre_hook(pre, with_kwargs=True))
    try:
        yield
    finally:
        for h in hooks:
            h.remove()


@torch.no_grad()
def generate(model, tok, prompts, mn=None, max_new=280, batch=50, stop="\n\n", fill=(), keep=None):
    """Greedy continuation of each prompt with the mnemonic loaded in front of it (mn=None: the plain model).
    Stops when every row has written `stop` (the text after it is to be cut off by the caller).
    keep: bool [tokens], the mnemonic tokens that are visible (nested truncation; None = all)."""
    outs = []
    order = sorted(range(len(prompts)), key=lambda j: len(prompts[j]))
    for i in range(0, len(order), batch):
        idx = order[i:i + batch]
        seqs = [prompts[j] if isinstance(prompts[j], list) else tok(prompts[j])["input_ids"] for j in idx]  # a prompt may be ready token ids
        ids, att, mm, _ = layout(tok, seqs, n_tok(mn), fill)
        att = hide_slots(att, mm, keep)
        B = len(seqs)
        state = {}
        with mask_hooks(model, state):
            if mn is not None:
                state["m"] = make_masks(model, att, mm, mn)
            with inject(model, mn, mm):
                o = model.model(input_ids=ids, attention_mask=att, use_cache=True)
            pkv = o.past_key_values
            nxt = model.lm_head(o.last_hidden_state[:, -1]).argmax(-1)
            gen = [nxt]
            for step in range(max_new - 1):
                att = torch.cat([att, torch.ones((B, 1), dtype=att.dtype, device=att.device)], 1)
                mm = torch.cat([mm, torch.zeros((B, 1), dtype=torch.bool, device=mm.device)], 1)
                if mn is not None:
                    state["m"] = make_masks(model, att, mm, mn, last_only=True)
                o = model.model(input_ids=nxt[:, None], attention_mask=att, past_key_values=pkv, use_cache=True)
                pkv = o.past_key_values
                nxt = model.lm_head(o.last_hidden_state[:, -1]).argmax(-1)
                gen.append(nxt)
                if step % 8 == 7 and all(stop in t for t in tok.batch_decode(torch.stack(gen, 1), skip_special_tokens=True)):
                    break
        outs += zip(idx, tok.batch_decode(torch.stack(gen, 1), skip_special_tokens=True))
    return [t for _, t in sorted(outs)]


# ---------------------------------------------------------------- start values, controls, saving

@torch.no_grad()
def from_text(model, tok, text, n, mode="kv", layers=None):
    """A mnemonic read off REAL tokens: the keys and values (or input embeddings) of the first n tokens of `text`
    (repeated if shorter), from a plain run of the model on that text alone. This is also the "forward-pass
    mnemonic" of the text when used untrained."""
    from . import cache as ca
    ids = tok(text)["input_ids"]
    ids = (ids * (n // len(ids) + 1))[:n]
    t = torch.tensor([ids], device=DEVICE)
    if mode == "emb":
        return {"mode": "emb", "e": model.model.embed_tokens(t)[0].float().clone()}
    layers = list(range(model.config.num_hidden_layers)) if layers is None else list(layers)
    store = {}
    with ca.capture_kv(model, store):
        model.model(input_ids=t)
    return {"mode": "kv", "layers": layers, "k": torch.stack([store[l][0][0] for l in layers]).float().clone(),
            "v": torch.stack([store[l][1][0] for l in layers]).float().clone()}


def random_like(mn, seed=0):
    """Random numbers with the same mean and spread (per layer) as mn."""
    g = torch.Generator().manual_seed(seed)
    out = dict(mn)
    for key in ("k", "v", "e"):
        if key in mn:
            x = mn[key]
            dims = tuple(range(1, x.dim())) if key != "e" else (0, 1)
            out[key] = (torch.randn(x.shape, generator=g).to(x.device) * x.std(dims, keepdim=True) + x.mean(dims, keepdim=True))
    return out


def save(mn, path, meta=None, dtype=torch.float16):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    d = {k: (v.detach().to(dtype).cpu() if torch.is_tensor(v) else v) for k, v in mn.items()}
    d["meta"] = meta or {}
    torch.save(d, path)
    return os.path.getsize(path)


def load(path, device=None):
    device = device or DEVICE
    d = torch.load(path)
    return {k: (v.float().to(device) if torch.is_tensor(v) else v) for k, v in d.items() if k != "meta"}


def concat(mns):
    """Several mnemonics loaded one after the other (same mode and layers)."""
    if mns[0]["mode"] == "emb":
        return {"mode": "emb", "e": torch.cat([m["e"] for m in mns], 0)}
    assert all(m["layers"] == mns[0]["layers"] for m in mns)
    return {"mode": "kv", "layers": mns[0]["layers"], "k": torch.cat([m["k"] for m in mns], 1), "v": torch.cat([m["v"] for m in mns], 1)}


def sub_layers(mn, layers):
    """The same mnemonic present only in some of its layers."""
    ix = [mn["layers"].index(l) for l in layers]
    return {"mode": "kv", "layers": list(layers), "k": mn["k"][ix], "v": mn["v"][ix]}


# ---------------------------------------------------------------- nested truncation (exp129)

def nest_draw(rng, N, p):
    """Number of mnemonic tokens to keep for one training example: geometric with parameter p (mean about 1/p),
    capped at N; p = 0 draws uniformly from 1..N; p >= 1 means always exactly int(p) tokens (the control: a fixed
    length trained in the same slots). First used for exp129 (nested truncation)."""
    if p >= 1:
        return min(N, int(p))
    if not p:
        return rng.randint(1, N)
    m = 1
    while m < N and rng.random() > p:
        m += 1
    return m


def keep_mask(N, m, end="near"):
    """Bool [N]: which of the N mnemonic tokens stay visible when only m are kept. "near" keeps the m tokens next to
    the question (the same as loading cut(mn, m)); "far" keeps the m farthest from it, in place, so the hidden
    tokens leave a gap of N - m positions. First used for exp129."""
    k = torch.zeros(N, dtype=torch.bool)
    if end == "near":
        k[N - m:] = True
    else:
        k[:m] = True
    return k


def hide_slots(att, mm, keep):
    """The attention mask with the mnemonic tokens not in `keep` hidden like padding (keep None: unchanged).
    keep: bool [tokens] for every row, or [rows, tokens]. First used for exp129."""
    if keep is None:
        return att
    att = att.clone()
    B = att.shape[0]
    k = keep.to(att.device)
    att[mm] = att[mm] * (k.repeat(B) if k.dim() == 1 else k.reshape(-1)).to(att.dtype)
    return att


def cut(mn, m):
    """A nested-trained mnemonic cut to the m tokens nearest the question: a smaller mnemonic to store and load.
    (Nesting at the far end cannot be stored this way; load it whole with generate(keep=keep_mask(N, m, "far")).)
    First used for exp129."""
    out = dict(mn)
    for key in ("k", "v", "e"):
        if key in mn:
            out[key] = mn[key][..., -m:, :]
    return out


# ---------------------------------------------------------------- training the stored numbers (weights frozen)

class Live:
    """A trainable mnemonic: value = start + scale * delta. scale = the spread of the start values in that layer, so
    one learning rate fits every layer; delta starts at zero."""

    def __init__(self, start):
        self.start = {k: (v.detach().clone() if torch.is_tensor(v) else v) for k, v in start.items()}
        self.keys = ["k", "v"] if start["mode"] == "kv" else ["e"]
        self.scale, self.delta = {}, {}
        for key in self.keys:
            x = self.start[key]
            self.scale[key] = x.std(tuple(range(1, x.dim())), keepdim=True).clamp_min(1e-3) if key != "e" else x.std().clamp_min(1e-3)
            self.delta[key] = torch.zeros_like(x, requires_grad=True)

    def params(self):
        return [self.delta[k] for k in self.keys]

    def mn(self):
        out = dict(self.start)
        for key in self.keys:
            out[key] = self.start[key] + self.scale[key] * self.delta[key]
        return out

    def frozen(self):
        return {k: (v.detach().clone() if torch.is_tensor(v) else v) for k, v in self.mn().items()}


def seq_loss(model, tok, part, mn, fill=(), keep=None):
    """Mean cross-entropy of the continuation tokens of the sequences in `part` ([(ids, n prompt tokens)]).
    keep: which mnemonic tokens each row may see, bool [rows, tokens] or [tokens] (nested truncation)."""
    ids, att, mm, starts = layout(tok, [s[0] for s in part], n_tok(mn), fill)
    att = hide_slots(att, mm, keep)
    lab = torch.full(ids.shape, -100, device=ids.device)
    for j, (il, npr) in enumerate(part):
        lab[j, starts[j] + npr:] = torch.tensor(il[npr:], device=ids.device)
    state = {"m": make_masks(model, att, mm, mn) if mn is not None else None}
    with mask_hooks(model, state), inject(model, mn, mm):
        h = model.model(input_ids=ids, attention_mask=att).last_hidden_state
    sel = lab[:, 1:] != -100
    return torch.nn.functional.cross_entropy(model.lm_head(h[:, :-1][sel]), lab[:, 1:][sel])


def train(model, tok, seqs, live, steps, lr, bs=12, seed=0, log=200, extra=None, extra_bs=6, fills=None, nest=None):
    """Gradient descent on the mnemonic's numbers only; the model's weights have requires_grad False throughout.
    extra: a second list of sequences (e.g. questions that must go straight to the answer) mixed in at extra_bs per step.
    fills: optional list of filler token lists; one is drawn per step and put between mnemonic and sequence.
    nest: nested truncation, {"p": q, "keep": "near" or "far"}; see keep_mask and nest_draw (first used for exp129)."""
    for p in model.parameters():
        p.requires_grad_(False)
    opt = torch.optim.Adam(live.params(), lr=lr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 30) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * s / steps))))
    g = random.Random(seed)
    ng = random.Random(seed + 7919)  # its own stream, so the batches are the same with and without nesting
    hist, run = [], []
    for step in range(steps):
        opt.zero_grad()
        fill = g.choice(fills) if fills else ()
        part = [seqs[g.randrange(len(seqs))] for _ in range(bs)]
        keep = None
        if nest:  # nested truncation: every example sees only m of the N tokens, m drawn per example
            N = n_tok(live.start)
            keep = torch.stack([keep_mask(N, nest_draw(ng, N, nest["p"]), nest.get("keep", "near")) for _ in range(bs)])
        loss = seq_loss(model, tok, part, live.mn(), fill, keep=keep)
        loss.backward()
        run.append(loss.item())
        if extra:
            part = [extra[g.randrange(len(extra))] for _ in range(extra_bs)]
            seq_loss(model, tok, part, live.mn(), fill).backward()
        opt.step()
        sched.step()
        if (step + 1) % log == 0 or step == steps - 1:
            hist.append((step + 1, sum(run) / len(run)))
            run = []
    return hist


def rev_sets(seed, n=100):
    """{"rev 4": [...], "rev 5": [...], "rev 6": [...]}: n lists per length. seed 2001 = dev, 2002 = test."""
    out, seen = {}, []
    for i, L in enumerate((4, 5, 6)):
        out[f"rev {L}"] = rev_items(n, seed * 10 + i, lengths=(L,), avoid=seen)
        seen += out[f"rev {L}"]
    return out
