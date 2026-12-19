"""Assembly-style primitives on the page (exp140-142; notes/language.md follow-up 26, Mike 2026-12-15).

Named variables written on the page and fetched by name (SET / GET), and GOTO by name: several small skill
mnemonics loaded together, each with a name; the name is written in the question, as a line of the work, read off a
plan, or looked up in a written table. The reader is always the frozen original model; only the keys and values of
placeholder tokens are tuned (wsp/skillmn.py).

  pages (exp140)     page, header, page_seqs, score_gets, FILL
  skills (exp141)    SKILLS, NAMES, work, fmt_q / fmt_goto / fmt_chain / fmt_branch, items, classify, score_single, score_chain
  tuning             live (Live with only keys or only values trainable), tune (several mnemonics together, rotating
                     which are loaded), start_mn (start values = the name's own keys and values: "natural" keys)
  looking inside     hybrid (keys of one, values of another, per layer band), slot_attention (attention mass per head
                     from the work tokens to each loaded mnemonic)
Runs on gpu-server only. SMOKE (WSP_DEVICE=cpu) shrinks everything for scripts/exp108_cpu_smoke.py.
"""
import difflib
import math
import os
import random
import re

import torch

from . import skillmn as sk

SMOKE = os.environ.get("WSP_DEVICE") == "cpu"

# ---------------------------------------------------------------- exp140: named variables on the page

NAMES_W = {"train": "count total left size mode flag step sum rest item last next top key side rate mark point level score turn row col base part goal limit width depth speed".split(),
           "test": "carry word digit result index place first end length state pos name start value head tail answer input output buffer offset height weight colour".split()}
NAMES_L = {"train": list("abcdefghijkl"), "test": list("mnopqrstuvwxyz")}
VAL_W = {"train": "cat dog sun tree blue red fish bird milk salt rock sand door king ship moon rain gold leaf corn".split(),
         "test": "cup hat pen box star lamp frog wolf rose bell drum coin boat cake desk fork goat hill jar kite".split()}
VAL_L = list("ABCDEFGHJKLMNPRSTUVWXYZ")
VAL_D = list("0123456789")
FILL = ["The road ran along the river for a long way.", "She opened the window and looked at the garden.", "Nobody had told them about the change of plan.",
        "It was late and the shop was already closed.", "The old bridge was painted green last summer.", "He put the letter on the table and went out.",
        "Most of the children were playing in the yard.", "A cold wind came down from the mountains.", "They waited by the gate until the bus arrived.",
        "The kitchen smelled of bread and coffee.", "Some birds were sitting on the roof of the barn.", "We walked slowly because the path was wet.",
        "The teacher wrote a long sentence on the board.", "Her brother works in a small town near the coast.", "There was a quiet street behind the market."]


def rand_name(r, split="test"):
    """A three-consonant string; train and test names differ in their first letter."""
    return r.choice("bcdfghjkm" if split == "train" else "npqrstvwxz") + "".join(r.choice("bcdfghjkmnpqrstvwxz") for _ in range(2))


def filler(r, tok, dist):
    """Lines of plain prose of about `dist` tokens (0: nothing)."""
    out, n = [], 0
    while n < dist:
        s = r.choice(FILL)
        out.append(s)
        n += len(tok(s + "\n")["input_ids"])
    return out


def page(r, tok, v, valtype="digit", nametype="word", dist=0, reassign=False, split="test", computed=0.0, write=False):
    """One page: v SET lines, filler, then a GET. Returns dict(prompt, answer, others (the other values on the page),
    stale (the old value when the name was set twice), plus for write=True the pieces of the two-stage test).
    computed: share of SET lines written as a step with its result ("SET n = 3 + 1 = 4"; digit values only)."""
    if nametype == "word":
        names = r.sample(NAMES_W[split], v)
    elif nametype == "letter":
        names = r.sample(NAMES_L[split], v)
    else:
        names = []
        for _ in range(50 * v):
            n = rand_name(r, split)
            if n not in names and len(names) < v:
                names.append(n)
    pool = VAL_D if valtype == "digit" else VAL_L if valtype == "letter" else VAL_W[split]
    vals = [r.choice(pool) for _ in names]
    t = r.randrange(v)

    def setline(n, val):
        if valtype == "digit" and val != "0" and r.random() < computed:
            return f"SET {n} = {int(val) - 1} + 1 = {val}"
        return f"SET {n} = {val}"
    lines = [setline(n, val) for n, val in zip(names, vals)]
    stale = None
    if reassign:
        stale = vals[t]
        vals[t] = r.choice([x for x in pool if x != stale])
        lines.insert(r.randint(t + 1, len(lines)), setline(names[t], vals[t]))
    d = {"answer": vals[t], "others": [x for i, x in enumerate(vals) if i != t], "stale": stale}
    if write:   # the target's SET line is the LAST one and is computed by the model: "SET name = d + 1 =" -> " d+1"
        a = r.randint(0, 8)
        lines = [ln for ln in lines if not ln.startswith(f"SET {names[t]} ")]
        d.update(answer=str(a + 1), w_prompt="\n".join(lines + [f"SET {names[t]} = {a} + 1 ="]),
                 w_tail="\n" + "".join(s + "\n" for s in filler(r, tok, dist)) + f"GET {names[t]} =")
        d["prompt"] = d["w_prompt"] + " " + d["answer"] + d["w_tail"]
        return d
    d["prompt"] = "\n".join(lines + filler(r, tok, dist) + [f"GET {names[t]} ="])
    return d


def header(r, tok, valtype, nametype, reassign=False, write=False, k=3):
    """k worked pages for the bare model (train names and values, 3 variables each, one with a little filler)."""
    out = ""
    for i in range(k):
        p = page(r, tok, 3, valtype, nametype, dist=12 if i == 1 else 0, reassign=reassign and i != 1, split="train", computed=0.5 if write else 0.0)
        out += p["prompt"] + " " + p["answer"] + "\n\n"
    return out


def page_seqs(tok, n, seed):
    """Training sequences for the notation mnemonic: random pages from the TRAIN names and values; 15% end in a
    computed SET line the model must finish. [(ids, n prompt tokens)]."""
    r = random.Random(seed)
    seqs = []
    for _ in range(n):
        vt, nt = r.choice(["digit", "digit", "letter", "word"]), r.choice(["word", "word", "letter", "random"])
        v = r.randint(2, 12 if nt == "letter" else 16)
        p = page(r, tok, v, vt, nt, dist=r.choice([0, 0, 0, 30, 80, 150, 220]), reassign=r.random() < 0.3, split="train",
                 computed=0.25, write=r.random() < 0.15)
        pr = p["w_prompt"] if "w_prompt" in p else p["prompt"]
        ip = tok(pr)["input_ids"]
        seqs.append((ip + tok(" " + p["answer"] + "\n")["input_ids"], len(ip)))
    return seqs


def first_line(o):
    return o.split("\n")[0].strip()


def score_gets(outs, pages):
    """Percent exact, percent 'another variable's value', percent 'the old value' (re-assignment), best constant."""
    n = len(pages)
    pred = [first_line(o) for o in outs]
    ex = sum(p == g["answer"] for p, g in zip(pred, pages))
    oth = sum(p != g["answer"] and p != g["stale"] and p in g["others"] for p, g in zip(pred, pages))
    st = sum(g["stale"] is not None and p == g["stale"] for p, g in zip(pred, pages))
    ans = [g["answer"] for g in pages]
    const = max(ans.count(a) for a in set(ans))
    return {"exact": 100 * ex / n, "other": 100 * oth / n, "stale": 100 * st / n, "const": 100 * const / n, "n": n}


# ---------------------------------------------------------------- exp141: named skills

def _rev(x):
    return sk.work_rev(x).split("\n"), list(x[::-1])


SKILL_FN = {
    "upper": lambda x: ([], [i.upper() for i in x]),
    "rev": _rev,
    "inc": lambda x: ([], [str(int(i) + 1) if i.isdigit() else i for i in x]),
    "drop": lambda x: ([], list(x[:-1])),
    "copy": lambda x: ([], list(x)),
    "double": lambda x: ([], [j for i in x for j in (i, i)]),
    "dash": lambda x: ([], ["-".join(x)]),
    "rot": lambda x: ([], list(x[1:]) + list(x[:1])),
}
SKILLS = list(SKILL_FN)
CHAIN = SKILLS[:4]
NAME = dict(zip(SKILLS, ["amber", "birch", "cedar", "dune", "ember", "flint", "grove", "haven"]))   # arbitrary names: the binding lives in the mnemonics
HELD_PAIRS = [("upper", "rev"), ("rev", "inc"), ("inc", "drop"), ("drop", "upper")]
TRAIN_PAIRS = [(a, b) for a in CHAIN for b in CHAIN if a != b and (a, b) not in HELD_PAIRS]
TRIPLES = [(a, b, c) for a in CHAIN for b in CHAIN for c in CHAIN if len({a, b, c}) == 3]
STATES = {"train": [("carry 0", "carry 1"), ("sign +", "sign -"), ("mode a", "mode b", "mode c"), ("size 1", "size 2", "size 3")],
          "held": [("door open", "door shut"), ("level 7", "level 8", "level 9")]}


def work(s, x):
    """(text of skill s carried out on the list x, the result list). The text ends with the line "out: <result>"."""
    lines, res = SKILL_FN[s](tuple(x))
    return "\n".join(lines + ["out: " + " ".join(res)]), res


def items(r, lengths=(3, 4, 5), avoid=()):
    """A list of distinct lower-case letters and digits 0-8 with at least one of each."""
    for _ in range(1000):
        x = tuple(r.sample(list("abcdefghjkmnpqrstuvwxyz") + list("012345678") * 2, r.choice(lengths)))
        if len(set(x)) == len(x) and any(i.isdigit() for i in x) and any(i.isalpha() for i in x) and x not in avoid:
            return x
    raise RuntimeError("no list")


def fmt_q(s, x):
    return f"Do {NAME[s]}: {' '.join(x)}\n", work(s, x)[0] + "\n\n"


def fmt_goto(s, x):
    return f"in: {' '.join(x)}\ngoto {NAME[s]}\n", work(s, x)[0] + "\n\n"


def fmt_chain(ss, x, given=0):
    """The plan names the skills; each is entered by a written "goto <name>" line and runs on the last "out:" line;
    the last line is "goto end". given: number of leading goto lines put in the prompt (0 = the model writes all)."""
    p, c, cur = f"plan: {' '.join(NAME[s] for s in ss)} end\nin: {' '.join(x)}\n", "", x
    for s in ss:
        w, cur = work(s, cur)
        c += f"goto {NAME[s]}\n{w}\n"
    return p, c + "goto end\n\n"


def fmt_branch(s, x, r, loaded, fam="train"):
    """A written table maps a state to a name; the state is written; the model writes "goto <name>" and runs it."""
    keys = list(r.choice([f for f in STATES[fam] if len(f) <= len(loaded)]))
    r.shuffle(keys)
    names = [s] + r.sample([t for t in loaded if t != s], len(keys) - 1)
    rows = list(zip(keys, names))
    state = keys[0]
    r.shuffle(rows)
    p = "table: " + "; ".join(f"{k} -> {NAME[n]}" for k, n in rows) + f"\nstate: {state}\nin: {' '.join(x)}\n"
    return p, f"goto {NAME[s]}\n" + work(s, x)[0] + "\n\n"


def draw(r, S, mix, avoid=()):
    """One training example (prompt, continuation) that needs only skills in S. mix: {format: weight}."""
    f = r.choices(list(mix), list(mix.values()))[0]
    s = r.choice(S)
    if f == "branch" and len(S) < 2:
        f = "goto"
    if f == "chain2":
        prs = [p for p in TRAIN_PAIRS if p[0] in S and p[1] in S]
        if not prs:
            f = "plan"
        else:
            return fmt_chain(r.choice(prs), items(r, (4, 5), avoid))
    x = items(r, (3, 4, 5), avoid)
    if f == "q":
        return fmt_q(s, x)
    if f == "goto":
        return fmt_goto(s, x)
    if f == "plan":
        return fmt_chain([s], x)
    return fmt_branch(s, x, r, S)


def classify(text, x, among=SKILLS):
    """The skill whose correct work on x is closest to `text` (exact match wins)."""
    best, bs = None, -1.0
    for s in among:
        w = work(s, x)[0]
        sc = 2.0 if w == text else difflib.SequenceMatcher(None, w, text).ratio()
        if sc > bs:
            best, bs = s, sc
    return best


def score_single(outs, cases, wrote_goto):
    """cases: [(skill, list)]. wrote_goto: the model writes the "goto <name>" line itself (plan, branch); then
    'chosen' is the name it wrote, else the skill its work is closest to. Returns percent: whole exact, right skill
    chosen, carried out exactly given the right choice."""
    ex = ch = both = 0
    for o, (s, x) in zip(outs, cases):
        o = o.split("\n\n")[0].strip()
        w = work(s, x)[0]
        if wrote_goto:
            head, _, rest = o.partition("\n")
            chosen = head.strip() == f"goto {NAME[s]}"
            rest = rest.replace("\ngoto end", "")
        else:
            rest = o
            chosen = classify(o, x) == s
        ex += chosen and rest == w
        ch += chosen
    n = len(cases)
    return {"exact": 100 * ex / n, "chosen": 100 * ch / n, "carried": 100 * ex / max(ch, 1), "n": n}


def score_chain(outs, cases):
    """cases: [(skills, list)]. Percent: whole text exact; every goto line right (names in plan order, then end);
    whole exact given the goto lines right."""
    ex = nm = 0
    for o, (ss, x) in zip(outs, cases):
        o = o.split("\n\n")[0].strip()
        ref = fmt_chain(ss, x)[1].strip()
        gl = lambda t: [ln for ln in t.split("\n") if ln.startswith("goto")]  # noqa: E731
        ex += o == ref
        nm += gl(o) == gl(ref)
    n = len(cases)
    return {"exact": 100 * ex / n, "chosen": 100 * nm / n, "carried": 100 * ex / max(nm, 1), "n": n}


# ---------------------------------------------------------------- tuning several mnemonics together

def start_mn(model, tok, text, n):
    """Start values = the keys and values of the text's own tokens from a plain run (repeated to n tokens).
    For a skill's name this is the "natural key" of exp142."""
    return sk.from_text(model, tok, text, n)


def live(start, only=None):
    """A trainable mnemonic; only="k" or "v" trains the keys or the values alone, the other part stays at its start."""
    L = sk.Live(start)
    if only:
        L.keys = [only]
    return L


def seq(tok, p, c):
    ip = tok(p)["input_ids"]
    return ip + tok(c)["input_ids"], len(ip)


def tune(model, tok, lives, gen, steps, lr=0.03, bs=12, seed=0, rotate=True, log=None, fixed=None):
    """Gradient descent on the numbers of several mnemonics at once, weights frozen. lives: {skill: Live}. Each step
    loads either all of them or (half of the steps, when rotate) a random subset, in random order, and trains on bs
    examples gen(r, loaded skills) -> (prompt, continuation). Returns [(step, mean loss)]."""
    if SMOKE:
        steps, bs = min(steps, 3), 4
    for p in model.parameters():
        p.requires_grad_(False)
    params = [q for L in lives.values() for q in L.params()]
    opt = torch.optim.Adam(params, lr=lr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 30) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * s / steps))))
    r = random.Random(seed)
    names = list(lives)
    hist, run = [], []
    log = log or max(1, steps // 5)
    for step in range(steps):
        opt.zero_grad()
        S = r.sample(names, r.randint(1, len(names))) if (rotate and r.random() < 0.5) else r.sample(names, len(names))
        # fixed(r) -> frozen mnemonics loaded after the trainable ones (exp144: skill bodies under a control mnemonic)
        mn = sk.concat([lives[s].mn() for s in S] + (fixed(r) if fixed else []))
        part = [seq(tok, *gen(r, S)) for _ in range(bs)]
        loss = sk.seq_loss(model, tok, part, mn)
        loss.backward()
        opt.step()
        sched.step()
        run.append(loss.item())
        if (step + 1) % log == 0 or step == steps - 1:
            hist.append((step + 1, round(sum(run) / len(run), 4)))
            run = []
    return hist


# ---------------------------------------------------------------- looking inside (exp142)

def hybrid(ka, vb, layers=None):
    """A mnemonic with the keys of ka everywhere and the values of vb in `layers` (None: all), ka's values elsewhere."""
    out = {"mode": "kv", "layers": ka["layers"], "k": ka["k"].clone(), "v": ka["v"].clone()}
    ix = list(range(len(ka["layers"]))) if layers is None else [ka["layers"].index(l) for l in layers]
    out["v"][ix] = vb["v"][ix]
    return out


def _rot(x, cos, sin):
    h = x.shape[-1] // 2
    return x * cos + torch.cat((-x[..., h:], x[..., :h]), -1) * sin


@torch.no_grad()
def slot_attention(model, tok, seqs, mn, n_each):
    """Attention mass from the continuation tokens of each sequence to each loaded mnemonic, per head.
    seqs: [(ids, n prompt tokens)]; mn: the concatenated mnemonics, n_each tokens each. Returns [rows, layers, heads,
    mnemonics]: mean over the continuation tokens of the attention summed over a mnemonic's tokens. Attention is
    recomputed from the q_proj and k_proj outputs (after the mnemonic is put in) with the rotary step, as exp123."""
    cfg = model.config
    NL, NH = cfg.num_hidden_layers, cfg.num_attention_heads
    HD, REP = cfg.hidden_size // NH, NH // cfg.num_key_value_heads
    ids, att, mm, starts = sk.layout(tok, [s[0] for s in seqs], sk.n_tok(mn))
    B, T = ids.shape
    masks = sk.make_masks(model, att, mm, mn)
    store = {}
    with sk.mask_hooks(model, {"m": masks}), sk.inject(model, mn, mm):
        hooks = []
        for l, layer in enumerate(model.model.layers):
            hooks.append(layer.self_attn.q_proj.register_forward_hook(lambda m, a, o, l=l: store.__setitem__(("q", l), o.detach())))
            hooks.append(layer.self_attn.k_proj.register_forward_hook(lambda m, a, o, l=l: store.__setitem__(("k", l), o.detach())))
        model.model(input_ids=ids, attention_mask=att)
        for h in hooks:
            h.remove()
    nm = sk.n_tok(mn) // n_each
    out = torch.zeros(B, NL, NH, nm)
    pos = torch.arange(T, device=ids.device)[None]
    for l in range(NL):
        q = store[("q", l)].view(B, T, NH, HD).transpose(1, 2)
        k = store[("k", l)].view(B, T, NH // REP, HD).transpose(1, 2).repeat_interleave(REP, dim=1)
        cos, sin = model.model.rotary_emb(q, pos)
        A = (_rot(q, cos[:, None], sin[:, None]) @ _rot(k, cos[:, None], sin[:, None]).transpose(-1, -2)) / math.sqrt(HD) + masks[l]
        A = A.softmax(-1)
        for b in range(B):
            c0 = int(mm[b].nonzero()[0])
            rows = A[b, :, starts[b] + seqs[b][1]:, :]            # [H, continuation tokens, T]
            for j in range(nm):
                out[b, l, :, j] = rows[:, :, c0 + j * n_each:c0 + (j + 1) * n_each].sum(-1).mean(-1).cpu()
    return out
