"""Anchor-cache tools (exp080 onward): knowledge kept in the keys and values of a few
"anchor" tokens instead of in the weights (Mike's idea, notes/language.md, 2026-12-14).

Made-up facts
  make_worlds     passages of invented people with attributes (job, city, colour, ...).
  build           one example = start token + [header] + passage + anchor + question, as token
                  ids with the span of each segment, the answer token and the candidates.
Attention surgery (weights untouched)
  collate         left-padded batch + per-example segment spans.
  allow_matrix    who may look at whom: causal, minus chosen (rows segment -> columns segment).
  layer_masks     give chosen layers their own attention mask (hook on each self_attn).
  capture_kv      record every layer's keys and values (the outputs of k_proj and v_proj,
                  BEFORE the rotary position step, so they carry no position).
  inject_kv       overwrite the keys and values of chosen (placeholder) tokens with saved ones.
                  The rotary step then gives them the placeholder's position, so a saved
                  anchor can be replayed at any position.
  score           accuracy of the answer token at the last position.

Runs on gpu-server only.
"""
import contextlib
import random

import torch

# ---------------------------------------------------------------- made-up facts

SYL_A = ["zor", "mi", "tal", "ken", "bri", "vas", "lo", "dun", "pel", "sha", "ri", "gor", "nim", "tes", "hal", "wen", "dra", "fen", "ky", "mar",
         "ol", "ves", "jun", "bal", "sor", "tib", "nar", "qui", "rem", "ula"]
SYL_B = ["vak", "ra", "dek", "lin", "mor", "sa", "ten", "wyn", "go", "bur", "lis", "dan", "rek", "mi", "tov", "nel", "pha", "rit", "sum", "lo",
         "ven", "dax", "ko", "ril", "mund", "sey", "tha", "bo", "nix", "ard"]

# attribute: (sentence, question, other wording of the question, values)
ATTRS = {
    "job": ("{n} works as a {v}.", "What is {n}'s job?", "What does {n} do for work?",
            ["teacher", "doctor", "farmer", "baker", "lawyer", "nurse", "pilot", "painter", "singer", "driver", "judge", "chef", "writer", "soldier",
             "dentist", "plumber", "butcher", "sailor", "priest", "banker", "miner", "guard", "clerk", "tailor"]),
    "city": ("{n} lives in {v}.", "Where does {n} live?", "In which city does {n} live?",
             ["Paris", "London", "Rome", "Berlin", "Madrid", "Tokyo", "Cairo", "Lima", "Oslo", "Dublin", "Vienna", "Prague", "Boston", "Chicago",
              "Delhi", "Moscow", "Sydney", "Toronto", "Athens", "Lisbon", "Seattle", "Miami", "Dallas", "Denver"]),
    "colour": ("{n}'s favourite colour is {v}.", "What is {n}'s favourite colour?", "Which colour does {n} like best?",
               ["red", "blue", "green", "yellow", "purple", "orange", "pink", "black", "white", "brown", "grey", "gold", "silver", "violet"]),
    "pet": ("{n} has a pet {v}.", "What pet does {n} have?", "What kind of animal does {n} keep as a pet?",
            ["dog", "cat", "rabbit", "parrot", "horse", "snake", "turtle", "mouse", "goat", "pig", "duck", "frog", "sheep", "lizard", "monkey",
             "spider", "donkey", "cow", "owl", "rat"]),
    "food": ("{n}'s favourite food is {v}.", "What is {n}'s favourite food?", "Which food does {n} like best?",
             ["rice", "pizza", "bread", "soup", "cheese", "pasta", "salad", "chicken", "cake", "chocolate", "fish", "beef", "corn", "beans",
              "eggs", "honey", "curry", "noodles", "potatoes", "apples"]),
    # held-out attributes: never in training
    "instrument": ("{n} plays the {v}.", "What instrument does {n} play?", "Which instrument is played by {n}?",
                   ["piano", "guitar", "violin", "drums", "flute", "trumpet", "harp", "cello", "organ", "banjo", "horn", "bass"]),
    "month": ("{n} was born in {v}.", "In which month was {n} born?", "What is {n}'s birth month?",
              ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]),
    "sport": ("{n}'s favourite sport is {v}.", "What is {n}'s favourite sport?", "Which sport does {n} like best?",
              ["tennis", "football", "golf", "hockey", "chess", "rugby", "cricket", "boxing", "baseball", "basketball", "swimming", "soccer"]),
}
# further attributes for the capacity runs (exp089 onward). They reuse the value lists above, so
# the attribute has to be told apart by its wording, not by the kind of value.
_J, _C, _K, _P, _F = (ATTRS[k][3] for k in ("job", "city", "colour", "pet", "food"))
ATTRS.update({
    "mother": ("{n}'s mother works as a {v}.", "What is the job of {n}'s mother?", "What does {n}'s mother do for work?", _J),
    "father": ("{n}'s father works as a {v}.", "What is the job of {n}'s father?", "What does {n}'s father do for work?", _J),
    "brother": ("{n}'s brother works as a {v}.", "What is the job of {n}'s brother?", "What does {n}'s brother do for work?", _J),
    "born": ("{n} grew up in {v}.", "Where did {n} grow up?", "In which city did {n} grow up?", _C),
    "office": ("{n}'s office is in {v}.", "Where is {n}'s office?", "In which city is {n}'s office?", _C),
    "studied": ("{n} studied in {v}.", "Where did {n} study?", "In which city did {n} study?", _C),
    "sister": ("{n}'s sister lives in {v}.", "Where does {n}'s sister live?", "In which city does {n}'s sister live?", _C),
    "car": ("{n}'s car is {v}.", "What colour is {n}'s car?", "Which colour is the car of {n}?", _K),
    "house": ("{n}'s house is {v}.", "What colour is {n}'s house?", "Which colour is the house of {n}?", _K),
    "bike": ("{n}'s bike is {v}.", "What colour is {n}'s bike?", "Which colour is the bike of {n}?", _K),
    "fear": ("{n} is afraid of the {v}.", "Which animal is {n} afraid of?", "What animal frightens {n}?", _P),
    "farm": ("{n}'s uncle keeps a {v}.", "Which animal does {n}'s uncle keep?", "What animal is kept by {n}'s uncle?", _P),
    "lunch": ("{n} had {v} for lunch.", "What did {n} have for lunch?", "Which food did {n} eat for lunch?", _F),
    "hates": ("{n} never eats {v}.", "What does {n} never eat?", "Which food does {n} never eat?", _F),
    "drink": ("{n}'s favourite drink is {v}.", "What is {n}'s favourite drink?", "Which drink does {n} like best?",
              ["tea", "coffee", "milk", "juice", "water", "wine", "beer", "soda", "cider", "lemonade", "cocoa", "vodka"]),
    "day": ("{n}'s day off is {v}.", "Which day is {n}'s day off?", "On which day is {n} off work?",
            ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]),
})
EXTRA_ATTRS = ["mother", "father", "brother", "born", "office", "studied", "sister", "car", "house", "bike", "fear", "farm", "lunch", "hates",
               "drink", "day"]
TRAIN_ATTRS = ["job", "city", "colour", "pet", "food"]
ALL24 = TRAIN_ATTRS + EXTRA_ATTRS + ["instrument", "month", "sport"]

# ---- hand-designed mnemonic lines (exp089). Each design is a list of segments (text, owner, part):
# owner = index of the person the segment belongs to, or None; part = "m" if the segment's tokens
# ARE that person's mnemonic (the tokens the question may look at), else None.
SLOT = {"job": "job", "city": "city", "colour": "colour", "pet": "pet", "food": "food", "instrument": "instrument", "month": "month", "sport": "sport"}
DESIGNS = ["name", "first", "tag", "nametag", "stars3", "slots", "nameslots", "equals"]


def design_segments(w, design):
    segs, names = [], w["names"]
    slot = lambda: " " + ",".join(" " + SLOT.get(a, a) for a in w["attrs"]).strip()  # noqa: E731
    lab = w.get("label", "People")
    if design == "generic":                     # a content-free line; its tokens belong to everybody (the round-1 kind of anchor)
        segs.append(("\nSummary of the facts above:", None, "all"))
    elif design in ("name", "first"):
        segs.append(("\n" + lab + ":", None, None))
        for i, x in enumerate(names):
            segs += [(" " + (x if design == "name" else x.split()[0]), i, "m"), ("," if i < len(names) - 1 else ".", None, None)]
    elif design in ("tag", "nametag"):          # a fixed word after each name; the mnemonic is the word alone, or name + word
        segs.append(("\nFiles:", None, None))
        for i, x in enumerate(names):
            segs += [(" " + x, i, "m" if design == "nametag" else None), (" file", i, "m"), ("," if i < len(names) - 1 else ".", None, None)]
    elif design == "stars3":                    # three contentless tokens after each name
        segs.append(("\n" + lab + ":", None, None))
        for i, x in enumerate(names):
            segs += [(" " + x, i, None), (" * * *", i, "m"), ("," if i < len(names) - 1 else ".", None, None)]
    elif design in ("slots", "nameslots"):      # one slot word per fact after each name: "Name: job, city, colour."
        segs.append(("\n", None, None))
        for i, x in enumerate(names):
            segs += [((" " if i else "") + x, i, "m" if design == "nameslots" else None), (":", None, None), (slot(), i, "m"), (".", None, None)]
    elif design == "bare":                      # no line at all: the names are simply said once more, as a last sentence of the passage
        for i, x in enumerate(names):
            segs += [(" " + x, i, "m"), (".", None, None)]
    elif design == "equals":                    # a short symbolic expression: "Name = ?; Name = ?."
        segs.append(("\n", None, None))
        for i, x in enumerate(names):
            segs += [((" " if i else "") + x, i, None), (" = ?", i, "m"), (";" if i < len(names) - 1 else ".", None, None)]
    else:
        raise ValueError(design)
    segs.append(("\n\n", None, None))
    return segs
HELD_ATTRS = ["instrument", "month", "sport"]

HEADER = ("Tom Reed works as a waiter. Tom Reed lives in Geneva. Tom Reed has a pet hamster. "
          "Anna Bell works as a florist. Anna Bell lives in Havana. Anna Bell has a pet canary.\n\n"
          "Q: Where does Anna Bell live?\nA: Havana\n\nQ: What is Tom Reed's job?\nA: waiter\n\n")


def single_token_values(tok):
    """{attribute: [values that are ONE token with a leading space]}."""
    out = {}
    for a, (_, _, _, vals) in ATTRS.items():
        out[a] = [v for v in vals if len(tok(" " + v, add_special_tokens=False)["input_ids"]) == 1]
    return out


def make_name(rng, held):
    """Invented two-word name. Held-out names start with syllables training names never start with."""
    a = SYL_A[20:] if held else SYL_A[:20]
    b = SYL_B[20:] if held else SYL_B[:20]
    first = rng.choice(a) + rng.choice(SYL_B)
    last = rng.choice(b) + rng.choice(SYL_A) + rng.choice(["", "", rng.choice(SYL_B)])
    return first.capitalize() + " " + last.capitalize()


def make_worlds(rng, n, values, attrs=TRAIN_ATTRS, held_names=False, value_part=None, people=2, n_attr=3):
    """n passages: `people` invented people, the same `n_attr` attributes each, different values.
    value_part: None = all values, "train" = the first 3/4 of each list, "held" = the last 1/4."""
    worlds, seen = [], set()
    for _ in range(n):
        names = []
        for _ in range(50):
            nm = make_name(rng, held_names)
            if nm not in seen and nm.split()[0] not in [x.split()[0] for x in names]:
                names.append(nm)
                seen.add(nm)
            if len(names) == people:
                break
        at = rng.sample(attrs, n_attr)
        facts = {}
        for a in at:
            vals = values[a]
            cut = (3 * len(vals)) // 4
            pool = vals if value_part is None else (vals[:cut] if value_part == "train" else vals[cut:])
            if len(pool) < people:
                pool = vals
            for nm, v in zip(names, rng.sample(pool, people)):
                facts[(nm, a)] = v
        worlds.append({"names": names, "attrs": at, "facts": facts})
    return worlds


def passage_text(w, rng=None):
    sents = [ATTRS[a][0].format(n=nm, v=w["facts"][(nm, a)]) for nm in w["names"] for a in w["attrs"]]
    if rng is not None:
        rng.shuffle(sents)
    return " ".join(sents)


def question_text(nm, a, alt=False):
    return f"Q: {ATTRS[a][2 if alt else 1].format(n=nm)}\nA:"


def anchor_text(w, kind, nm=None, a=None):
    """The line(s) between passage and question. Only "kv" contains the answers in its text."""
    if kind == "none":
        return ""
    if kind == "kv":
        return "Summary: " + " ".join(f"{x}: " + ", ".join(w["facts"][(x, y)] for y in w["attrs"]) + "." for x in w["names"])
    if kind == "names":
        return "People: " + ", ".join(w["names"]) + "."
    if kind == "generic":
        return "Summary of the facts above:"
    if kind == "stars":
        return "* * * * * * * *"
    if kind.startswith("stars:"):
        return " ".join("*" * int(kind[6:]))
    if kind.startswith("text:"):
        return kind[5:]
    if kind == "qsame":
        return question_text(nm, a)
    if kind == "qalt":
        return question_text(nm, a, alt=True)
    if kind == "qall":
        return "\n".join(ATTRS[y][1].format(n=x) for x in w["names"] for y in w["attrs"])
    if kind in ("qallalt", "qmix", "qrev", "qhalf", "qother"):
        # the six questions again: all in the other wording / a fixed mix of wordings / in reverse
        # order / only those about the first person / only those NOT about the asked fact
        pairs = [(x, y) for x in w["names"] for y in w["attrs"]]
        if kind == "qrev":
            pairs = pairs[::-1]
        if kind == "qhalf":
            pairs = [(x, y) for x, y in pairs if x == w["names"][0]]
        if kind == "qother":
            pairs = [(x, y) for x, y in pairs if (x, y) != (nm, a)]
        wording = lambda x, y: 2 if kind == "qallalt" or (kind == "qmix" and (len(x) + len(y) + ord(x[1])) % 2) else 1  # noqa: E731
        return "\n".join(ATTRS[y][wording(x, y)].format(n=x) for x, y in pairs)
    if kind == "qallA":
        return "\n".join(question_text(x, y) for x in w["names"] for y in w["attrs"])
    if kind == "qgeneric":
        return "\n".join(f"Q: What do we know about {x}?\nA:" for x in w["names"])
    raise ValueError(kind)


def build(tok, w, nm, a, kind, values, header=False, alt=False, passage=True, start_id=0, filler_ids=(), sents=None):
    """One example. Segments: S (start token), H (header), P (passage), A (anchor, with the
    line breaks around it), Q (question up to "A:"). Inside the passage: T (the sentence that
    states the asked fact), V (its value token), D (its full stop), Vall / Dall (all value
    tokens / all full stops; lists of ranges). Returns ids, spans {label: (from, to)},
    target token id, candidate token ids (all values of the attribute), swap (the other
    person's value of the same attribute)."""
    enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]  # noqa: E731
    one = lambda v: enc(" " + v)[0]  # noqa: E731
    p_ids, inner = [], {"Vall": [], "Dall": [], "Pown": [], "Poth": []}   # Pown / Poth: sentences about the asked / another person
    # round 3: Nown / Noth = where the asked / another thing's NAME stands inside the passage (one range per
    # sentence that names it, in order); Down = the full stops of the own sentences; t_sent = which of the
    # own sentences states the asked fact (kept in the example as "t_sent").
    inner.update(Nown=[], Noth=[], Down=[])
    t_sent = -1
    if passage:
        # sents (round 3, free text): a ready list of (sentence, owner name or None, [attributes stated])
        plan = sents if sents is not None else [(ATTRS[y][0].format(n=x, v=w["facts"][(x, y)]), x, [y]) for x in w["names"] for y in w["attrs"]]
        for text, x, ys in plan:
            sent = enc((" " if p_ids else "") + text)
            di = len(p_ids) + len(sent) - 1
            if x is not None:
                for y in ys:
                    v_id = one(w["facts"][(x, y)])
                    vi = len(p_ids) + (sent.index(v_id) if v_id in sent else len(sent) - 2)
                    inner["Vall"].append((vi, vi + 1))
                    if (x, y) == (nm, a):
                        inner.update(T=(len(p_ids), len(p_ids) + len(sent)), V=(vi, vi + 1), D=(di, di + 1))
                        t_sent = len(inner["Pown"])
                inner["Dall"].append((di, di + 1))
                inner["Pown" if x == nm else "Poth"].append((len(p_ids), len(p_ids) + len(sent)))
                if x == nm:
                    inner["Down"].append((di, di + 1))
                for cand in (enc(" " + x), enc(x)):
                    hit = [i for i in range(len(sent) - len(cand) + 1) if sent[i:i + len(cand)] == cand]
                    if hit:
                        inner["Nown" if x == nm else "Noth"].append((len(p_ids) + hit[0], len(p_ids) + hit[0] + len(cand)))
                        break
            p_ids += sent
    m_own, m_oth = [], []
    if kind.startswith("d:"):                   # a hand-designed mnemonic line, tokenised segment by segment
        a_ids = []
        for text, owner, part in design_segments(w, kind[2:]):
            t = enc(text)
            if part == "all":
                m_own.append((len(a_ids), len(a_ids) + len(t)))
            elif part == "m":
                (m_own if w["names"][owner] == nm else m_oth).append((len(a_ids), len(a_ids) + len(t)))
            a_ids += t
    else:
        a_ids = enc("\n" + anchor_text(w, kind, nm, a) + "\n\n")
    parts = [("S", [start_id]), ("H", enc(HEADER) if header else []), ("P", p_ids),
             ("A", a_ids), ("F", list(filler_ids)),
             ("Q", enc(question_text(nm, a, alt)))]
    ids, spans = [], {}
    for lab, x in parts:
        spans[lab] = (len(ids), len(ids) + len(x))
        ids += x
    a0 = spans["A"][0]
    # Mown / Moth: the asked person's / the other people's mnemonic tokens; Mown1: the last own one
    spans["Mown"] = [(a0 + x, a0 + y) for x, y in m_own]
    spans["Moth"] = [(a0 + x, a0 + y) for x, y in m_oth]
    spans["Mown1"] = [(spans["Mown"][-1][1] - 1, spans["Mown"][-1][1])] if m_own else []
    spans["Aq"] = [(a0 + i, a0 + i + 1) for i, t in enumerate(parts[3][1]) if "?" in tok.decode([t])]  # the question marks of the anchor
    # where each person's name stands in the anchor (if it does): Aown = the asked person's name
    # tokens, Aown1 = the last of them, Aoth = the other people's name tokens
    spans["Aown"], spans["Aown1"], spans["Aoth"] = [], [], []
    a_ids = parts[3][1]  # noqa
    for x in w["names"]:
        n_ids = enc(" " + x)
        for i in range(len(a_ids) - len(n_ids) + 1):
            if a_ids[i:i + len(n_ids)] == n_ids:
                if x == nm:
                    spans["Aown"].append((a0 + i, a0 + i + len(n_ids)))
                    spans["Aown1"].append((a0 + i + len(n_ids) - 1, a0 + i + len(n_ids)))
                else:
                    spans["Aoth"].append((a0 + i, a0 + i + len(n_ids)))
    p0 = spans["P"][0]
    for lab, v in inner.items():
        spans[lab] = [(p0 + s, p0 + e) for s, e in v] if isinstance(v, list) else (p0 + v[0], p0 + v[1])
    other = [x for x in w["names"] if x != nm]
    spans.update(Bx=[], Mfor=[])                 # round 3: foreign blocks (see add_blocks); empty by default
    for k in range(1, 10):
        spans[f"B{k}"], spans[f"Bpre{k}"] = [], []
    return {"ids": ids, "spans": spans, "target": one(w["facts"][(nm, a)]), "cands": [one(v) for v in values[a]],
            "swap": one(w["facts"][(other[0], a)]) if other else -1, "name": nm, "attr": a, "kind": kind, "t_sent": t_sent}


# ---------------------------------------------------------------- attention surgery

def collate(tok, exs, device="cuda"):
    """Left-padded ids and attention mask, and each example's padding offset."""
    L = max(len(e["ids"]) for e in exs)
    ids = torch.full((len(exs), L), tok.pad_token_id)
    att = torch.zeros((len(exs), L), dtype=torch.long)
    offs = []
    for j, e in enumerate(exs):
        n = len(e["ids"])
        ids[j, L - n:] = torch.tensor(e["ids"])
        att[j, L - n:] = 1
        offs.append(L - n)
    return ids.to(device), att.to(device), offs


def _ranges(e, lab):
    r = e["spans"][lab] if isinstance(lab, str) else lab
    return r if isinstance(r, list) else [r]


def allow_matrix(exs, att, offs, block=(), allow_back=()):
    """[batch, T, T] bool, True = row token may look at column token. Causal, padding hidden,
    every token sees itself; each (rows, cols) in `block` (segment labels, or explicit
    (from, to) index pairs relative to the example) is switched off, then each (rows, cols)
    in `allow_back` is switched on again (still causal)."""
    B, T = att.shape
    causal = torch.tril(torch.ones(T, T, dtype=torch.bool, device=att.device))[None] & att.bool()[:, None, :]
    allow = causal.clone()
    for pairs, val in ((block, False), (allow_back, True)):
        for j, e in enumerate(exs):
            for rows, cols in pairs:
                for r0, r1 in _ranges(e, rows):
                    for c0, c1 in _ranges(e, cols):
                        allow[j, offs[j] + r0:offs[j] + r1, offs[j] + c0:offs[j] + c1] = val
    eye = torch.eye(T, dtype=torch.bool, device=att.device)[None]
    return (allow & causal) | eye


def additive(allow, dtype):
    m = torch.zeros(allow.shape, dtype=dtype, device=allow.device)
    m.masked_fill_(~allow, torch.finfo(dtype).min)
    return m[:, None]


@contextlib.contextmanager
def layer_masks(model, masks):
    """masks: {layer: additive mask [batch, 1, T, T]} (see `additive`). Those layers use it
    in place of the ordinary causal mask."""
    hooks = []
    for l, m in masks.items():
        def pre(mod, args, kwargs, m=m):
            kwargs["attention_mask"] = m
            return args, kwargs
        hooks.append(model.model.layers[l].self_attn.register_forward_pre_hook(pre, with_kwargs=True))
    try:
        yield
    finally:
        for h in hooks:
            h.remove()


@contextlib.contextmanager
def capture_kv(model, store, keep_graph=False):
    """store[layer] = (keys, values): the outputs of k_proj and v_proj, [batch, T, kv width],
    before the rotary position step."""
    hooks = []
    for l, layer in enumerate(model.model.layers):
        def post(which, l=l):
            def f(m, a, out):
                store.setdefault(l, [None, None])[which] = out if keep_graph else out.detach()
            return f
        hooks.append(layer.self_attn.k_proj.register_forward_hook(post(0)))
        hooks.append(layer.self_attn.v_proj.register_forward_hook(post(1)))
    try:
        yield
    finally:
        for h in hooks:
            h.remove()


@contextlib.contextmanager
def inject_kv(model, saved, rows, cols):
    """saved: {layer: (keys [n, kv width], values [n, kv width])}; rows, cols: index tensors [n]
    saying which token of the running batch receives each saved entry. Layers not in `saved`
    are left alone (hide the placeholders there with layer_masks)."""
    hooks = []
    for l, (k, v) in saved.items():
        def post(src):
            def f(m, a, out):
                out = out.clone()
                out[rows, cols] = src.to(out.device, out.dtype)
                return out
            return f
        hooks.append(model.model.layers[l].self_attn.k_proj.register_forward_hook(post(k)))
        hooks.append(model.model.layers[l].self_attn.v_proj.register_forward_hook(post(v)))
    try:
        yield
    finally:
        for h in hooks:
            h.remove()


def last_logprobs(model, ids, att, masks=None):
    """Log-probabilities of the next token at the last position, with per-layer masks if given."""
    with layer_masks(model, masks or {}):
        h = model.model(input_ids=ids, attention_mask=att).last_hidden_state[:, -1]
    return torch.log_softmax(model.lm_head(h).float(), -1)


def tally(lp, exs):
    """Per example: right over the whole vocabulary, right among the attribute's candidate
    values, log-probability of the answer, and whether the candidate pick was the OTHER
    person's value (a binding mistake)."""
    rows = []
    for j, e in enumerate(exs):
        c = torch.tensor(e["cands"], device=lp.device)
        pick = c[lp[j, c].argmax()].item()
        rows.append((int(lp[j].argmax().item() == e["target"]), int(pick == e["target"]), lp[j, e["target"]].item(), int(pick == e["swap"]), pick))
    return rows


@torch.no_grad()
def score(model, tok, exs, block=(), layers=None, batch=64, allow_back=(), plans=None):
    """Score examples with (rows, cols) attention blocked in `layers` (None = every layer).
    plans: [(layers, block, allow_back), ...] for different masks in different layers (overrides
    the simple arguments). Returns {"vocab", "cand", "logp", "swap"} averages and per-example rows."""
    n_layers = model.config.num_hidden_layers
    if plans is None:
        plans = [(range(n_layers) if layers is None else layers, block, allow_back)] if block else []
    dtype = next(model.parameters()).dtype
    rows = []
    order = sorted(range(len(exs)), key=lambda j: len(exs[j]["ids"]))
    for i in range(0, len(order), batch):
        idx = order[i:i + batch]
        b = [exs[j] for j in idx]
        ids, att, offs = collate(tok, b)
        masks = {}
        for ls, blk, back in plans:
            m = additive(allow_matrix(b, att, offs, blk, back), dtype)
            masks.update({l: m for l in ls})
        rows += zip(idx, tally(last_logprobs(model, ids, att, masks), b))
    rows = [r for _, r in sorted(rows)]
    n = len(rows)
    return {"vocab": sum(r[0] for r in rows) / n, "cand": sum(r[1] for r in rows) / n, "logp": sum(r[2] for r in rows) / n,
            "swap": sum(r[3] for r in rows) / n, "rows": rows}


# ---------------------------------------------------------------- training helpers (exp082)

def prefix_index(exs, offs, device="cuda"):
    """(rows, cols) of every token before the question (start, header, passage, anchor)."""
    rows, cols = [], []
    for j, e in enumerate(exs):
        n = e["spans"]["Q"][0]
        rows += [j] * n
        cols += list(range(offs[j], offs[j] + n))
    return torch.tensor(rows, device=device), torch.tensor(cols, device=device)


@contextlib.contextmanager
def detach_kv(model, rows, cols):
    """Cut the gradient at the keys and values of the given tokens (they are still used, but
    nothing learns through them): training then reaches only what the LATER tokens compute."""
    def post(m, a, out):
        cut = torch.zeros(out.shape[:2], dtype=torch.bool, device=out.device)
        cut[rows, cols] = True
        return torch.where(cut[..., None], out.detach(), out)
    hooks = []
    for layer in model.model.layers:
        hooks.append(layer.self_attn.k_proj.register_forward_hook(post))
        hooks.append(layer.self_attn.v_proj.register_forward_hook(post))
    try:
        yield
    finally:
        for h in hooks:
            h.remove()


def apply_diff(model, path, scale=1.0):
    """Add a saved trained-minus-original difference (half precision on disk) to the model."""
    diff = torch.load(path)
    named = dict(model.named_parameters())
    for n, d in diff.items():
        named[n].data += scale * d.to(named[n].device, named[n].dtype)
    return len(diff)


# ---------------------------------------------------------------- save and replay (exp081)

@torch.no_grad()
def save_memories(model, tok, exs, labels, batch=32, dtype=torch.float16):
    """For each example: the keys and values (before the rotary step) of the tokens in the
    spans `labels`, at every layer: {"k": [layers, n, kv width], "v": same} on the CPU.
    This is what would be written to disk: a memory with no position and no text."""
    mems = [None] * len(exs)
    for i in range(0, len(exs), batch):
        b = exs[i:i + batch]
        ids, att, offs = collate(tok, b)
        store = {}
        with capture_kv(model, store):
            model.model(input_ids=ids, attention_mask=att)
        for j, e in enumerate(b):
            pos = [offs[j] + t for lab in labels for r0, r1 in _ranges(e, lab) for t in range(r0, r1)]
            pos = torch.tensor(sorted(pos), device=ids.device)
            mems[i + j] = {"k": torch.stack([store[l][0][j, pos] for l in sorted(store)]).to(dtype).cpu(),
                           "v": torch.stack([store[l][1][j, pos] for l in sorted(store)]).to(dtype).cpu()}
    return mems


def replay_example(tok, e, mems, header=True, gap_ids=(), start_id=0):
    """A fresh prompt: start token, header, one placeholder token per saved entry (segment M,
    with M0, M1, ... per memory), optional filler text (F), then the question of example e."""
    enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]  # noqa: E731
    q = e["ids"][e["spans"]["Q"][0]:e["spans"]["Q"][1]]
    ids = [start_id] + (enc(HEADER) if header else [])
    spans = {"S": (0, 1), "H": (1, len(ids))}
    m0 = len(ids)
    for i, m in enumerate(mems):
        n = m["k"].shape[1]
        spans[f"M{i}"] = (len(ids), len(ids) + n)
        ids += [tok.pad_token_id] * n
    spans["M"] = (m0, len(ids))
    spans["F"] = (len(ids), len(ids) + len(gap_ids))
    ids += list(gap_ids)
    spans["Q"] = (len(ids), len(ids) + len(q))
    ids += q
    return dict(e, ids=ids, spans=spans, mems=mems)


@torch.no_grad()
def replay_score(model, tok, rexs, layers=None, batch=32, want_logprobs=False):
    """Score replay examples: the saved keys and values are put on the placeholder tokens in
    `layers` (None = all); in the other layers the placeholders are hidden from the question.
    Filler text never sees the placeholders."""
    NL = model.config.num_hidden_layers
    layers = list(range(NL)) if layers is None else list(layers)
    dtype = next(model.parameters()).dtype
    rows, lps = [], []
    order = sorted(range(len(rexs)), key=lambda j: len(rexs[j]["ids"]))
    i = 0
    for _ in range(len(order)):
        if i >= len(order):
            break
        step = max(1, min(batch, int(4e6 / len(rexs[order[i]]["ids"]) ** 2)))  # long prompts: fewer at a time (10 GB card)
        idx = order[i:i + step]
        i += step
        b = [rexs[j] for j in idx]
        ids, att, offs = collate(tok, b)
        r_, c_ = [], []
        for j, e in enumerate(b):
            m0, m1 = e["spans"]["M"]
            r_ += [j] * (m1 - m0)
            c_ += list(range(offs[j] + m0, offs[j] + m1))
        r_, c_ = torch.tensor(r_, device=ids.device), torch.tensor(c_, device=ids.device)
        saved = {l: (torch.cat([m["k"][l] for e in b for m in e["mems"]]), torch.cat([m["v"][l] for e in b for m in e["mems"]])) for l in layers}
        on = additive(allow_matrix(b, att, offs, [("F", "M")]), dtype)
        off = additive(allow_matrix(b, att, offs, [("F", "M"), ("Q", "M")]), dtype)
        masks = {l: (on if l in layers else off) for l in range(NL)}
        with inject_kv(model, saved, r_, c_):
            lp = last_logprobs(model, ids, att, masks)
        rows += zip(idx, tally(lp, b))
        lps += zip(idx, lp.cpu())
    rows = [r for _, r in sorted(rows)]
    n = len(rows)
    res = {"vocab": sum(r[0] for r in rows) / n, "cand": sum(r[1] for r in rows) / n, "logp": sum(r[2] for r in rows) / n,
           "swap": sum(r[3] for r in rows) / n, "rows": rows}
    if want_logprobs:
        res["lp"] = torch.stack([x for _, x in sorted(lps, key=lambda t: t[0])])
    return res


# ---------------------------------------------------------------- round 2 tools (exp089 onward)

def rot(x, cos, sin):
    """The rotary position step on [..., T, head width] (as transformers' apply_rotary_pos_emb)."""
    h = x.shape[-1] // 2
    return x * cos + torch.cat((-x[..., h:], x[..., :h]), -1) * sin


@torch.no_grad()
def attention_from(model, tok, exs, row_label, col_labels, batch=24):
    """Where do the tokens of span `row_label` look? Returns [examples, layers, heads, len(col_labels)]:
    the attention mass (averaged over the row tokens) that falls on each column span, computed from the
    recorded queries and keys exactly as the model does (ordinary causal run, nothing hidden)."""
    NL, NH = model.config.num_hidden_layers, model.config.num_attention_heads
    HD = model.config.hidden_size // NH
    REP = NH // model.config.num_key_value_heads
    out = torch.zeros(len(exs), NL, NH, len(col_labels))
    for i in range(0, len(exs), batch):
        b = exs[i:i + batch]
        ids, att, offs = collate(tok, b)
        qs, ks = {}, {}
        hooks = []
        for l, layer in enumerate(model.model.layers):
            hooks.append(layer.self_attn.q_proj.register_forward_hook(lambda m, a, o, l=l: qs.__setitem__(l, o.detach())))
            hooks.append(layer.self_attn.k_proj.register_forward_hook(lambda m, a, o, l=l: ks.__setitem__(l, o.detach())))
        model.model(input_ids=ids, attention_mask=att)
        for h in hooks:
            h.remove()
        T = ids.shape[1]
        cos, sin = model.model.rotary_emb(qs[0], torch.arange(T, device=ids.device)[None])
        cos, sin = cos[0], sin[0]
        for j, e in enumerate(b):
            rows = torch.tensor([offs[j] + t for r0, r1 in _ranges(e, row_label) for t in range(r0, r1)], device=ids.device)
            if len(rows) == 0:
                continue
            for l in range(NL):
                q = rot(qs[l][j, rows].view(len(rows), NH, HD).transpose(0, 1), cos[rows], sin[rows])              # [H, n, HD]
                k = rot(ks[l][j].view(T, NH // REP, HD).transpose(0, 1).repeat_interleave(REP, dim=0), cos, sin)     # [H, T, HD]
                lg = (q @ k.transpose(-1, -2)) * HD ** -0.5
                ok = (torch.arange(T, device=ids.device)[None, :] <= rows[:, None]) & att[j].bool()[None, :]
                p = torch.softmax(lg.masked_fill(~ok[None], float("-inf")), -1)                                        # [H, n, T]
                for c, lab in enumerate(col_labels):
                    cols = [offs[j] + t for r0, r1 in _ranges(e, lab) for t in range(r0, r1)]
                    if cols:
                        out[i + j, l, :, c] = p[:, :, cols].sum(-1).mean(-1).cpu()
    return out


@contextlib.contextmanager
def inject_resid(model, block, saved, rows, cols):
    """After block `block`, overwrite the state of chosen (placeholder) tokens with saved states [n, width].
    The blocks above then compute those tokens' keys and values themselves."""
    def post(m, a, out):
        t = (out[0] if isinstance(out, tuple) else out).clone()
        t[rows, cols] = saved.to(t.device, t.dtype)
        return (t,) + tuple(out[1:]) if isinstance(out, tuple) else t
    h = model.model.layers[block].register_forward_hook(post)
    try:
        yield
    finally:
        h.remove()


@torch.no_grad()
def save_resid(model, tok, exs, labels, block, batch=32):
    """For each example: the state after block `block` of the tokens in spans `labels`, [n, width] float32 CPU."""
    res = [None] * len(exs)
    for i in range(0, len(exs), batch):
        b = exs[i:i + batch]
        ids, att, offs = collate(tok, b)
        got = {}
        h = model.model.layers[block].register_forward_hook(lambda m, a, o: got.__setitem__("x", (o[0] if isinstance(o, tuple) else o).detach()))
        model.model(input_ids=ids, attention_mask=att)
        h.remove()
        for j, e in enumerate(b):
            pos = sorted(offs[j] + t for lab in labels for r0, r1 in _ranges(e, lab) for t in range(r0, r1))
            res[i + j] = got["x"][j, pos].float().cpu()
    return res


def filler_bank(tok):
    """Token lists of unrelated text, by kind. "general_a" is used for training, the others are held out."""
    from . import texts as tx
    enc = lambda s_: tok(s_, add_special_tokens=False)["input_ids"]  # noqa: E731
    g = [x for x in tx.GENERAL.split("\n") if x.strip()]
    qa = ("Q: What is the capital of the northern province?\nA: Halden\n\nQ: Who repaired the clock in the square?\nA: the smith\n\n"
          "Q: Which river runs past the mill?\nA: the Orne\n\nQ: What did the baker sell on Sunday?\nA: rolls\n\n")
    code = ("def total(items):\n    s = 0\n    for x in items:\n        s += x\n    return s\n\nfor i in range(10):\n    print(i, total([i, i + 1]))\n\n"
            "if name == 'main':\n    run(config)\nelse:\n    stop()\n\n")
    return {"general_a": [enc(" " + x) for x in g[:20]], "general_b": [enc(" " + x) for x in g[20:]],
            "numeric": [enc(" " + x) for x in tx.NUMERIC.split("\n") if x.strip()], "qa": [enc(qa)], "code": [enc(code)]}


def make_filler(bank, kind, n_tokens, rng, end_ids):
    """About n_tokens of filler of one kind (pieces drawn at random, cut to length), ending in a line break."""
    if n_tokens <= 0:
        return []
    out = []
    for _ in range(200):
        if len(out) >= n_tokens:
            break
        out += rng.choice(bank[kind])
    return out[:n_tokens] + list(end_ids)


# ---------------------------------------------------------------- other kinds of named thing (exp089 onward)

_M = ATTRS["month"][3]
COUNTRIES = ["France", "Spain", "Italy", "Germany", "Poland", "Japan", "China", "India", "Brazil", "Canada", "Egypt", "Kenya", "Mexico", "Sweden",
             "Norway", "Greece", "Turkey", "Peru", "Ireland", "Austria", "Russia", "Portugal", "Australia", "Scotland"]
PRODUCTS = ["wine", "cheese", "silk", "glass", "steel", "coal", "salt", "wool", "tea", "coffee", "beer", "honey", "bread", "paper", "soap", "lace"]
BUILDINGS = ["church", "castle", "bridge", "tower", "library", "hospital", "museum", "station", "factory", "market", "school", "prison", "mill", "theatre"]
DIET = ["fish", "grass", "insects", "fruit", "leaves", "seeds", "meat", "berries", "nuts", "worms", "eggs", "roots", "moss", "honey"]
HABITAT = ["forest", "desert", "ocean", "mountains", "jungle", "river", "swamp", "caves", "hills", "snow", "fields", "trees"]
NUMS = ["two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "twelve"]
MATERIALS = ["steel", "wood", "glass", "plastic", "copper", "iron", "gold", "silver", "stone", "paper", "rubber", "leather", "clay", "brass"]
ROOMS = ["kitchen", "garage", "bedroom", "garden", "office", "bathroom", "cellar", "attic", "hall", "barn", "shed", "library"]
GOODS = ["cars", "shoes", "books", "toys", "phones", "clothes", "furniture", "computers", "bikes", "watches", "flowers", "tools", "boats", "hats"]
FIELDS = ["physics", "chemistry", "biology", "medicine", "economics", "geology", "astronomy", "psychology", "mathematics", "history", "music", "law"]
ATTRS.update({
    "tw_country": ("{n} is a town in {v}.", "In which country is {n}?", "Which country is {n} in?", COUNTRIES),
    "tw_product": ("{n} is famous for its {v}.", "What is {n} famous for?", "Which product is {n} known for?", PRODUCTS),
    "tw_building": ("The oldest building in {n} is the {v}.", "What is the oldest building in {n}?", "Which building in {n} is the oldest?", BUILDINGS),
    "tw_flag": ("The flag of {n} is {v}.", "What colour is the flag of {n}?", "Which colour is the flag of {n}?", _K),
    "tw_founder": ("{n} was founded by a {v}.", "What was the job of the founder of {n}?", "Who founded {n}?", _J),
    "an_eats": ("The {n} eats {v}.", "What does the {n} eat?", "What is the food of the {n}?", DIET),
    "an_lives": ("The {n} lives in the {v}.", "Where does the {n} live?", "What is the home of the {n}?", HABITAT),
    "an_colour": ("The {n} is {v}.", "What colour is the {n}?", "Which colour is the {n}?", _K),
    "an_legs": ("The {n} has {v} legs.", "How many legs does the {n} have?", "What is the number of legs of the {n}?", NUMS),
    "an_hunter": ("The {n} is hunted by the {v}.", "Which animal hunts the {n}?", "What animal is the {n} hunted by?", _P),
    "ob_material": ("The {n} is made of {v}.", "What is the {n} made of?", "Which material is the {n} made of?", MATERIALS),
    "ob_colour": ("The {n} is painted {v}.", "What colour is the {n}?", "Which colour is the {n}?", _K),
    "ob_room": ("The {n} is kept in the {v}.", "Where is the {n} kept?", "In which room is the {n} kept?", ROOMS),
    "ob_user": ("The {n} is used by the {v}.", "Who uses the {n}?", "By whom is the {n} used?", _J),
    "ob_wheels": ("The {n} has {v} wheels.", "How many wheels does the {n} have?", "What is the number of wheels of the {n}?", NUMS),
    "or_sells": ("{n} sells {v}.", "What does {n} sell?", "Which goods does {n} sell?", GOODS),
    "or_based": ("{n} is based in {v}.", "Where is {n} based?", "In which city is {n} based?", _C),
    "or_logo": ("The logo of {n} is {v}.", "What colour is the logo of {n}?", "Which colour is the logo of {n}?", _K),
    "or_founded": ("{n} was founded in {v}.", "In which month was {n} founded?", "What is the founding month of {n}?", _M),
    "or_boss": ("The head of {n} is a former {v}.", "What was the head of {n} before?", "What was the earlier job of the head of {n}?", _J),
    "te_field": ("The {n} effect is studied in {v}.", "In which field is the {n} effect studied?", "Which field studies the {n} effect?", FIELDS),
    "te_city": ("The {n} effect was discovered in {v}.", "Where was the {n} effect discovered?", "In which city was the {n} effect discovered?", _C),
    "te_month": ("The {n} effect is strongest in {v}.", "In which month is the {n} effect strongest?", "When is the {n} effect strongest?", _M),
    "te_material": ("The {n} effect is seen in {v}.", "In which material is the {n} effect seen?", "Which material shows the {n} effect?", MATERIALS),
})
# kind: (attributes, capitalised name?, word in front of the mnemonic line)
KINDS = {
    "person": (TRAIN_ATTRS, True, "People"),
    "town": (["tw_country", "tw_product", "tw_building", "tw_flag", "tw_founder"], True, "Names"),
    "animal": (["an_eats", "an_lives", "an_colour", "an_legs", "an_hunter"], False, "Names"),
    "object": (["ob_material", "ob_colour", "ob_room", "ob_user", "ob_wheels"], False, "Names"),
    "org": (["or_sells", "or_based", "or_logo", "or_founded", "or_boss"], True, "Names"),
    "term": (["te_field", "te_city", "te_month", "te_material"], True, "Names"),
}


def make_word(rng, held, cap):
    """One invented word (2-3 syllables); held-out words start with syllables training words never start with."""
    a = SYL_A[20:] if held else SYL_A[:20]
    w = rng.choice(a) + rng.choice(SYL_B) + rng.choice(["", "", rng.choice(SYL_A)])
    return w.capitalize() if cap else w


def make_kind_worlds(rng, n, values, kind, held_names=False, value_part=None, people=2, n_attr=3, label=None):
    """Like make_worlds, for any kind of named thing. A person keeps a two-word name; everything else has a one-word name."""
    attrs, cap, lab = KINDS[kind]
    attrs = [a for a in attrs if len(values[a]) >= 4]
    if kind == "person":
        ws = make_worlds(rng, n, values, attrs=attrs, held_names=held_names, value_part=value_part, people=people, n_attr=n_attr)
    else:
        ws, seen = [], set()
        for _ in range(n):
            names = []
            for _ in range(50):
                nm = make_word(rng, held_names, cap)
                if nm not in seen and nm not in names:
                    names.append(nm)
                    seen.add(nm)
                if len(names) == people:
                    break
            at = rng.sample(attrs, min(n_attr, len(attrs)))
            facts = {}
            for a in at:
                vals = values[a]
                cut = (3 * len(vals)) // 4
                pool = vals if value_part is None else (vals[:cut] if value_part == "train" else vals[cut:])
                if len(pool) < people:
                    pool = vals
                for nm, v in zip(names, rng.sample(pool, people)):
                    facts[(nm, a)] = v
            ws.append({"names": names, "attrs": at, "facts": facts})
    for w in ws:
        w["kind"], w["label"] = kind, (label or lab)
    return ws


# real things with a fact the model may already know (exp089 "real" section)
REAL_CITY = {"Paris": "France", "Madrid": "Spain", "Rome": "Italy", "Berlin": "Germany", "Warsaw": "Poland", "Tokyo": "Japan", "Beijing": "China",
             "Delhi": "India", "Toronto": "Canada", "Cairo": "Egypt", "Nairobi": "Kenya", "Stockholm": "Sweden", "Oslo": "Norway", "Athens": "Greece",
             "Lima": "Peru", "Dublin": "Ireland", "Vienna": "Austria", "Moscow": "Russia", "Lisbon": "Portugal", "Sydney": "Australia",
             "Istanbul": "Turkey", "Milan": "Italy", "Munich": "Germany", "Barcelona": "Spain", "Osaka": "Japan", "Shanghai": "China",
             "Mumbai": "India", "Lyon": "France", "Venice": "Italy", "Hamburg": "Germany"}


def make_real_worlds(rng, n, values, cities=None):
    """Passages about two REAL cities: the country (stated truly or, half the time, wrongly on purpose) and two
    facts with no prior (product, flag colour). w["truth"][name] is the real country; w["contrary"] the set of names lied about."""
    ok = [c for c, k in REAL_CITY.items() if k in values["tw_country"] and (cities is None or c in cities)]
    ws = []
    for _ in range(n):
        names = rng.sample(ok, 2)
        if REAL_CITY[names[0]] == REAL_CITY[names[1]]:
            names[1] = next(c for c in ok if REAL_CITY[c] != REAL_CITY[names[0]] and c != names[0])
        at = ["tw_country"] + rng.sample(["tw_product", "tw_flag", "tw_building"], 2)
        rng.shuffle(at)
        facts, contrary = {}, set()
        for a in at:
            if a == "tw_country":
                for nm in names:
                    if rng.random() < 0.5:
                        facts[(nm, a)] = REAL_CITY[nm]
                    else:
                        facts[(nm, a)] = rng.choice([k for k in values[a] if k not in (REAL_CITY[names[0]], REAL_CITY[names[1]])])
                        contrary.add(nm)
            else:
                for nm, v in zip(names, rng.sample(values[a], 2)):
                    facts[(nm, a)] = v
        ws.append({"names": names, "attrs": at, "facts": facts, "kind": "town", "label": "Names", "truth": {nm: REAL_CITY[nm] for nm in names},
                   "contrary": contrary})
    return ws



# ---------------------------------------------------------------- round 3: several passages in one prompt, free text

def add_blocks(tok, e, foreign, values, design, rng):
    """Put further, unrelated passage+line blocks (worlds in `foreign`) into example e, before or after its
    own block, in random order. New spans: B1..B9 = each block (own included) in order, Bpre<k> = everything
    in blocks before block k, Bx = the foreign blocks, Mfor = the mnemonic tokens of the foreign lines.
    With the mask pairs of BLOCK_HIDE no block can look at another block, so every line is written as if
    its passage stood alone: the same situation as mnemonics saved from different passages and replayed."""
    p0, a1 = e["spans"]["P"][0], e["spans"]["A"][1]
    own = e["ids"][p0:a1]
    blocks = []
    for fw in foreign:
        fb = build(tok, fw, fw["names"][0], fw["attrs"][0], "d:" + design, values)
        f0, f1 = fb["spans"]["P"][0], fb["spans"]["A"][1]
        blocks.append((fb["ids"][f0:f1], [(x - f0, y - f0) for x, y in fb["spans"]["Mown"] + fb["spans"]["Moth"]]))
    order = list(range(len(blocks) + 1))          # index len(blocks) = the own block
    rng.shuffle(order)
    ids, ranges, mfor, own_at = e["ids"][:p0], [], [], None
    for j in order:
        start = len(ids)
        if j == len(blocks):
            own_at = start
            ids += own
        else:
            ids += blocks[j][0]
            mfor += [(start + x, start + y) for x, y in blocks[j][1]]
        ranges.append((start, len(ids)))
    total = len(ids) - a1                         # shift of everything after the own block
    ids += e["ids"][a1:]
    pre = own_at - p0

    def shift(r):
        if p0 <= r[0] < a1:                       # inside the own block
            return (r[0] + pre, r[1] + pre)
        return (r[0] + total, r[1] + total) if r[0] >= a1 else r
    spans = {}
    for lab, v in e["spans"].items():
        spans[lab] = [shift(r) for r in v] if isinstance(v, list) else shift(v)
    spans["Bx"] = [r for r, j in zip(ranges, order) if j != len(blocks)]
    spans["Mfor"] = mfor
    for k, r in enumerate(ranges, 1):
        spans[f"B{k}"] = [r]
        spans[f"Bpre{k}"] = ranges[:k - 1]
    return dict(e, ids=ids, spans=spans)


# mask pairs for prompts made by add_blocks: question and filler see no block; no block sees an earlier block
BLOCK_HIDE = [("Q", "Bx"), ("F", "Bx")] + [(f"B{k}", f"Bpre{k}") for k in range(2, 10)]

# several ways to say each fact about a person. {S} subject at the start of a sentence, {s} subject inside a
# sentence, {P} possessive at the start. Form 0 is the round-1 template; forms 1-2 are for training; form 3 is held out.
FORMS = {
    "job": ["{S} works as a {v}.", "{S} is a {v} by trade.", "{S} earns a living as a {v}.", "Everyone knows {s} as the local {v}."],
    "city": ["{S} lives in {v}.", "{S} has a home in {v}.", "{S} moved to {v} years ago and stayed.", "The city {s} calls home is {v}."],
    "colour": ["{P} favourite colour is {v}.", "{S} likes the colour {v} best.", "The colour {s} loves most is {v}.", "Ask {s} for a colour and the answer is always {v}."],
    "pet": ["{S} has a pet {v}.", "{S} keeps a {v} as a pet.", "{S} owns a pet {v}.", "At home {s} looks after a {v}."],
    "food": ["{P} favourite food is {v}.", "{S} loves to eat {v}.", "{S} likes {v} more than any other food.", "Give {s} a plate of {v} and all is well."],
}
CLAUSE = {"job": "works as a {v}", "city": "lives in {v}", "colour": "likes {v} best of all colours", "pet": "keeps a pet {v}", "food": "loves to eat {v}"}
ASIDES = ["The weather had been mild all week.", "Nobody in the street paid much attention.", "It was a quiet morning.", "The bus was late again.",
          "There was a market in the square that day.", "A dog barked somewhere far off.", "The shops had just opened.", "Rain was expected by the evening.",
          # held out (never in training):
          "The church clock struck ten.", "Two children ran past with a kite.", "Someone was mending a fence nearby.", "The river was high after the storm."]


NEG = {"job": ["{S} has never worked as a {d}.", "Nobody would take {s} for a {d}."], "city": ["{S} has never lived in {d}.", "{S} left {d} long ago."],
       "colour": ["{S} cannot stand the colour {d}.", "{S} never wears {d}."], "pet": ["{S} would never keep a {d}.", "{S} once had a {d}, but no longer."],
       "food": ["{S} refuses to eat {d}.", "{S} has had enough of {d}."]}


def free_sentences(w, rng, level, forms=(1, 2), asides=ASIDES[:8], values=None):
    """A less templated passage about the world's two people, as a list of (sentence, owner, [attributes]).
    level 1: varied sentence forms, full name every time, grouped by person.
    level 2: + pronouns: after the first mention a person is "she" / "he".
    level 3: + sentences that have nothing to do with the facts in between.
    level 4: + two facts in one sentence, and the two people's facts interleaved (name used again after a switch).
    level 5: + decoy sentences that name another value of the same kind which is NOT the fact ("X has never lived in Rome.")."""
    pron = [("She", "she", "Her"), ("He", "he", "His")]
    rng.shuffle(pron)
    out, last = [], None
    items = []
    for i, x in enumerate(w["names"]):
        ats = list(w["attrs"])
        rng.shuffle(ats)
        groups = [[y] for y in ats]
        if level >= 4 and len(ats) >= 2 and all(y in CLAUSE for y in ats[:2]):
            groups = [ats[:2]] + [[y] for y in ats[2:]]
        items.append([(i, x, g) for g in groups])
    if level >= 4:                                # interleave the two people's sentences
        seq = []
        for k in range(max(len(v) for v in items)):
            for v in items:
                if k < len(v):
                    seq.append(v[k])
    else:
        seq = [t for v in items for t in v]
    mentioned = set()
    for i, x, g in seq:
        use_pron = level >= 2 and x in mentioned and last == x
        S, s_, P = (pron[i % 2][0], pron[i % 2][1], pron[i % 2][2]) if use_pron else (x, x, x + "'s")
        if len(g) == 2:
            text = f"{S} " + CLAUSE[g[0]].format(v=w["facts"][(x, g[0])]) + " and " + CLAUSE[g[1]].format(v=w["facts"][(x, g[1])]) + "."
        else:
            text = FORMS[g[0]][rng.choice(forms)].format(S=S, s=s_, P=P, v=w["facts"][(x, g[0])])
        decoy = None
        if level >= 5 and values is not None and len(g) == 1 and g[0] in NEG and rng.random() < 0.6:
            # level 5: a sentence that names ANOTHER value of the same kind, which is NOT the fact
            pool = [v for v in values[g[0]] if v not in [w["facts"][(n2, g[0])] for n2 in w["names"]]]
            decoy = (rng.choice(NEG[g[0]]).format(S=S, s=s_, d=rng.choice(pool)), None, [])
        before = decoy is not None and rng.random() < 0.5
        if before:
            out.append(decoy)
        out.append((text, x, list(g)))
        if decoy is not None and not before:
            out.append(decoy)
        mentioned.add(x)
        last = x
        if level >= 3 and rng.random() < 0.5:
            out.append((rng.choice(asides), None, []))
    return out
