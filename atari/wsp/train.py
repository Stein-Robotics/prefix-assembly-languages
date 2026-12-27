"""Masked gradient training: gradients decide HOW the weights change, a mask chosen from
the mechanism work decides WHICH weights may change and how fast (2026-12-12).

  encode_items   prompts + answers as token lists for training on the answer tokens only.
  masked_train   Adam on chosen parameters; after every step each parameter's update is
                 multiplied by its mask (1 = free, 0 = frozen, in between = slower), so a
                 mask is a per-weight learning rate.
  snapshot / restore   put the model back exactly as it was.

First used in exp015. Needs a GPU.
"""
import torch

from . import evaluate as ev


def encode_items(tok, shots, items):
    enc = []
    for it in items:
        p = tok(ev.make_prompt(shots, it))["input_ids"]
        a = tok(" " + it["answer"] + "\n", add_special_tokens=False)["input_ids"]
        enc.append((p, a))
    return enc


def snapshot(model):
    return {n: p.data.clone() for n, p in model.named_parameters()}


def restore(model, snap):
    for n, p in model.named_parameters():
        p.data.copy_(snap[n])


def masked_train(model, tok, enc, masks, lr=1e-4, steps=200, batch=50, seed=0, micro=10):
    """masks: {parameter name: None (all free) or a tensor broadcastable to the parameter,
    values in [0, 1]}. Returns the last loss."""
    named = dict(model.named_parameters())
    for p in named.values():
        p.requires_grad_(False)
    ps = {n: named[n] for n in masks}
    for p in ps.values():
        p.requires_grad_(True)
    opt = torch.optim.Adam(list(ps.values()), lr=lr)
    g = torch.Generator().manual_seed(seed)
    done, loss = 0, None
    while done < steps:
        order = torch.randperm(len(enc), generator=g).tolist()
        for i in range(0, len(order), batch):
            if done >= steps:
                break
            b = [enc[j] for j in order[i:i + batch]]
            L = max(len(p) + len(a) for p, a in b)
            ids = torch.full((len(b), L), tok.pad_token_id)
            att = torch.zeros((len(b), L), dtype=torch.long)
            lab = torch.full((len(b), L), -100)
            for j, (p, a) in enumerate(b):
                full = p + a
                ids[j, L - len(full):] = torch.tensor(full)
                att[j, L - len(full):] = 1
                lab[j, L - len(a):] = torch.tensor(a)
            # in chunks of `micro` prompts, scores only at the positions that predict an
            # answer token: keeps whole-model training inside the 10 GB card
            opt.zero_grad()
            n_tok = int((lab[:, 1:] != -100).sum())
            total = 0.0
            for c in range(0, len(b), micro):
                h = model.model(input_ids=ids[c:c + micro].cuda(),
                                attention_mask=att[c:c + micro].cuda()).last_hidden_state[:, :-1]
                tgt = lab[c:c + micro, 1:].cuda()
                keep = tgt != -100
                part = torch.nn.functional.cross_entropy(model.lm_head(h[keep]), tgt[keep], reduction="sum") / n_tok
                part.backward()
                total += part.item()
            loss = torch.tensor(total)
            prev = {n: p.data.clone() for n, p in ps.items() if masks[n] is not None}
            opt.step()
            for n, old in prev.items():
                ps[n].data.copy_(old + masks[n].to(old.device, old.dtype) * (ps[n].data - old))
            done += 1
    for p in ps.values():
        p.requires_grad_(False)
    return loss.item()


# ---- masks -------------------------------------------------------------------------

def mlp_masks(blocks, parts=("down_proj", "gate_proj", "up_proj")):
    """Whole MLP blocks free."""
    return {f"model.layers.{l}.mlp.{p}.weight": None for l in blocks for p in parts}


def unit_masks(model, picks):
    """picks {block: unit indices}: only those units' input and output weights free."""
    n_units = model.model.layers[0].mlp.down_proj.in_features
    m = {}
    for l, idx in picks.items():
        col = torch.zeros(1, n_units)
        col[0, idx] = 1
        row = torch.zeros(n_units, 1)
        row[idx, 0] = 1
        m[f"model.layers.{l}.mlp.down_proj.weight"] = col
        m[f"model.layers.{l}.mlp.gate_proj.weight"] = row
        m[f"model.layers.{l}.mlp.up_proj.weight"] = row
    return m


def head_masks(model, heads):
    """heads [(layer, head)]: only those heads' query rows and output columns free."""
    width = model.config.hidden_size
    hd = width // model.config.num_attention_heads
    m = {}
    for l, h in heads:
        q = m.setdefault(f"model.layers.{l}.self_attn.q_proj.weight", torch.zeros(width, 1))
        q[h * hd:(h + 1) * hd, 0] = 1
        o = m.setdefault(f"model.layers.{l}.self_attn.o_proj.weight", torch.zeros(1, width))
        o[0, h * hd:(h + 1) * hd] = 1
    return m


def difference(model, snap):
    """{parameter name: trained minus original} for the parameters that changed (CPU)."""
    out = {}
    for n, p in model.named_parameters():
        d = p.data - snap[n]
        if d.abs().max() > 0:
            out[n] = d.cpu()
    return out


def add_difference(model, diff, scale=1.0, only=None):
    """Add a stored difference (or the part of it whose names contain `only`) to the model."""
    named = dict(model.named_parameters())
    for n, d in diff.items():
        if only is None or any(o in n for o in only):
            named[n].data += scale * d.to(named[n].device)


def grad_map(model, tok, enc, micro=10):
    """{parameter name: gradient of the average loss over enc} (CPU), weights untouched.
    Says where the loss on these items would most like the weights to change. (exp023)"""
    named = dict(model.named_parameters())
    for p in named.values():
        p.requires_grad_(True)
        p.grad = None
    n_tok = sum(len(a) for _, a in enc)
    for c in range(0, len(enc), micro):
        b = enc[c:c + micro]
        L = max(len(p) + len(a) for p, a in b)
        ids = torch.full((len(b), L), tok.pad_token_id)
        att = torch.zeros((len(b), L), dtype=torch.long)
        lab = torch.full((len(b), L), -100)
        for j, (p, a) in enumerate(b):
            full = p + a
            ids[j, L - len(full):] = torch.tensor(full)
            att[j, L - len(full):] = 1
            lab[j, L - len(a):] = torch.tensor(a)
        h = model.model(input_ids=ids.cuda(), attention_mask=att.cuda()).last_hidden_state[:, :-1]
        tgt = lab[:, 1:].cuda()
        keep = tgt != -100
        (torch.nn.functional.cross_entropy(model.lm_head(h[keep]), tgt[keep], reduction="sum") / n_tok).backward()
    out = {n: p.grad.detach().cpu() for n, p in named.items() if p.grad is not None}
    for p in named.values():
        p.grad = None
        p.requires_grad_(False)
    return out


def fresh_items(bench, name, n, seed, skip_pairs=()):
    """n items of a benchmark task that appear nowhere in the benchmark (any split)."""
    import random
    from . import tasks
    gen, needs_rng = tasks.ALL[name]
    items = list(gen(random.Random(seed + 1000)) if needs_rng else gen())
    used = {it["prompt"] for part in bench[name].values() for it in part}
    skip = {f"What is {a} + {b}?" for a, b in skip_pairs}
    seen, fresh = set(), []
    for it in items:
        if it["prompt"] in used or it["prompt"] in seen or it["prompt"] in skip:
            continue
        seen.add(it["prompt"])
        fresh.append(it)
    random.Random(seed).shuffle(fresh)
    return fresh[:n]
