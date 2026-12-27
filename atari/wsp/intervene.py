"""Intervention tools: change what flows through the model during a run (weights untouched).

Everything here works on the LAST token of each text, which is the token the next answer
piece is predicted from. Texts are left-padded, so the last token lines up across a batch.

  pad_left        tokenise texts into one left-padded batch.
  score_last      accuracy and log-probability of a target token at the last position.
  last_states     the state after every layer at the last token.
  knockout        switch off attention heads / MLP blocks / whole attention layers at the
                  last token, by replacing their output with its average over the batch
                  (removes what is specific to this prompt, keeps the typical level).
  scale           turn heads or MLP blocks up or down at the last token.
  set_resid_last  overwrite or shift the state at the last token after a given layer
                  (used to swap in another prompt's state, or to push along a direction).
  attention_last  where each head looks from the last token.
  unit_acts       activation of every MLP unit at the last token (exp009).
  units           silence chosen MLP units, or make them respond more or less strongly (exp009).
  sharpen         make a head's attention more (or less) concentrated at every token (exp010).
  fetch_from      make a head fetch from chosen tokens only, at the last token (exp010).

First used in exp002 unless marked. Needs a GPU.
"""
import contextlib

import torch


def pad_left(tok, texts, device="cuda"):
    # a text may also be given as a ready list of token ids
    ids_list = [t if isinstance(t, list) else tok(t)["input_ids"] for t in texts]
    L = max(map(len, ids_list))
    ids = torch.full((len(ids_list), L), tok.pad_token_id)
    att = torch.zeros((len(ids_list), L), dtype=torch.long)
    for j, x in enumerate(ids_list):
        ids[j, L - len(x):] = torch.tensor(x)
        att[j, L - len(x):] = 1
    return ids.to(device), att.to(device), [L - len(x) for x in ids_list]


@torch.no_grad()
def score_last(model, tok, texts, targets, batch=None):
    """Predict the next token after each text. targets: token ids. One batch by default,
    so that knockout's batch average is taken over all the texts."""
    batch = batch or len(texts)
    preds, lps = [], []
    for i in range(0, len(texts), batch):
        ids, att, _ = pad_left(tok, texts[i:i + batch])
        h = model.model(input_ids=ids, attention_mask=att).last_hidden_state[:, -1]
        lp = torch.log_softmax(model.lm_head(h).float(), -1)
        t = torch.tensor(targets[i:i + batch], device=lp.device)
        preds.append(lp.argmax(-1).cpu())
        lps.append(lp.gather(1, t[:, None])[:, 0].cpu())
    preds, lps = torch.cat(preds), torch.cat(lps)
    hit = preds == torch.tensor(targets)
    return {"acc": hit.float().mean().item(), "logp": lps.mean().item(), "preds": preds, "hit": hit}


@torch.no_grad()
def last_states(model, tok, texts):
    """[n, layers + 1, width] float32 on the CPU: state at the last token after every layer (entry 0 = embedding;
    the final entry has already been through the final norm)."""
    out = []
    for i in range(0, len(texts), 100):
        ids, att, _ = pad_left(tok, texts[i:i + 100])
        hs = model.model(input_ids=ids, attention_mask=att, output_hidden_states=True).hidden_states
        out.append(torch.stack([h[:, -1] for h in hs], 1).float().cpu())
    return torch.cat(out)


def _last_mean(x):
    x = x.clone()
    x[:, -1] = x[:, -1].mean(0, keepdim=True)
    return x


@contextlib.contextmanager
def knockout(model, heads=(), mlps=(), attns=()):
    """heads: [(layer, head)], mlps: [layer], attns: [layer]; layers are 0-based blocks."""
    hooks = []
    layers = model.model.layers
    nh = model.config.num_attention_heads
    hd = model.config.hidden_size // nh
    by_layer = {}
    for l, h in heads:
        by_layer.setdefault(l, []).append(h)
    for l, hl in by_layer.items():
        def pre(mod, args, hl=hl):
            x = args[0].clone()
            for h in hl:
                x[:, -1, h * hd:(h + 1) * hd] = x[:, -1, h * hd:(h + 1) * hd].mean(0, keepdim=True)
            return (x,) + tuple(args[1:])
        hooks.append(layers[l].self_attn.o_proj.register_forward_pre_hook(pre))
    for l in mlps:
        hooks.append(layers[l].mlp.register_forward_hook(lambda m, a, out: _last_mean(out)))
    for l in attns:
        def post(m, a, out):
            if isinstance(out, tuple):
                return (_last_mean(out[0]),) + tuple(out[1:])
            return _last_mean(out)
        hooks.append(layers[l].self_attn.register_forward_hook(post))
    try:
        yield
    finally:
        for h in hooks:
            h.remove()


@contextlib.contextmanager
def scale(model, heads=None, mlps=None):
    """Turn parts up or down at the last token. heads: {(layer, head): factor},
    mlps: {layer: factor}. Factor 1 = unchanged, 0 = silent, 2 = twice as loud.
    First used in exp004."""
    hooks = []
    layers = model.model.layers
    nh = model.config.num_attention_heads
    hd = model.config.hidden_size // nh
    by_layer = {}
    for (l, h), f in (heads or {}).items():
        by_layer.setdefault(l, []).append((h, f))
    for l, hl in by_layer.items():
        def pre(mod, args, hl=hl):
            x = args[0].clone()
            for h, f in hl:
                x[:, -1, h * hd:(h + 1) * hd] *= f
            return (x,) + tuple(args[1:])
        hooks.append(layers[l].self_attn.o_proj.register_forward_pre_hook(pre))
    for l, f in (mlps or {}).items():
        def post(m, a, out, f=f):
            out = out.clone()
            out[:, -1] *= f
            return out
        hooks.append(layers[l].mlp.register_forward_hook(post))
    try:
        yield
    finally:
        for h in hooks:
            h.remove()


@contextlib.contextmanager
def set_resid_last(model, block, fn):
    """After block `block` (0-based), replace the last-token state x [batch, width] by fn(x)."""
    def post(m, a, out):
        t = (out[0] if isinstance(out, tuple) else out).clone()
        t[:, -1] = fn(t[:, -1]).to(t.device, t.dtype)
        return (t,) + tuple(out[1:]) if isinstance(out, tuple) else t
    h = model.model.layers[block].register_forward_hook(post)
    try:
        yield
    finally:
        h.remove()


@torch.no_grad()
def attention_last(model, tok, texts):
    """Attention from the last token: [n, layers, heads, padded length], plus each text's
    left-padding offset. The model must be loaded with attn_implementation='eager'."""
    ids, att, offs = pad_left(tok, texts)
    out = model.model(input_ids=ids, attention_mask=att, output_attentions=True).attentions
    return torch.stack([a[:, :, -1, :] for a in out], 1).float().cpu(), offs


@torch.no_grad()
def unit_acts(model, tok, texts, blocks, batch=250):
    """{block: [n, units] float32 CPU}: activation of every MLP unit (the input of
    down_proj) at the last token. Other hooks in force stay in force."""
    store = {l: [] for l in blocks}
    hooks = [model.model.layers[l].mlp.down_proj.register_forward_pre_hook(
        lambda m, args, l=l: store[l].append(args[0][:, -1].float().cpu())) for l in blocks]
    try:
        for i in range(0, len(texts), batch):
            ids, att, _ = pad_left(tok, texts[i:i + batch])
            model.model(input_ids=ids, attention_mask=att)
    finally:
        for h in hooks:
            h.remove()
    return {l: torch.cat(v) for l, v in store.items()}


@contextlib.contextmanager
def units(model, picks, factor=0.0):
    """picks: {block: tensor of unit indices}. At the last token, each picked unit's
    activation x becomes  average + factor * (x - average), the average taken over the
    batch. factor 0 = silenced (no longer says anything about this prompt), 1 = unchanged,
    2 = responds twice as strongly."""
    hooks = []
    for l, idx in picks.items():
        idx = torch.as_tensor(idx).cuda()

        def pre(m, args, idx=idx):
            x = args[0].clone()
            sel = x[:, -1, idx]
            mean = sel.mean(0, keepdim=True)
            x[:, -1, idx] = mean + factor * (sel - mean)
            return (x,) + tuple(args[1:])
        hooks.append(model.model.layers[l].mlp.down_proj.register_forward_pre_hook(pre))
    try:
        yield
    finally:
        for h in hooks:
            h.remove()


@contextlib.contextmanager
def sharpen(model, heads):
    """heads: {(layer, head): factor}. Multiplies the head's query by factor at every
    token, which concentrates its attention (factor > 1) or spreads it (factor < 1). The
    same thing as multiplying that head's rows of q_proj.weight by factor."""
    hooks = []
    nh = model.config.num_attention_heads
    hd = model.config.hidden_size // nh
    by_layer = {}
    for (l, h), f in heads.items():
        by_layer.setdefault(l, []).append((h, f))
    for l, hl in by_layer.items():
        def post(m, a, out, hl=hl):
            out = out.clone()
            for h, f in hl:
                out[..., h * hd:(h + 1) * hd] *= f
            return out
        hooks.append(model.model.layers[l].self_attn.q_proj.register_forward_hook(post))
    try:
        yield
    finally:
        for h in hooks:
            h.remove()


@contextlib.contextmanager
def fetch_from(model, heads):
    """heads: {(layer, head): positions [batch, k]} (token indices in the padded batch).
    At the last token the head's output becomes the plain average of what it would fetch
    from those k tokens: as if all its attention were there, equally split. Needs the
    whole set in ONE batch (the positions are per row)."""
    hooks = []
    nh = model.config.num_attention_heads
    hd = model.config.hidden_size // nh
    rep = nh // model.config.num_key_value_heads  # heads sharing one set of values
    by_layer = {}
    for (l, h), pos in heads.items():
        by_layer.setdefault(l, []).append((h, torch.as_tensor(pos)))
    for l, hl in by_layer.items():
        vals = {}

        def grab(m, a, out, vals=vals):
            vals["v"] = out

        def pre(m, args, hl=hl, vals=vals):
            x = args[0].clone()
            v = vals["v"]
            rows = torch.arange(x.shape[0], device=x.device)
            for h, pos in hl:
                g = h // rep
                pos = pos.to(x.device)
                got = torch.stack([v[rows, pos[:, j], g * hd:(g + 1) * hd] for j in range(pos.shape[1])]).mean(0)
                x[:, -1, h * hd:(h + 1) * hd] = got
            return (x,) + tuple(args[1:])
        hooks.append(model.model.layers[l].self_attn.v_proj.register_forward_hook(grab))
        hooks.append(model.model.layers[l].self_attn.o_proj.register_forward_pre_hook(pre))
    try:
        yield
    finally:
        for h in hooks:
            h.remove()


@torch.no_grad()
def block_out_last(model, tok, texts, blocks, batch=250):
    """{block: [n, width] float32 CPU}: the state at the last token right after each given
    block (before the final norm, also for the last block). First used in exp011."""
    store = {l: [] for l in blocks}

    def grab(l):
        def post(m, a, out):
            store[l].append((out[0] if isinstance(out, tuple) else out)[:, -1].float().cpu())
        return post
    hooks = [model.model.layers[l].register_forward_hook(grab(l)) for l in blocks]
    try:
        for i in range(0, len(texts), batch):
            ids, att, _ = pad_left(tok, texts[i:i + batch])
            model.model(input_ids=ids, attention_mask=att)
    finally:
        for h in hooks:
            h.remove()
    return {l: torch.cat(v) for l, v in store.items()}


@torch.no_grad()
def head_out_last(model, tok, texts, heads, batch=300):
    """{(layer, head): [n, width] float32 CPU}: what each head adds to the state at the
    last token (its own slice pushed through its output weights). First used in exp017."""
    nh = model.config.num_attention_heads
    hd = model.config.hidden_size // nh
    layers = sorted({l for l, _ in heads})
    store = {l: [] for l in layers}
    hooks = [model.model.layers[l].self_attn.o_proj.register_forward_pre_hook(
        lambda m, args, l=l: store[l].append(args[0][:, -1].float())) for l in layers]
    try:
        for i in range(0, len(texts), batch):
            ids, att, _ = pad_left(tok, texts[i:i + batch])
            model.model(input_ids=ids, attention_mask=att)
    finally:
        for h in hooks:
            h.remove()
    out = {}
    for l, h in heads:
        z = torch.cat(store[l])[:, h * hd:(h + 1) * hd]
        w = model.model.layers[l].self_attn.o_proj.weight.float()[:, h * hd:(h + 1) * hd]
        out[(l, h)] = (z @ w.T).cpu()
    return out
