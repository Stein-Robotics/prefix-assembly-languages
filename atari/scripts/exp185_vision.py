"""exp185 (part 1): the frozen VISION-language model HuggingFaceTB/SmolVLM-256M-Instruct reads a cart-pole picture.
Core (model loading, own decoder pass with a key/value prefix, picture drawing), STEP 0 plumbing and STEP 1 perception survey.
Weights frozen (language model, vision encoder, connector). Plant, bins, words and compiler are imported from exp181_control (unchanged).

Usage: python -u scripts/exp185_vision.py plumb | survey [n=100] [only=<prefix>]   (add `smoke` for a tiny CPU run)
The decoder pass is written out here (class Dec) from the model's own layers so that a prefix of free key/value vectors can sit in
front of the sequence; it is checked against the library's forward pass in `plumb`.
"""
import json
import math
import os
import random
import resource
import sys
import time
import traceback

os.environ["HF_HUB_OFFLINE"] = "1"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp181_control as C  # noqa: E402  (starts the time guard: 170 s for smoke, budget + 75 s otherwise)
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

MODEL = "HuggingFaceTB/SmolVLM-256M-Instruct"
REVISION = "d039ab0d4b9311b617e8ffec1d06c8464364aeb3"  # the one the prefix vectors were trained on
ARGS, SMOKE, opt, left, pct = C.ARGS, C.SMOKE, C.opt, C.left, C.pct
RES = "results/exp185" + ("/smoke" if SMOKE else "")
W = 512
ALIM, SLIM = 0.2, 1.5                             # largest angle (rad) and spin (rad/s) drawn; beyond 0.21 rad the pole has fallen
AMAP = ([0, 0.015, 0.07, 0.21], [0, 10, 32, 65])  # real angle (rad) -> DRAWN lean (degrees): exaggerated, piecewise linear
SMAP = ([0, 0.12, 0.6, 1.5], [0, 8, 24, 45])      # spin (rad/s) -> angle between ghost and pole (degrees)
GA = ([0, 0.015, 0.07, 0.21], [0, 0.1, 0.3, 0.5])  # gauge: fraction of the bar from its middle (five zones of equal width)
GS = ([0, 0.12, 0.6, 1.5], [0, 0.1, 0.3, 0.5])
ARROW = ([0, 0.12, 0.6, 1.5], [0, 25, 80, 150])   # arrow length in pixels
ACOL = [(30, 60, 220), (60, 200, 230), (120, 120, 120), (250, 160, 30), (220, 30, 30)]
SCOL = [(130, 40, 200), (240, 120, 200), (255, 255, 255), (160, 230, 60), (20, 140, 40)]


def pw(v, xs, ys):
    a = min(abs(v), xs[-1])
    for i in range(1, len(xs)):
        if a <= xs[i]:
            y = ys[i - 1] + (ys[i] - ys[i - 1]) * (a - xs[i - 1]) / (xs[i] - xs[i - 1])
            return y if v >= 0 else -y
    return ys[-1] if v >= 0 else -ys[-1]


def draw(th, om, kind="lean", spin="ghost", x=0, nz=None):
    """Schematic cart-pole picture 512 x 512. kind lean: the pole leans by the exaggerated angle; gauge / colour: the pole is drawn at its real
    (tiny) angle and the state is shown on two bars / by colours. spin: ghost (faint pole where it was a moment ago, exaggerated), arrow, none."""
    nz = nz or {}
    im = Image.new("RGB", (W, W), nz.get("bg", (255, 255, 255)))
    d = ImageDraw.Draw(im)
    cx, py, Lp, wd = 256 + x, 400 + nz.get("dy", 0), nz.get("len", 300), nz.get("wd", 22)
    d.line([(0, py + 70), (W, py + 70)], fill=(60, 60, 60), width=6)
    d.rectangle([cx - 70, py, cx + 70, py + 50], fill=nz.get("cart", (40, 90, 200)))
    for wx in (-45, 45):
        d.ellipse([cx + wx - 12, py + 44, cx + wx + 12, py + 68], fill=(30, 30, 30))
    A = math.radians(pw(th, *AMAP)) if kind == "lean" else th
    tip = (cx + Lp * math.sin(A), py - Lp * math.cos(A))
    if spin == "ghost":
        G = A - math.radians(pw(om, *SMAP))
        d.line([(cx, py), (cx + Lp * math.sin(G), py - Lp * math.cos(G))], fill=nz.get("ghost", (175, 175, 175)), width=wd)
    d.line([(cx, py), tip], fill=ACOL[C.binof(th, C.AEDGE)] if kind == "colour" else nz.get("pole", (200, 30, 30)), width=wd)
    d.ellipse([cx - 14, py - 14, cx + 14, py + 14], fill=(20, 20, 20))
    if spin == "arrow":
        L = pw(om, *ARROW)
        if abs(L) > 3:
            e, s = (tip[0] + L, tip[1]), (1 if L > 0 else -1)
            d.line([tip, e], fill=(20, 150, 40), width=10)
            d.polygon([(e[0] + 16 * s, e[1]), (e[0] - 6 * s, e[1] - 16), (e[0] - 6 * s, e[1] + 16)], fill=(20, 150, 40))
    if kind == "gauge":
        for row, (v, mp) in enumerate(((th, GA), (om, GS))):
            y0 = 24 + 64 * row
            for z in range(5):
                d.rectangle([56 + 80 * z, y0, 136 + 80 * z, y0 + 36], fill=(235, 235, 235) if z % 2 else (200, 215, 235), outline=(40, 40, 40), width=3)
            xm = 256 + 400 * pw(v, *mp)
            d.rectangle([xm - 8, y0 - 10, xm + 8, y0 + 46], fill=(0, 0, 0) if row == 0 else (200, 30, 30))
    if kind == "colour":
        d.ellipse([cx - 22, py + 3, cx + 22, py + 47], fill=SCOL[C.binof(om, C.SEDGE)], outline=(0, 0, 0), width=3)
    return im


def pics(th, om, kind, spin, x=0, nz=None):
    if spin == "two":                              # two separate pictures: where the pole was a moment ago (exaggerated), then now
        prev = math.copysign(pw(abs(pw(th, *AMAP) - pw(om, *SMAP)), AMAP[1], AMAP[0]), pw(th, *AMAP) - pw(om, *SMAP))
        return [draw(prev, 0, kind, "none", x, nz), draw(th, 0, kind, "none", x, nz)]
    return [draw(th, om, kind, spin, x, nz)]


def samp(r, b, edges, lim):
    return r.uniform(([-lim] + edges)[b], (edges + [lim])[b])


def loadj(p):
    try:
        with open(p) as f:
            return json.load(f)
    except Exception:
        return {}


def savej(p, o):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p + ".tmp", "w") as f:
        json.dump(o, f, indent=1)
    os.replace(p + ".tmp", p)


class Dec:
    """The text decoder run layer by layer with the model's own modules. pre [B, 2, NL, NT, KVW]: free keys (0) and values (1) in front of the
    sequence (keys are used as they are, with no rotary step; real tokens are rotated by their position counted from the first real token)."""

    def __init__(self, tm, head):
        c = tm.config
        self.layers, self.norm, self.emb, self.head = tm.layers, tm.norm, tm.get_input_embeddings(), head
        self.NL, self.H, self.KH, self.hd = len(tm.layers), c.num_attention_heads, c.num_key_value_heads, c.hidden_size // c.num_attention_heads
        self.KVW = self.KH * self.hd
        self.inv = tm.rotary_emb.inv_freq.detach().float().cpu()      # the model's own rotary frequencies

    def rot(self, x, pos):
        f = pos[..., None].float() * self.inv.to(pos.device)
        e = torch.cat([f, f], -1)[:, None]
        h = self.hd // 2
        return (x.float() * e.cos() + torch.cat([-x[..., h:], x[..., :h]], -1).float() * e.sin()).to(x.dtype)

    def run(self, x, pos, pre, keymask, cache=None, upto=None):
        """x [B, T, d]; pos [B, T]; keymask [B, Tc + T] bool (True = a real token); cache: per layer (k, v) of earlier tokens. -> hidden, new cache"""
        B, T, _ = x.shape
        NT = 0 if pre is None else pre.shape[3]
        Tc = cache[0][0].shape[2] if cache else 0
        dev = x.device
        cur = (keymask[:, None, Tc:] & torch.ones(T, T, dtype=torch.bool, device=dev).tril()[None]) | torch.eye(T, dtype=torch.bool, device=dev)[None]
        m = torch.cat([torch.ones(B, T, NT, dtype=torch.bool, device=dev), keymask[:, None, :Tc].expand(B, T, Tc), cur], -1)[:, None]
        new = []
        for i, L in enumerate(self.layers[:upto]):
            a = L.self_attn
            h = L.input_layernorm(x)
            q = a.q_proj(h).view(B, T, self.H, self.hd).transpose(1, 2)
            k = self.rot(a.k_proj(h).view(B, T, self.KH, self.hd).transpose(1, 2), pos)
            v = a.v_proj(h).view(B, T, self.KH, self.hd).transpose(1, 2)
            q = self.rot(q, pos)
            if cache:
                k, v = torch.cat([cache[i][0], k], 2), torch.cat([cache[i][1], v], 2)
            new.append((k, v))
            if NT:
                pk, pv = (pre[:, j, i].reshape(B, NT, self.KH, self.hd).transpose(1, 2).to(k.dtype) for j in (0, 1))
                k, v = torch.cat([pk, k], 2), torch.cat([pv, v], 2)
            n = self.H // self.KH
            o = F.scaled_dot_product_attention(q, k.repeat_interleave(n, 1), v.repeat_interleave(n, 1), attn_mask=m)
            x = x + a.o_proj(o.transpose(1, 2).reshape(B, T, -1))
            x = x + L.mlp(L.post_attention_layernorm(x))
        return (self.norm(x) if upto is None else x), new


class Seq:
    def __init__(self, V, bos=True):
        self.V, self.ids, self.im = V, ([V.bos] if bos else []), []

    def text(self, s):
        self.ids += self.V.enc(s)
        return self

    def imgs(self, L):
        for im in L:
            self.ids += self.V.block
            self.im.append(im)
        return self


class VLM:
    def __init__(self):
        from transformers import AutoTokenizer, Idefics3ForConditionalGeneration
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype = torch.float16 if self.dev == "cuda" else torch.float32
        t = time.time()
        self.tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
        self.model = Idefics3ForConditionalGeneration.from_pretrained(MODEL, revision=REVISION, dtype=self.dtype).to(self.dev).eval()
        self.model.requires_grad_(False)
        mm = self.model.model
        self.dec = Dec(mm.text_model, self.model.lm_head)
        self.vision, self.conn = mm.vision_model, mm.connector
        tid = self.tok.convert_tokens_to_ids
        self.IMG, self.FAKE, self.GLOB = tid("<image>"), tid("<fake_token_around_image>"), tid("<global-img>")
        self.NIMG = getattr(self.model.config, "image_seq_len", 64)
        self.block = [self.FAKE, self.GLOB] + [self.IMG] * self.NIMG + [self.FAKE]
        self.bos = self.tok.bos_token_id if self.tok.bos_token_id is not None else tid("<|im_start|>")
        self.pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else 0
        C.TOK[0] = lambda s: {"input_ids": self.enc(s)}
        C.sk = type("S", (), {"DEVICE": self.dev})
        self.load_s = time.time() - t

    def enc(self, s):
        return list(self.tok(s, add_special_tokens=False)["input_ids"])

    def pixels(self, ims):
        """PIL pictures 512 x 512 -> [N, 3, 512, 512], scaled to 0..1 and normalised with mean 0.5, std 0.5 (the processor's specification)."""
        out = [torch.frombuffer(bytearray(im.tobytes()), dtype=torch.uint8).view(W, W, 3).permute(2, 0, 1) for im in ims]
        return (torch.stack(out).to(self.dev).float() / 255.0 - 0.5) / 0.5

    @torch.no_grad()
    def encode(self, ims, bs=None):
        """-> [N, 64, 576] image features (vision encoder + connector, frozen, no gradients)."""
        out, bs = [], bs or (4 if self.dev == "cpu" else 48)
        for i in range(0, len(ims), bs):
            pv = self.pixels(ims[i:i + bs]).to(self.dtype)
            pm = torch.ones(pv.shape[0], W // 16, W // 16, dtype=torch.bool, device=self.dev)
            out.append(self.conn(self.vision(pixel_values=pv, patch_attention_mask=pm).last_hidden_state))
        return torch.cat(out) if out else torch.zeros(0, self.NIMG, 576, device=self.dev, dtype=self.dtype)

    @torch.no_grad()
    def embed(self, ids, feats):
        e = self.dec.emb(ids)
        if feats is not None and feats.shape[0]:
            e = e.clone()
            e[ids == self.IMG] = feats.reshape(-1, feats.shape[-1]).to(e.dtype)
        return e

    def batch(self, idl, side="right"):
        B, T = len(idl), max(len(x) for x in idl)
        ids = torch.full((B, T), self.pad, dtype=torch.long)
        att = torch.zeros(B, T, dtype=torch.bool)
        for j, x in enumerate(idl):
            sl = slice(0, len(x)) if side == "right" else slice(T - len(x), T)
            ids[j, sl] = torch.tensor(x)
            att[j, sl] = True
        ids, att = ids.to(self.dev), att.to(self.dev)
        return ids, att, (att.long().cumsum(1) - 1).clamp_min(0)

    @torch.no_grad()
    def last_logits(self, idl, feats, pre=None):
        ids, att, pos = self.batch(idl, "left")
        h, _ = self.dec.run(self.embed(ids, feats), pos, pre, att)
        return self.dec.head(h[:, -1]).float()

    @torch.no_grad()
    def generate(self, idl, feats, pre=None, max_new=12):
        """Greedy, batched, with a key/value cache. -> list of new token id lists."""
        ids, att, pos = self.batch(idl, "left")
        h, cache = self.dec.run(self.embed(ids, feats), pos, pre, att)
        nxt, out, p = self.dec.head(h[:, -1]).argmax(-1), [], pos[:, -1:]
        for t in range(max_new):
            out.append(nxt)
            if t == max_new - 1:
                break
            att = torch.cat([att, torch.ones_like(att[:, :1])], 1)
            h, cache = self.dec.run(self.dec.emb(nxt[:, None]), p + 1 + t, pre, att, cache)
            nxt = self.dec.head(h[:, -1]).argmax(-1)
        return torch.stack(out, 1).tolist()

    def chat(self, q, nimg=1):
        """The model's own chat template around nimg pictures and a question -> token ids."""
        s = self.tok.apply_chat_template([{"role": "user", "content": [{"type": "image"}] * nimg + [{"type": "text", "text": q}]}], add_generation_prompt=True, tokenize=False)
        parts, ids = s.split("<image>"), []
        assert len(parts) == nimg + 1, s
        for i, p in enumerate(parts):
            ids += self.enc(p) + (self.block if i < nimg else [])
        return ids, s


def choose(V, items, choices, tokcap=None):
    """items: [(Seq or (ids, pictures), label)]; choices: per answer a list of token ids (variants). -> predicted answer per item."""
    tokcap = tokcap or (1500 if V.dev == "cpu" else 14000)
    cid = [torch.tensor(c, device=V.dev) for c in choices]
    preds, i = [], 0
    while i < len(items):
        g = [items[i]]
        i += 1
        while i < len(items) and (len(g) + 1) * max(len(q[0].ids) for q in g + [items[i]]) <= tokcap and sum(len(q[0].im) for q in g) < 200:
            g.append(items[i])
            i += 1
        lp = V.last_logits([q[0].ids for q in g], V.encode([im for q in g for im in q[0].im])).log_softmax(-1)
        sc = torch.stack([lp[:, c].logsumexp(-1) for c in cid], 1)
        preds += sc.argmax(-1).tolist()
    return preds


def report(labels, preds, names):
    n, k = len(labels), len(names)
    conf = [[sum(1 for a, b in zip(labels, preds) if a == i and b == j) for j in range(k)] for i in range(k)]
    share = [sum(1 for b in preds if b == j) for j in range(k)]
    return {"n": n, "right %": pct(sum(a == b for a, b in zip(labels, preds)), n), "chance %": round(100.0 / k, 1),
            "most-given answer": names[share.index(max(share))], "its share %": pct(max(share), n),
            "adjacent or right %": pct(sum(abs(a - b) <= 1 for a, b in zip(labels, preds)), n), "answers": names, "confusion (rows true, columns answered)": conf}


# ---------------------------------------------------------------- STEP 0: plumbing
def plumb(V):
    m, cfg = V.model, V.model.config
    tc, vc = cfg.text_config, cfg.vision_config
    np_ = lambda mod: round(sum(p.numel() for p in mod.parameters()) / 1e6, 1)  # noqa: E731
    att0 = V.dec.layers[0].self_attn
    print(f"  model {MODEL}: class {type(m).__name__}, dtype {V.dtype}, device {V.dev}, loaded in {V.load_s:.0f} s; weights (M): all {np_(m)}, text decoder {np_(m.model.text_model)}, "
          f"vision {np_(V.vision)}, connector {np_(V.conn)}", flush=True)
    print(f"  text decoder: class {type(m.model.text_model).__name__}, layers {tc.num_hidden_layers}, hidden {tc.hidden_size}, query heads {tc.num_attention_heads}, key/value heads "
          f"{tc.num_key_value_heads}, head width {V.dec.hd}, key/value width {V.dec.KVW}, rope {dict(tc.rope_parameters)}, vocab {tc.vocab_size}, k_proj {tuple(att0.k_proj.weight.shape)} "
          f"bias {att0.k_proj.bias is not None}", flush=True)
    print(f"  vision: class {type(V.vision).__name__}, layers {vc.num_hidden_layers}, hidden {vc.hidden_size}, patch {vc.patch_size}, image size {vc.image_size}; "
          f"image_seq_len {V.NIMG}, scale_factor {getattr(cfg, 'scale_factor', None)}", flush=True)
    print(f"  tokens: bos {V.tok.bos_token!r} {V.bos}, eos {V.tok.eos_token!r}, pad {V.tok.pad_token!r} {V.pad}, <image> {V.IMG}, fake {V.FAKE}, global {V.GLOB}; "
          f"tok('angle left') with special tokens: {V.tok.convert_ids_to_tokens(V.tok('angle left')['input_ids'])}", flush=True)
    C.pick_words(C.TOK[0])
    red = Image.new("RGB", (W, W), (255, 255, 255))
    ImageDraw.Draw(red).ellipse([150, 150, 360, 360], fill=(220, 20, 20))
    blue = Image.new("RGB", (W, W), (255, 255, 255))
    ImageDraw.Draw(blue).rectangle([120, 200, 400, 330], fill=(20, 40, 220))
    cp = draw(0.12, 0.0, "lean", "none")
    ims = [red, blue, cp]
    ids, s = V.chat("What is in this image?")
    print(f"  chat template (one picture): {s!r}\n  one picture = {len(V.block)} positions ({V.NIMG} image tokens + 3 markers); prompt length {len(ids)}; image tokens at positions "
          f"{ids.index(V.IMG)}..{len(ids) - 1 - ids[::-1].index(V.IMG)}", flush=True)
    # the processor, if it loads without torchvision: its pixel values and token ids against ours
    try:
        from transformers import AutoProcessor
        try:
            proc, which = AutoProcessor.from_pretrained(MODEL, revision=REVISION), "default"
        except Exception as e1:
            print(f"  default processor failed ({type(e1).__name__}: {str(e1)[:150]}); trying use_fast=False", flush=True)
            proc, which = AutoProcessor.from_pretrained(MODEL, revision=REVISION, use_fast=False), "slow (use_fast=False)"
        o = proc(text=[s], images=[[red]], return_tensors="pt", do_image_splitting=False, size={"longest_edge": W})
        pid = o["input_ids"][0].tolist()
        pv = o["pixel_values"].float()
        mine = V.pixels([red]).cpu()
        print(f"  processor ({which}, {type(proc.image_processor).__name__}): ids equal to ours {pid == ids} (lengths {len(pid)} / {len(ids)}; image tokens {pid.count(V.IMG)}); "
              f"pixel_values shape {tuple(pv.shape)}, max abs difference from ours {float((pv.view(-1, 3, W, W)[-1] - mine[0]).abs().max()) if pv.shape[-1] == W else 'other size'}", flush=True)
    except Exception as e:
        print(f"  processor check not possible ({type(e).__name__}: {str(e)[:300]}); pixel values are built by hand to the specification (0..1, mean 0.5, std 0.5)", flush=True)
    # our decoder pass against the library's forward pass, same input
    qs = ["What colour is the circle?", "What shape is this?", "Describe this image."]
    idl = [V.chat(q)[0] for q in qs]
    sync = (lambda: torch.cuda.synchronize()) if V.dev == "cuda" else (lambda: None)
    feats = V.encode(ims)
    for rep in range(2):
        sync()
        t = time.time()
        feats = V.encode(ims)
        sync()
        t_enc = time.time() - t
        mine = V.last_logits(idl, feats)
        sync()
        t_dec = time.time() - t - t_enc
    print(f"  image features {tuple(feats.shape)}; time for {len(ims)} pictures: vision encoder + connector {t_enc:.3f} s, decoder pass ({max(map(len, idl))} positions) {t_dec:.3f} s", flush=True)
    try:
        ids_, att, _ = V.batch(idl, "left")
        pv = V.pixels(ims).to(V.dtype)[:, None]
        with torch.no_grad():
            sync()
            t = time.time()
            lib = V.model(input_ids=ids_, attention_mask=att.long(), pixel_values=pv, pixel_attention_mask=torch.ones(len(ims), 1, W, W, dtype=torch.long, device=V.dev)).logits[:, -1].float()
            sync()
        same = [bool(torch.equal(a.argmax(), b.argmax())) for a, b in zip(lib, mine)]
        print(f"  library forward pass {time.time() - t:.3f} s; last-position scores: max abs difference from our pass {float((lib - mine).abs().max()):.4f} "
              f"(score range {float(lib.max() - lib.min()):.1f}); same top token {same}", flush=True)
    except Exception as e:
        print(f"  library forward pass failed ({type(e).__name__}: {str(e)[:300]})", flush=True)
    # a key/value prefix in front of the sequence: zeros must not crash, and a random prefix must change the scores
    pre = torch.zeros(len(ims), 2, V.dec.NL, 4, V.dec.KVW, device=V.dev)
    a = V.last_logits(idl, feats, pre)
    b = V.last_logits(idl, feats, pre + 0.5 * torch.randn_like(pre))
    print(f"  prefix of 4 key/value positions: zero prefix changes scores by {float((a - mine).abs().max()):.3f}, random prefix by {float((b - mine).abs().max()):.3f}", flush=True)
    qs += ["Is the red pole leaning to the left or to the right?"]
    ims += [cp]
    out = V.generate([V.chat(q)[0] for q in qs], V.encode(ims), max_new=6 if SMOKE else 24)
    for q, im, o in zip(qs, ["red circle", "blue rectangle", "cart-pole leaning right", "cart-pole leaning right"], out):
        print(f"  [{im}] {q} -> {V.tok.decode(o)!r}", flush=True)
    os.makedirs(RES + "/pics", exist_ok=True)
    for kind, spin in (("lean", "ghost"), ("lean", "arrow"), ("gauge", "none"), ("colour", "none")):
        for b in range(5):
            draw(C.ACEN[b], C.SCEN[4 - b] if b != 2 else 0.35, kind, spin).resize((256, 256)).save(f"{RES}/pics/survey_{kind}_{spin}_angle{b}_spin{4 - b if b != 2 else 3}.png")


# ---------------------------------------------------------------- STEP 1: perception survey (bare model)
def fewshot(V, r, var, kind, spin, k, n):
    words, items = (C.AW if var == "angle" else C.SW), []
    for j in range(n):
        def unit(bb):
            th = samp(r, bb if var == "angle" else r.randrange(5), C.AEDGE, ALIM)
            om = samp(r, bb if var == "spin" else r.randrange(5), C.SEDGE, SLIM)
            return pics(th, om, kind, spin, r.randint(-90, 90))
        order = [bb for bb in range(5) for _ in range(k)]
        r.shuffle(order)
        sq = Seq(V)
        for bb in order[:2] if SMOKE else order:
            sq.imgs(unit(bb)).text(f"{var} {words[bb]}\n")
        items.append((sq.imgs(unit(j % 5)).text(var), j % 5))
    return items, [V.enc(" " + w) for w in words], words


def variants(V, w):
    return [t[0] for t in (V.enc(x) for x in (" " + w, " " + w.capitalize(), w, w.capitalize())) if len(t) == 1]


def chatcell(V, r, q, names, make, n):
    """make(r, label index) -> list of pictures."""
    items = []
    for j in range(n):
        ims = make(r, j % len(names))
        sq = Seq(V, bos=False)
        sq.ids, sq.im = V.chat(q, len(ims))[0], ims
        items.append((sq, j % len(names)))
    return items, [variants(V, w) for w in names], names


def survey(V):
    n = 5 if SMOKE else int(opt("n", 100))
    path = f"{RES}/survey.json"
    out = loadj(path)
    A = lambda r, b: samp(r, b, C.AEDGE, ALIM)  # noqa: E731
    S = lambda r, b: samp(r, b, C.SEDGE, SLIM)  # noqa: E731
    X = lambda r: r.randint(-90, 90)  # noqa: E731
    ra = lambda r: A(r, r.randrange(5))  # noqa: E731
    rs = lambda r: S(r, r.randrange(5))  # noqa: E731
    fs = lambda var, kind, spin, k=1: (lambda r: fewshot(V, r, var, kind, spin, k, n))  # noqa: E731
    ch = lambda q, names, make: (lambda r: chatcell(V, r, q, names, make, n))  # noqa: E731
    five = "Answer with one word."
    cells = [
        ("fewshot angle | lean (exaggerated), no ghost | 1 example per bin", fs("angle", "lean", "none")),
        ("fewshot angle | lean (exaggerated), no ghost | 2 examples per bin", fs("angle", "lean", "none", 2)),
        ("fewshot angle | lean + ghost in the picture | 1 example per bin", fs("angle", "lean", "ghost")),
        ("fewshot angle | gauge bar | 1 example per bin", fs("angle", "gauge", "none")),
        ("fewshot angle | gauge bar | 2 examples per bin", fs("angle", "gauge", "none", 2)),
        ("fewshot angle | colour of the pole | 1 example per bin", fs("angle", "colour", "none")),
        ("fewshot spin | ghost | 1 example per bin", fs("spin", "lean", "ghost")),
        ("fewshot spin | ghost | 2 examples per bin", fs("spin", "lean", "ghost", 2)),
        ("fewshot spin | arrow | 1 example per bin", fs("spin", "lean", "arrow")),
        ("fewshot spin | two pictures (before, now) | 1 example per bin", fs("spin", "lean", "two")),
        ("fewshot spin | gauge bar | 1 example per bin", fs("spin", "gauge", "none")),
        ("fewshot spin | colour of the disc | 1 example per bin", fs("spin", "colour", "none")),
        ("chat angle 5 words | lean", ch("The picture shows a red pole standing on a blue cart. Which word describes the pole: west (leaning far to the left), left (leaning a little to the "
                                         "left), level (upright), right (leaning a little to the right) or east (leaning far to the right)? " + five, C.AW,
                                         lambda r, b: pics(A(r, b), 0, "lean", "none", X(r)))),
        ("chat angle 5 words | gauge", ch("The bar at the top has five zones. From left to right they are called west, left, level, right and east. In which zone is the black marker? " + five,
                                          C.AW, lambda r, b: pics(A(r, b), rs(r), "gauge", "none", X(r)))),
        ("primitive | lean left or right (far bins only)", ch("Is the red pole leaning to the left or to the right? " + five, ["left", "right"],
                                                              lambda r, b: pics(A(r, 4 * b), 0, "lean", "none", X(r)))),
        ("primitive | lean left or right (near bins only)", ch("Is the red pole leaning to the left or to the right? " + five, ["left", "right"],
                                                               lambda r, b: pics(A(r, 1 + 2 * b), 0, "lean", "none", X(r)))),
        ("primitive | yes/no: is the pole leaning to the left (far bins)", ch("Is the red pole leaning to the left? Answer yes or no.", ["yes", "no"],
                                                                              lambda r, b: pics(A(r, 4 * b), 0, "lean", "none", X(r)))),
        ("primitive | yes/no: is the pole leaning to the right (far bins)", ch("Is the red pole leaning to the right? Answer yes or no.", ["no", "yes"],
                                                                               lambda r, b: pics(A(r, 4 * b), 0, "lean", "none", X(r)))),
        ("primitive | ghost on which side of the pole (fast spin only)", ch("There is a red pole and a grey pole. Is the grey pole to the left or to the right of the red pole? " + five,
                                                                            ["right", "left"], lambda r, b: pics(A(r, 2), S(r, 4 * b), "lean", "ghost", X(r)))),
        ("primitive | arrow points which way (fast spin only)", ch("Does the green arrow point to the left or to the right? " + five, ["left", "right"],
                                                                   lambda r, b: pics(ra(r), S(r, 4 * b), "lean", "arrow", X(r)))),
        ("primitive | colour of the pole (5 colours)", ch("What colour is the pole: blue, cyan, grey, orange or red? " + five, ["blue", "cyan", "grey", "orange", "red"],
                                                          lambda r, b: pics(A(r, b), rs(r), "colour", "none", X(r)))),
        ("primitive | cart position in thirds", ch("Is the blue cart on the left, in the middle or on the right of the picture? " + five, ["left", "middle", "right"],
                                                   lambda r, b: pics(0.0, 0, "lean", "none", (b - 1) * 150 + r.randint(-25, 25)))),
        ("primitive | gauge marker left or right half", ch("Is the black marker in the left half or in the right half of the bar at the top? " + five, ["left", "right"],
                                                           lambda r, b: pics(A(r, 4 * b), rs(r), "gauge", "none", X(r)))),
    ]
    if SMOKE:
        cells = [cells[i] for i in (0, 9, 13, 21)]
        n = 2
    rem = 0
    for nm, fn in cells:
        if nm in out or not nm.startswith(opt("only", "")):
            continue
        if left() < (10 if SMOKE else 40):
            rem += 1
            continue
        t = time.time()
        items, choices, names = fn(random.Random(f"survey/{nm}"))
        v = out[nm] = report([q[1] for q in items], choose(V, items, choices), names)
        v["seconds"], v["positions per prompt"] = round(time.time() - t, 1), len(items[0][0].ids)
        savej(path, out)
        print(f"  [{nm}] n {v['n']} right {v['right %']}% (chance {v['chance %']}) adjacent-or-right {v['adjacent or right %']}% | most given: {v['most-given answer']} {v['its share %']}% | "
              f"{v['positions per prompt']} positions | {v['seconds']} s\n      confusion {json.dumps(v['confusion (rows true, columns answered)'])}", flush=True)
    print(f"  REMAINING cells: {rem}", flush=True)


def main():
    print(f"exp185 args {ARGS}", flush=True)
    V = VLM()
    if "plumb" in ARGS or SMOKE:
        plumb(V)
    if "survey" in ARGS or SMOKE:
        if not C.AW:
            C.pick_words(C.TOK[0])
        survey(V)
    gpu = torch.cuda.max_memory_allocated() / 2 ** 30 if V.dev == "cuda" else 0.0
    print(f"peak GPU {gpu:.2f} GB, peak RAM {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20:.2f} GB, {time.time() - C.T0:.0f} s", flush=True)


if __name__ == "__main__":
    try:
        main()
        print("DONE", flush=True)
    except Exception:
        traceback.print_exc()
        print("FAILED", flush=True)
    os._exit(0)
