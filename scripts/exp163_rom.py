"""exp163 (notes/language.md follow-up 49): A STORED-PROGRAM MACHINE. ROM tokens assembled from a parts table + a CPU mnemonic.

Weights frozen. In front of the page sit NC = 8 free "CPU" tokens and L "ROM" tokens, one per program line (keys and
values in all 30 layers). ROM token of line k = start + base + address_k + sum of the parts of the instruction on line
k (one opcode part + one part per operand role and value). The address vectors, the parts, the base and the CPU tokens
are tuned JOINTLY through the frozen reader on RANDOM programs; a program's ROM is assembled, never tuned on it.

MACHINE. 4 registers r1..r4 (cells on the page, single digits), a written program counter `pc`, L lines (0..L-1; the
last line is always `halt`). 9 instruction kinds; one cycle of work is
    GET pc = 5
    ROM 5 = add r1 r2            the fetched instruction, written out (fetch is explicit and scorable)
    <execute lines>
    SET pc = 6                   or the target
  set rX d      SET rX = d
  mov rX rY     GET rY = v / SET rX = v
  inc rX        GET rX = v / v + 1 = w / SET rX = units of w
  add rX rY     GET rX = a / GET rY = b / a + b = s / SET rX = units of s
  out rX        GET rX = v / OUT v
  goto n        (nothing; SET pc = n)
  beq rX rY n   GET rX = a / GET rY = b / same a b = yes|no / SET pc = n or k + 1
  jz rX n       GET rX = a / zero a = yes|no / SET pc = n or k + 1
  halt          END (stop, no SET pc)
PARTS: op:<kind> (9), a:<reg> (4), b:<reg> (4), imm:<digit> (10), tgt:<line> (L).

ARMS  A: address only in the KEYS, instruction parts only in the VALUES (base and CPU in both).
      B: address and parts both in keys and values.
      C: control, a separate parts table for every line (no sharing across lines).

DATA. Tuning page = [busy matter] + the four register cells + [busy matter] + `SET pc = k` + the next 2-12 cycles of a
random program from a random state (loss on every work token). Busy matter (80% of pages): fill2's SEEN kinds, unread
cells, and a look-alike machine (MEM / ip / x1..x4). Hard cap 1,000 page tokens. HELD-OUT PAIRS: 20% of all
(part, line) pairs (opcode x line, operand part x line; seed 163) never occur on a tuning ROM.

TESTS (free greedy generation). cyc_*: ONE cycle from a true state (0-6 earlier cycles written as history): fetch line
right, execute lines right, next pc right, all right; split by the fetched line's held flag (op / tgt / opd / none).
trace_*: programs run from pc 0 for 16 cycles: whole trace exact through 4 / 8 / 16 cycles, first wrong line kind.
Controls: norom (CPU tokens alone), swap (history of program P on the page, ROM of Q: scored against Q and P), bare
(the listing written on the page, no mnemonic), helddist (held-out distractor kinds: fill2.HELD + machine LIST/at/y).

Usage: python -u scripts/exp163_rom.py arm=A|B|C [tag=a1] [L=32] [steps=1600] [budget=420] [lr=0.01] [seed=1] [cpu] [ev]
The same command again continues (kept table ~/models/wsp-keep/skill/rom_<tag>.pt, optimiser ~/scratch/wsp/rom/);
when tuning is complete the same command scores the remaining cells (results/exp163/<tag>.json).

PREDICTIONS (written before any run, 2026-12-17):
  P1 Arm C (free table per line) fits: 90%+ of single cycles all right on fresh programs; 0-10% fetch on held lines
     whose OPCODE pair is held (its part there was never tuned), by construction.
  P2 Arm B: 80%+ cycles all right on fresh programs at 1,600 steps (confidence 55%); on held lines clearly lower,
     50-80%, and the first wrong line is the ROM line (fetch), not execute.
  P3 Arm A (split) tunes slower than B and ends lower on fresh programs (50-80%), but loses LESS between fresh and
     held lines than B (confidence 40%: the split forces "address selects, value says").
  P4 Weakest part type: tgt (two-digit targets, 1,024 pairs with few examples each); opcode pairs are the strongest.
  P5 Where the fetch line is right, execute + next pc are right 90%+ (execute reads the written ROM line, an ordinary
     tuned-mnemonic job). The known weak spot (exp158: 52% using a fetched value) should NOT show, because the
     fetched instruction is written on the page before it is used.
  P6 Whole trace at 16 cycles is well under (per-cycle rate)^16 would allow only if long pages hurt; I expect
     trace16 below 50% even at 95% per cycle (tuning shows at most 12 cycles).
  P7 Controls: norom fetch under 5%; swap runs Q at about the fresh rate and P under 5%; bare model under 10% all right.
"""
import json
import math
import os
import random
import resource
import sys
import time
import traceback

ARGS = sys.argv[1:]
SMALL = "cpu" in ARGS
if SMALL:
    os.environ["WSP_DEVICE"] = "cpu"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
import torch  # noqa: E402

if SMALL:
    torch.set_num_threads(4)
    torch.Tensor.cuda = lambda self, *a, **k: self
    torch.nn.Module.cuda = lambda self, *a, **k: self
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wsp import evaluate as ev  # noqa: E402
from wsp import fill2 as f2  # noqa: E402
from wsp import skillmn as sk  # noqa: E402

T0 = time.time()
opt = lambda key, d=None: next((x[len(key) + 1:] for x in ARGS if x.startswith(key + "=")), d)  # noqa: E731
ARM = opt("arm", "B")
TAG = ("smoke_" if SMALL else "") + opt("tag", ARM.lower() + "1")
L = int(opt("L", 8 if SMALL else 32))
STEPS = int(opt("steps", 3 if SMALL else 1600))
BUDGET = float(opt("budget", 420))
LR, WARM, SEED = float(opt("lr", 0.01)), int(opt("warm", 100)), int(opt("seed", 1))
PAGES = 3 if SMALL else int(opt("pages", 24))
NC = 8
NTOK = NC + L
CAP = 300 if SMALL else 1000                       # hard cap on the tokens of a tuning page (prompt + work)
TRCAP = 900 if SMALL else int(opt("trcap", 7000))  # rows x longest row per backward pass
GCAP, GBMAX = (4000, 4) if SMALL else (60000, 120)
AMP = not SMALL
TCYC = 3 if SMALL else 16                          # cycles of a trace test
KEEP = os.path.expanduser("~/scratch/wsp/rom" if SMALL else "~/models/wsp-keep/skill")
CKD = os.path.expanduser("~/scratch/wsp/rom")
RES = "results/exp163" + ("/smoke" if SMALL else "")
START_TEXT = ("This page is the notebook of a small machine. The lines before it hold a program, one instruction on each numbered line. "
              "The machine reads the program counter, fetches the instruction stored on that line, writes it out, carries it out with the "
              "named cells, and then writes the next program counter. Other lines on the page are notes and old work; leave them alone. "
              "It repeats this cycle, one instruction at a time, until it fetches the instruction that tells it to stop, and then it ends. "
              "Every register holds one digit, every line has one address, and nothing is guessed: each value is read from where it was last set.")

OPS = ["set", "mov", "inc", "add", "out", "goto", "beq", "jz", "halt"]
WTS = [1, 1, 1, 1.2, 0.6, 0.8, 1, 0.8, 0.35]
FIELDS = {"set": "ai", "mov": "ab", "inc": "a", "add": "ab", "out": "a", "goto": "t", "beq": "abt", "jz": "at", "halt": ""}
REGS = ["r1", "r2", "r3", "r4"]
def vocab(n):
    return [f"op:{o}" for o in OPS] + [f"a:{x}" for x in REGS] + [f"b:{x}" for x in REGS] + [f"imm:{d}" for d in range(10)] + [f"tgt:{t}" for t in range(n)]


def held_set(n):
    h = random.Random(163)
    return {(p, k) for p in vocab(n) for k in range(n - 1) if h.random() < 0.2}


VOCAB = vocab(L)
VID = {p: i for i, p in enumerate(VOCAB)}
NP = len(VOCAB)
HELD = held_set(L)
# ---- stage 2 options (2026-12-17, second agent) ----
# GROWTH: init=<kept table of a smaller machine> L0=<its lines>: a NEW table (new tag) starts from the small one: base, CPU,
# the first L0 addresses and every part the small table has are copied; a new address k (and a new target part tgt:k) starts
# from the mean of the old addresses (target parts) whose line has the same UNITS digit, plus noise (noise x the spread over
# the old lines). The held-out pairs of the old lines stay the OLD table's held pairs (so "held" still means never tuned).
# sched=const: rate constant after the warm-up, with a linear fall to a tenth over the last 300 steps.
# PROGRAMS: `prog`: no tuning; hand-written programs are assembled (text -> parts -> ROM tokens) and run from pc 0 to halt.
INIT, L0 = opt("init"), int(opt("L0", 0))
SCHED, NOISE = opt("sched", "cos"), float(opt("noise", 0.3))
PROG, PAD, SEG, NOSEG = "prog" in ARGS, opt("pad", "halt"), int(opt("S", 3 if SMALL else 8)), int(opt("noseg", 45))
if INIT:
    assert 0 < L0 < L
    HELD = held_set(L0) | {(p, k) for p, k in HELD if k >= L0 - 1 or (p.startswith("tgt:") and int(p[4:]) >= L0)}


def left():
    return BUDGET - (time.time() - T0)


def loadj(path):
    if os.path.exists(path) and os.path.getsize(path):
        try:
            with open(path) as f:
                return json.load(f)
        except Exception:
            return {}
    return {}


def savej(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(path + ".tmp", path)


# ---------------------------------------------------------------- the machine

def pnames(ins):
    op, a, b, imm, tgt = ins
    return [f"op:{op}"] + ([f"a:{a}"] if a else []) + ([f"b:{b}"] if b else []) + ([f"imm:{imm}"] if imm is not None else []) + ([f"tgt:{tgt}"] if tgt is not None else [])


def itext(ins):
    return " ".join(str(x) for x in ins if x is not None)


def draw(r):
    op = r.choices(OPS, WTS)[0]
    a = r.choice(REGS)
    b = r.choice([x for x in REGS if x != a])
    f = FIELDS[op]
    return (op, a if "a" in f else None, b if "b" in f else None, r.randrange(10) if "i" in f else None, r.randrange(L) if "t" in f else None)


def rand_ins(r, k, mode):
    """mode train: no held (part, line) pair; held: at least one; any."""
    for _ in range(400):
        ins = draw(r)
        h = any((p, k) in HELD for p in pnames(ins))
        if mode == "any" or h == (mode == "held"):
            return ins
    raise RuntimeError(f"no instruction for line {k} mode {mode}")


def program(r, mode):
    """mode train / any / mix (each line with probability 0.5 carries a held pair)."""
    return [rand_ins(r, k, (r.choice(("held", "train")) if mode == "mix" else mode)) for k in range(L - 1)] + [("halt", None, None, None, None)]


def flag(prog, k):
    hs = [p.split(":")[0] for p in pnames(prog[k]) if (p, k) in HELD]
    return "op" if "op" in hs else "tgt" if "tgt" in hs else "opd" if hs else "none"


def rand_regs(r):
    v = {x: r.randrange(10) for x in REGS}
    for x in REGS:
        u = r.random()
        if u < 0.15:
            v[x] = 0
        elif u < 0.4:
            v[x] = v[r.choice(REGS)]
    return v


def cycle(prog, pc, regs):
    """One cycle from (pc, regs): -> ([(line, kind)], next pc or None). regs is changed in place."""
    op, a, b, imm, tgt = ins = prog[pc]
    out = [(f"GET pc = {pc}", "getpc"), (f"ROM {pc} = {itext(ins)}", "rom")]
    nxt = pc + 1
    if op == "halt":
        return out + [("END", "end")], None
    if op == "set":
        regs[a] = imm
        out.append((f"SET {a} = {imm}", "set"))
    elif op == "mov":
        out += [(f"GET {b} = {regs[b]}", "get"), (f"SET {a} = {regs[b]}", "set")]
        regs[a] = regs[b]
    elif op == "inc":
        v = regs[a]
        regs[a] = (v + 1) % 10
        out += [(f"GET {a} = {v}", "get"), (f"{v} + 1 = {v + 1}", "step"), (f"SET {a} = {regs[a]}", "set")]
    elif op == "add":
        x, y = regs[a], regs[b]
        regs[a] = (x + y) % 10
        out += [(f"GET {a} = {x}", "get"), (f"GET {b} = {y}", "get"), (f"{x} + {y} = {x + y}", "step"), (f"SET {a} = {regs[a]}", "set")]
    elif op == "out":
        out += [(f"GET {a} = {regs[a]}", "get"), (f"OUT {regs[a]}", "out")]
    elif op == "goto":
        nxt = tgt
    elif op == "beq":
        x, y = regs[a], regs[b]
        out += [(f"GET {a} = {x}", "get"), (f"GET {b} = {y}", "get"), (f"same {x} {y} = {'yes' if x == y else 'no'}", "step")]
        nxt = tgt if x == y else nxt
    elif op == "jz":
        x = regs[a]
        out += [(f"GET {a} = {x}", "get"), (f"zero {x} = {'yes' if x == 0 else 'no'}", "step")]
        nxt = tgt if x == 0 else nxt
    return out + [(f"SET pc = {nxt}", "setpc")], nxt


def run(prog, pc, regs, n):
    """Up to n cycles. -> [(lines, fetched pc)], state after: (pc or None, regs)."""
    cs = []
    for _ in range(n):
        if pc is None:
            break
        lines, nx = cycle(prog, pc, regs)
        cs.append((lines, pc))
        pc = nx
    return cs, pc


# ---------------------------------------------------------------- pages

def ntok(tok, lines):
    return len(tok("\n".join(lines) + "\n")["input_ids"]) if lines else 0


def lookalike(r, held):
    """Finished work of ANOTHER machine with other names (seen: MEM / ip / x1..; held-out form: LIST / at / y1..)."""
    rom, pcn, rg = ("LIST", "at", "y") if held else ("MEM", "ip", "x")
    regs = rand_regs(r)
    pc = r.randrange(L)
    lines = [f"SET {x} = {regs[x]}" for x in REGS] + [f"SET pc = {pc}"]
    cs, _ = run(program(r, "any"), pc, regs, r.choice((1, 2, 3)))
    lines += [ln for c, _ in cs for ln, _ in c]
    return [ln.replace("ROM ", rom + " ").replace(" pc ", f" {pcn} ").replace(" r", " " + rg) for ln in lines]


def matter(r, tok, target, held):
    out, n = [], 0
    for _ in range(30):
        if n >= target:
            break
        k = r.choice(("fill", "fill", "look", "cells"))
        if k == "look":
            ch = lookalike(r, held)
        elif k == "cells":
            s0, nm = r.randint(1, 80), r.choice("de" if not held else "uw")
            ch = [f"SET {nm}{s0 + j} = {r.randint(0, 9)}" for j in range(r.randint(1, 8))]
        else:
            ch = f2.fill(r, tok, min(r.choice([40, 100, 200]), max(20, target - n)), f2.HELD if held else f2.SEEN)
        out += ch
        n += ntok(tok, ch)
    return out


def listing(prog):
    return [f"ROM {k} = {itext(ins)}" for k, ins in enumerate(prog)]


def page(prog, r, tok, ncyc, T=0, hist=0, held=False, pc=None, bare=False, prog2=None):
    """A page: matter, cells, matter, `SET pc`, `hist` finished cycles; the reference is the next ncyc cycles.
    prog2: the reference is prog2's work from the state reached by prog (the swap control; ref_p = prog's own)."""
    regs = rand_regs(r)
    pc = r.randrange(L) if pc is None else pc
    fr = int(T * r.random()) if T else 0
    cl = [f"SET {x} = {regs[x]}" for x in REGS]
    r.shuffle(cl)
    lines = matter(r, tok, fr, held) + (listing(prog) if bare else []) + cl + matter(r, tok, T - fr, held) + [f"SET pc = {pc}"]
    for _ in range(hist):
        if prog[pc][0] == "halt":
            break
        c, pc = cycle(prog, pc, regs)
        lines += [ln for ln, _ in c]
    out = {"prompt": "\n".join(lines) + "\n", "prog": prog}
    if prog2 is not None:
        out["ref_p"] = [ln for c, _ in run(prog, pc, dict(regs), ncyc)[0] for ln, _ in c]
        out["prog"] = prog = prog2
    cs, _ = run(prog, pc, regs, ncyc)
    out.update(cyc=[c for c, _ in cs], pcs=[k for _, k in cs], ref=[ln for c, _ in cs for ln, _ in c])
    return out


def tune_seq(cx, prog, r):
    """-> (token ids, prompt length, fetched lines). Trimmed to CAP tokens."""
    T = 0 if r.random() < 0.2 else r.choice([60] if SMALL else [100, 200, 300, 500])
    for T_ in (T, 0):
        pg = page(prog, r, cx.tok, r.choice((2, 3) if SMALL else (2, 3, 4, 6, 8, 12)), T_)
        ip = cx.tok(pg["prompt"])["input_ids"]
        cyc = [cx.tok("\n".join(ln for ln, _ in c) + "\n")["input_ids"] for c in pg["cyc"]]
        while len(cyc) > 1 and len(ip) + sum(len(c) for c in cyc) > CAP:
            cyc.pop()
        if len(ip) + sum(len(c) for c in cyc) <= CAP:
            break
    il = (ip + [t for c in cyc for t in c])[:CAP]
    return il, min(len(ip), len(il) - 1), pg["pcs"][:len(cyc)]


# ---------------------------------------------------------------- the tokens

class Space:
    def __init__(self, reader, tok, n):
        st = sk.from_text(reader, tok, START_TEXT, n)
        self.layers = st["layers"]
        self.start = {k: st[k] for k in ("k", "v")}
        self.scale = {k: st[k].std((1, 2), keepdim=True).clamp_min(1e-3) for k in ("k", "v")}

    def build(self, D):
        """D [rows, 2 (keys, values), layers, n, 192] in start units -> a mnemonic with one token set per row."""
        return {"mode": "kv", "layers": self.layers,
                "k": self.start["k"][:, None] + self.scale["k"][:, None] * D[:, 0].transpose(0, 1),
                "v": self.start["v"][:, None] + self.scale["v"][:, None] * D[:, 1].transpose(0, 1)}


class Rom:
    """B base [1, 2, NL, 192]; A address per line [L, ...]; E parts [NP, ...] (arm C: [L, NP, ...]); C the CPU tokens [2, NL, NC, 192]."""

    def __init__(self, NL, arm, path):
        self.arm, self.path, self.dev, self.NL = arm, path, sk.DEVICE, NL
        sh = (2, NL, 192)
        z = lambda *s: torch.zeros(*s, device=self.dev)  # noqa: E731
        self.P = {"B": z(1, *sh), "A": z(L, *sh), "E": z(L, NP, *sh) if arm == "C" else z(NP, *sh), "C": z(2, NL, NC, 192)}
        self.mA = torch.tensor([1.0, 0.0] if arm == "A" else [1.0, 1.0], device=self.dev).view(1, 2, 1, 1)
        self.mE = torch.tensor([0.0, 1.0] if arm == "A" else [1.0, 1.0], device=self.dev).view(1, 2, 1, 1)
        self.step, self.hist, self.seen = 0, [], torch.zeros(NP, L, dtype=torch.long)
        if os.path.exists(path):
            sv = torch.load(path)
            assert sv["vocab"] == VOCAB and sv["arm"] == arm, "the kept table is of another kind"
            self.P = {k: v.float().to(self.dev) for k, v in sv["P"].items()}
            self.step, self.hist, self.seen = sv["step"], sv["hist"], sv["seen"]
        elif INIT:
            sv = torch.load(os.path.expanduser(INIT))
            assert sv["arm"] == arm and sv["L"] == L0 and arm != "C", "init table of another kind"
            g = torch.Generator().manual_seed(1000 + SEED)
            P0 = {k: v.float() for k, v in sv["P"].items()}
            v0 = {p: i for i, p in enumerate(sv["vocab"])}

            def grown(old, n):   # old [L0, ...] -> [n, ...]: copies, then units-digit means + noise
                sd = old.std(0)
                new = [torch.stack([old[j] for j in range(L0) if j % 10 == k % 10]).mean(0) + NOISE * sd * torch.randn(sd.shape, generator=g) for k in range(L0, n)]
                return torch.cat([old, torch.stack(new)], 0)
            E = torch.zeros(NP, *sh)
            for p, i in VID.items():
                if p in v0:
                    E[i] = P0["E"][v0[p]]
            t0 = VID["tgt:0"]
            E[t0:t0 + L] = grown(P0["E"][v0["tgt:0"]:v0["tgt:0"] + L0], L)
            self.P = {"B": P0["B"].to(self.dev), "A": grown(P0["A"], L).to(self.dev), "E": E.to(self.dev), "C": P0["C"].to(self.dev)}
            print(f"  grown from {INIT} ({L0} lines, step {sv['step']}): {L - L0} new addresses and target parts = units-digit mean + {NOISE} x spread noise", flush=True)

    def rows(self, progs, rom=True):
        """-> D [rows, 2, NL, NC + L, 192]. rom=False: the CPU tokens alone (ROM tokens at their start values)."""
        R = len(progs)
        cpu = self.P["C"][None].expand(R, 2, self.NL, NC, 192)
        if not rom:
            return torch.cat([cpu, torch.zeros(R, 2, self.NL, L, 192, device=self.dev)], 3)
        idx = torch.tensor([[([VID[p] for p in pnames(ins)] + [NP] * 5)[:5] for ins in pr] for pr in progs], device=self.dev)  # [R, L, 5]
        if self.arm == "C":
            Ep = torch.cat([self.P["E"], torch.zeros(L, 1, 2, self.NL, 192, device=self.dev)], 1)
            inst = Ep[torch.arange(L, device=self.dev)[None, :, None], idx].sum(2)
        else:
            M = torch.zeros(R * L, NP + 1, device=self.dev).scatter_(1, idx.view(R * L, 5), 1.0)[:, :NP]   # multi-hot (no 5-fold copy: L = 128)
            inst = (M @ (self.P["E"] * self.mE).reshape(NP, -1)).view(R, L, 2, self.NL, 192)
        tk = self.P["B"] + (self.P["A"] * self.mA)[None] + inst
        return torch.cat([cpu, tk.permute(0, 2, 3, 1, 4)], 3)

    def save(self, meta):
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        torch.save({"P": {k: v.detach().cpu() for k, v in self.P.items()}, "vocab": VOCAB, "arm": self.arm, "L": L, "step": self.step,
                    "hist": self.hist, "seen": self.seen, "meta": meta}, self.path)


class Ctx:
    def __init__(self):
        self.reader, self.tok = ev.load_model(sk.MODEL, dtype=torch.float32)
        for p in self.reader.parameters():
            p.requires_grad_(False)
        self.NL = self.reader.config.num_hidden_layers


def loss_rows(cx, sp, D, seqs):
    mn = sp.build(D)
    ids, att, mm, starts = sk.layout(cx.tok, [s[0] for s in seqs], NTOK)
    lab = torch.full(ids.shape, -100, device=ids.device)
    for j, (il, npr) in enumerate(seqs):
        lab[j, starts[j] + npr:] = torch.tensor(il[npr:], device=ids.device)
    m = sk.make_masks(cx.reader, att, mm, mn)
    if AMP:
        seen = set()
        for t in m.values():
            if id(t) not in seen:
                seen.add(id(t))
                t.clamp_min_(-3e4)
    with sk.mask_hooks(cx.reader, {"m": m}), sk.inject(cx.reader, mn, mm):
        with torch.autocast("cuda", dtype=torch.float16, enabled=AMP):
            h = cx.reader.model(input_ids=ids, attention_mask=att).last_hidden_state
    sel = lab[:, 1:] != -100
    return torch.nn.functional.cross_entropy(cx.reader.lm_head(h[:, :-1][sel].float()), lab[:, 1:][sel], reduction="sum")


def groups(lens, cap):
    order, out, i = sorted(range(len(lens)), key=lambda j: lens[j]), [], 0
    while i < len(order):
        g = [order[i]]
        i += 1
        while i < len(order) and (len(g) + 1) * lens[order[i]] <= cap:
            g.append(order[i])
            i += 1
        out.append(g)
    return out


def tune(cx, sp, rom, reserve):
    params = list(rom.P.values())
    for p in params:
        p.requires_grad_(True)
    opt_ = torch.optim.Adam(params, lr=LR)
    ck = f"{CKD}/{TAG}_opt.pt"
    if rom.step and os.path.exists(ck):
        opt_.load_state_dict(torch.load(ck))
    scaler = torch.cuda.amp.GradScaler(enabled=AMP)
    runl, oom, t1, s0, ntk = [], 0, time.time(), rom.step, 0
    while rom.step < STEPS and left() > reserve:
        s = rom.step
        for g_ in opt_.param_groups:
            fall = min(1.0, 0.1 + 0.9 * (STEPS - s) / 300) if SCHED == "const" else 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * s / STEPS))
            g_["lr"] = LR * min(1.0, (s + 1) / WARM) * fall
        r = random.Random(7919 * s + SEED)
        opt_.zero_grad()
        progs = [program(r, "train") for _ in range(PAGES)]
        seqs = [tune_seq(cx, p, r) for p in progs]
        ntgt = sum(len(q[0]) - q[1] for q in seqs)
        tot = 0.0
        for g in groups([len(q[0]) + NTOK for q in seqs], TRCAP):
            try:
                loss = loss_rows(cx, sp, rom.rows([progs[i] for i in g]), [seqs[i][:2] for i in g]) / ntgt
                scaler.scale(loss).backward()
                tot += loss.item()
                del loss
            except torch.cuda.OutOfMemoryError:
                oom += 1
                torch.cuda.empty_cache()
        scaler.step(opt_)
        scaler.update()
        for p, q in zip(progs, seqs):
            for k in q[2]:
                for nm in pnames(p[k]):
                    rom.seen[VID[nm], k] += 1
        runl.append(tot)
        ntk += sum(len(q[0]) for q in seqs)
        rom.step += 1
        if rom.step % 100 == 0 or rom.step == STEPS or SMALL:
            rom.hist.append((rom.step, round(sum(runl) / len(runl), 4)))
            runl = []
    for p in params:
        p.requires_grad_(False)
    os.makedirs(CKD, exist_ok=True)
    torch.save(opt_.state_dict(), ck)
    dt, done = time.time() - t1, rom.step - s0
    print(f"  tuned {done} steps -> {rom.step}/{STEPS} in {dt:.0f} s ({done / max(dt, 1e-6):.2f} steps/s), mean page {ntk / max(1, done * PAGES):.0f} tokens, "
          f"groups skipped for memory {oom}; loss per 100 steps: {[h[1] for h in rom.hist[-8:]]}", flush=True)


# ---------------------------------------------------------------- free generation and scoring

@torch.no_grad()
def generate(cx, sp, rom, cases, how="rom"):
    """how: rom (each case's program assembled), norom (CPU tokens alone), bare (no mnemonic)."""
    ids = [cx.tok(c["prompt"])["input_ids"] for c in cases]
    need = [len(cx.tok("\n".join(c["ref"]) + "\n")["input_ids"]) + 3 for c in cases]
    if SMALL:
        need = [min(q, 24) for q in need]
    nt = 0 if how == "bare" else NTOK
    order = sorted(range(len(cases)), key=lambda j: len(ids[j]) + need[j])
    outs, i = [None] * len(cases), 0
    while i < len(order):
        g = [order[i]]
        i += 1
        while i < len(order) and len(g) < GBMAX and (len(g) + 1) * (len(ids[order[i]]) + need[order[i]] + nt) <= GCAP:
            g.append(order[i])
            i += 1
        g.sort(key=lambda j: len(ids[j]))  # sk.generate sorts by prompt length (stable): keep the rows in step
        mn = None if how == "bare" else sp.build(rom.rows([cases[j]["prog"] for j in g], rom=(how == "rom")))
        o = sk.generate(cx.reader, cx.tok, [ids[j] for j in g], mn=mn, max_new=max(need[j] for j in g), batch=len(g), stop="\n\n\n\n")
        for j, t in zip(g, o):
            outs[j] = [ln.strip() for ln in t.split("\n")]
    return outs


def pct(a, b):
    return round(100 * a / b, 1) if b else None


def score_cyc(outs, cases, ref_key=None):
    """One cycle per case. -> overall and per-flag rates, first wrong line kinds, examples."""
    S, kinds, ex = {}, {}, []
    for o, c in zip(outs, cases):
        cy = c["cyc"][0]
        ref = [ln for ln, _ in cy]
        o = (o + [""] * len(ref))[:len(ref)]
        ok = [a == b for a, b in zip(o, ref)]
        d = {"n": 1, "fetch": ok[1], "exec": all(ok[2:-1]) if cy[-1][1] == "setpc" else ok[-1], "next": ok[-1], "all": all(ok)}
        d["exec|fetch"] = d["exec"] if d["fetch"] else None
        for grp in ("total", "flag " + c.get("flag", "none"), "op " + c["prog"][c["pcs"][0]][0]) + ((("lines new" if c["pcs"][0] >= L0 - 1 else "lines old"),) if L0 else ()):
            g = S.setdefault(grp, {})
            for k, v in d.items():
                if v is not None:
                    g[k] = g.get(k, 0) + int(v)
            if d["fetch"]:
                g["nf"] = g.get("nf", 0) + 1
        if not all(ok):
            j = ok.index(False)
            kinds[cy[j][1]] = kinds.get(cy[j][1], 0) + 1
            if len(ex) < 5:
                ex.append({"right": ref[j], "wrote": o[j][:40], "flag": c.get("flag")})
    out = {}
    for grp, g in sorted(S.items()):
        n = g["n"]
        out[grp] = {"n": n, "all": pct(g.get("all", 0), n), "fetch": pct(g.get("fetch", 0), n), "exec": pct(g.get("exec", 0), n),
                    "next": pct(g.get("next", 0), n), "exec|fetch": pct(g.get("exec|fetch", 0), g.get("nf", 0))}
    out["first wrong"] = kinds
    out["examples"] = ex
    return out


def score_trace(outs, cases):
    n, at, kinds, pre, ex, heldfirst = len(cases), {4: 0, 8: 0, 16: 0}, {}, 0, [], 0
    for o, c in zip(outs, cases):
        flat = [(ln, k, ci) for ci, cy in enumerate(c["cyc"]) for ln, k in cy]
        o = (o + [""] * len(flat))[:len(flat)]
        bad = next((j for j, (ln, _, _) in enumerate(flat) if o[j] != ln), None)
        good = len(c["cyc"]) if bad is None else flat[bad][2]
        pre += good
        for q in at:
            at[q] += good >= min(q, len(c["cyc"]))
        if bad is not None:
            kinds[flat[bad][1]] = kinds.get(flat[bad][1], 0) + 1
            heldfirst += flag(c["prog"], c["pcs"][flat[bad][2]]) != "none"
            if len(ex) < 4:
                ex.append({"cycle": flat[bad][2], "right": flat[bad][0], "wrote": o[bad][:40]})
    return {"n": n, "cycles": len(cases[0]["cyc"]), "exact at 4": pct(at[4], n), "exact at 8": pct(at[8], n), "exact at 16": pct(at[16], n),
            "mean cycles right before the first wrong line": round(pre / n, 2), "first wrong": kinds, "first wrong on a held line": heldfirst, "examples": ex}


def cyc_cases(cx, mode, n, seed, T=0, held=False, bare=False, swap=False):
    out = []
    for i in range(n):
        r = random.Random(seed * 100003 + i)
        pr = program(r, mode)
        if swap:
            c = page(pr, r, cx.tok, 1, T, hist=r.choice((2, 3, 5)), prog2=program(r, "train"))
        else:
            c = page(pr, r, cx.tok, 1, T, hist=r.choice((0, 0, 1, 3, 6)), held=held, bare=bare)
        if c["cyc"]:
            c["flag"] = flag(c["prog"], c["pcs"][0])
            out.append(c)
    return out


def trace_cases(cx, mode, n, seed, T):
    out = []
    for i in range(40 * n):
        if len(out) == n:
            break
        r = random.Random(seed * 100003 + i)
        pr = program(r, mode)
        st = r.getstate()
        if len(run(pr, 0, rand_regs(r), TCYC)[0]) < TCYC:   # must run TCYC cycles without halting
            continue
        r.setstate(st)                                       # page() draws the same registers first
        out.append(page(pr, r, cx.tok, TCYC, T, pc=0))
    return out


def quick(cx, sp, rom):
    n = 6 if SMALL else 96
    res = {}
    for nm, mode in (("fresh", "train"), ("held", "mix")):
        cs = cyc_cases(cx, mode, n, 31, 0)
        s = score_cyc(generate(cx, sp, rom, cs), cs)
        res[nm] = {k: (v["n"], v["all"], v["fetch"]) for k, v in s.items() if k == "total" or k.startswith("flag") or k.startswith("lines")}
        res[nm]["first wrong"] = s["first wrong"]
    print(f"  quick look at step {rom.step} (clean pages; n, all right %, fetch right %): {json.dumps(res)}", flush=True)
    return res


def evaluate(cx, sp, rom):
    path = f"{RES}/{TAG}.json"
    out = loadj(path)
    key = f"s{rom.step}"
    out.setdefault(key, {})
    n1, n2, n3 = (6, 4, 4) if SMALL else (300, 60, 120)
    Tb = 60 if SMALL else 300

    def cyc(mode, n, seed, how="rom", **kw):
        def f():
            cs = cyc_cases(cx, mode, n, seed, **kw)
            return score_cyc(generate(cx, sp, rom, cs, how), cs)
        return f

    def tr(mode, seed, T):
        def f():
            cs = trace_cases(cx, mode, n2, seed, T)
            return score_trace(generate(cx, sp, rom, cs), cs)
        return f

    def swap():
        cs = cyc_cases(cx, "train", n3, 47, T=Tb, swap=True)
        outs = generate(cx, sp, rom, cs)
        res = score_cyc(outs, cs)
        diff = [(o, c) for o, c in zip(outs, cs) if c["ref_p"] != c["ref"]]
        res["wrote the page program's cycle instead (where it differs)"] = pct(sum((o + [""] * 9)[:len(c["ref_p"])] == c["ref_p"] for o, c in diff), len(diff))
        return res

    cells = [("cyc_fresh busy", 25, cyc("train", n1, 41, T=Tb)), ("cyc_held busy", 35, cyc("mix", n1 + n1 // 2, 42, T=Tb)),
             ("trace_fresh busy", 80, tr("train", 43, Tb // 2)), ("trace_held busy", 80, tr("mix", 44, Tb // 2)),
             ("ctl norom", 15, cyc("train", n3, 45, how="norom", T=Tb)), ("ctl swap", 15, swap),
             ("cyc_fresh held-out distractors", 25, cyc("train", n1, 46, T=Tb, held=True)), ("cyc_fresh clean", 20, cyc("train", n1, 48)),
             ("ctl bare listing", 25, cyc("train", n3, 49, how="bare", bare=True))]
    rem = 0
    for nm, need, fn in cells:
        if nm in out[key]:
            continue
        if left() < (5 if SMALL else need):
            rem += 1
            continue
        t = time.time()
        out[key][nm] = fn()
        out[key][nm]["seconds"] = round(time.time() - t)
        savej(path, out)
        v = out[key][nm]
        short = {k: v[k] for k in v if k not in ("examples",) and not k.startswith("op ")}
        print(f"  [{nm}] {json.dumps(short)}", flush=True)
        if "examples" in v and nm in ("cyc_held busy", "trace_fresh busy"):
            print(f"      examples: {json.dumps(v['examples'][:3])}", flush=True)
    print(f"  REMAINING cells: {rem}", flush=True)
    return rem


# ---------------------------------------------------------------- written programs (stage 2, task 1)

def assemble(text):
    """The 'compiler': assembly text (optional `label:` in front, `;` comments, targets as labels or numbers) -> instructions."""
    rows, labels = [], {}
    for raw in text.strip().split("\n"):
        w = raw.split(";")[0].split()
        if w and w[0].endswith(":"):
            labels[w[0][:-1]] = len(rows)
            w = w[1:]
        if w:
            rows.append(w)
    prog = []
    for w in rows:
        f = FIELDS[w[0]]
        assert len(w) - 1 == len(f), w
        d = dict(zip(f, w[1:]))
        t = d.get("t")
        t = labels[t] if t in labels else (int(t) if t is not None else None)
        ins = (w[0], d.get("a"), d.get("b"), int(d["i"]) if "i" in d else None, t)
        assert all(p in VID for p in pnames(ins)) and (ins[1] is None or ins[1] != ins[2]), ins
        prog.append(ins)
    assert prog[-1][0] == "halt" and len(prog) < L
    return prog


def _fib(v):
    a, b, o = v["r1"], v["r2"], []
    for _ in range((10 - v["r4"]) % 10):
        a, b = b, (a + b) % 10
        o.append(b)
    return o


def _search(v):
    x, c, o = v["r1"], v["r3"], []
    while True:
        if x == v["r2"]:
            return o + [1]
        x = (x + v["r4"]) % 10
        o.append(x)
        c = (c + 1) % 10
        if c == 0:
            return o


def _pow2(v):
    x, o = 1, []
    for _ in range((10 - v["r4"]) % 10):
        x = 2 * x % 10
        o.append(x)
    return o


def _rv(r, **fix):
    v = {x: r.randrange(10) for x in REGS}
    v.update(fix)
    return v


def _in_search(r, i):
    v = _rv(r, r3=6 + i % 4)
    if i % 2:
        v["r2"] = (v["r1"] + (i // 2 % 4) * v["r4"]) % 10
    return v


# name, what it does, text, inputs (i-th start state), expected OUT values (written independently of the simulator)
WRITTEN = [
    ("countup", "print 1..n (n in r2)", """
              set r1 0
        loop: beq r1 r2 end
              inc r1
              out r1
              goto loop
        end:  halt""", lambda r, i: _rv(r, r2=i % 10), lambda v: list(range(1, v["r2"] + 1))),
    ("mul", "r1 x r2, units digit, by repeated addition", """
              set r3 0
              set r4 0
        loop: beq r4 r2 end
              add r3 r1
              inc r4
              goto loop
        end:  out r3
              halt""", lambda r, i: _rv(r, r2=(9 - i) % 10), lambda v: [v["r1"] * v["r2"] % 10]),
    ("sumn", "1 + 2 + .. + n, units digit (n in r1)", """
              set r2 0
              set r3 0
        loop: beq r2 r1 end
              inc r2
              add r3 r2
              goto loop
        end:  out r3
              halt""", lambda r, i: _rv(r, r1=i % 10), lambda v: [v["r1"] * (v["r1"] + 1) // 2 % 10]),
    ("fib", "Fibonacci-like recurrence mod 10 from r1, r2; r4 counts up to the wrap at 10", """
        loop: jz r4 end
              mov r3 r1
              add r3 r2
              mov r1 r2
              mov r2 r3
              out r2
              inc r4
              goto loop
        end:  halt""", lambda r, i: _rv(r, r4=(0, 5, 6, 7, 8, 9)[i % 6]), _fib),
    ("max", "larger of r1 and r2 (count up until one of them is met)", """
              set r4 0
        loop: beq r4 r1 isa
              beq r4 r2 isb
              inc r4
              goto loop
        isa:  mov r3 r2
              goto show
        isb:  mov r3 r1
        show: out r3
              halt""", lambda r, i: _rv(r) if i % 4 else _rv(r, r1=i % 10, r2=i % 10), lambda v: [max(v["r1"], v["r2"])]),
    ("equal", "1 if r1 = r2, else 0", """
              beq r1 r2 yes
              set r3 0
              goto show
        yes:  set r3 1
        show: out r3
              halt""", lambda r, i: _rv(r) if i % 2 else _rv(r, r1=i % 10, r2=i % 10), lambda v: [int(v["r1"] == v["r2"])]),
    ("search", "walk r1 in steps of r4 until it meets r2 (early exit, print 1) or the step budget in r3 wraps", """
        loop: beq r1 r2 hit
              add r1 r4
              out r1
              inc r3
              jz r3 end
              goto loop
        hit:  set r3 1
              out r3
        end:  halt""", _in_search, _search),
    ("swap", "swap r1 and r2 through r3, print both", """
              mov r3 r1
              mov r1 r2
              mov r2 r3
              out r1
              out r2
              halt""", lambda r, i: _rv(r), lambda v: [v["r2"], v["r1"]]),
    ("pow2", "powers of two mod 10; r4 counts up to the wrap at 10", """
              set r1 1
        loop: jz r4 end
              mov r2 r1
              add r1 r2
              out r1
              inc r4
              goto loop
        end:  halt""", lambda r, i: _rv(r, r4=(0, 5, 6, 7, 8, 9)[i % 6]), _pow2),
    ("clock", "two-digit counter: units r2 wrap ten times per tens digit r1, until r1 = r3 (the LONG one)", """
              set r1 0
              set r2 0
        loop: beq r1 r3 end
        tick: inc r2
              jz r2 tens
              goto tick
        tens: inc r1
              out r1
              goto loop
        end:  halt""", lambda r, i: _rv(r, r3=i % 4), lambda v: list(range(1, v["r3"] + 1))),
]


def build_written():
    """-> [{name, prog (padded to L), n lines, cases: [{regs, cyc, flat [(line, kind, pc)], outs, final}]}], each checked with the simulator."""
    out = []
    for name, what, text, inp, expect in WRITTEN:
        core = assemble(text)
        r = random.Random("pad/" + name)
        fillr = [rand_ins(r, k, "train") if PAD == "rand" else ("halt", None, None, None, None) for k in range(len(core), L - 1)]
        prog = core + fillr + [("halt", None, None, None, None)]
        r = random.Random("inputs/" + name)
        cases = []
        for i in range(12 if name in ("clock", "pow2") else 20):
            v = inp(r, i)
            regs = dict(v)
            cs, pc = run(prog, 0, regs, 400)
            flat = [(ln, kd, k) for c, k in cs for ln, kd in c]
            outs = [int(ln[4:]) for ln, kd, _ in flat if kd == "out"]
            assert pc is None and outs == expect(v), (name, v, outs, expect(v))
            cases.append({"regs": v, "cyc": len(cs), "flat": flat, "outs": outs, "final": regs})
        cy = [c["cyc"] for c in cases]
        out.append({"name": name, "what": what, "prog": prog, "lines": len(core), "cases": cases,
                    "held": [flag(prog, k) for k in range(len(core))], "cycles": [min(cy), round(sum(cy) / len(cy), 1), max(cy)]})
        print(f"  program {name}: {len(core)} lines, cycles {out[-1]['cycles']}, n {len(cases)}, simulator = expected: yes; held lines "
              + str([k for k in range(len(core)) if out[-1]["held"][k] != "none"]), flush=True)
        if "list" in ARGS:
            print("      " + "\n      ".join(f"{k:2d}: {itext(ins):14s}{'' if out[-1]['held'][k] == 'none' else '   <- held-out pair (' + out[-1]['held'][k] + ')'}" for k, ins in enumerate(core)), flush=True)
    return out


def ppage(prog, regs, pc, r, tok, T, ncyc, bare=False):
    """A page for a GIVEN state: matter, the four cells, matter, `SET pc`; the reference is the simulator's next ncyc cycles."""
    cl = [f"SET {x} = {regs[x]}" for x in REGS]
    r.shuffle(cl)
    fr = int(T * r.random()) if T else 0
    lines = matter(r, tok, fr, False) + (listing(prog) if bare else []) + cl + matter(r, tok, T - fr, False) + [f"SET pc = {pc}"]
    cs, _ = run(prog, pc, dict(regs), ncyc)
    return {"prompt": "\n".join(lines) + "\n", "prog": prog, "ref": [ln for c, _ in cs for ln, _ in c]}


def absorb(lines, regs, maxc):
    """Read the model's lines cycle by cycle (a cycle ends at its `SET pc` or `END`); an unfinished last cycle is dropped.
    regs is updated from the model's own `SET rX = d` lines. -> (lines kept, pc, halted, cycles)"""
    kept, cur, pend, pc, n = [], [], {}, None, 0
    for ln in lines:
        cur.append(ln)
        w = ln.split()
        if len(w) == 4 and w[0] == "SET" and w[2] == "=" and w[3].isdigit():
            if w[1] in REGS and len(w[3]) == 1:
                pend[w[1]] = int(w[3])
            elif w[1] == "pc":
                regs.update(pend)
                kept, cur, pend, pc, n = kept + cur, [], {}, int(w[3]), n + 1
                if n >= maxc:
                    break
        elif ln == "END":
            regs.update(pend)
            return kept + cur, None, True, n + 1
    return kept, pc, False, n


def run_set(cx, sp, rom, items, S=None, how="rom", limit=None, T=150):
    """items: [(program record, case)]. S: segment length in cycles (None: the whole trace on ONE page). limit: only the first
    `limit` cycles (controls). how: rom / norom / bare / oracle (the reference stands in for the model: a self-test of the harness).
    SEGMENT RULE: after every S cycles the harness builds a NEW page from the registers and pc AS THE MODEL WROTE THEM."""
    st = [{"regs": dict(c["regs"]), "pc": 0, "lines": [], "halt": False, "dead": False, "cyc": 0, "aim": min(c["cyc"], limit or 10 ** 6)} for _, c in items]
    rnd = 0
    while True:
        act = [j for j, s in enumerate(st) if not (s["halt"] or s["dead"]) and (S is None and rnd == 0 or S is not None and s["cyc"] < s["aim"] + (0 if limit else 8))]
        if not act:
            break
        if left() < -90:
            print("  ABORTED a cell: over the time budget", flush=True)
            return None
        cases = [ppage(items[j][0]["prog"], st[j]["regs"], st[j]["pc"], random.Random(f"{items[j][0]['name']}/{j}/{rnd}"), cx.tok, T,
                       S or st[j]["aim"], bare=(how == "bare")) for j in act]
        outs = [c["ref"] for c in cases] if how == "oracle" else generate(cx, sp, rom, cases, how)
        for j, o in zip(act, outs):
            s = st[j]
            kept, pc, halted, n = absorb(o, s["regs"], S or s["aim"])
            s["lines"] += kept
            s["cyc"] += n
            s["halt"] = halted
            if not halted:
                if n == 0 or pc is None or pc >= L:
                    s["dead"] = True
                else:
                    s["pc"] = pc
        rnd += 1
    res = {}
    for (pr, c), s in zip(items, st):
        g = res.setdefault(pr["name"], {"n": 0, "exact": 0, "first4": 0, "outs": 0, "final": 0, "halted": 0, "first wrong": {}, "first wrong on a held line": 0, "cyc": [], "examples": []})
        flat = c["flat"]
        if limit:
            ends = [i for i, (_, kd, _) in enumerate(c["flat"]) if kd in ("setpc", "end")]
            flat = c["flat"][:ends[min(limit, len(ends)) - 1] + 1]
        ends = [i for i, (_, kd, _) in enumerate(flat) if kd in ("setpc", "end")]
        n4 = ends[min(4, len(ends)) - 1] + 1
        ml = s["lines"]
        ok = ml == [x[0] for x in flat]
        g["n"] += 1
        g["cyc"].append(c["cyc"])
        g["exact"] += ok
        g["first4"] += ml[:n4] == [x[0] for x in flat[:n4]]
        g["outs"] += [int(ln[4:]) for ln in ml if ln.startswith("OUT ") and ln[4:].isdigit()] == c["outs"]
        g["final"] += s["regs"] == c["final"]
        g["halted"] += s["halt"]
        if not ok:
            j = next((i for i, x in enumerate(flat) if i >= len(ml) or ml[i] != x[0]), len(flat) - 1)
            kd = flat[j][1] if j < len(ml) or s["dead"] or len(ml) >= len(flat) else "stopped early"
            if len(ml) > len(flat) and ml[:len(flat)] == [x[0] for x in flat]:
                kd = "ran on"
            g["first wrong"][kd] = g["first wrong"].get(kd, 0) + 1
            g["first wrong on a held line"] += pr["held"][flat[j][2]] != "none" if flat[j][2] < pr["lines"] else 0
            if len(g["examples"]) < 3:
                g["examples"].append({"start": c["regs"], "line": j, "of": len(flat), "right": flat[j][0], "wrote": (ml[j] if j < len(ml) else "")[:40]})
        if "excerpt" not in g and c["cyc"] >= 8:
            g["excerpt"] = {"start": c["regs"], "model wrote": ml[:26]}
    for g in res.values():
        n = g["n"]
        cy = g.pop("cyc")
        g["cycles to halt min/mean/max"] = [min(cy), round(sum(cy) / n, 1), max(cy)]
        for k in ("exact", "first4", "outs", "final", "halted"):
            g[k + " %"] = pct(g.pop(k), n)
    return res


def prog_main(cx, sp, rom):
    path = f"{RES}/prog_{TAG}.json"
    out = loadj(path)
    key = f"s{rom.step} pad={PAD}"
    out.setdefault(key, {})
    W = build_written()
    out[key]["programs"] = {w["name"]: {"what": w["what"], "listing": [itext(i) for i in w["prog"][:w["lines"]]], "held": w["held"], "cycles": w["cycles"]} for w in W}
    main_, clock = [w for w in W if w["name"] != "clock"], [w for w in W if w["name"] == "clock"]
    al = lambda ws, f=lambda c: True: [(w, c) for w in ws for c in w["cases"] if f(c)]  # noqa: E731
    short = lambda c: c["cyc"] <= NOSEG  # noqa: E731
    if SMALL:
        for S in (SEG, None):
            o = run_set(cx, sp, rom, al(W), S=S, how="oracle")
            assert all(g[k] == 100.0 for g in o.values() for k in ("exact %", "outs %", "final %", "halted %", "first4 %")), o
        o = run_set(cx, sp, rom, al(W), limit=4, how="oracle")
        assert all(g["exact %"] == 100.0 for g in o.values()), o
        print("  harness self-test (the reference in place of the model): all 100%, segments, one page and the 4-cycle limit", flush=True)
    h = len(main_) // 2
    cells = [("ctl no ROM, first 4 cycles", 60, lambda: run_set(cx, sp, rom, al(W), limit=4, how="norom")),
             ("ctl bare model with the listing, first 4 cycles", 80, lambda: run_set(cx, sp, rom, al(W), limit=4, how="bare")),
             (f"segments of {SEG}", 110, lambda: run_set(cx, sp, rom, al(main_), S=SEG)),
             ("one page (a)", 170, lambda: run_set(cx, sp, rom, al(main_[:h], short))),
             ("one page (b)", 170, lambda: run_set(cx, sp, rom, al(main_[h:], short))),
             (f"clock, segments of {SEG}", 170, lambda: run_set(cx, sp, rom, al(clock), S=SEG)),
             ("clock, one page (start states that halt within the bound)", 150, lambda: run_set(cx, sp, rom, al(clock, short)))]
    rem = 0
    for nm, need, fn in cells:
        if nm in out[key]:
            continue
        if left() < (0 if SMALL else need):
            rem += 1
            continue
        t = time.time()
        res = fn()
        if res is None:
            rem += 1
            continue
        out[key][nm] = res
        savej(path, out)
        print(f"  [{nm}] {time.time() - t:.0f} s", flush=True)
        for pn, g in res.items():
            e = g["examples"][:1] if "ctl" not in nm else []
            print(f"    {pn:8s} n {g['n']} cyc {g['cycles to halt min/mean/max']} exact {g['exact %']} first4 {g['first4 %']} outs {g['outs %']} final {g['final %']} "
                  f"halted {g['halted %']} wrong {json.dumps(g['first wrong'])} held {g['first wrong on a held line']}"
                  + (f" eg line {e[0]['line']}/{e[0]['of']} right '{e[0]['right']}' wrote '{e[0]['wrote']}'" if e else ""), flush=True)
    print(f"  REMAINING cells: {rem}", flush=True)


def main():
    print(f"exp163 arm {ARM} tag {TAG} L {L} steps {STEPS} lr {LR} parts {NP} held pairs {len(HELD)} of {NP * (L - 1)}", flush=True)
    cx = Ctx()
    sp = Space(cx.reader, cx.tok, NTOK)
    rom = Rom(cx.NL, ARM, f"{KEEP}/rom_{TAG}.pt")
    if rom.step == 0:
        r = random.Random(5)
        pg = page(program(r, "train"), r, cx.tok, 2, 60)
        print("  sample page:\n    " + "\n    ".join((pg["prompt"] + "\n".join(pg["ref"])).split("\n")[-22:]), flush=True)
        t = cx.tok
        print(f"  tokens: ' r1' {t(' r1')['input_ids']} 'SET r1 = 4' {t('SET r1 = 4')['input_ids']} 'add r1 r2' {t(' add r1 r2')['input_ids']} "
              f"' 17' {t(' 17')['input_ids']} 'SET pc = 17' {t('SET pc = 17')['input_ids']} 'ROM 17 = goto 17' {t('ROM 17 = goto 17')['input_ids']}", flush=True)
    if PROG and not SMALL:
        prog_main(cx, sp, rom)
    elif rom.step < STEPS and "ev" not in ARGS:
        tune(cx, sp, rom, 5 if SMALL else 55)
        rom.save({"steps": STEPS, "lr": LR, "seed": SEED, "pages": PAGES})
        q = quick(cx, sp, rom) if (SMALL or left() > 30) else None
        tp = f"{RES}/train_{TAG}.json"
        tj = loadj(tp)
        tj.update(hist=rom.hist, step=rom.step, held_pairs_seen_in_tuning=int((torch.tensor([[(p, k) in HELD for k in range(L)] for p in VOCAB]) & (rom.seen > 0)).sum()),
                  pairs_seen=int((rom.seen > 0).sum()), pairs_not_held=NP * L - len(HELD))
        tj.setdefault("quick", {})[f"s{rom.step}"] = q
        savej(tp, tj)
        print(f"  pairs seen in tuning {tj['pairs_seen']} (held pairs among them: {tj['held_pairs_seen_in_tuning']})", flush=True)
    if PROG and SMALL:
        prog_main(cx, sp, rom)
    if (not PROG or SMALL) and (rom.step >= STEPS or "ev" in ARGS or SMALL):
        evaluate(cx, sp, rom)
    gpu = 0.0 if SMALL else torch.cuda.max_memory_allocated() / 2 ** 30
    print(f"peak GPU {gpu:.2f} GB, peak RAM {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20:.2f} GB, {time.time() - T0:.0f} s", flush=True)


if __name__ == "__main__":
    try:
        main()
        print("DONE", flush=True)
    except Exception:
        traceback.print_exc()
        print("FAILED", flush=True)
