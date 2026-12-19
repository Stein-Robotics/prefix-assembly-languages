"""exp165 (stage 3 of exp163, the stored-program machine): DATA MEMORY, INDEXED LOAD / STORE and CARRY, so that
MULTI-DIGIT ADDITION can be written as an ordinary assembly program, assembled into ROM tokens and run by the frozen model.

Everything of exp163 is imported and kept (weights frozen; 8 CPU tokens + 32 ROM tokens; ROM token of line k = start + base +
address_k + sum of the instruction's parts; arm B). This script only ADDS to the machine and never changes exp163's options.

NEW STATE ON THE PAGE (my choices):
  memory cells `a0..a9`, `b0..b9`, `s0..s9` (three banks of ten ONE-digit cells, least significant digit at index 0) and a carry
  cell `cf` (0 or 1). A page shows all 35 cells (4 registers, cf, 30 memory cells) as `SET <cell> = d` lines in shuffled order.
NEW INSTRUCTIONS (4 opcodes, one new operand role "bank"):
  ld rX B rY    rX = B[rY]     GET rY = i / GET Bi = v / SET rX = v           (index register first, then the named cell)
  st rX B rY    B[rY] = rX     GET rX = v / GET rY = i / SET Bi = v           (the index is fetched just before the cell name)
  adc rX rY     rX+rY+cf       GET rX = x / GET rY = y / GET cf = c / x + y + c = t / SET rX = units of t / SET cf = tens of t
  clc           cf = 0         SET cf = 0
  New parts: op:ld, op:st, op:adc, op:clc, m:a, m:b, m:s (appended to the 32-line vocabulary of rom_b1).
THE TABLE is GROWN from rom_b1 (kept, never overwritten): base, CPU tokens, the 32 addresses and all old parts are copied; a
  new opcode part starts at the mean of the 9 old opcode parts + 0.3 x their spread x noise; a bank part starts at the mean of
  the 8 register parts (roles a and b) + the same noise. Everything is then tuned jointly (constant rate 0.01 after a 100-step
  warm-up, falling to a tenth over the last 300 steps, as the growth of stage 2). Held-out pairs: rom_b1's own for old parts,
  20% of the (new part, line) pairs (seed 165) for the new ones. Kept table ~/models/wsp-keep/skill/mem_<tag>.pt.
TUNING DATA: (1) random programs from random machine states as in exp163 (busy pages 80%, the look-alike machine uses only
  the old register instructions so that it never writes a real cell name); (2) LOOP-SHAPED programs (30% of pages): a random
  template placed at a random line: [set c d] / exit test (beq c n END or jz c END, at the top or the bottom) / a body of 1-4
  instructions / inc c / goto loop, registers permuted, no held pair on its lines; started at its first line and run for 8-20
  cycles so that the same lines are fetched again and again. Two families: MEM (1-2 load / store instructions, usually
  indexed by the counter, + register instructions; NEVER adc) and REG (register instructions and clc; NEVER adc, ld or st).
STRICT HOLD-OUT (checked in the generator, counted, asserted on every tuning page):
  S1 static: no tuning program has, in any 8 consecutive lines, loads from two different banks at the same index register
     together with an adc and a store (addition's loop body). The check must reject the written addition program (self-test).
  S2 trace: a tuning trace is CUT just before the cycle at which it would contain both (a) a load / store line fetched for
     the second time (a memory-walking loop) and (b) any adc. So no tuned trace has an adc anywhere in a memory-walking
     loop (stricter than "produces a carry and reads it back in a later turn"). Loop templates never contain adc at all.
  What IS tuned and is nearest: memory loops such as `ld x a c / add x y / st x s c / inc c / goto` (no carry, at most two
  memory instructions per body); straight-line random code in which one adc is followed by another some lines later (the
  second reads the carry the first wrote); adc from a random state with `cf` on the page.
WRITTEN PROGRAMS (never tuned; `prog`): assembled from text, unused lines padded with random instructions, run from pc 0 with
  the SEGMENT rule: every 8 cycles the harness builds a NEW page from the registers, memory cells, cf and pc AS THE MODEL
  WROTE THEM. add (n digits, n in r3; result s0..sn), add10 (ten digits, loop until the index wraps, top carry by OUT),
  copy, rev (reverse copy; `add r2 r1` with r1 = 9 steps an index down), incr (multi-digit + 1 in place), cmp (equal digit
  by digit), and stage 2's mul and clock.

Usage: python -u scripts/exp165_mem.py [tag=m1] [steps=1200] [budget=420] [prog] [cpu] [ev] [loopf=0.3] [mid=0]
       [from=<tag> : a new tag that continues tuning from kept table mem_<tag>]
The same command again continues tuning; when tuning is complete it scores (results/exp165/<tag>.json); `prog` runs the
written programs (results/exp165/prog_<tag>.json), resumable by cells.

PREDICTIONS (written before the first GPU run, 2026-12-17):
  M1 The new instructions are learned inside 1,200 steps with no long plateau (the fetch already works; four new execute
     shapes): one cycle, busy pages: fresh 97%+ all right, held-mix 90%+; old instructions stay at 98%+. Weakest new kind:
     adc (the three-value sum line), 90-97%; ld and st 95%+ (composing `a` + index into a cell name is the new skill).
  M2 16-cycle traces of fresh random programs exact 70-90% (pages are longer than in stage 1).
  M3 Addition, never tuned: answer right (all result digits) 75-90% at 2 digits, falling with length to 35-65% at 8 digits
     (64 cycles at about 99% per cycle); long carry chains (999 + 1) no worse than random operands. First wrong line: the
     ROM line (a mis-fetch on a later loop turn) most often, then the sum line of adc. Confidence 50%.
  M4 copy and cmp 80%+ answer right; rev and incr 60%+ (rev uses `add` with 9 as a decrement, unusual).
  M5 mul and clock (register only) still 90%+ / 75%+ whole trace exact on the new table.
  M6 Controls: ROM removed under 5% of cycles; bare model with the listing under 5%; swap runs Q at about the fresh rate.
"""
import collections
import os
import random
import sys

if "cpu" in sys.argv and not any(x.startswith("L=") for x in sys.argv):
    sys.argv.append("L=32")
if not any(x.startswith("arm=") for x in sys.argv):
    sys.argv.append("arm=B")
if not any(x.startswith("tag=") for x in sys.argv):
    sys.argv.append("tag=m1")
if not any(x.startswith("steps=") for x in sys.argv) and "cpu" not in sys.argv:
    sys.argv.append("steps=1200")
if not any(x.startswith("sched=") for x in sys.argv):
    sys.argv.append("sched=const")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp163_rom as R  # noqa: E402
import torch  # noqa: E402
import json  # noqa: E402
import resource  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402

assert R.L == 32 and R.ARM == "B" and not R.INIT
SMALL, TAG, L, REGS = R.SMALL, R.TAG, R.L, R.REGS
BASE = os.path.expanduser(f"~/models/wsp-keep/skill/rom_{R.opt('base', 'b1')}.pt")   # base=b2 hseed=<n> seed=<n>: a second seed (exp166 job 1)
KEEP = os.path.expanduser("~/scratch/wsp/mem" if SMALL else "~/models/wsp-keep/skill")
R.CKD = os.path.expanduser("~/scratch/wsp/mem")
R.RES = "results/exp165" + ("/smoke" if SMALL else "")
if SMALL:
    R.CAP, R.BUDGET = 450, float(R.opt("budget", 330))
LOOPF, MID, FROM = float(R.opt("loopf", 0.3)), float(R.opt("mid", 0)), R.opt("from")
PROG, SEG = R.PROG, (2 if SMALL else 8)
# THE FIX after mem5 (`nohold`, used with from=m1 and a new tag): tuning ROMs may carry ANY (part, line) pair (no held-out pairs;
# S1 / S2, the strict hold-out of addition, unchanged). Scoring still flags the pairs that were held for the first table.
NOHOLD = "nohold" in sys.argv
FILL = "any" if NOHOLD else "train"

# ---------------------------------------------------------------- the larger machine (patched into exp163's module)
OLD_OPS, OLD_WTS, OLD_RR, OLD_CYCLE = list(R.OPS), list(R.WTS), R.rand_regs, R.cycle
NEW_OPS = ["ld", "st", "adc", "clc"]
BANKS = ["a", "b", "s"]
MEMC = [f"{b}{i}" for b in BANKS for i in range(10)]
CELLS = REGS + ["cf"] + MEMC
CELLSET = set(CELLS)
NEWP = [f"op:{o}" for o in NEW_OPS] + [f"m:{b}" for b in BANKS]
HALT = ("halt", None, None, None, None, None)
R.OPS = OLD_OPS + NEW_OPS
R.WTS = OLD_WTS + [1.2, 1.2, 1.2, 0.4]
R.FIELDS = dict(R.FIELDS, ld="amb", st="amb", adc="ab", clc="")
R.VOCAB = R.VOCAB + NEWP                      # old indices unchanged
R.VID = {p: i for i, p in enumerate(R.VOCAB)}
R.NP = len(R.VOCAB)
_h = random.Random(int(R.opt("hseed", 165)))
R.HELD = set(R.HELD) | {(p, k) for p in NEWP for k in range(L - 1) if _h.random() < 0.2}
STAT = collections.Counter()
TUNING = [False]


def pnames(ins):
    op, a, b, imm, tgt = ins[:5]
    m = ins[5] if len(ins) > 5 else None
    return ([f"op:{op}"] + ([f"a:{a}"] if a else []) + ([f"b:{b}"] if b else []) + ([f"imm:{imm}"] if imm is not None else [])
            + ([f"tgt:{tgt}"] if tgt is not None else []) + ([f"m:{m}"] if m else []))


def itext(ins):
    if ins[0] in ("ld", "st"):
        return f"{ins[0]} {ins[1]} {ins[5]} {ins[2]}"
    return " ".join(str(x) for x in ins[:5] if x is not None)


def draw(r, old=False):
    op = r.choices(OLD_OPS, OLD_WTS)[0] if old else r.choices(R.OPS, R.WTS)[0]
    a = r.choice(REGS)
    b = r.choice([x for x in REGS if x != a])
    f = R.FIELDS[op]
    return (op, a if "a" in f else None, b if "b" in f else None, r.randrange(10) if "i" in f else None,
            r.randrange(L) if "t" in f else None, r.choice(BANKS) if "m" in f else None)


def rand_state(r):
    v = OLD_RR(r)
    v["cf"] = r.randrange(2)
    for c in MEMC:
        v[c] = r.randrange(10)
    return v


def cycle(prog, pc, regs):
    ins = prog[pc]
    op, a, b, m = ins[0], ins[1], ins[2], (ins[5] if len(ins) > 5 else None)
    if op not in NEW_OPS:
        return OLD_CYCLE({pc: ins[:5]}, pc, regs)
    out = [(f"GET pc = {pc}", "getpc"), (f"ROM {pc} = {itext(ins)}", "rom")]
    if op == "ld":
        i = regs[b]
        v = regs[f"{m}{i}"]
        out += [(f"GET {b} = {i}", "geti"), (f"GET {m}{i} = {v}", "getm"), (f"SET {a} = {v}", "set")]
        regs[a] = v
    elif op == "st":
        v, i = regs[a], regs[b]
        out += [(f"GET {a} = {v}", "get"), (f"GET {b} = {i}", "geti"), (f"SET {m}{i} = {v}", "setm")]
        regs[f"{m}{i}"] = v
    elif op == "adc":
        x, y, c = regs[a], regs[b], regs["cf"]
        t = x + y + c
        out += [(f"GET {a} = {x}", "get"), (f"GET {b} = {y}", "get"), (f"GET cf = {c}", "getcf"), (f"{x} + {y} + {c} = {t}", "sum3"),
                (f"SET {a} = {t % 10}", "set"), (f"SET cf = {t // 10}", "setcf")]
        regs[a], regs["cf"] = t % 10, t // 10
    else:
        out.append(("SET cf = 0", "setcf"))
        regs["cf"] = 0
    return out + [(f"SET pc = {pc + 1}", "setpc")], pc + 1


def lookalike(r, held):
    """Finished work of another machine with other names; OLD register instructions only (it must not write a real cell)."""
    rom, pcn, rg = ("LIST", "at", "y") if held else ("MEM", "ip", "x")
    regs = OLD_RR(r)
    pc = r.randrange(L)
    lines = [f"SET {x} = {regs[x]}" for x in REGS] + [f"SET pc = {pc}"]
    cs, _ = R.run([draw(r, old=True) for _ in range(L - 1)] + [HALT], pc, regs, r.choice((1, 2, 3)))
    lines += [ln for c, _ in cs for ln, _ in c]
    return [ln.replace("ROM ", rom + " ").replace(" pc ", f" {pcn} ").replace(" r", " " + rg) for ln in lines]


def page(prog, r, tok, ncyc, T=0, hist=0, held=False, pc=None, bare=False, prog2=None, state=None):
    """As exp163's page, with all 35 cells shown; state: a given machine state (else random, drawn first)."""
    regs = rand_state(r) if state is None else dict(state)
    pc = r.randrange(L) if pc is None else pc
    fr = int(T * r.random()) if T else 0
    cl = [f"SET {x} = {regs[x]}" for x in CELLS]
    r.shuffle(cl)
    lines = R.matter(r, tok, fr, held) + (R.listing(prog) if bare else []) + cl + R.matter(r, tok, T - fr, held) + [f"SET pc = {pc}"]
    for _ in range(hist):
        if prog[pc][0] == "halt":
            break
        c, pc = cycle(prog, pc, regs)
        lines += [ln for ln, _ in c]
    out = {"prompt": "\n".join(lines) + "\n", "prog": prog}
    if prog2 is not None:
        out["ref_p"] = [ln for c, _ in R.run(prog, pc, dict(regs), ncyc)[0] for ln, _ in c]
        out["prog"] = prog = prog2
    cs, _ = R.run(prog, pc, regs, ncyc)
    out.update(cyc=[c for c, _ in cs], pcs=[k for _, k in cs], ref=[ln for c, _ in cs for ln, _ in c])
    return out


# ---------------------------------------------------------------- strict hold-out checks

def has_add_body(prog):
    """S1: any 8 consecutive lines with loads from two banks at the same index register + an adc + a store."""
    for o in range(len(prog)):
        w = prog[o:o + 8]
        lds = [(i[5], i[2]) for i in w if i[0] == "ld"]
        two = any(x[1] == y[1] and x[0] != y[0] for x in lds for y in lds)
        if two and any(i[0] == "adc" for i in w) and any(i[0] == "st" for i in w):
            return True
    return False


def strict_len(prog, pcs):
    """S2: number of leading cycles that may be kept: cut before (a revisited ld / st line) and (any adc) are both in the trace."""
    seen, memrev, adc = set(), False, False
    for i, k in enumerate(pcs):
        op = prog[k][0]
        memrev = memrev or (op in ("ld", "st") and k in seen)
        adc = adc or op == "adc"
        if memrev and adc:
            return i
        seen.add(k)
    return len(pcs)


class Loop(list):
    pass


def free(ins, k):
    return NOHOLD or not any((p, k) in R.HELD for p in pnames(ins))


def loop_prog(r):
    for _ in range(300):
        fam = "mem" if r.random() < 0.7 else "reg"
        rg = REGS[:]
        r.shuffle(rg)
        c, n, x, y = rg
        var, nb, pre = r.randrange(4), r.choice((1, 2, 2, 3, 3, 4)), int(r.random() < 0.7)
        if fam == "mem":
            nm = min(nb, r.choice((1, 2, 2)))
            kinds = [r.choice(("ld", "st")) for _ in range(nm)] + r.choices(["inc", "add", "mov", "out", "set"], k=nb - nm)
        else:
            kinds = r.choices(["inc", "add", "add", "mov", "out", "set", "clc"], k=nb)
        r.shuffle(kinds)
        n_ = pre + nb + 3
        o = r.randrange(0, L - n_)
        head, end = o + pre, o + n_
        test = ("beq", c, n, None, end, None) if var % 2 == 0 else ("jz", c, None, None, end, None)
        tmpl = [("set", c, None, r.randrange(10) if var % 2 == 0 else r.randrange(4, 10), None, None)] if pre else []
        if var < 2:
            tmpl.append(test)
        ok = True
        for kd in kinds:
            for _ in range(20):
                a = r.choice((x, y))
                if kd in ("ld", "st"):
                    ins = (kd, a, c if r.random() < 0.8 else (y if a == x else x), None, None, r.choice(BANKS))
                elif kd in ("add", "mov"):
                    ins = (kd, a, r.choice([q for q in REGS if q != a]), None, None, None)
                elif kd == "set":
                    ins = (kd, a, None, r.randrange(10), None, None)
                elif kd == "out":
                    ins = (kd, r.choice(REGS), None, None, None, None)
                elif kd == "inc":
                    ins = (kd, a, None, None, None, None)
                else:
                    ins = ("clc", None, None, None, None, None)
                if free(ins, o + len(tmpl)):
                    break
            else:
                ok = False
            tmpl.append(ins)
        tmpl.append(("inc", c, None, None, None, None))
        if var >= 2:
            tmpl.append(test)
        tmpl.append(("goto", None, None, None, head, None))
        if not ok or not all(free(ins, o + j) for j, ins in enumerate(tmpl)):
            continue
        p = Loop([R.rand_ins(r, k, FILL) for k in range(o)] + tmpl + [R.rand_ins(r, k, FILL) for k in range(end, L - 1)] + [HALT])
        assert len(p) == L and not any(i[0] == "adc" for i in tmpl)
        if has_add_body(p):
            STAT["S1 static rejects"] += 1
            continue
        p.lo, p.hi, p.fam, p.sig = o, end, fam, fam + ": " + " ".join(i[0] for i in tmpl[pre:])
        return p
    STAT["loop template not placed"] += 1
    return None


def program(r, mode):
    if TUNING[0] and mode == "train" and r.random() < LOOPF:
        p = loop_prog(r)
        if p is not None:
            STAT["loop programs " + p.fam] += 1
            STAT["sig " + p.sig] += 1
            return p
    if TUNING[0] and mode == "train":
        mode = FILL
    for _ in range(50):
        p = [R.rand_ins(r, k, (r.choice(("held", "train")) if mode == "mix" else mode)) for k in range(L - 1)] + [HALT]
        if not has_add_body(p):
            if TUNING[0]:
                STAT["random programs"] += 1
            return p
        STAT["S1 static rejects"] += 1
    raise RuntimeError("no program passes the static check")


def tune_seq(cx, prog, r):
    loop = isinstance(prog, Loop)
    T = r.choice((0, 0, 100, 200)) if loop else (0 if r.random() < 0.2 else r.choice([60] if SMALL else [100, 200, 300, 500]))
    for T_ in (T, 0):
        if loop:
            pc0 = r.randrange(prog.lo, prog.hi) if r.random() < MID else prog.lo
            pg = page(prog, r, cx.tok, r.choice((3, 4) if SMALL else (8, 12, 16, 20)), T_, pc=pc0)
        else:
            pg = page(prog, r, cx.tok, r.choice((2, 3) if SMALL else (2, 3, 4, 6, 8, 12)), T_)
        keep = strict_len(prog, pg["pcs"])
        ip = cx.tok(pg["prompt"])["input_ids"]
        cyc = [cx.tok("\n".join(ln for ln, _ in c) + "\n")["input_ids"] for c in pg["cyc"][:keep]]
        while len(cyc) > 1 and len(ip) + sum(len(c) for c in cyc) > R.CAP:
            cyc.pop()
        if len(ip) + sum(len(c) for c in cyc) <= R.CAP:
            break
    il = (ip + [t for c in cyc for t in c])[:R.CAP]
    pcs = pg["pcs"][:len(cyc)]
    assert strict_len(prog, pcs) == len(pcs) and not has_add_body(prog) and len(il) <= R.CAP
    STAT["S2 traces cut"] += keep < len(pg["pcs"])
    STAT["tuning pages"] += 1
    mv = max(collections.Counter(pcs).values())
    STAT[("loop" if loop else "random") + f" pages, most fetches of one line = {min(mv, 4)}{'+' if mv >= 4 else ''}"] += 1
    STAT["pages with an adc after an earlier adc (straight-line carry read-back)"] += sum(prog[k][0] == "adc" for k in pcs) >= 2
    return il, min(len(ip), len(il) - 1), pcs


R.pnames, R.itext, R.draw, R.rand_regs, R.cycle, R.lookalike, R.page, R.program, R.tune_seq = pnames, itext, draw, rand_state, cycle, lookalike, page, program, tune_seq


def grow(rom):
    src = f"{KEEP}/mem_{FROM}.pt" if FROM else BASE
    sv = torch.load(src)
    assert sv["arm"] == "B" and sv["L"] == L
    P0 = {k: v.float() for k, v in sv["P"].items()}
    if FROM:
        assert sv["vocab"] == R.VOCAB
        rom.P = {k: v.to(rom.dev) for k, v in P0.items()}
        print(f"  continued from {src} (step {sv['step']}); this tag counts its own steps from 0", flush=True)
        return
    v0 = {p: i for i, p in enumerate(sv["vocab"])}
    assert sv["vocab"] == R.VOCAB[:len(v0)]
    g = torch.Generator().manual_seed(1650 + R.SEED)
    E = torch.zeros(R.NP, *P0["E"].shape[1:])
    E[:len(v0)] = P0["E"]
    for p in NEWP:
        old = torch.stack([P0["E"][i] for q, i in v0.items() if q.startswith("op:" if p.startswith("op:") else ("a:", "b:"))])
        E[R.VID[p]] = old.mean(0) + R.NOISE * old.std(0) * torch.randn(old.shape[1:], generator=g)
    rom.P = {"B": P0["B"].to(rom.dev), "A": P0["A"].to(rom.dev), "E": E.to(rom.dev), "C": P0["C"].to(rom.dev)}
    print(f"  grown from {src} (step {sv['step']}): {len(NEWP)} new parts {NEWP}", flush=True)


# ---------------------------------------------------------------- written programs

def assemble(text):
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
        f = R.FIELDS[w[0]]
        assert len(w) - 1 == len(f), w
        d = dict(zip(f, w[1:]))
        t = d.get("t")
        t = labels[t] if t in labels else (int(t) if t is not None else None)
        ins = (w[0], d.get("a"), d.get("b"), int(d["i"]) if "i" in d else None, t, d.get("m"))
        assert all(p in R.VID for p in pnames(ins)) and (ins[1] is None or ins[1] != ins[2]), ins
        prog.append(ins)
    assert prog[-1][0] == "halt" and len(prog) < L
    return prog


ADD = """
              clc
              set r4 0
        loop: beq r4 r3 end      ; r3 = number of digits
              ld r1 a r4
              ld r2 b r4
              adc r1 r2
              st r1 s r4
              inc r4
              goto loop
        end:  set r1 0
              set r2 0
              adc r1 r2          ; r1 = the last carry
              st r1 s r4
              halt"""
ADD10 = """
              clc
              set r4 0
        loop: ld r1 a r4
              ld r2 b r4
              adc r1 r2
              st r1 s r4
              inc r4
              jz r4 end          ; the index wrapped: ten digits done
              goto loop
        end:  set r1 0
              set r2 0
              adc r1 r2
              out r1             ; the last carry
              halt"""
COPY = """
              set r4 0
        loop: beq r4 r3 end
              ld r1 a r4
              st r1 s r4
              inc r4
              goto loop
        end:  halt"""
REV = """
              set r4 0
              set r1 9
        loop: jz r2 end          ; r2 = number of digits, counts down
              add r2 r1          ; units of r2 + 9 = r2 - 1
              ld r3 a r4
              st r3 s r2
              inc r4
              goto loop
        end:  halt"""
INCR = """
              set r4 0
        loop: beq r4 r3 end
              ld r1 a r4
              inc r1
              st r1 a r4
              inc r4
              jz r1 loop         ; the digit wrapped to 0: carry on
        end:  halt"""
CMP = """
              set r4 0
        loop: beq r4 r3 same
              ld r1 a r4
              ld r2 b r4
              inc r4
              beq r1 r2 loop
              set r1 0
              goto show
        same: set r1 1
        show: out r1
              halt"""


def digs(v, n):
    return [v // 10 ** k % 10 for k in range(n)]


def mem(r, n, A=None, B=None, **fix):
    st = rand_state(r)
    for nm, v in (("a", A), ("b", B)):
        if v is not None:
            for k, d in enumerate(digs(v, n)):
                st[f"{nm}{k}"] = d
    st.update(fix)
    return st


def cells(nm, n):
    return lambda st, outs: [st[f"{nm}{k}"] for k in range(n)]


def g_add(n, n10=False):
    def inp(r, i):
        A = 10 ** n - 1 if i % 5 == 0 else r.randrange(10 ** (n - 1), 10 ** n)
        B = 1 if i % 5 == 0 else (10 ** n - A if i % 5 == 1 else r.randrange(10 ** n))
        return (mem(r, n, A, B) if n10 else mem(r, n, A, B, r3=n)), digs(A + B, n + 1)
    return inp, ((lambda st, outs: cells("s", 10)(st, outs) + outs) if n10 else cells("s", n + 1))


def g_copy(n):
    def inp(r, i):
        A = r.randrange(10 ** n)
        return mem(r, n, A, r3=n), digs(A, n)
    return inp, cells("s", n)


def g_rev(n):
    def inp(r, i):
        A = r.randrange(10 ** n)
        return mem(r, n, A, r2=n), digs(A, n)[::-1]
    return inp, cells("s", n)


def g_incr(n):
    def inp(r, i):
        A = r.randrange(10 ** n)
        if i % 3 == 0:
            A = A - A % 10 ** (i // 3 % n + 1) + 10 ** (i // 3 % n + 1) - 1      # trailing nines
        return mem(r, n, A, r3=n), digs((A + 1) % 10 ** n, n)
    return inp, cells("a", n)


def g_cmp(n):
    def inp(r, i):
        A = r.randrange(10 ** n)
        B = A if i % 2 == 0 else (A + (1 + r.randrange(9)) * 10 ** (i // 2 % n)) % 10 ** n
        return mem(r, n, A, B, r3=n), [int(A == B)]
    return inp, (lambda st, outs: outs)


def g_old(name):
    _, _, text, inp0, expect = next(w for w in R.WRITTEN if w[0] == name)

    def inp(r, i):
        v = inp0(r, i)
        st = rand_state(r)
        st.update(v)
        return st, expect(v)
    return text, inp, (lambda st, outs: outs)


def groups():
    """-> [(cell, [(group name, program name, text, inp, ans, n cases)])]"""
    q = 3 if SMALL else 1
    out = [(f"add{n}", [(f"add{n}", "add", ADD) + g_add(n) + ((60 if n < 5 else 50) // (20 if SMALL else 1),)]) for n in (2, 3, 4, 6, 8)]
    out.append(("add10", [("add10", "add10", ADD10) + g_add(10, True) + (30 // (10 if SMALL else 1),)]))
    oth = []
    for nm, text, gf in (("copy", COPY, g_copy), ("rev", REV, g_rev), ("incr", INCR, g_incr), ("cmp", CMP, g_cmp)):
        for n in (3, 6):
            oth.append((f"{nm}{n}", nm, text) + gf(n) + (1 if SMALL else 24,))
    out.append(("memory programs copy, rev (n 24)", oth[:4]))      # (the first run, mem6, had n = 3 per group by a slip: cell
    out.append(("memory programs incr, cmp (n 24)", oth[4:]))      # "other memory programs" in prog_m1.json)
    out.append(("stage-2 programs", [(nm, nm) + g_old(nm) + (k // (4 * q) if SMALL else k,) for nm, k in (("mul", 20), ("clock", 12))]))
    return out


def build(gname, pname, text, inp, ans, n):
    core = assemble(text)
    r = random.Random("pad/" + pname)
    prog = core + [R.rand_ins(r, k, "train") for k in range(len(core), L - 1)] + [HALT]
    cases = []
    for i in range(n):
        st, want = inp(random.Random(f"in/{gname}/{i}"), i)
        regs = dict(st)
        cs, pc = R.run(prog, 0, regs, 600)
        vis, flat = collections.Counter(), []
        for ci, (c, k) in enumerate(cs):
            flat += [(ln, kd, k, ci, vis[k]) for ln, kd in c]
            vis[k] += 1
        outs = [int(ln[4:]) for ln, kd, *_ in flat if kd == "out"]
        assert pc is None and ans(regs, outs) == want, (gname, i, ans(regs, outs), want)
        cases.append({"state": st, "cyc": len(cs), "flat": flat, "outs": outs, "final": regs})
    return {"name": gname, "prog": prog, "core": core, "cases": cases, "ans": ans, "held": [R.flag(prog, k) for k in range(len(core))]}


def absorb(lines, regs, maxc):
    """The model's lines, cycle by cycle (a cycle ends at `SET pc` or `END`); an unfinished last cycle is dropped. regs takes
    every `SET <cell> = d` the model wrote (registers, memory cells, cf). -> (lines kept, pc, halted, cycles)"""
    kept, cur, pend, pc, n = [], [], {}, None, 0
    for ln in lines:
        cur.append(ln)
        w = ln.split()
        if len(w) == 4 and w[0] == "SET" and w[2] == "=" and w[3].isdigit():
            if w[1] in CELLSET and len(w[3]) == 1:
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


def run_set(cx, sp, rom, items, S, how="rom", T=150, maxseg=None):
    """items: [(program record, case)]. SEGMENT RULE: after every S cycles a NEW page is built from the 35 cells and the pc as
    the model wrote them. how: rom / norom / bare / oracle (the reference in place of the model: harness self-test)."""
    st = [{"regs": dict(c["state"]), "pc": 0, "lines": [], "halt": False, "dead": False, "cyc": 0} for _, c in items]
    rnd = 0
    while maxseg is None or rnd < maxseg:
        act = [j for j, s in enumerate(st) if not (s["halt"] or s["dead"]) and s["cyc"] < items[j][1]["cyc"] + 8]
        if not act:
            break
        if R.left() < -100:
            print("  ABORTED a cell: over the time budget", flush=True)
            return None
        cases = [page(items[j][0]["prog"], random.Random(f"{items[j][0]['name']}/{j}/{rnd}"), cx.tok, S, T, pc=st[j]["pc"], state=st[j]["regs"],
                      bare=(how == "bare")) for j in act]
        outs = [c["ref"] for c in cases] if how == "oracle" else R.generate(cx, sp, rom, cases, how)
        for j, o in zip(act, outs):
            s = st[j]
            kept, pc, halted, n = absorb(o, s["regs"], S)
            s["lines"] += kept
            s["cyc"] += n
            s["halt"] = halted
            if not halted:
                if n == 0 or pc is None or pc >= L:
                    s["dead"] = True
                    s["tail"] = o[:8]
                else:
                    s["pc"] = pc
        rnd += 1
    return st


def summarize(pr, sts, limit=None):
    g = {"n": 0, "exact": 0, "answer": 0, "final": 0, "halted": 0, "low": 0}
    kinds, where, visit, segpos, romerr = (collections.Counter() for _ in range(5))
    ex, chain = [], [0, 0, 0, 0]
    for ci_, (c, s) in enumerate(zip(pr["cases"], sts)):
        flat = c["flat"]
        if limit:
            flat = [x for x in flat if x[3] < limit]
        ref = [x[0] for x in flat]
        ml = s["lines"][:len(ref)] if limit else s["lines"]
        ok = ml == ref
        outs = [int(ln[4:]) for ln in s["lines"] if ln.startswith("OUT ") and ln[4:].isdigit()]
        an = pr["ans"](s["regs"], outs) == pr["ans"](c["final"], c["outs"])
        g["n"] += 1
        g["exact"] += ok
        g["answer"] += an
        g["final"] += s["regs"] == c["final"]
        g["halted"] += s["halt"]
        g["low"] += pr["ans"](s["regs"], outs)[:-1] == pr["ans"](c["final"], c["outs"])[:-1]    # add: all digits but the top carry
        if pr["name"].startswith("add") and not limit:          # cases 0, 1 mod 5 are the long carry chains
            ch = ci_ % 5 < 2
            chain[0 if ch else 2] += 1
            chain[1 if ch else 3] += an
        if not ok:
            j = min(next((i for i, x in enumerate(ref) if i >= len(ml) or ml[i] != x), len(ref) - 1), len(ref) - 1)
            ln, kd, k, ci, v = flat[j]
            wrote = (ml[j] if j < len(ml) else "<nothing>")[:40]
            if len(ml) > len(ref) and ml[:len(ref)] == ref:
                kd, wrote = "ran on", ml[len(ref)][:40]
            kinds[kd] += 1
            where[f"{kd} on line {k} ({itext(pr['prog'][k])})" + (" [held pair]" if k < len(pr["held"]) and pr["held"][k] != "none" else "")] += 1
            visit[min(v, 6)] += 1
            segpos[ci % SEG] += 1
            if kd == "rom":
                romerr[f"{ln[ln.index('=') + 2:]} -> {wrote[wrote.index('=') + 2:] if '=' in wrote else wrote}"] += 1
            if len(ex) < 4:
                ex.append({"cycle": ci, "visit": v, "right": ln, "wrote": wrote, "answer right": bool(an)})
    n = g["n"]
    res = {"n": n, **{k + " %": R.pct(g[k], n) for k in ("exact", "answer", "final", "halted")}, "first wrong kind": dict(kinds),
           "first wrong where": dict(where.most_common(8)), "visit number of the wrong line (0 = first fetch)": dict(sorted(visit.items())),
           "cycle within its page": dict(sorted(segpos.items())), "rom line right -> wrote": dict(romerr.most_common(6)), "examples": ex,
           "cycles min/max": [min(c["cyc"] for c in pr["cases"]), max(c["cyc"] for c in pr["cases"])]}
    if chain[0]:
        res["answer % on long carry chains / random operands"] = [R.pct(chain[1], chain[0]), R.pct(chain[3], chain[2])]
        res["all digits below the top carry right %"] = R.pct(g["low"], n)
    return res


def show(nm, res):
    print(f"    {nm:7s} n {res['n']} cyc {res['cycles min/max']} exact {res['exact %']} answer {res['answer %']} final {res['final %']} halted {res['halted %']}"
          + (f" chains/random {res['answer % on long carry chains / random operands']} low digits {res.get('all digits below the top carry right %')}"
             if "answer % on long carry chains / random operands" in res else ""), flush=True)
    if res["first wrong kind"]:
        print(f"      first wrong: {json.dumps(res['first wrong kind'])}; where: {json.dumps(res['first wrong where'])}", flush=True)
        print(f"      visit: {json.dumps(res['visit number of the wrong line (0 = first fetch)'])}; cycle in page: {json.dumps(res['cycle within its page'])}; "
              f"rom: {json.dumps(res['rom line right -> wrote'])}", flush=True)
        print(f"      eg: {json.dumps(res['examples'][:1])}", flush=True)


def prog_main(cx, sp, rom):
    path = f"{R.RES}/prog_{TAG}.json"
    out = R.loadj(path)
    key = f"s{rom.step}"
    out.setdefault(key, {})
    G = groups()
    add_core = assemble(ADD)
    full = add_core + [HALT] * (L - len(add_core))
    tr = [k for _, k in R.run(full, 0, mem(random.Random(1), 3, 999, 1, r3=3), 60)[0]]
    assert has_add_body(full) and has_add_body(assemble(ADD10) + [HALT]) and strict_len(full, tr) < len(tr)
    print(f"  strict self-test: the written addition program is rejected by S1, and its trace is cut by S2 at cycle {strict_len(full, tr)} of {len(tr)}", flush=True)
    if "listing" not in out[key]:
        out[key]["listing"] = {"add": [itext(i) for i in add_core], "held pairs on add's lines": [R.flag(full, k) for k in range(len(add_core))]}
        print("  add:\n      " + "\n      ".join(f"{k:2d}: {itext(i):14s}{'' if R.flag(full, k) == 'none' else '   <- held-out pair (' + R.flag(full, k) + ')'}" for k, i in enumerate(add_core)), flush=True)
    if SMALL:
        for cell, specs in G:
            for sp_ in specs:
                pr = build(*sp_)
                res = summarize(pr, run_set(cx, sp, rom, [(pr, c) for c in pr["cases"]], SEG, how="oracle"))
                assert res["exact %"] == res["answer %"] == res["final %"] == res["halted %"] == 100.0, (sp_[0], res)
        print("  harness self-test (the reference in place of the model, segments with memory): all groups 100%", flush=True)
        pr = build(*G[0][1][0])
        R.SMALL = False
        for how in ("rom", "norom", "bare"):
            sts = run_set(cx, sp, rom, [(pr, c) for c in pr["cases"][:2]], 2, how=how, T=40, maxseg=2)
            print(f"  model-driven segment path ({how}): cycles {[s['cyc'] for s in sts]} dead {[s['dead'] for s in sts]} first lines {sts[0]['lines'][:3] or sts[0].get('tail', [])[:3]}", flush=True)
        R.SMALL = True
        show("add2 (untuned table)", summarize(pr, sts + sts[:1] * (len(pr["cases"]) - 2)))
        return

    def cell_fn(specs):
        def f():
            res = {}
            for sp_ in specs:
                pr = build(*sp_)
                sts = run_set(cx, sp, rom, [(pr, c) for c in pr["cases"]], SEG)
                if sts is None:
                    return None
                res[sp_[0]] = summarize(pr, sts)
                if sp_[0] in ("add2", "add3"):
                    j = next((i for i, (c, s) in enumerate(zip(pr["cases"], sts)) if i % 5 == 0), 0)
                    res[sp_[0]]["excerpt"] = {"start": {k: v for k, v in pr["cases"][j]["state"].items() if k in REGS or k == "cf" or (k[0] in "ab" and int(k[1:]) < int(sp_[0][3:]))},
                                              "model wrote": sts[j]["lines"]}
            return res
        return f

    def ctl():
        pr = build(*G[1][1][0])
        res = {}
        for how in ("norom", "bare"):
            sts = run_set(cx, sp, rom, [(pr, c) for c in pr["cases"][:40]], 4, how=how, maxseg=1)
            pr2 = dict(pr, cases=pr["cases"][:40])
            res[f"add3, {how}, first 4 cycles"] = summarize(pr2, sts, limit=4)
        return res
    need = {"add2": 50, "add3": 60, "add4": 75, "add6": 100, "add8": 120, "add10": 100, "memory programs copy, rev (n 24)": 150, "memory programs incr, cmp (n 24)": 150, "stage-2 programs": 120}
    cells_ = [(c, need[c], cell_fn(s)) for c, s in G] + [("controls on add3", 30, ctl)]
    only = R.opt("cells")
    rem = 0
    for nm, nd, fn in cells_:
        if nm in out[key] or (only and not any(nm.startswith(x) for x in only.split(","))):
            continue
        if R.left() < nd:
            rem += 1
            continue
        t = time.time()
        res = fn()
        if res is None:
            rem += 1
            continue
        out[key][nm] = res
        R.savej(path, out)
        print(f"  [{nm}] {time.time() - t:.0f} s", flush=True)
        for gn, g in res.items():
            show(gn, g)
            if "excerpt" in g and gn == "add2" and g["exact %"] == 0:
                print("      excerpt (999-style case, the model's own lines): " + " | ".join(g["excerpt"]["model wrote"][:60]), flush=True)
    print(f"  REMAINING cells: {rem}", flush=True)


def quick(cx, sp, rom):
    n, res = (6 if SMALL else 96), {}
    for nm, mode in (("fresh", "train"), ("held", "mix")):
        cs = R.cyc_cases(cx, mode, n, 31, 0)
        s = R.score_cyc(R.generate(cx, sp, rom, cs), cs)
        res[nm] = {"total": (s["total"]["n"], s["total"]["all"], s["total"]["fetch"]), "old ops": None, "first wrong": s["first wrong"]}
        res[nm].update({o: (s["op " + o]["n"], s["op " + o]["all"]) for o in NEW_OPS if "op " + o in s})
        old = [(s["op " + o]["n"], s["op " + o]["all"]) for o in OLD_OPS if "op " + o in s]
        res[nm]["old ops"] = (sum(a for a, _ in old), round(sum(a * b for a, b in old) / max(1, sum(a for a, _ in old)), 1))
    print(f"  quick look at step {rom.step} (clean pages, one cycle; n, all right %[, fetch %]): {json.dumps(res)}", flush=True)
    return res


def main():
    print(f"exp165 tag {TAG} L {L} steps {R.STEPS} lr {R.LR} parts {R.NP} held pairs {len(R.HELD)} of {R.NP * (L - 1)} loopf {LOOPF} mid {MID} "
          f"nohold {NOHOLD} from {FROM}", flush=True)
    cx = R.Ctx()
    sp = R.Space(cx.reader, cx.tok, R.NTOK)
    path = f"{KEEP}/mem_{TAG}.pt"
    new = not os.path.exists(path)
    rom = R.Rom(cx.NL, "B", path)
    if new:
        grow(rom)
    if rom.step == 0:
        r = random.Random(5)
        pg = page(program(r, "train"), r, cx.tok, 3, 0)
        print("  sample page (last lines):\n    " + " | ".join((pg["prompt"] + "\n".join(pg["ref"])).split("\n")[-30:]), flush=True)
        t = lambda s: cx.tok(s)["input_ids"]  # noqa: E731
        print(f"  tokens: 'GET a3 = 7' {t('GET a3 = 7')} 'SET s3 = 7' {t('SET s3 = 7')} 'SET b9 = 0' {t('SET b9 = 0')} 'ROM 5 = ld r1 a r4' {t('ROM 5 = ld r1 a r4')} "
              f"'ROM 5 = st r1 s r4' {t('ROM 5 = st r1 s r4')} 'ROM 5 = adc r1 r2' {t('ROM 5 = adc r1 r2')} 'ROM 5 = clc' {t('ROM 5 = clc')} 'SET cf = 1' {t('SET cf = 1')} "
              f"'GET cf = 0' {t('GET cf = 0')} '9 + 9 + 1 = 19' {t('9 + 9 + 1 = 19')} 'ld r1 b r4' {t(' ld r1 b r4')}", flush=True)
        TUNING[0] = True
        rr = random.Random(11)
        for _ in range(60):
            p = program(rr, "train")
            if isinstance(p, Loop) and STAT["shown " + p.fam] < 2:
                STAT["shown " + p.fam] += 1
                pg = page(p, rr, cx.tok, 12, 0, pc=p.lo)
                print(f"  sample loop program ({p.sig}) at lines {p.lo}-{p.hi - 1}: " + " / ".join(itext(i) for i in p[p.lo:p.hi]) + f"; lines fetched: {pg['pcs']}", flush=True)
        STAT.clear()
        TUNING[0] = False
    if PROG and not SMALL:
        prog_main(cx, sp, rom)
    elif rom.step < R.STEPS and "ev" not in R.ARGS:
        TUNING[0] = True
        R.tune(cx, sp, rom, 5 if SMALL else 60)
        TUNING[0] = False
        rom.save({"steps": R.STEPS, "lr": R.LR, "seed": R.SEED, "pages": R.PAGES, "loopf": LOOPF, "mid": MID, "from": FROM or BASE})
        st = dict(STAT)
        q = quick(cx, sp, rom) if (SMALL or R.left() > 30) else None
        tp = f"{R.RES}/train_{TAG}.json"
        tj = R.loadj(tp)
        tj.update(hist=rom.hist, step=rom.step)
        tj.setdefault("quick", {})[f"s{rom.step}"] = q
        tot = collections.Counter(tj.get("generator counts", {}))
        tot.update(st)
        tj["generator counts"] = dict(tot)
        R.savej(tp, tj)
        sig = sorted(((v, k) for k, v in tot.items() if k.startswith("sig mem")), reverse=True)
        print("  generator counts so far: " + json.dumps({k: v for k, v in sorted(tot.items()) if not k.startswith("sig ")}), flush=True)
        print(f"  memory-loop bodies tuned so far: {len(sig)} kinds; most common: {[(k[9:], v) for v, k in sig[:6]]}; with ld and st and add: "
              f"{sum(v for v, k in sig if ' ld' in k and ' st' in k and ' add' in k)}; with two ld: {sum(v for v, k in sig if k.count(' ld') == 2)}", flush=True)
    if PROG and SMALL:
        prog_main(cx, sp, rom)
    if (not PROG or SMALL) and (rom.step >= R.STEPS or "ev" in R.ARGS or SMALL):
        R.evaluate(cx, sp, rom)
        ej = R.loadj(f"{R.RES}/{TAG}.json").get(f"s{rom.step}", {})
        for cn in ("cyc_fresh busy", "cyc_held busy"):
            if cn in ej:
                print(f"  [{cn}] by instruction (n, all right %): " + json.dumps({k[3:]: (v["n"], v["all"]) for k, v in ej[cn].items() if k.startswith("op ")}), flush=True)
    gpu = 0.0 if SMALL else torch.cuda.max_memory_allocated() / 2 ** 30
    print(f"peak GPU {gpu:.2f} GB, peak RAM {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20:.2f} GB, {time.time() - R.T0:.0f} s", flush=True)


if __name__ == "__main__":
    try:
        main()
        print("DONE", flush=True)
    except Exception:
        traceback.print_exc()
        print("FAILED", flush=True)
