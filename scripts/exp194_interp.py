"""exp194: the TUNED-INTERPRETER baseline (Mike, 2026-12-19). Weights frozen (SmolLM2-135M-Instruct).

THE QUESTION. Every text baseline so far used the BARE model (or our tuned tokens with the program listing as text, never tuned that
way). A reviewer will ask: tune a GENERAL prefix (the same number of free tokens, the same tuning budget, the same random-program
pages) to execute programs WRITTEN AS TEXT on the page; does a never-tuned program written as text then run as well as the
assembled program? Equal budget is the point; both results are reported whichever wins.

ARM cpu (the stored-program computer of exp163 / exp165). N free prefix tokens (N = 40 = the assembled table's 8 CPU tokens + 32 ROM
slots, or N = 8 = the CPU tokens alone), all tuned, nothing assembled. Tuning pages are exp165's pages (same generator, loop-shaped
templates 30%, strict hold-out checks S1 / S2 asserted on every page, the same steps, 24 pages a step, rate 0.01, constant schedule
with warm-up and final fall, busy matter) EXCEPT that the program listing is written on the page as text lines `ROM k = <instruction>`
(32 lines, the same 32 the ROM tokens would hold; placed after the first block of busy matter, before the cells: the layout of the
"bare listing" control). The page cap is raised by `listcap` (400) tokens so that the work tokens per page stay as in exp165.
Held-out (part, line) pairs are excluded for the first 2,800 steps and allowed for the last 700 (the assembled chain: rom_b1 1,600 +
mem_m1 1,200 with held pairs, mem_m2 700 without). Budget matched: 3,500 steps x 24 pages. DIFFERENCE (favours text): the chain's
first 1,600 steps used exp163's smaller generator (no memory instructions, no loop templates); here all 3,500 steps use exp165's.
Tests: one cycle on fresh random programs (busy, clean), formerly-held mix, 16-cycle traces; controls: listing removed (tuned prefix
alone), untuned start prefix with the listing; written programs never tuned, as text, through exp165's harness with the 8-cycle page
rebuild: add at 2 / 3 / 4 / 6 / 8 / 10 digits, copy / rev / incr / cmp, mul, clock.

ARM ctl (the compiled controller of exp181). 33 free driver tokens (8 drivers + 25 rule slots), tuned on exp181's random tables
(same generator, ok_tune exclusion of every PD-shaped and held table asserted per step, swap pages, sticky readings, busy matter,
1,000 steps x 24 pages, cosine rate 0.01) with the table written on the page as 25 text lines `rule <angle> <spin> = <action>`
(shuffled per page, at the top of the page; exactly the line the model writes). Tests: per step on every cell of never-tuned tables
(seven compiled controllers, 30 other PD tables, 30 held random tables, point-mass tables), rules sorted instead of shuffled, swap
(page shows table P's steps, text is table Q), text removed; closed loop 500 steps on the seven pole controllers (8 starts) and the
three point-mass controllers (8 starts), against the exact Python reference.

Usage: python -u scripts/exp194_interp.py arm=cpu|ctl tag=<t> [n=40] [steps=..] [from=<tag>] [budget=420] [cpu] [smoke]
  The same command again continues; once tuning is complete it scores (resumable by cells; ctl then runs the closed loop).
  Prints `NOTHING LEFT` when every cell is done. Results results/exp194/; kept prefixes ~/models/wsp-keep/skill/interp_<tag>.pt.

PREDICTIONS (written before any GPU run, 2026-12-19):
  I1 cpu, N = 40, at 3,500 steps: the fetch from a text listing is a content copy (find `ROM k =`, copy the rest), which this
     model does natively, so the interpreter learns. One cycle on fresh random programs 85-98% all right (confidence 60%); the
     loss plateau before the fetch is learned is shorter than the assembled table's.
  I2 Written addition, as text, never tuned, N = 40: answer right 50-90% at 2-4 digits and lower at 8-10 digits (30-80%); below
     the assembled machine (94-100), with the misses in reading cells / the three-value sum and some mis-copied listing lines.
     I would not be surprised by a win for text at short lengths. mul / clock 70%+.
  I3 N = 8: below N = 40 on every cell at equal steps (one cycle 70-95%; addition lower still).
  I4 Controls: listing removed under 5% per cycle; untuned start prefix with listing under 5%.
  I5 ctl, 33 tokens, 1,000 steps: per step 95-100% on never-tuned tables (content lookup of a two-word key in 25 lines is easy);
     closed loop: at least 40 of 56 pole runs identical to the reference; the sign-flipped one falls with its reference. I.e. for
     the controller a tuned text interpreter is probably about as good as the assembled tokens; the computer is where they part.
"""
import collections
import json
import os
import random
import resource
import sys
import time
import traceback

os.environ["HF_HUB_OFFLINE"] = "1"
ARGS = sys.argv[1:]
opt = lambda key, d=None: next((x[len(key) + 1:] for x in ARGS if x.startswith(key + "=")), d)  # noqa: E731
ARM = opt("arm", "cpu")
SMALL = "cpu" in ARGS or "smoke" in ARGS
FROM = opt("from")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
RES = "results/exp194" + ("/smoke" if SMALL else "")
KEEPD = os.path.expanduser("~/scratch/wsp/interp" if SMALL else "~/models/wsp-keep/skill")
CKD = os.path.expanduser("~/scratch/wsp/interp")
T00 = time.time()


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


def pct(a, b):
    return round(100 * a / b, 1) if b else None


class Free:
    """N free prefix tokens, keys and values in every layer: C [2, NL, N, 192] in start units. Nothing is assembled: the same
    tokens for every program / table. rows(x, rom=False) or rows(x, rules=False): the untuned start prefix."""

    def __init__(self, NL, n, path, NP=1, L=1, dev="cpu"):
        import torch
        self.torch, self.path, self.n, self.NL, self.dev = torch, path, n, NL, dev
        self.P = {"C": torch.zeros(2, NL, n, 192, device=dev)}
        self.step, self.hist, self.seen, self.gpu_s = 0, [], torch.zeros(NP, L, dtype=torch.long), 0.0
        if os.path.exists(path):
            sv = torch.load(path)
            assert sv["n"] == n and (sv["arm"] == ARM or ARM == "len"), "the kept prefix is of another kind"
            self.P = {k: v.float().to(dev) for k, v in sv["P"].items()}
            self.step, self.hist, self.gpu_s = sv["step"], sv["hist"], sv.get("gpu_s", 0.0)
        elif FROM:
            sv = torch.load(f"{KEEPD}/interp_{FROM}.pt")
            assert sv["n"] == n and sv["arm"] == ARM
            self.P = {k: v.float().to(dev) for k, v in sv["P"].items()}
            print(f"  continued from interp_{FROM}.pt (step {sv['step']}); this tag counts its own steps from 0", flush=True)

    def rows(self, items, rom=True, rules=True):
        C = self.P["C"] if (rom and rules) else self.torch.zeros_like(self.P["C"])
        return C[None].expand(len(items), *C.shape)

    def save(self, meta=None):
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        self.torch.save({"P": {k: v.detach().cpu() for k, v in self.P.items()}, "n": self.n, "arm": ARM, "step": self.step, "hist": self.hist,
                         "gpu_s": self.gpu_s, "meta": meta or {}}, self.path)


# =============================================================================================== arm cpu
def cpu_main():
    # exp165 reads sys.argv at import (tag, steps, sched, budget, cpu); it appends arm=B and its defaults where missing.
    sys.argv[:] = [x for x in sys.argv if not x.startswith("arm=")]     # exp163 has its own arm= (B, set by exp165)
    if not any(x.startswith("steps=") for x in sys.argv) and not SMALL:
        sys.argv.append("steps=3500")
    import exp165_mem as M
    R = M.R
    import torch
    TAG, N = R.TAG, int(opt("n", 40))
    HOLDUNTIL = 0 if FROM else int(opt("holduntil", 2800))
    R.CKD, R.RES = CKD, RES
    R.CAP += int(opt("listcap", 400))
    R.NTOK = N
    LISTING = [True]
    page0, prog0 = M.page, M.program

    def page(*a, **k):
        k["bare"] = LISTING[0] or k.get("bare", False)          # the listing as text lines on every page
        return page0(*a, **k)
    M.page = R.page = page
    CUR = [None]

    def program(r, mode):
        nh = CUR[0] is not None and CUR[0].step >= HOLDUNTIL
        M.NOHOLD, M.FILL = nh, ("any" if nh else "train")
        return prog0(r, mode)
    M.program = R.program = program

    print(f"exp194 arm cpu tag {TAG} free tokens {N} steps {R.STEPS} page cap {R.CAP} held pairs excluded until step {HOLDUNTIL} from {FROM}", flush=True)
    cx = R.Ctx()
    sp = R.Space(cx.reader, cx.tok, N)
    rom = Free(cx.NL, N, f"{KEEPD}/interp_{TAG}.pt", R.NP, R.L, R.sk.DEVICE)
    CUR[0] = rom
    if rom.step == 0:
        r = random.Random(5)
        pg = page(prog0(r, "train"), r, cx.tok, 3, 0)
        lst = R.listing(pg["prog"])
        print(f"  listing as text: {len(cx.tok(chr(10).join(lst) + chr(10))['input_ids'])} tokens for {len(lst)} lines; sample page (last lines):\n    "
              + " | ".join((pg["prompt"] + "\n".join(pg["ref"])).split("\n")[-50:]), flush=True)
    left = R.left
    nothing = False
    if rom.step < R.STEPS and "ev" not in ARGS:
        M.TUNING[0] = True
        t = time.time()
        R.tune(cx, sp, rom, 5 if SMALL else 60)
        rom.gpu_s += time.time() - t
        M.TUNING[0] = False
        rom.save({"steps": R.STEPS, "lr": R.LR, "seed": R.SEED, "pages": R.PAGES, "cap": R.CAP, "holduntil": HOLDUNTIL, "from": FROM})
        st = dict(M.STAT)
        q = M.quick(cx, sp, rom) if (SMALL or left() > 40) else None
        tp = f"{RES}/train_{TAG}.json"
        tj = loadj(tp)
        tj.update(hist=rom.hist, step=rom.step, tuning_gpu_seconds=round(rom.gpu_s))
        tj.setdefault("quick", {})[f"s{rom.step}"] = q
        tot = collections.Counter(tj.get("generator counts", {}))
        tot.update(st)
        tj["generator counts"] = dict(tot)
        savej(tp, tj)
        print(f"  tuning GPU seconds so far {rom.gpu_s:.0f}; generator counts so far: " + json.dumps({k: v for k, v in sorted(tot.items()) if not k.startswith("sig ")}), flush=True)
    if rom.step >= R.STEPS or "ev" in ARGS or SMALL:
        rem = cpu_eval(cx, sp, rom, R, M, LISTING, left)
        if rem == 0 and (SMALL or left() > 60):
            M.prog_main(cx, sp, rom)
            if not SMALL:
                done = loadj(f"{RES}/prog_{TAG}.json").get(f"s{rom.step}", {})
                only = opt("cells")
                need = [c for c, _ in M.groups()] + ["controls on add3"]
                need = [c for c in need if not only or any(c.startswith(x) for x in only.split(","))]
                nothing = all(c in done for c in need)
    gpu = 0.0 if SMALL else torch.cuda.max_memory_allocated() / 2 ** 30
    print(f"peak GPU {gpu:.2f} GB, peak RAM {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20:.2f} GB, {time.time() - T00:.0f} s", flush=True)
    if nothing:
        print("NOTHING LEFT", flush=True)


def cpu_eval(cx, sp, rom, R, M, LISTING, left):
    path = f"{RES}/{R.TAG}.json"
    out = loadj(path)
    key = f"s{rom.step}"
    out.setdefault(key, {})
    n1, n2, n3 = (6, 3, 4) if SMALL else (300, 60, 120)
    Tb = 60 if SMALL else 300

    def cyc(mode, n, seed, how="rom", listing=True, **kw):
        def f():
            LISTING[0] = listing
            try:
                cs = R.cyc_cases(cx, mode, n, seed, **kw)
                return R.score_cyc(R.generate(cx, sp, rom, cs, how), cs)
            finally:
                LISTING[0] = True
        return f

    def tr(mode, seed, T):
        def f():
            cs = R.trace_cases(cx, mode, n2, seed, T)
            return R.score_trace(R.generate(cx, sp, rom, cs), cs)
        return f

    cells = [("cyc_fresh busy", 40, cyc("train", n1, 41, T=Tb)), ("cyc_held busy", 55, cyc("mix", n1 + n1 // 2, 42, T=Tb)),
             ("cyc_fresh clean", 30, cyc("train", n1, 48)), ("trace_fresh busy", 110, tr("train", 43, Tb // 2)),
             ("ctl listing removed (tuned prefix alone)", 20, cyc("train", n3, 45, listing=False, T=Tb)),
             ("ctl untuned start prefix with the listing", 20, cyc("train", n3, 49, how="norom", T=Tb))]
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
        print(f"  [{nm}] " + json.dumps({k: v[k] for k in v if k not in ("examples",) and not k.startswith("op ")}), flush=True)
        if "examples" in v:
            print(f"      examples: {json.dumps(v['examples'][:3])}", flush=True)
        if nm.startswith("cyc_"):
            print("      by instruction (n, all right %): " + json.dumps({k[3:]: (q["n"], q["all"]) for k, q in v.items() if k.startswith("op ")}), flush=True)
    print(f"  REMAINING one-cycle cells: {rem}", flush=True)
    return rem


# =============================================================================================== arm ctl
def ctl_main():
    import exp181_control as C
    import exp163_rom as R
    import torch
    C.R, C.sk = R, R.sk
    C.RES, C.CKD = RES, CKD
    TAG, N = C.TAG, C.NTOK
    print(f"exp194 arm ctl tag {TAG} free tokens {N} steps {C.STEPS} from {FROM}", flush=True)
    C.selftest()
    cx = R.Ctx()
    C.TOK[0] = cx.tok
    C.pick_words(cx.tok)
    R.START_TEXT = C.START_TEXT
    sp = R.Space(cx.reader, cx.tok, N)
    tab = Free(cx.NL, N, f"{KEEPD}/interp_{TAG}.pt", dev=R.sk.DEVICE)

    def rule_text(tb, r):
        return [C.ruleline(*ru) for ru in C.rules_of(tb, r)]
    tp0 = C.tune_page

    def tune_page(cx_, r):
        ids, lab, rl, tb = tp0(cx_, r)
        pre = [x for ln in rule_text(tb, r) for x in C.line_ids(ln)]     # the table as 25 text lines, shuffled, at the top of the page
        return pre + ids, [False] * len(pre) + lab, rl, tb
    C.tune_page = tune_page
    txp0 = C.text_pre

    def text_pre(tb, design, r):
        if design in ("T", "S"):
            return rule_text(tb, r if design == "T" else None)
        return txp0(tb, design, r)
    C.text_pre = text_pre
    if tab.step == 0:
        ids, lab, _, tb = tune_page(cx, random.Random(5))
        print(f"  sample tuning page ({len(ids)} tokens):\n    " + "\n    ".join(cx.tok.decode(ids).split("\n")), flush=True)

    def tcases(tables, seed, T=0, reps=1, order="T", text=True):
        out = []
        for i, (nm, tb) in enumerate(tables):
            for rep in range(reps):
                for c in C.CELLS:
                    r = random.Random(f"tc/{seed}/{i}/{rep}/{c}")
                    pre = (rule_text(tb, r if order == "T" else None) if text else []) + (C.matter(cx, r, T) if T else [])
                    out.append({"tb": tb, "rl": None, "pre": pre, "cell": c, "name": nm})
        return out[:8] if SMALL else out

    def show(nm, v):
        print(f"  [{nm}] total {json.dumps(v['total'])} ({v.get('seconds')} s)\n      " + "; ".join(f"{g}: {json.dumps(v[g])}" for g in v if g.startswith(("cell ", "table ", "swap ")))
              + f"\n      written {json.dumps(v['actions written'])} eg {json.dumps(v['examples'][:3])}", flush=True)

    named = [(k, C.CTAB[k]) for k in C.POLE]
    nothing = False
    if "cl" not in ARGS and tab.step < C.STEPS and "ev" not in ARGS:
        t = time.time()
        C.tune(cx, sp, tab, 5 if SMALL else 50)
        tab.gpu_s += time.time() - t
        tab.save({"steps": C.STEPS, "lr": C.LR, "seed": C.SEED, "pages": C.PAGES, "from": FROM})
        if SMALL or C.left() > 25:
            cs = tcases(named, 31) + tcases([(None, tb) for tb in C.HELDR[:6]], 32)
            s = C.score_steps(cs, C.run_steps(cx, sp, tab, cs))
            show(f"quick look at step {tab.step} (seven controllers + 6 held random tables, every cell, rules as text, clean page)", s)
            tj = loadj(f"{RES}/train_{TAG}.json")
            tj.update(hist=tab.hist, step=tab.step, tuning_gpu_seconds=round(tab.gpu_s))
            tj.setdefault("quick", {})[f"s{tab.step}"] = {k: v for k, v in s.items() if k != "examples"}
            savej(f"{RES}/train_{TAG}.json", tj)
        print(f"  tuning GPU seconds so far {tab.gpu_s:.0f}", flush=True)
    rem = None
    if "cl" not in ARGS and (tab.step >= C.STEPS or "ev" in ARGS or SMALL):
        path = f"{RES}/steps_{TAG}.json"
        out = loadj(path)
        key = f"s{tab.step}"
        out.setdefault(key, {})
        pds = [(None, tb) for tb in C.pd_sample(30, 1)]
        rnd = [(None, tb) for tb in C.HELDR]

        def cell(fn_cases, how="rules"):
            def f():
                cs = fn_cases()
                return C.score_steps(cs, C.run_steps(cx, sp, tab, cs, how))
            return f

        def swap(tables):
            cs = C.swap_cases(cx, tables, 6 if SMALL else 200, 47, 150)
            for j, c in enumerate(cs):
                c["pre"] = rule_text(c["tb"], random.Random(f"swaptext/{j}")) + c["pre"]
            return C.score_steps(cs, C.run_steps(cx, sp, tab, cs))

        cells = [("seven controllers as text (shuffled), every cell, text before the step", cell(lambda: tcases(named, 11, T=150, reps=2))),
                 ("seven controllers as text (shuffled), clean page", cell(lambda: tcases(named, 12))),
                 ("seven controllers as text SORTED, text before the step", cell(lambda: tcases(named, 13, T=150, order="S"))),
                 ("30 other PD tables (never tuned) as text, every cell", cell(lambda: tcases(pds, 14, T=150))),
                 ("30 held random tables (never tuned) as text, every cell", cell(lambda: tcases(rnd, 15, T=150))),
                 ("E2 three point-mass controllers as text, every cell, text before the step", cell(lambda: tcases([(k, C.CTAB[k]) for k in C.MASS], 16, T=150, reps=2))),
                 ("ctl rule text removed (tuned prefix alone), seven controllers", cell(lambda: tcases(named, 17, T=150, text=False))),
                 ("ctl swap: page shows P's finished steps, rule text is Q's (PD tables)", lambda: swap([tb for _, tb in named + pds])),
                 ("ctl untuned start prefix with the rule text, seven controllers", cell(lambda: tcases(named, 18, T=150), "norules")),
                 ("ctl bare model with the same rule text, seven controllers", cell(lambda: tcases(named, 19, T=150), "bare"))]
        rem = 0
        for nm, fn in cells:
            if nm in out[key]:
                continue
            if C.left() < (4 if SMALL else 45):
                rem += 1
                continue
            t = time.time()
            v = out[key][nm] = fn()
            v["seconds"] = round(time.time() - t)
            savej(path, out)
            show(nm, v)
        print(f"  REMAINING cells: {rem}", flush=True)
    if ("cl" in ARGS or rem == 0) and (SMALL or C.left() > 60):
        C.CLGROUPS = [("rules", "std", "T", C.POLE, 8), ("rules", "std", "T", C.MASS, 8)]
        C.closed(cx, sp, tab)
        S = loadj(f"{RES}/cl_{TAG}_state.json")
        nothing = bool(S.get("runs")) and all(q["done"] for q in S["runs"])
    gpu = torch.cuda.max_memory_allocated() / 2 ** 30 if torch.cuda.is_available() else 0.0
    print(f"peak GPU {gpu:.2f} GB, peak RAM {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20:.2f} GB, {time.time() - T00:.0f} s", flush=True)
    if nothing and not SMALL:
        print("NOTHING LEFT", flush=True)


# =============================================================================================== arm len (Mike, 2026-12-19, added after ip10)
# LENGTH: a 128-line program, text listing (about 1,400 tokens) against assembled ROM tokens (128 + 8). No tuning in this arm:
# the 32-line text interpreter (kept prefix `src=`, default interp_c40) is run as is on 128-line listings, beside the grown
# 128-line assembled table rom_g128 (exp163; b1 1,600 + growth 1,800 steps). Same cases for both. One cycle on fresh random
# programs (exp163's machine, busy pages) split by the fetched line's position in the listing; written programs (exp163 stage 2)
# placed at line 0 and FAR into the listing (line `off`, reached by a `goto` on line 0), segments of 8.
# PREDICTION (written before the run): the text interpreter, tuned on pages of at most 1,400 tokens with 32-line listings, falls
# on 128-line listings (pages about 2,000-2,400 tokens), worst on lines far into the listing: one cycle 30-70% overall, under 40%
# on lines 96-127; the assembled table stays at 99%+ at every position. Written programs at line 96: text under 30%, assembled
# as at line 0 (its stage-2 scores: 20-100 by program).
def len_main():
    sys.argv[:] = [x for x in sys.argv if not x.startswith(("arm=", "n=", "src=", "off="))] + ["arm=B", "L=128", "tag=g128", "init=~/models/wsp-keep/skill/rom_b1.pt",
                                                                                        "L0=32", "pad=rand", "S=8", "steps=1800"]
    import exp163_rom as R
    import torch
    SRC, OFF = opt("src", "c40"), int(opt("off", 96))
    assert R.L == 128 and R.ARM == "B" and R.L0 == 32
    page0, ppage0, asm0 = R.page, R.ppage, R.assemble
    LIST = [False]

    def page(*a, **k):
        k["bare"] = LIST[0] or k.get("bare", False)
        return page0(*a, **k)

    def ppage(*a, **k):
        k["bare"] = LIST[0] or k.get("bare", False)
        return ppage0(*a, **k)
    R.page, R.ppage = page, ppage
    print(f"exp194 arm len: 128-line programs; text interpreter interp_{SRC}.pt (40 tokens) against assembled rom_g128 (136 tokens); far offset {OFF}", flush=True)
    cx = R.Ctx()
    out = loadj(f"{RES}/len_{SRC}.json")
    models = {}
    for nm in ("text", "assembled"):
        if nm == "text":
            sp = R.Space(cx.reader, cx.tok, 40)
            m = Free(cx.NL, 40, os.path.expanduser(f"~/models/wsp-keep/skill/interp_{SRC}.pt"), dev=R.sk.DEVICE)
            assert m.step > 0, "no kept text interpreter"
        else:
            sp = R.Space(cx.reader, cx.tok, R.NC + R.L)
            m = R.Rom(cx.NL, "B", os.path.expanduser("~/models/wsp-keep/skill/rom_g128.pt"))
            assert m.step == 1800
        models[nm] = (sp, m, 40 if nm == "text" else R.NC + R.L)

    def use(nm):
        LIST[0] = nm == "text"
        R.NTOK = models[nm][2]
        return models[nm][0], models[nm][1]

    def bypos(outs, cases):
        g = {}
        for o, c in zip(outs, cases):
            ref = [ln for ln, _ in c["cyc"][0]]
            ok = (o + [""] * len(ref))[:len(ref)] == ref
            fe = (o + ["", ""])[1] == ref[1]
            b = f"lines {32 * (c['pcs'][0] // 32)}-{32 * (c['pcs'][0] // 32) + 31}"
            q = g.setdefault(b, [0, 0, 0])
            q[0] += 1
            q[1] += ok
            q[2] += fe
        return {b: {"n": q[0], "all": pct(q[1], q[0]), "fetch": pct(q[2], q[0])} for b, q in sorted(g.items(), key=lambda x: int(x[0].split()[1].split("-")[0]))}

    def far(text):
        core = asm0(text)
        r = random.Random("far/" + text[:40])
        sh = [(i[0], i[1], i[2], i[3], (i[4] + OFF) if i[4] is not None else None) for i in core]
        return [("goto", None, None, None, OFF)] + [R.rand_ins(r, k, "train") for k in range(1, OFF)] + sh
    names = ("countup", "mul", "sumn", "max", "search", "swap")
    keepw = [w for w in R.WRITTEN if w[0] in names]
    n1 = 3 if SMALL else 300
    for nm in ("text", "assembled"):
        o = out.setdefault(nm, {})
        sp, m = use(nm)
        if "cyc_fresh busy" not in o and R.left() > 120:
            t = time.time()
            cs = R.cyc_cases(cx, "train", n1, 41, T=300)
            ln = [len(cx.tok(c["prompt"])["input_ids"]) for c in cs]
            outs = R.generate(cx, sp, m, cs)
            s = R.score_cyc(outs, cs)
            o["cyc_fresh busy"] = {"total": s["total"], "by position of the fetched line": bypos(outs, cs), "first wrong": s["first wrong"],
                                   "examples": s["examples"], "page tokens min/mean/max": [min(ln), round(sum(ln) / len(ln)), max(ln)], "seconds": round(time.time() - t)}
            savej(f"{RES}/len_{SRC}.json", out)
            print(f"  [{nm}] one cycle, fresh 128-line programs, busy: {json.dumps({k: v for k, v in o['cyc_fresh busy'].items() if k != 'examples'})}\n      eg {json.dumps(s['examples'][:3])}", flush=True)
        for where in ("at line 0", f"at line {OFF}"):
            key = f"written programs {where}, segments of 8"
            if key in o:
                continue
            if R.left() < 150:
                print("  (time) left for the next job", flush=True)
                continue
            t = time.time()
            R.assemble = asm0 if where == "at line 0" else far
            R.WRITTEN[:] = keepw
            W = R.build_written()
            items = [(w, c) for w in W for c in w["cases"]]
            items = items[:2] if SMALL else items
            res = R.run_set(cx, sp, m, items, S=8)
            R.assemble = asm0
            if res is None:
                continue
            o[key] = {pn: {k: g[k] for k in ("n", "exact %", "outs %", "final %", "halted %", "first wrong", "examples")} for pn, g in res.items()}
            o[key]["seconds"] = round(time.time() - t)
            savej(f"{RES}/len_{SRC}.json", out)
            print(f"  [{nm}] {key} ({o[key]['seconds']} s):", flush=True)
            for pn, g in res.items():
                print(f"    {pn:8s} n {g['n']} exact {g['exact %']} outs {g['outs %']} final {g['final %']} halted {g['halted %']} wrong {json.dumps(g['first wrong'])} eg {json.dumps(g['examples'][:1])}", flush=True)
    gpu = torch.cuda.max_memory_allocated() / 2 ** 30 if torch.cuda.is_available() else 0.0
    print(f"peak GPU {gpu:.2f} GB, peak RAM {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20:.2f} GB, {time.time() - T00:.0f} s", flush=True)
    if all(k in out.get(nm, {}) for nm in ("text", "assembled") for k in ("cyc_fresh busy", "written programs at line 0, segments of 8", f"written programs at line {OFF}, segments of 8")):
        print("NOTHING LEFT", flush=True)


if __name__ == "__main__":
    try:
        cpu_main() if ARM == "cpu" else len_main() if ARM == "len" else ctl_main()
        print("DONE", flush=True)
    except Exception:
        traceback.print_exc()
        print("FAILED", flush=True)
    os._exit(0)
