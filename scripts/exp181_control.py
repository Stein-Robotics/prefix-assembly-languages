"""exp181: a COMPILED FEEDBACK CONTROLLER run by the frozen model in closed loop on a simulated cart-pole (SmolLM2-135M-Instruct).

Behaviour scripts (exp170) used as a controller. A controller is a 5 x 5 rule table: (angle bin, spin bin) -> one of 5 force levels.
In front of the page sit NC = 8 free driver tokens and one token per rule (25). Rule token = shared start + base + CONDITION parts
(angle bin, spin bin; keys only) + ACTION part (force level; values only). Parts, base and drivers are tuned once on RANDOM tables;
a controller's tokens are assembled by lookup and sum from the table the COMPILER emits for its gains, never tuned.

One control step on the page (the harness writes the two readings, the model writes the two lines after them):
    angle left
    spin rise
    rule left rise = nudge
    act nudge
The harness applies the force of the `act` line and steps the physics (plain Python, dt 0.02 s).

Usage: python -u scripts/exp181_control.py [tag=c5] [steps=1000] [ev] [cl] [smoke] [plant]
  (no flag)  continue tuning (kept table ~/models/wsp-keep/skill/ctl_<tag>.pt, optimiser ~/scratch/wsp/ctl/); when tuning is complete, score per-step cells
  cl         closed-loop runs, resumable in chunks (state in results/exp181/cl_<tag>_state.json)
  plant      no model: survey of the reference controllers in the simulation (CPU only; use with NOLOCK=1)
  smoke      tiny CPU run of every path (170 s guard); a fresh table every time
"""
import json
import math
import os
import random
import resource
import sys
import threading
import time
import traceback
from functools import lru_cache

os.environ["HF_HUB_OFFLINE"] = "1"
ARGS = sys.argv[1:]
SMOKE = "smoke" in ARGS
PLANT = "plant" in ARGS
if (SMOKE or PLANT) and "cpu" not in sys.argv:
    sys.argv.append("cpu")                      # exp163_rom reads this: CPU, GPU hidden
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
T0 = time.time()
opt = lambda key, d=None: next((x[len(key) + 1:] for x in ARGS if x.startswith(key + "=")), d)  # noqa: E731
TAG = f"smoke{int(T0)}" if SMOKE else opt("tag", "c5")
STEPS = int(opt("steps", 3 if SMOKE else 1000))
BUDGET = float(opt("budget", 140 if SMOKE else 390))
LR, WARM, SEED = float(opt("lr", 0.01)), 100, int(opt("seed", 1))
PAGES = 3 if SMOKE else 24
NC, NB, NA = 8, 5, 5
RN = NB * NB
NTOK = NC + RN
CAP = 300 if SMOKE else 800
TRCAP = 900 if SMOKE else int(opt("trcap", 7000))
SWAPF = float(opt("swapf", 0.2))
HORIZON = int(opt("h", 6 if SMOKE else 500))
HIST = 3                                         # finished steps kept on the page in closed loop
KEEP = os.path.expanduser("~/scratch/wsp/ctl" if SMOKE else "~/models/wsp-keep/skill")
CKD = os.path.expanduser("~/scratch/wsp/ctl")
RES = "results/exp181" + ("/smoke" if SMOKE else "")
START_TEXT = ("This page is the log of a small controller that balances a pole on a cart. The controller is a table of rules; each rule says which push to give "
              "for one reading of the angle and the spin of the pole. At every step the controller reads the angle and the spin, looks up the rule for that "
              "reading, and writes the action.")


def _abort():
    print("FAILED time guard", flush=True)
    os._exit(1)


_g = threading.Timer(170 if SMOKE else BUDGET + 75, _abort)
_g.daemon = True
_g.start()
left = lambda: BUDGET - (time.time() - T0)  # noqa: E731
pct = lambda a, b: round(100.0 * a / b, 1) if b else None  # noqa: E731

# ---------------------------------------------------------------- the plant, the bins, the compiler (no network anywhere here)
DT, FALL = 0.02, 0.21                            # time step (s); the pole has fallen beyond 0.21 rad (12 degrees)
AEDGE, ACEN = [-0.07, -0.015, 0.015, 0.07], [-0.12, -0.04, 0.0, 0.04, 0.12]      # pole angle (rad), + = leaning right
SEDGE, SCEN = [-0.6, -0.12, 0.12, 0.6], [-1.0, -0.35, 0.0, 0.35, 1.0]            # angular velocity (rad/s)
FORCE = [-10.0, -3.0, 0.0, 3.0, 10.0]            # force on the cart (N), + = to the right
CELLS = [(a, s) for a in range(NB) for s in range(NB)]
binof = lambda v, edges: sum(v > e for e in edges)  # noqa: E731


def plant_step(st, F):
    """Cart-pole, standard equations (cart 1 kg, pole 0.1 kg, half-length 0.5 m), Euler step."""
    x, v, th, om = st
    ct, sn = math.cos(th), math.sin(th)
    tmp = (F + 0.05 * om * om * sn) / 1.1
    tha = (9.8 * sn - ct * tmp) / (0.5 * (4.0 / 3.0 - 0.1 * ct * ct / 1.1))
    xa = tmp - 0.05 * tha * ct / 1.1
    return [x + DT * v, v + DT * xa, th + DT * om, om + DT * tha]


def compile_pd(kp, kd, dz=1.5, hard=6.5, sign=1, sign_d=None):
    """THE COMPILER: controller parameters -> rule table. u = sign*kp*angle + sign_d*kd*spin at the bin centres, quantised: |u| < dz -> no force,
    |u| < hard -> soft push (3 N), else hard push (10 N), towards the sign of u. sign=+1 pushes the cart under the lean (stabilising)."""
    tb = {}
    for a, s in CELLS:
        u = sign * kp * ACEN[a] + (sign if sign_d is None else sign_d) * kd * SCEN[s]
        m = 0 if abs(u) < dz else 1 if abs(u) < hard else 2
        tb[(a, s)] = 2 + (m if u > 0 else -m)
    return tb


CTL = {"soft": dict(kp=40, kd=4), "stiff": dict(kp=150, kd=12), "overdamped": dict(kp=60, kd=25), "underdamped": dict(kp=80, kd=2),
       "deadzone": dict(kp=60, kd=8, dz=4.0), "wrong": dict(kp=150, kd=12, sign=-1), "ponly": dict(kp=60, kd=0)}
POLE = list(CTL)
# E2, a SECOND PLANT with the same tokens: a 1 kg point mass on a line driven to position 0. Readings: `angle` = 0.1 x position error (m),
# `spin` = 0.5 x velocity (m/s), so the same bin edges mean +-0.15, +-0.7 m and +-0.24, +-1.2 m/s. Real gains: Kp = kp/10 N/m, Kd = kd/2 N s/m.
# Here the stabilising sign is -1 (push against the error); the sign that balances the pole makes the mass run away.
CTL.update({"mass_damped": dict(kp=40, kd=8, sign=-1, plant="mass"), "mass_bouncy": dict(kp=150, kd=2, sign=-1, plant="mass"),
            "mass_wrong": dict(kp=40, kd=8, sign=1, plant="mass")})
MASS = [k for k in CTL if k not in POLE]
CTAB = {k: compile_pd(**{p: q for p, q in v.items() if p != "plant"}) for k, v in CTL.items()}
flat = lambda tb: tuple(tb[c] for c in CELLS)  # noqa: E731
plant_of = lambda nm: CTL[nm].get("plant", "pole")  # noqa: E731


def mass_step(st, F):
    return [st[0] + DT * st[1], st[1] + DT * F]


# obs: the two values that are binned; rec: the two values recorded per step; thr: "settled" threshold on the first recorded value
PLANTS = {"pole": dict(step=plant_step, obs=lambda st: (st[2], st[3]), fail=lambda st: abs(st[2]) > FALL, rec=lambda st: (st[2], st[0]), thr=0.03),
          "mass": dict(step=mass_step, obs=lambda st: (0.1 * st[0], 0.5 * st[1]), fail=lambda st: abs(st[0]) > 5.0, rec=lambda st: (st[0], st[1]), thr=0.15)}


def start_state(i, plant="pole"):
    if plant == "mass":
        r = random.Random(f"mstart/{i}")
        return [r.uniform(-1.5, 1.5), r.uniform(-0.5, 0.5)]
    r = random.Random(f"start/{i}")
    return [0.0, 0.0, r.uniform(-0.06, 0.06), r.uniform(-0.3, 0.3)]


def simulate(st, policy, H=None, err=0.0, r=None, plant="pole"):
    """policy(binned values) -> (force, action index or None). -> rows [angle (or position), action, cart position (or velocity)] per step,
    until the pole falls (the mass leaves +-5 m) or H steps."""
    st, rows, P = list(st), [], PLANTS[plant]
    for _ in range(H or HORIZON):
        F, x = policy(P["obs"](st))
        if err and r.random() < err:
            x = r.choice([y for y in range(NA) if y != x])
            F = FORCE[x]
        rc = P["rec"](st)
        rows.append([round(rc[0], 5), x if x is not None else round(F, 3), round(rc[1], 4)])
        st = P["step"](st, F)
        if P["fail"](st):
            break
    return rows


def table_policy(tb):
    def f(ob):
        x = tb[(binof(ob[0], AEDGE), binof(ob[1], SEDGE))]
        return FORCE[x], x
    return f


def pd_policy(kp, kd, sign=1, **_):
    return lambda ob: (max(-10.0, min(10.0, sign * (kp * ob[0] + kd * ob[1]))), None)


def stats(rows, H=None, thr=0.03):
    H = H or HORIZON
    th = [abs(q[0]) for q in rows]
    ok = len(rows) >= H
    late = [i for i, v in enumerate(th) if v > thr]
    return {"balance steps": len(rows), "held to the end": ok, "mean abs angle": round(sum(th) / len(th), 4),
            "settle s": round((late[-1] + 1) * DT, 2) if (ok and late) else 0.0 if ok else None,
            "late amplitude": round(max(th[len(th) // 2:]), 4), "cart drift m": round(abs(rows[-1][2]), 2)}


def mean_stats(L):
    out = {"n": len(L), "balance steps": round(sum(q["balance steps"] for q in L) / len(L), 1), "held": sum(q["held to the end"] for q in L)}
    for k in ("mean abs angle", "late amplitude", "cart drift m", "settle s"):
        v = [q[k] for q in L if q[k] is not None]
        out[k] = round(sum(v) / len(v), 4) if v else None
    return out


# ---------------------------------------------------------------- tables: the PD family (never tuned), held random tables, tuning tables
def monotone(tb):
    for da in (1, -1):
        for ds in (1, -1):
            if all(da * (tb[(a + 1, s)] - tb[(a, s)]) >= 0 for a in range(NB - 1) for s in range(NB)) and \
               all(ds * (tb[(a, s + 1)] - tb[(a, s)]) >= 0 for a in range(NB) for s in range(NB - 1)):
                return True
    return False


def pd_family():
    fam = {flat(CTAB[k]): None for k in POLE}
    for kp in (0, 10, 20, 40, 60, 80, 100, 150, 250, 400):
        for kd in (0, 2, 4, 8, 12, 20, 25, 40, 80):
            for sg in (1, -1):
                for sd in (1, -1):
                    for dz in (0.75, 1.5, 3.0, 4.0, 6.0):
                        for hard in (4.0, 6.5, 10.0, 1e9):
                            fam[flat(compile_pd(kp, kd, dz, hard, sg, sd))] = None
    NFAM0[0] = len(fam)
    for k in MASS:                               # appended at the end so that the sample of "other PD tables" stays the one scored in ct2
        fam[flat(CTAB[k])] = None
    return [dict(zip(CELLS, f)) for f in fam]


NFAM0 = [0]


def draw_table(r):
    """Half uniformly random per cell; 30% random per cell with skewed action frequencies; 20% a default action per row or column with exceptions."""
    m = r.random()
    if m < 0.5:
        return {c: r.randrange(NA) for c in CELLS}
    if m < 0.8:
        w = [r.random() ** 3 + 0.02 for _ in range(NA)]
        return {c: r.choices(range(NA), w)[0] for c in CELLS}
    ax, tb = r.random() < 0.5, {}
    for i in range(NB):
        d = r.randrange(NA)
        for j in range(NB):
            tb[(i, j) if ax else (j, i)] = d if r.random() < 0.75 else r.randrange(NA)
    return tb


FAM = pd_family()
HELDR = [{c: random.Random(f"heldtable/{i}/{c}").randrange(NA) for c in CELLS} for i in range(30)]
import torch  # noqa: E402
FAMT = torch.tensor([flat(tb) for tb in FAM + HELDR])
MAXAGREE = 17                                    # of 25 cells = 68%: a tuning table agrees with no PD-family or held table on more than this


def ok_tune(tb):
    return not monotone(tb) and int((FAMT == torch.tensor(flat(tb))).sum(1).max()) <= MAXAGREE


def tune_table(r):
    for _ in range(300):
        tb = draw_table(r)
        if ok_tune(tb):
            return tb
    raise RuntimeError("no tuning table")


def rules_of(tb, r=None):
    rl = [(a, s, tb[(a, s)]) for a, s in CELLS]
    if r:
        r.shuffle(rl)
    return rl


def celltype(c):
    n = (c[0] in (0, NB - 1)) + (c[1] in (0, NB - 1))
    return "centre" if c == (2, 2) else ("inner", "edge", "corner")[n]


# ---------------------------------------------------------------- words and pages
ACAND = [["west", "far", "low"], ["left"], ["level", "mid", "flat", "up"], ["right"], ["east", "over", "high"]]
SCAND = [["dive", "drop", "down"], ["sink", "dip", "slow"], ["still", "calm", "zero"], ["rise", "lift", "climb"], ["soar", "jump", "fast"]]
XCAND = [["pull", "drag"], ["tug", "draw", "ease"], ["rest", "wait", "hold"], ["nudge", "tap", "press"], ["push", "shove", "kick"]]
AW, SW, XW = [], [], []
TOK = [None]


def pick_words(tok):
    used = set()
    for cand, dst in ((ACAND, AW), (SCAND, SW), (XCAND, XW)):
        for alts in cand:
            w = next(w for w in alts if len(tok(" " + w)["input_ids"]) == 1 and tok(" " + w)["input_ids"][0] not in used)
            used.add(tok(" " + w)["input_ids"][0])
            dst.append(w)
    assert len(line_ids(f"rule {AW[0]} {SW[0]} = {XW[0]}")) == 6 and len(line_ids(f"angle {AW[4]}")) == 3 and len(line_ids(f"act {XW[4]}")) == 3
    print(f"  bin words (one token each after a space): angle {AW} | spin {SW} | action {XW} = forces {FORCE} N", flush=True)


@lru_cache(maxsize=200000)
def line_ids(ln):
    return tuple(TOK[0](ln + "\n")["input_ids"])


def open_ids(ln):
    return list(TOK[0](ln)["input_ids"])


ruleline = lambda a, s, x: f"rule {AW[a]} {SW[s]} = {XW[x]}"  # noqa: E731


def step_lines(tb, c):
    a, s = c
    return [f"angle {AW[a]}", f"spin {SW[s]}"], [ruleline(a, s, tb[c]), f"act {XW[tb[c]]}"]


def readings(r, n, sticky):
    """Random cells; sticky = a random walk that often repeats a cell or moves to a neighbour (as closed-loop readings do)."""
    out, c = [], (r.randrange(NB), r.randrange(NB))
    for i in range(n):
        u = r.random()
        if not (i and sticky) or u > 0.8:
            c = (r.randrange(NB), r.randrange(NB))
        elif u > 0.45:
            c = tuple(min(NB - 1, max(0, v + r.choice((-1, 0, 1)))) for v in c)
        out.append(c)
    return out


def lookalike(r):
    """Finished work of ANOTHER table under other names (tilt / turn / law / do)."""
    tb, out = tune_table(r), []
    for a, s in readings(r, r.choice((1, 2, 3)), True):
        out += [f"tilt {AW[a]}", f"turn {SW[s]}", f"law {AW[a]} {SW[s]} = {XW[tb[(a, s)]]}", f"do {XW[tb[(a, s)]]}"]
    return out


def matter(cx, r, target):
    out, n = [], 0
    for _ in range(12):
        if n >= target:
            break
        ch = lookalike(r) if r.random() < 0.3 else R.matter(r, cx.tok, min(r.choice([40, 100, 200]), max(20, target - n)), False)
        out += ch
        n += sum(len(line_ids(ln)) for ln in ch)
    return out


def tune_page(cx, r):
    """-> (token ids, target flags, rule list in slot order). Targets: the rule line and the act line of every step of this page's table."""
    tb = tune_table(r)
    T = 0 if r.random() < 0.25 else r.choice([60] if SMOKE else [60, 150, 300])
    head = [(ln, False) for ln in matter(cx, r, T)]
    swap = r.random() < SWAPF
    nsw = r.choice((2, 3, 4)) if swap else 0
    nst = r.choice((2, 3) if SMOKE else (1, 2, 3, 4, 6, 8))
    cells = readings(r, nsw + nst, swap or r.random() < 0.4)
    if swap:                    # finished steps of ANOTHER table on the page (not scored): the rule must come from the tokens, not from the page
        P = tune_table(r)
        for c in cells[:nsw]:
            h, m = step_lines(P, c)
            head += [(ln, False) for ln in h + m]
    steps = []
    for i, c in enumerate(cells[nsw:]):
        h, m = step_lines(tb, c)
        mid = [(ln, False) for ln in matter(cx, r, 40)] if (i and r.random() < 0.1) else []
        steps.append(mid + [(ln, False) for ln in h] + [(ln, True) for ln in m])
    size = lambda st: sum(len(line_ids(ln)) for ln, _ in st)  # noqa: E731
    while len(steps) > 1 and size(head) + sum(size(st) for st in steps) > CAP:
        steps.pop()
    ids, lab = [], []
    for ln, tg in head + [x for st in steps for x in st]:
        t = line_ids(ln)
        ids += t
        lab += [tg] * len(t)
    return ids[-CAP:], lab[-CAP:], rules_of(tb, r), tb


# ---------------------------------------------------------------- the tokens (as exp170: condition parts in keys, action parts in values)
VOCAB = [f"angle:{i}" for i in range(NB)] + [f"spin:{i}" for i in range(NB)] + [f"act:{i}" for i in range(NA)]
NP = len(VOCAB)
ISCOND = [not p.startswith("act:") for p in VOCAB]
pidx = lambda ru: [ru[0], NB + ru[1], 2 * NB + ru[2]]  # noqa: E731


class Table:
    """B base [1, 2, NL, 192]; E parts [NP, 2, NL, 192]; C driver tokens [2, NL, NC, 192]."""

    def __init__(self, NL, path):
        self.path, self.dev, self.NL = path, sk.DEVICE, NL
        z = lambda *s: torch.zeros(*s, device=self.dev)  # noqa: E731
        self.P = {"B": z(1, 2, NL, 192), "E": z(NP, 2, NL, 192), "C": z(2, NL, NC, 192)}
        self.mE = torch.tensor([[1.0, 0.0] if c else [0.0, 1.0] for c in ISCOND], device=self.dev).view(NP, 2, 1, 1)
        self.step, self.hist = 0, []
        if os.path.exists(path):
            sv = torch.load(path)
            assert sv["vocab"] == VOCAB and sv["words"] == [AW, SW, XW], "the kept table is of another kind"
            self.P = {k: v.float().to(self.dev) for k, v in sv["P"].items()}
            self.step, self.hist = sv["step"], sv["hist"]

    def rows(self, rls, rules=True):
        """rls: one rule list (slot order) per row -> D [rows, 2, NL, NC + RN, 192]. rules=False: driver tokens alone."""
        n = len(rls)
        cpu = self.P["C"][None].expand(n, 2, self.NL, NC, 192)
        if not rules:
            return torch.cat([cpu, torch.zeros(n, 2, self.NL, RN, 192, device=self.dev)], 3)
        idx = torch.tensor([[pidx(ru) for ru in rl] for rl in rls], device=self.dev)
        M = torch.zeros(n * RN, NP, device=self.dev).scatter_(1, idx.view(n * RN, 3), 1.0)
        inst = (M @ (self.P["E"] * self.mE).reshape(NP, -1)).view(n, RN, 2, self.NL, 192)
        return torch.cat([cpu, (self.P["B"][None] + inst).permute(0, 2, 3, 1, 4)], 3)

    def save(self):
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        torch.save({"P": {k: v.detach().cpu() for k, v in self.P.items()}, "vocab": VOCAB, "words": [AW, SW, XW], "step": self.step, "hist": self.hist,
                    "meta": {"steps": STEPS, "lr": LR, "seed": SEED, "pages": PAGES, "bins": [AEDGE, SEDGE], "force": FORCE, "swapf": SWAPF}}, self.path)


def make_space(cx):
    R.START_TEXT = START_TEXT
    sp = R.Space(cx.reader, cx.tok, NC + 1)
    idx = list(range(NC)) + [NC] * RN                  # every rule slot starts from the SAME vector
    sp.start = {k: v[:, idx].contiguous() for k, v in sp.start.items()}
    return sp


def loss_rows(cx, sp, D, seqs):
    mn = sp.build(D)
    ids, att, mm, starts = sk.layout(cx.tok, [s[0] for s in seqs], NTOK)
    lab = torch.full(ids.shape, -100, device=ids.device)
    for j, (il, lb) in enumerate(seqs):
        t = torch.tensor(il, device=ids.device)
        t[~torch.tensor(lb, device=ids.device)] = -100
        lab[j, starts[j]:] = t
    m = sk.make_masks(cx.reader, att, mm, mn)
    if R.AMP:
        seen = set()
        for t in m.values():
            if id(t) not in seen:
                seen.add(id(t))
                t.clamp_min_(-3e4)
    with sk.mask_hooks(cx.reader, {"m": m}), sk.inject(cx.reader, mn, mm):
        with torch.autocast("cuda", dtype=torch.float16, enabled=R.AMP):
            h = cx.reader.model(input_ids=ids, attention_mask=att).last_hidden_state
    sel = lab[:, 1:] != -100
    return torch.nn.functional.cross_entropy(cx.reader.lm_head(h[:, :-1][sel].float()), lab[:, 1:][sel], reduction="sum")


def tune(cx, sp, tab, reserve):
    params = list(tab.P.values())
    for p in params:
        p.requires_grad_(True)
    opt_ = torch.optim.Adam(params, lr=LR)
    ck = f"{CKD}/{TAG}_opt.pt"
    if tab.step and os.path.exists(ck):
        opt_.load_state_dict(torch.load(ck))
    scaler = torch.cuda.amp.GradScaler(enabled=R.AMP)
    runl, oom, t1, s0, ntk = [], 0, time.time(), tab.step, 0
    while tab.step < STEPS and left() > reserve:
        s = tab.step
        for g_ in opt_.param_groups:
            g_["lr"] = LR * min(1.0, (s + 1) / WARM) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * s / STEPS)))
        r = random.Random(7919 * s + SEED)
        opt_.zero_grad()
        pg = [tune_page(cx, r) for _ in range(PAGES)]
        assert all(ok_tune(q[3]) for q in pg), "a PD-shaped or held table on a tuning page"
        ntgt = sum(sum(q[1]) for q in pg)
        tot = 0.0
        for g in R.groups([len(q[0]) + NTOK for q in pg], TRCAP):
            try:
                loss = loss_rows(cx, sp, tab.rows([pg[i][2] for i in g]), [pg[i][:2] for i in g]) / ntgt
                scaler.scale(loss).backward()
                tot += loss.item()
                del loss
            except torch.cuda.OutOfMemoryError:
                oom += 1
                torch.cuda.empty_cache()
        scaler.step(opt_)
        scaler.update()
        runl.append(tot)
        ntk += sum(len(q[0]) for q in pg)
        tab.step += 1
        if tab.step % 100 == 0 or tab.step == STEPS or SMOKE:
            tab.hist.append((tab.step, round(sum(runl) / len(runl), 4)))
            runl = []
    for p in params:
        p.requires_grad_(False)
    os.makedirs(CKD, exist_ok=True)
    torch.save(opt_.state_dict(), ck)
    dt, done = time.time() - t1, tab.step - s0
    print(f"  tuned {done} steps -> {tab.step}/{STEPS} in {dt:.0f} s, mean page {ntk / max(1, done * PAGES):.0f} tokens, memory skips {oom}; "
          f"loss per 100 steps: {[h[1] for h in tab.hist[-8:]]}", flush=True)


# ---------------------------------------------------------------- generation, one control step
@torch.no_grad()
def gen(cx, sp, tab, prompts, rls, need, how):
    nt = 0 if how == "bare" else NTOK
    order = sorted(range(len(prompts)), key=lambda j: len(prompts[j]) + need[j])
    outs, i = [None] * len(prompts), 0
    while i < len(order):
        g = [order[i]]
        i += 1
        while i < len(order) and len(g) < R.GBMAX and (len(g) + 1) * (len(prompts[order[i]]) + need[order[i]] + nt) <= R.GCAP:
            g.append(order[i])
            i += 1
        g.sort(key=lambda j: len(prompts[j]))
        mn = None if how == "bare" else sp.build(tab.rows([rls[j] for j in g], rules=(how != "norules")))
        o = sk.generate(cx.reader, cx.tok, [prompts[j] for j in g], mn=mn, max_new=max(need[j] for j in g), batch=len(g), stop="\n\n\n\n")
        for j, t in zip(g, o):
            outs[j] = [ln.strip() for ln in t.split("\n")]
    return outs


def run_steps(cx, sp, tab, cases, how="rules", fmt="std"):
    """case: {tb, rl, pre (lines), cell}. The harness writes the readings; the model writes the rule line and the act line (fmt std) or the
    action word alone (fmt compact, text baseline C). how: rules / norules / bare / oracle (the table stands in for the model: harness self-test)."""
    prompts, need = [], []
    for c in cases:
        a, s = c["cell"]
        pre = [x for ln in c["pre"] for x in line_ids(ln)]
        if fmt == "std":
            prompts.append(pre + [x for ln in step_lines(c["tb"], c["cell"])[0] for x in line_ids(ln)])
            need.append(10)
        else:
            prompts.append(pre + open_ids(f"angle {AW[a]} spin {SW[s]} act"))
            need.append(3)
    if how == "oracle":
        outs = [step_lines(c["tb"], c["cell"])[1] if fmt == "std" else [XW[c["tb"][c["cell"]]]] for c in cases]
    else:
        outs = gen(cx, sp, tab, prompts, [c["rl"] for c in cases], need, how)
    res = []
    for o in outs:
        if fmt == "std":
            rule, actl = (o + ["", ""])[:2]
            w = actl[4:] if actl.startswith("act ") else ""
        else:
            rule, actl = "", (o + [""])[0]
            w = actl
        res.append({"rule": rule, "actl": actl, "x": XW.index(w) if w in XW else -1})
    return res


def score_steps(cases, outs, fmt="std"):
    G, wrote, ex = {}, [0] * (NA + 1), []
    for c, o in zip(cases, outs):
        ref = c["tb"][c["cell"]]
        d = {"act": o["x"] == ref, "rule": o["rule"] == ruleline(c["cell"][0], c["cell"][1], ref) if fmt == "std" else o["x"] == ref}
        if "P" in c:
            d["act of page table"] = o["x"] == c["P"][c["cell"]]
        wrote[o["x"]] += 1
        if not d["act"] and len(ex) < 5:
            ex.append({"right": ruleline(c["cell"][0], c["cell"][1], ref), "wrote": (o["rule"] + " / " + o["actl"])[:60]})
        for g in ["total", "cell " + celltype(c["cell"])] + (["table " + c["name"]] if c.get("name") else []) + (["swap " + c["trap"]] if "trap" in c else []):
            for k, v in d.items():
                q = G.setdefault(g, {}).setdefault(k, [0, 0])
                q[0] += int(v)
                q[1] += 1
    out = {g: dict({"n": v["act"][1]}, **{k: pct(*q) for k, q in v.items()}) for g, v in sorted(G.items())}
    out.update({"actions written": dict(zip(XW + ["invalid"], wrote)), "examples": ex})
    return out


def text_pre(tb, design, r):
    """The controller as TEXT for the bare model. A: shuffled rule lines + 3 worked steps. B: sorted rule lines + 8 worked steps.
    C: compact sorted table + 8 one-line worked steps; the model writes only the action word.
    D: sorted rule lines + a worked step for EVERY one of the 25 readings (shuffled), so the answer is always on the page as a finished step."""
    cells = readings(r, 3 if design == "A" else 8, False)
    if design == "D":
        cells = list(CELLS)
        r.shuffle(cells)
    if design == "C":
        return [START_TEXT, "table"] + [f"{AW[a]} {SW[s]} = {XW[tb[(a, s)]]}" for a, s in CELLS] + ["steps"] + [f"angle {AW[a]} spin {SW[s]} act {XW[tb[(a, s)]]}" for a, s in cells]
    return [START_TEXT] + [ruleline(*ru) for ru in rules_of(tb, r if design == "A" else None)] + [ln for c in cells for part in step_lines(tb, c) for ln in part]


def cases_for(cx, tables, seed, T=0, design=None, reps=1):
    """Every cell of every table (exhaustive), reps page variants each. tables: [(name or None, table)]."""
    out = []
    for i, (nm, tb) in enumerate(tables):
        for rep in range(reps):
            for c in CELLS:
                r = random.Random(f"case/{seed}/{i}/{rep}/{c}")
                pre = text_pre(tb, design, random.Random(f"text/{seed}/{i}/{rep}")) if design else matter(cx, r, T) if T else []
                out.append({"tb": tb, "rl": rules_of(tb, r), "pre": pre, "cell": c, "name": nm})
    return out[:8] if SMOKE else out


def swap_cases(cx, tables, n, seed, T):
    """Four finished steps of table P on the page; the tokens are table Q's; then a reading whose rule differs between P and Q."""
    out = []
    for i in range(8 * n):
        if len(out) == n:
            break
        r = random.Random(f"swap/{seed}/{i}")
        P, Q = r.sample(tables, 2)
        cells = readings(r, 4, True)
        pre = matter(cx, r, T) + [ln for c in cells for part in step_lines(P, c) for ln in part]
        diff = [c for c in CELLS if P[c] != Q[c]]
        trap = [c for c in diff if c in cells]
        if not diff:
            continue
        c = r.choice(trap) if trap and r.random() < 0.6 else r.choice(diff)
        out.append({"tb": Q, "P": P, "rl": rules_of(Q, r), "pre": pre, "cell": c, "trap": "same reading earlier on the page (P's rule)" if c in cells else "reading new on the page"})
    return out


def pd_sample(n, seed):
    r = random.Random(f"pdsample/{seed}")
    pool = [tb for tb in FAM[len(POLE):NFAM0[0]] if len(set(tb.values())) >= 3]
    return r.sample(pool, n)


def evaluate(cx, sp, tab):
    path = f"{RES}/steps_{TAG}.json"
    out = R.loadj(path)
    key = f"s{tab.step}"
    out.setdefault(key, {})
    named = [(k, CTAB[k]) for k in POLE]
    pds = [(None, tb) for tb in pd_sample(30, 1)]
    rnd = [(None, tb) for tb in HELDR]

    def cell(tables, how="rules", fmt="std", **kw):
        def f():
            cs = cases_for(cx, tables, hash_seed(how + fmt + str(kw)), **kw)
            return score_steps(cs, run_steps(cx, sp, tab, cs, how, fmt), fmt)
        return f

    def swap(tables):
        def f():
            cs = swap_cases(cx, tables, 6 if SMOKE else 200, 47, 150)
            return score_steps(cs, run_steps(cx, sp, tab, cs))
        return f

    cells = [("six compiled controllers, every cell, text before the step", cell(named, T=150, reps=2)),
             ("six compiled controllers, every cell, clean page", cell(named)),
             ("30 other PD tables (never tuned), every cell", cell(pds, T=150)),
             ("30 held random tables (never tuned), every cell", cell(rnd, T=150)),
             ("ctl rule tokens removed (six controllers)", cell(named, "norules", T=150)),
             ("ctl swap: page shows PD table P, tokens are PD table Q", swap([tb for _, tb in named + pds])),
             ("ctl swap: held random tables", swap(HELDR)),
             ("ctl bare model, text A (shuffled rules + 3 worked steps), six controllers", cell(named, "bare", design="A", reps=2)),
             ("ctl bare model, text B (sorted rules + 8 worked steps), six controllers", cell(named, "bare", design="B", reps=2)),
             ("ctl bare model, text C (compact table, one-word answer), six controllers", cell(named, "bare", "compact", design="C", reps=2)),
             ("ctl bare model, text B, held random tables", cell(rnd[:10], "bare", design="B")),
             ("ctl bare model, text C, held random tables", cell(rnd[:10], "bare", "compact", design="C")),
             ("ctl bare model, text D (sorted rules + a worked step for every reading), seven controllers", cell(named, "bare", design="D", reps=2)),
             ("ctl bare model, text D, held random tables", cell(rnd[:10], "bare", design="D")),
             ("E2 three point-mass controllers, every cell, text before the step", cell([(k, CTAB[k]) for k in MASS], T=150, reps=2))]
    rem = 0
    for nm, fn in cells:
        if nm in out[key]:
            continue
        if left() < (4 if SMOKE else 45):
            rem += 1
            continue
        t = time.time()
        v = out[key][nm] = fn()
        v["seconds"] = round(time.time() - t)
        R.savej(path, out)
        if SMOKE:
            print(f"  [{nm[:60]}] ran, total {json.dumps(v['total'])}", flush=True)
            continue
        print(f"  [{nm}] total {json.dumps(v['total'])} ({v['seconds']} s)\n      " + "; ".join(f"{g}: {json.dumps(v[g])}" for g in v if g.startswith(("cell ", "table ", "swap ")))
              + f"\n      written {json.dumps(v['actions written'])} eg {json.dumps(v['examples'][:3])}", flush=True)
    print(f"  REMAINING cells: {rem}", flush=True)


def hash_seed(s):
    return sum((i + 1) * ord(ch) for i, ch in enumerate(s)) % 100003


def quick(cx, sp, tab):
    cs = cases_for(cx, list(CTAB.items()), 31) + cases_for(cx, [(None, tb) for tb in HELDR[:6]], 32)
    s = score_steps(cs, run_steps(cx, sp, tab, cs))
    print(f"  quick look at step {tab.step} (six compiled controllers + 6 held random tables, every cell, clean page): total {json.dumps(s['total'])}\n      "
          + "; ".join(f"{g}: {json.dumps(s[g])}" for g in s if g.startswith(("cell ", "table "))) + f"\n      written {json.dumps(s['actions written'])} eg {json.dumps(s['examples'][:3])}", flush=True)
    return s


# ---------------------------------------------------------------- closed loop
CLGROUPS = [("rules", "std", None, POLE, 8), ("norules", "std", None, ["stiff", "soft"], 4),
            ("bare", "std", "B", POLE, 4), ("bare", "compact", "C", POLE, 4),
            ("rules", "std", None, MASS, 8), ("bare", "std", "D", POLE, 4), ("norules", "std", None, ["mass_damped"], 4), ("bare", "std", "D", ["mass_damped"], 4)]


def cl_key(q):
    return f"{q['how']}/{q['design'] or '-'}"


def closed(cx, sp, tab, how_only=None):
    path = f"{RES}/cl_{TAG}_state.json"
    S = R.loadj(path)
    have = {(q["ctl"], q["how"], q["design"], q["start"]) for q in S.setdefault("runs", [])}
    S["runs"] += [{"ctl": nm, "how": how, "fmt": fmt, "design": dg, "start": i, "st": start_state(i, plant_of(nm)), "t": 0, "hist": [], "traj": [], "done": False}
                  for how, fmt, dg, names, n in CLGROUPS for nm in (names[:2] if SMOKE else names) for i in range(2 if SMOKE else n) if (nm, how, dg, i) not in have]
    runs = [q for q in S["runs"] if how_only is None or q["how"] == how_only]
    pres = {}
    touched = {(cl_key(q), q["ctl"]) for q in runs if not q["done"]}     # only groups advanced in this job are printed (all are saved)
    nstep, t1 = 0, time.time()
    while left() > (4 if SMOKE else 40):
        act = [q for q in runs if not q["done"]]
        if not act:
            break
        for gk in sorted({(q["how"], q["fmt"]) for q in act}):
            grp = [q for q in act if (q["how"], q["fmt"]) == gk]
            cases = []
            for q in grp:
                tb = CTAB[q["ctl"]]
                if q["design"] and (q["ctl"], q["design"]) not in pres:
                    pres[(q["ctl"], q["design"])] = text_pre(tb, q["design"], random.Random(f"cltext/{q['ctl']}/{q['design']}"))
                pre = pres.get((q["ctl"], q["design"]), []) + [ln for h in q["hist"][-HIST:] for ln in h]
                ob = PLANTS[plant_of(q["ctl"])]["obs"](q["st"])
                cases.append({"tb": tb, "rl": rules_of(tb, random.Random(f"slot/{q['ctl']}/{q['start']}/{q['t']}")), "pre": pre,
                              "cell": (binof(ob[0], AEDGE), binof(ob[1], SEDGE))})
            outs = run_steps(cx, sp, tab, cases, "oracle" if "oracle" in ARGS else gk[0], gk[1])
            for q, c, o in zip(grp, cases, outs):
                a, s = c["cell"]
                x = o["x"]
                P = PLANTS[plant_of(q["ctl"])]
                rc = P["rec"](q["st"])
                q["traj"].append([round(rc[0], 5), x, c["tb"][c["cell"]], a, s, round(rc[1], 4)])
                q["hist"] = q["hist"][-HIST:] + [([f"angle {AW[a]}", f"spin {SW[s]}"] + [ln for ln in (o["rule"], o["actl"]) if ln]) if gk[1] == "std"
                                                 else [f"angle {AW[a]} spin {SW[s]} act {o['actl']}"]]
                q["st"] = P["step"](q["st"], FORCE[x] if x >= 0 else 0.0)
                q["t"] += 1
                q["done"] = P["fail"](q["st"]) or q["t"] >= HORIZON
            nstep += len(grp)
    R.savej(path, S)
    rem = sum(not q["done"] for q in S["runs"])
    print(f"  closed loop: {nstep} model steps in {time.time() - t1:.0f} s; runs not finished: {rem} of {len(S['runs'])}", flush=True)
    cl_report(S, touched)
    print(f"  REMAINING runs: {rem}", flush=True)


def cl_report(S, touched=None):
    """Model-run against the SAME table executed exactly (reference) against the continuous PD law, from the same starts. Finished runs only."""
    summ = {}
    for key in sorted({(cl_key(q), q["ctl"]) for q in S["runs"]}):
        rs = [q for q in S["runs"] if (cl_key(q), q["ctl"]) == key and q["done"]]
        if not rs:
            continue
        tb, cell_ok, trajs, pl = CTAB[key[1]], {}, [], plant_of(key[1])
        thr = PLANTS[pl]["thr"]
        for q in rs:
            for th, x, ref, a, s, _ in q["traj"]:
                for g in ("all", celltype((a, s))):
                    v = cell_ok.setdefault(g, [0, 0])
                    v[0] += x == ref
                    v[1] += 1
            refr = simulate(start_state(q["start"], pl), table_policy(tb), plant=pl)
            cont = simulate(start_state(q["start"], pl), pd_policy(**CTL[key[1]]), plant=pl)
            same = next((i for i, (m, f) in enumerate(zip(q["traj"], refr)) if m[1] != f[1]), min(len(q["traj"]), len(refr)))
            trajs.append({"start": q["start"], "identical to reference for steps": same,
                          "model": {"angle": [v[0] for v in q["traj"]], "action": [v[1] for v in q["traj"]], "cart": [v[5] for v in q["traj"]]},
                          "reference": {"angle": [v[0] for v in refr], "action": [v[1] for v in refr], "cart": [v[2] for v in refr]},
                          "continuous": {"angle": [v[0] for v in cont], "force": [v[1] for v in cont]}})
        m = mean_stats([stats([[v[0], v[1], v[5]] for v in q["traj"]], thr=thr) for q in rs])
        f = mean_stats([stats(list(zip(t["reference"]["angle"], t["reference"]["action"], t["reference"]["cart"])), thr=thr) for t in trajs])
        cn = mean_stats([stats([[a, 0, 0.0] for a in t["continuous"]["angle"]], thr=thr) for t in trajs])
        m["last 100 steps mean abs"], f["last 100 steps mean abs"] = [round(sum(sum(abs(a) for a in t[w]["angle"][-100:]) / len(t[w]["angle"][-100:]) for t in trajs) / len(trajs), 4)
                                                                      for w in ("model", "reference")]
        acts = [0] * (NA + 1)
        for q in rs:
            for v in q["traj"]:
                acts[v[1]] += 1
        summ[f"{key[0]} | {key[1]}"] = {"runs": len(rs), "model": m, "reference": f, "continuous PD": cn, "per-step agreement %": {g: [pct(*v), v[1]] for g, v in sorted(cell_ok.items())},
                                        "identical to reference for steps (mean)": round(sum(t["identical to reference for steps"] for t in trajs) / len(trajs), 1),
                                        "actions written": dict(zip(XW + ["invalid"], acts))}
        v = summ[f"{key[0]} | {key[1]}"]
        if key[0].startswith("rules") or SMOKE:
            R.savej(f"{RES}/traj_{TAG}_{key[1]}.json", {"what": "angle (rad; for the point mass: position error in m) and action index (0..4 = forces " + str(FORCE) + " N; -1 = unreadable, no force) per control "
                                                        "step; time = index x 0.02 s; cart = cart position (m; for the point mass: velocity in m/s)",
                                                        "controller": CTL[key[1]], "table": [[tb[(a, s)] for s in range(NB)] for a in range(NB)], "runs": trajs})
        if touched is not None and key not in touched:
            continue
        if SMOKE:
            print(f"  [{key[0]} | {key[1]}] n {len(rs)} balance model {m['balance steps']} ref {f['balance steps']} per-step {v['per-step agreement %']['all']}", flush=True)
            continue
        print(f"  [{key[0]} | {key[1]}] n {len(rs)} | balance steps model {m['balance steps']} ref {f['balance steps']} cont {cn['balance steps']} | held model {m['held']} ref {f['held']} | "
              f"mean abs angle model {m['mean abs angle']} ref {f['mean abs angle']} cont {cn['mean abs angle']} | late amp model {m['late amplitude']} ref {f['late amplitude']} | "
              f"settle model {m['settle s']} ref {f['settle s']} | drift model {m['cart drift m']} ref {f['cart drift m']} | per-step {json.dumps(v['per-step agreement %'])} | "
              f"same as ref for {v['identical to reference for steps (mean)']} steps | last 100 mean abs model {m['last 100 steps mean abs']} ref {f['last 100 steps mean abs']} | "
              f"acts {json.dumps(v['actions written'])}", flush=True)
    R.savej(f"{RES}/cl_{TAG}.json", summ)


# ---------------------------------------------------------------- plant survey and self-test (no model)
def grid(tb, words=True):
    return "\n".join("      " + " ".join(f"{(XW[tb[(a, s)]] if words and XW else str(tb[(a, s)])):>6s}" for s in range(NB)) for a in range(NB))


def plant_survey():
    out = {"controllers": {}, "robustness": {}, "grid": {}}
    print("  reference controllers in the simulation (table executed exactly; 16 starts; horizon %d steps):" % HORIZON, flush=True)
    only = opt("only", "")
    for nm, tb in CTAB.items():
        if not nm.startswith(only):
            continue
        pl = plant_of(nm)
        thr = PLANTS[pl]["thr"]
        f = mean_stats([stats(simulate(start_state(i, pl), table_policy(tb), plant=pl), thr=thr) for i in range(16)])
        cn = mean_stats([stats(simulate(start_state(i, pl), pd_policy(**CTL[nm]), plant=pl), thr=thr) for i in range(16)])
        out["controllers"][nm] = {"params": CTL[nm], "table": f, "continuous": cn}
        print(f"  {nm} {CTL[nm]}: table {json.dumps(f)}\n      continuous {json.dumps(cn)}\n" + grid(tb, False), flush=True)
    print("  pairwise agreement of the six tables (cells of 25): " + " ".join(f"{a[:4]}/{b[:4]}={sum(CTAB[a][c] == CTAB[b][c] for c in CELLS)}" for a in CTAB for b in CTAB if a < b), flush=True)
    print("  robustness: mean balance steps of the reference when each action is replaced by a random other one with probability p (20 starts)", flush=True)
    for nm, tb in CTAB.items():
        if not nm.startswith(only) or (SMOKE and nm != "mass_damped"):
            continue
        row, pl = {}, plant_of(nm)
        for p in (0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5):
            r = random.Random(f"err/{nm}/{p}")
            L = [stats(simulate(start_state(i, pl), table_policy(tb), err=p, r=r, plant=pl), thr=PLANTS[pl]["thr"]) for i in range(20)]
            row[str(p)] = [round(sum(q["balance steps"] for q in L) / 20, 1), sum(q["held to the end"] for q in L), round(sum(q["mean abs angle"] for q in L) / 20, 4)]
        out["robustness"][nm] = row
        print(f"  {nm}: " + " ".join(f"p={p}: {v[0]} ({v[1]}/20 held, |angle| {v[2]})" for p, v in row.items()), flush=True)
    if PLANT and not only:
        print("  gain grid (dz 1.5, hard 6.5): mean balance steps / mean abs angle / late amplitude over 8 starts", flush=True)
        for kp in (20, 40, 60, 80, 100, 150, 250, 400):
            row = []
            for kd in (0, 2, 4, 8, 12, 25, 40):
                f = mean_stats([stats(simulate(start_state(i), table_policy(compile_pd(kp, kd)))) for i in range(8)])
                out["grid"][f"{kp}/{kd}"] = f
                row.append(f"kd{kd}: {f['balance steps']:.0f}/{f['mean abs angle']:.3f}/{f['late amplitude']:.3f}")
            print(f"    kp {kp}: " + "  ".join(row), flush=True)
    os.makedirs(RES, exist_ok=True)
    with open(f"{RES}/plant{'_' + only if only else ''}{'_h' + str(HORIZON) if opt('h') else ''}.json", "w") as fh:
        json.dump(out, fh, indent=1)


def selftest():
    assert not any(ok_tune(tb) for tb in FAM + HELDR), "a PD-family or held table passes the tuning check"
    assert all(monotone(tb) for tb in FAM), "a PD table is not monotone"
    assert len({flat(tb) for tb in CTAB.values()}) == len(CTAB)
    r, nrej, cnt, N = random.Random(9), 0, {}, 400
    for _ in range(N):
        tb = draw_table(r)
        nrej += not ok_tune(tb)
    for _ in range(N):
        tb = tune_table(r)
        assert ok_tune(tb)
        for (a, s), x in tb.items():
            for p in (("a", a, x), ("s", s, x)):
                cnt[p] = cnt.get(p, 0) + 1
    assert len(cnt) == 2 * NB * NA and min(cnt.values()) / (N * RN) >= 0.01, "a (condition part, action part) pairing is on under 1% of tuning rules"
    # near-PD tables must be rejected too: a PD table with up to 7 cells changed still agrees on more than MAXAGREE cells
    for i in range(200):
        tb = dict(r.choice(FAM))
        for c in r.sample(CELLS, 7):
            tb[c] = r.randrange(NA)
        assert not ok_tune(tb)
    print(f"  self-test passed: PD family {len(FAM)} distinct tables + {len(HELDR)} held random tables, all rejected by the tuning check (monotone or more than {MAXAGREE}/25 cells shared); "
          f"{nrej} of {N} random draws rejected; rarest pairing on {100 * min(cnt.values()) / (N * RN):.1f}% of tuning rules", flush=True)


def main():
    global R, sk
    print(f"exp181 tag {TAG} steps {STEPS} rules/table {RN} parts {NP}; args {ARGS}", flush=True)
    selftest()
    if PLANT:
        plant_survey()
        return
    import exp163_rom as R_
    R, sk = R_, R_.sk
    print(f"  cuda available {torch.cuda.is_available()}, device {sk.DEVICE}", flush=True)
    cx = R.Ctx()
    TOK[0] = cx.tok
    pick_words(cx.tok)
    # harness self-test: with the table standing in for the model, the closed loop must reproduce the reference run exactly
    for nm in ("stiff", "wrong"):
        q = {"st": start_state(0), "traj": []}
        for _ in range(40):
            c = {"tb": CTAB[nm], "pre": [], "cell": (binof(q["st"][2], AEDGE), binof(q["st"][3], SEDGE)), "rl": None}
            x = run_steps(cx, None, None, [c], "oracle")[0]["x"]
            q["traj"].append([round(q["st"][2], 5), x])
            q["st"] = plant_step(q["st"], FORCE[x])
            if abs(q["st"][2]) > FALL:
                break
        assert [v[:2] for v in simulate(start_state(0), table_policy(CTAB[nm]), 40)] == q["traj"], "harness and reference disagree"
    sp = make_space(cx)
    tab = Table(cx.NL, f"{KEEP}/ctl_{TAG}.pt")
    if tab.step == 0:
        ids, lab, rl, tb = tune_page(cx, random.Random(5))
        print("  sample tuning page (last lines):\n    " + "\n    ".join(cx.tok.decode(ids).split("\n")[-14:]), flush=True)
        print("  its table (rows angle, columns spin):\n" + grid(tb), flush=True)
        print("  compiled table 'stiff':\n" + grid(CTAB["stiff"]), flush=True)
    if SMOKE:
        plant_survey()
    if "cl" in ARGS:
        closed(cx, sp, tab, opt("how"))
    else:
        if tab.step < STEPS and "ev" not in ARGS:
            tune(cx, sp, tab, 5 if SMOKE else 50)
            tab.save()
            if SMOKE or left() > 20:
                q = quick(cx, sp, tab)
                tj = R.loadj(f"{RES}/train_{TAG}.json")
                tj.update(hist=tab.hist, step=tab.step)
                tj.setdefault("quick", {})[f"s{tab.step}"] = {k: v for k, v in q.items() if k != "examples"}
                R.savej(f"{RES}/train_{TAG}.json", tj)
        if tab.step >= STEPS or "ev" in ARGS or SMOKE:
            evaluate(cx, sp, tab)
        if SMOKE:
            closed(cx, sp, tab)
    gpu = torch.cuda.max_memory_allocated() / 2 ** 30 if torch.cuda.is_available() else 0.0
    print(f"peak GPU {gpu:.2f} GB, peak RAM {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20:.2f} GB, {time.time() - T0:.0f} s", flush=True)


R = sk = None
if __name__ == "__main__":
    try:
        main()
        print("DONE", flush=True)
    except Exception:
        traceback.print_exc()
        print("FAILED", flush=True)
    os._exit(0)
