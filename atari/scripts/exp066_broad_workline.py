"""exp066: the work line made broad. One training run from the ORIGINAL model for the gaps exp065 found.

exp065: the work line (trained on "Q: What is a + b?" + the cue only) carries to "plus" and "Calculate", fails on word
problems (the numbers are not picked up), on numbers of different lengths, on subtraction, and is never started by
the model itself.
Here, loop notation, n sequences:
  - additions in nine wordings (three of them word problems), numbers of 1-4 digits, lengths mixed;
  - SUBTRACTION THROUGH THE ADDER (the author's complement idea, at the level of the work line): the nines' complement of
    b (no borrow ever), then the SAME addition loop with the first carry 1, then the leading 1 taken off:
        Q: What is 347 - 286?
        Work: 999 - 286 = 713
        347 713 | 7 + 3 = 10, 10 + 1 = 11 | 1
        34 71 | 4 + 1 = 5, 5 + 1 = 6 | 61
        3 7 | 3 + 7 = 10, 10 + 0 = 10 | 061
        0 0 | 0 + 0 = 0, 0 + 1 = 1 | 1061
        1061 - 1000 = 61
        A: 61
  - in half the sequences the model must write "Work:" itself (the prompt ends after the question).
Mask attention 11-23 + the wide protect set. Tested on held-out numbers AND held-out wordings.

Usage: python -u scripts/exp066_broad_workline.py <hf model id> [n] [steps]
"""
import json
import os
import random
import re
import resource
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wsp import evaluate as ev  # noqa: E402
from wsp import intervene as iv  # noqa: E402
from wsp import texts as tx  # noqa: E402
from wsp import train as tr  # noqa: E402

from pal_work import KEPT
KEEP = str(KEPT)


def segs(a, b):
    sa, sb = str(a)[::-1], str(b)[::-1]
    out, c = [], 0
    for i in range(max(len(sa), len(sb))):
        x, y = int(sa[i]) if i < len(sa) else 0, int(sb[i]) if i < len(sb) else 0
        out.append((x, y, x + y, c, x + y + c))
        c = (x + y + c) // 10
    return out


def loop_lines(a, b, c=0):
    sa, sb, lines, far = str(a), str(b), [], ""
    while sa or sb or c:
        la, lb = sa or "0", sb or "0"
        x, y = int(la[-1]), int(lb[-1])
        s_, t = x + y, x + y + c
        far = str(t % 10) + far
        lines.append(f"{la} {lb} | {x} + {y} = {s_}, {s_} + {c} = {t} | {far}")
        c, sa, sb = t // 10, sa[:-1], sb[:-1]
    return lines, far


def work_add(a, b):
    return "\n".join(loop_lines(a, b)[0])


def work_sub(a, b):
    d = len(str(a))
    nines = 10 ** d - 1
    lines, far = loop_lines(a, nines - b, 1)
    return "\n".join([f"{nines} - {b} = {nines - b}"] + lines + [f"{far} - {10 ** d} = {a - b}"])


ADD_TRAIN = ["Q: What is {a} + {b}?", "Q: What is {a} plus {b}?", "Q: Add {a} and {b}.", "Q: What is the sum of {a} and {b}?", "Q: {a} + {b} = ?", "Q: Calculate {a} + {b}.",
             "Q: Tom had {a} apples and got {b} more. How many apples does Tom have now?", "Q: A shop sold {a} cakes in the morning and {b} in the afternoon. How many cakes did it sell?",
             "Q: There are {a} red marbles and {b} blue marbles in a bag. How many marbles are in the bag?"]
ADD_HELD = ["Q: Anna read {a} pages on Monday and {b} pages on Tuesday. How many pages did she read in all?", "Q: She added {a} apples to {b} apples. How many apples are there in total?",
            "Q: Tom is 12 years old. He had {a} apples and got {b} more. How many apples does Tom have now?", "Q: How much is {a} and {b} together?"]
SUB_TRAIN = ["Q: What is {a} - {b}?", "Q: What is {a} minus {b}?", "Q: Subtract {b} from {a}.", "Q: Tom had {a} apples and gave away {b}. How many apples does Tom have now?"]
SUB_HELD = ["Q: Anna had {a} pages to read and has read {b}. How many pages are left?", "Q: What is the difference between {a} and {b}?"]


def main():
    model_id = sys.argv[1]
    n_train = int(sys.argv[2]) if len(sys.argv) > 2 else 3000
    STEPS = int(sys.argv[3]) if len(sys.argv) > 3 else 1200
    which = [2]
    t0 = time.time()
    model, tok = ev.load_model(model_id, dtype=torch.float32)
    base = tr.snapshot(model)
    bench = ev.load_bench()
    NL = model.config.num_hidden_layers
    used = {it["prompt"] for t in ("add_2digit", "add_3digit") for part in bench[t].values() if isinstance(part, list) for it in part}
    r = random.Random(62)

    def draw(k, lo, hi, avoid):
        res = []
        for _ in range(200000):
            a, b = r.randint(lo, hi), r.randint(lo, hi)
            if f"What is {a} + {b}?" not in used and (a, b) not in avoid and (a, b) not in res:
                res.append((a, b))
            if len(res) == k:
                break
        return res
    rn = lambda d: r.randint(10 ** (d - 1) if d > 1 else 2, 10 ** d - 1)  # noqa: E731
    T = {"add 2-digit": [(rn(2), rn(2)) for _ in range(100)], "add 3-digit": [(rn(3), rn(3)) for _ in range(100)], "add 4-digit": [(rn(4), rn(4)) for _ in range(100)],
         "add 3 + 2 digits": [(rn(3), rn(2)) for _ in range(100)], "add 2 + 1 digits": [(rn(2), rn(1)) for _ in range(100)]}
    for k in ("sub 2-digit", "sub 3-digit", "sub 3 - 2 digits"):
        da, db = (2, 2) if "2-digit" in k else (3, 3) if "3-digit" in k else (3, 2)
        prs = []
        while len(prs) < 100:
            a, b = rn(da), rn(db)
            if a > b:
                prs.append((a, b))
        T[k] = prs
    held = {p for v in T.values() for p in v}
    out = {"model": model_id, "n": n_train, "steps": STEPS}
    seqs, kinds_n = [], {"add": 0, "sub": 0}
    for i in range(n_train):
        for _ in range(100):
            if i % 5 < 3:
                a, b = rn(r.choice([1, 2, 2, 3, 3, 4])), rn(r.choice([1, 2, 2, 3, 3, 4]))
                tmpl, wk, ans, kd = (ADD_TRAIN[0] if r.random() < 0.4 else r.choice(ADD_TRAIN)), work_add, a + b, "add"
            else:
                a, b = rn(r.choice([2, 2, 3, 3])), rn(r.choice([1, 2, 2, 3]))
                a, b = max(a, b), min(a, b)
                tmpl, wk, ans, kd = (SUB_TRAIN[0] if r.random() < 0.4 else r.choice(SUB_TRAIN)), work_sub, a - b, "sub"
            if (a, b) not in held and (kd == "add" or a > b) and f"What is {a} + {b}?" not in used:
                break
        kinds_n[kd] += 1
        qn = tmpl.format(a=a, b=b)
        p = qn + ("\n" if i % 2 else "\nWork:")  # half the time the model must write the cue itself
        full = qn + "\nWork: " + wk(a, b) + f"\nA: {ans}\n\n"
        ip, il = tok(p)["input_ids"], tok(full)["input_ids"]
        assert il[:len(ip)] == ip, (p, full)
        seqs.append((il, len(ip)))
    print(f"{n_train} training sequences: {kinds_n}; {STEPS} steps")

    # ---- protect items: the ORIGINAL model's final state at its own answers
    ptexts = []
    PROTECT = {"add_2digit": 200, "add_3digit": 150, "sub_2digit": 200, "mul_2x1digit": 120, "successor": 100, "larger_2digit": 120, "parity": 60,
               "mul_1digit": 40, "add_1digit": 40, "first_letter": 60, "last_letter": 60, "count_letters": 40}
    for task, k in PROTECT.items():
        its = tr.fresh_items(bench, task, k, seed=62)
        prompts = [ev.make_prompt(bench[task]["shots"], it) for it in its]
        outs = [ev.first_line(x) for x in ev.generate(model, tok, prompts, max_new_tokens=8)] if prompts else []
        for p, o_ in zip(prompts, outs):
            for k_ in (range(len(o_) + 1) if o_.isdigit() else (0, len(o_))):
                ptexts.append(p + " " + o_[:k_])
    kinds = [lambda: (r.randint(2, 9), r.randint(2, 9)), lambda: (10 * r.randint(1, 9), 10 * r.randint(1, 9)), lambda: (r.randint(11, 99), 10 * r.randint(1, 9)),
             lambda: (r.randint(11, 99), r.randint(2, 9)), lambda: (r.randint(101, 199), r.randint(2, 9)), lambda: (10 * r.randint(2, 18), r.randint(2, 18)),
             lambda: (100 * r.randint(1, 9), 100 * r.randint(1, 9)), lambda: (r.randint(101, 999), 100 * r.randint(1, 9)), lambda: (r.randint(2, 9), r.randint(11, 99))]
    inv = []
    for f in kinds:
        ps = [f() for _ in range(34)]
        sh, ps = ps[:4], ps[4:]
        inv += ["".join(f"Q: What is {x} + {y}?\nA: {x + y}\n\n" for x, y in sh) + f"Q: What is {a} + {b}?\nA:" for a, b in ps]
        inv += ["".join(f"{x} + {y} = {x + y}\n" for x, y in sh) + f"{a} + {b} =" for a, b in ps]
    outs = [ev.first_line(x) for x in ev.generate(model, tok, inv, max_new_tokens=6)]
    for p, o_ in zip(inv, outs):
        o_ = o_.strip()
        for k_ in (range(len(o_) + 1) if o_.isdigit() else (0,)):
            ptexts.append(p + " " + o_[:k_])
    for ln in [s for s in tx.GENERAL.split("\n") if s.strip()]:
        ids_ = tok(ln)["input_ids"]
        ptexts += [tok.decode(ids_[:k_]) for k_ in range(6, len(ids_), 5)]

    @torch.no_grad()
    def final_states(texts, batch=100):
        res = []
        for c in range(0, len(texts), batch):
            ids, att, _ = iv.pad_left(tok, texts[c:c + batch])
            res.append(model.model(input_ids=ids, attention_mask=att).last_hidden_state[:, -1].cpu())
        return torch.cat(res)
    Rp = final_states(ptexts)
    prot = [(tok(t_)["input_ids"], r_) for t_, r_ in zip(ptexts, Rp)]
    scale = ((Rp - Rp.mean(0)) ** 2).sum(1).mean().item()
    print(f"n = {n_train} training sequences ({len(seqs)} sequences); {len(prot)} protect items ({time.time()-t0:.0f}s)")

    gen = lambda ps, k: ev.generate(model, tok, ps, batch=50, max_new_tokens=k)  # noqa: E731

    names_all = [nm for nm, _ in model.named_parameters() if ".layers." in nm]
    blk = lambda nm: int(nm.split(".layers.")[1].split(".")[0])  # noqa: E731
    named = dict(model.named_parameters())
    ARMS = [("BLIND", names_all, 1e-5, False), ("BLIND + protect", names_all, 1e-5, True),
            ("MASK attention 11-23 + protect", [nm for nm in names_all if 11 <= blk(nm) <= 23 and "self_attn" in nm], 1e-4, True),
            ("MASK attention 0-23 + protect", [nm for nm in names_all if blk(nm) <= 23 and "self_attn" in nm], 1e-4, True)]

    def train(names, lr, use_prot, steps=STEPS):
        for p_ in named.values():
            p_.requires_grad_(False)
        ps = [named[nm] for nm in names]
        for p_ in ps:
            p_.requires_grad_(True)
        opt = torch.optim.Adam(ps, lr=lr)
        g = torch.Generator().manual_seed(0)
        pad = tok.pad_token_id
        for step in range(steps):
            opt.zero_grad()
            idx = torch.randint(len(seqs), (12,), generator=g).tolist()
            for c in range(0, 12, 6):
                part = [seqs[j] for j in idx[c:c + 6]]
                L = max(len(s[0]) for s in part)
                ids = torch.full((len(part), L), pad)
                att = torch.zeros((len(part), L), dtype=torch.long)
                lab = torch.full((len(part), L), -100)
                for j, (il, npr) in enumerate(part):
                    ids[j, L - len(il):] = torch.tensor(il)
                    att[j, L - len(il):] = 1
                    lab[j, L - len(il) + npr:] = torch.tensor(il[npr:])
                h = model.model(input_ids=ids.cuda(), attention_mask=att.cuda()).last_hidden_state
                sel = (lab[:, 1:] != -100).cuda()
                loss = torch.nn.functional.cross_entropy(model.lm_head(h[:, :-1][sel]), lab[:, 1:].cuda()[sel], reduction="sum") / (sel.sum() * 2)
                loss.backward()
            if use_prot:
                pidx = torch.randint(len(prot), (24,), generator=g).tolist()
                for c in range(0, 24, 12):
                    part = [prot[j] for j in pidx[c:c + 12]]
                    ids, att, _ = iv.pad_left(tok, [x[0] for x in part])
                    st = model.model(input_ids=ids, attention_mask=att).last_hidden_state[:, -1]
                    (((st - torch.stack([x[1] for x in part]).cuda()) ** 2).sum() / scale / 24).backward()
            opt.step()
        for p_ in ps:
            p_.requires_grad_(False)

    q_txt, t_txt = tx.prefix_queries(tok, tx.NUMERIC)
    num = lambda o: (re.match(r"\s*(\d+)", o) or [None, None])[1]  # noqa: E731

    def report(name):
        x = {"canon": {}, "wordings": {}, "no cue": {}, "bench": {}, "inventory": {}}
        okf = lambda o, v: bool(re.search(r"\nA:\s*" + str(v) + r"\s*$", o))  # noqa: E731
        g2 = lambda ps: [o.split("\n\n")[0] for o in gen(ps, 280)]  # noqa: E731
        for k, prs in T.items():
            sub = k.startswith("sub")
            tm, val, wk = (SUB_TRAIN[0], (lambda a, b: a - b), work_sub) if sub else (ADD_TRAIN[0], (lambda a, b: a + b), work_add)
            outs = g2([tm.format(a=a, b=b) + "\nWork:" for a, b in prs])
            x["canon"][k] = [sum(okf(o, val(a, b)) for o, (a, b) in zip(outs, prs)) / len(prs), sum(o.split("\nA:")[0].strip() == wk(a, b) for o, (a, b) in zip(outs, prs)) / len(prs)]
            if k in ("add 3-digit", "sub 3-digit"):
                x[f"example {k}"] = f"{prs[0][0]}, {prs[0][1]} -> {outs[0]!r}"
            if k in ("add 2-digit", "sub 2-digit"):  # no cue: does it start the work line itself, and is the answer right
                o2 = g2([tm.format(a=a, b=b) + "\n" for a, b in prs])
                x["no cue"][k] = [sum(o.lstrip().startswith("Work:") for o in o2) / len(prs), sum(okf(o, val(a, b)) for o, (a, b) in zip(o2, prs)) / len(prs)]
        for grp, tms, key, val in (("add, trained wordings", ADD_TRAIN[1:], "add", lambda a, b: a + b), ("add, HELD-OUT wordings", ADD_HELD, "add", lambda a, b: a + b),
                                   ("sub, trained wordings", SUB_TRAIN[1:], "sub", lambda a, b: a - b), ("sub, HELD-OUT wordings", SUB_HELD, "sub", lambda a, b: a - b)):
            for tm in tms:
                prs = T[f"{key} 2-digit"][:50] + T[f"{key} 3-digit"][:50]
                outs = g2([tm.format(a=a, b=b) + "\nWork:" for a, b in prs])
                o2 = g2([tm.format(a=a, b=b) + "\n" for a, b in prs[:50]])
                x["wordings"][f"{grp} | {tm}"] = [sum(okf(o, val(a, b)) for o, (a, b) in zip(outs, prs)) / len(prs), sum(o.lstrip().startswith("Work:") for o in o2) / 50,
                                                  sum(okf(o, val(a, b)) for o, (a, b) in zip(o2, prs[:50])) / 50]
        # the cue must not be started for questions that are not sums
        oth = []
        for task in ("larger_2digit", "successor", "mul_1digit", "first_letter"):
            its = bench[task]["dev"][:30]
            o2 = gen([f"Q: {it['prompt']}\n" for it in its], 12)
            oth.append((task, sum(o.lstrip().startswith("Work:") for o in o2) / len(its)))
        x["starts work on other tasks"] = dict(oth)
        for task in ("add_2digit", "add_3digit", "sub_2digit", "mul_1digit", "mul_2x1digit", "larger_2digit", "successor", "first_letter", "last_letter"):
            p = bench[task]
            outs = [ev.first_line(o_) for o_ in ev.generate(model, tok, [ev.make_prompt(p["shots"], it) for it in p["dev"]], max_new_tokens=8)]
            x["bench"][task] = sum(o_ == it["answer"] for o_, it in zip(outs, p["dev"])) / len(outs)
        ri = random.Random(7)
        for kname, f in (("digit + digit", lambda: (ri.randint(2, 9), ri.randint(2, 9))), ("tens + tens", lambda: (10 * ri.randint(1, 9), 10 * ri.randint(1, 9))),
                         ("2-digit + digit", lambda: (ri.randint(11, 99), ri.randint(2, 9))), ("2-digit + tens", lambda: (ri.randint(11, 99), 10 * ri.randint(1, 9)))):
            ps_ = [f() for _ in range(104)]
            sh, ps_ = ps_[:4], ps_[4:]
            hq = "".join(f"Q: What is {u} + {v}?\nA: {u + v}\n\n" for u, v in sh)
            he = "".join(f"{u} + {v} = {u + v}\n" for u, v in sh)
            oq = [ev.first_line(o).strip() for o in gen([hq + f"Q: What is {a} + {b}?\nA:" for a, b in ps_], 6)]
            oe = [ev.first_line(o).strip() for o in gen([he + f"{a} + {b} =" for a, b in ps_], 6)]
            x["inventory"][kname] = [sum(o == str(a + b) for o, (a, b) in zip(oo, ps_)) / 100 for oo in (oq, oe)]
        x["text"] = iv.score_last(model, tok, q_txt, t_txt, batch=200)["logp"]
        out.setdefault("arms", {})[name] = x
        print(f"  {name}")
        print("     with the cue, trained wording (answer right / whole work exact): " + "   ".join(f"{k} {100*v[0]:.0f}/{100*v[1]:.0f}" for k, v in x["canon"].items()))
        print("     NO cue (starts 'Work:' itself / answer right): " + "   ".join(f"{k} {100*v[0]:.0f}/{100*v[1]:.0f}" for k, v in x["no cue"].items())
              + "   | starts work on other tasks: " + "  ".join(f"{k} {100*v:.0f}" for k, v in x["starts work on other tasks"].items()))
        for k, v in x["wordings"].items():
            print(f"       {k[:112]:112s} cue: {100*v[0]:3.0f}   no cue: starts {100*v[1]:3.0f}, right {100*v[2]:3.0f}")
        print("     plain mode, benchmark (dev): " + "  ".join(f"{t} {100*v:.1f}" for t, v in x["bench"].items()) + f" | numeric text {x['text']:+.3f}")
        print("     small sums, question/equation: " + "   ".join(f"{k} {100*v[0]:.0f}/{100*v[1]:.0f}" for k, v in x["inventory"].items()))
        print(f"     e.g. {x['example add 3-digit']}")
        print(f"     e.g. {x['example sub 3-digit']}", flush=True)
        with open(f"results/exp066_partial_{n_train}.json", "w") as f:
            json.dump(out, f)

    if 0 in which:
        report("original")
    os.makedirs(f"{KEEP}/exp066", exist_ok=True)
    for ai, (name, names, lr, use_prot) in enumerate(ARMS):
        if ai not in which:
            continue
        tr.restore(model, base)
        t1 = time.time()
        train(names, lr, use_prot)
        print(f"  [{name}: {time.time()-t1:.0f}s]")
        report(name)
        if ai == 2:
            torch.save(tr.difference(model, base), f"{KEEP}/exp066/broad_n{n_train}_s{STEPS}.pt")
    with open(f"{KEEP}/exp066/README.md", "w") as f:
        f.write("exp066 (2026-12-14): trained-minus-ORIGINAL difference, attention 11-23 + protect items: the loop work line for\n"
                "additions (nine wordings, 1-4 digits) and subtractions through the nines' complement, cue written by the model in\n"
                "half the sequences. Made by scripts/exp066_broad_workline.py <model> [n] [steps].\n")
    tr.restore(model, base)
    os.makedirs("results/exp066", exist_ok=True)
    with open(f"results/exp066/n{n_train}_s{STEPS}.json", "w") as f:
        json.dump(out, f)
    print(f"\ngpu peak {torch.cuda.max_memory_allocated()/2**30:.2f} GB, "
          f"ram peak {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20:.2f} GB, {time.time()-t0:.0f}s")
    print("DONE")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback
        traceback.print_exc()
        print("FAILED")
        sys.exit(1)
