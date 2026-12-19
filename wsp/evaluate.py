"""Score a model on the frozen benchmark (bench/v1).

Format: 4 worked examples in plain text, then the question; greedy decoding; the answer is
the first line the model writes after "A:"; exact match, case kept.

Two numbers per task:
  acc      share answered exactly right.
  logp     mean log-probability the model gives the right answer (teacher-forced, summed
           over the answer's tokens). Smooth, so it moves before accuracy does: useful for
           telling whether an edit pushed in the right direction.

`evaluate(model, tok, ...)` takes a loaded model, so an edited model is scored the same way
in the same process. Runs on gpu-server only.
"""
import collections
import json
import os

import torch

BENCH_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "bench", "v1")


def load_bench(bench_dir=BENCH_DIR):
    with open(os.path.join(bench_dir, "bench.json")) as f:
        return json.load(f)


def load_model(model_id, dtype=torch.float16):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    revision = "12fd25f77366fa6b3b4b768ec3050bf629380bac" if model_id == "HuggingFaceTB/SmolLM2-135M-Instruct" else None
    tok = AutoTokenizer.from_pretrained(model_id, revision=revision)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype, revision=revision).cuda().eval()
    return model, tok


def make_prompt(shots, item):
    head = "".join(f"Q: {s['prompt']}\nA: {s['answer']}\n\n" for s in shots)
    return head + f"Q: {item['prompt']}\nA:"


def first_line(out):
    return out.strip().split("\n")[0].strip()


@torch.no_grad()
def generate(model, tok, prompts, batch=50, max_new_tokens=16):
    outs = []
    for i in range(0, len(prompts), batch):
        enc = tok(prompts[i:i + batch], return_tensors="pt", padding=True).to(model.device)
        gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                             pad_token_id=tok.pad_token_id)
        outs += tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    return outs


@torch.no_grad()
def answer_logprob(model, tok, prompts, answers, batch=50):
    """Log-probability of ' <answer>' following each prompt, summed over the answer tokens."""
    res = []
    for i in range(0, len(prompts), batch):
        p_ids = [tok(p)["input_ids"] for p in prompts[i:i + batch]]
        a_ids = [tok(" " + a, add_special_tokens=False)["input_ids"] for a in answers[i:i + batch]]
        full = [p + a for p, a in zip(p_ids, a_ids)]
        L = max(map(len, full))
        ids = torch.full((len(full), L), tok.pad_token_id)
        att = torch.zeros((len(full), L), dtype=torch.long)
        for j, f in enumerate(full):  # left pad
            ids[j, L - len(f):] = torch.tensor(f)
            att[j, L - len(f):] = 1
        logits = model(input_ids=ids.to(model.device), attention_mask=att.to(model.device)).logits
        lp = torch.log_softmax(logits.float(), -1)
        for j, a in enumerate(a_ids):
            n = len(a)
            pos = torch.arange(L - n - 1, L - 1)
            res.append(lp[j, pos, torch.tensor(a)].sum().item())
    return res


def _diff(pred, ans):
    try:
        return int(pred) - int(ans)
    except ValueError:
        return None


def evaluate(model, tok, bench=None, split="dev", tasks=None, keep_rows=True):
    """Return {"tasks": {name: {...}}, "rows": [...]} for the chosen split."""
    bench = bench or load_bench()
    result, rows = {}, []
    for name, parts in bench.items():
        if tasks and name not in tasks:
            continue
        items = parts[split]
        prompts = [make_prompt(parts["shots"], it) for it in items]
        outs = [first_line(o) for o in generate(model, tok, prompts)]
        logps = answer_logprob(model, tok, prompts, [it["answer"] for it in items])
        hits = [o == it["answer"] for o, it in zip(outs, items)]
        by_tag = collections.defaultdict(list)
        diffs = collections.Counter()
        for it, o, h in zip(items, outs, hits):
            for t in it["tags"]:
                by_tag[t].append(h)
            if not h:
                d = _diff(o, it["answer"])
                diffs[d if d is not None else "not a number"] += 1
        result[name] = {
            "n": len(items),
            "acc": sum(hits) / len(items),
            "logp": sum(logps) / len(logps),
            "by_tag": {t: {"n": len(v), "acc": sum(v) / len(v)} for t, v in sorted(by_tag.items())},
            # for numeric tasks: the most common (model answer - right answer) among misses
            "miss_diffs": [[str(k), v] for k, v in diffs.most_common(6)],
        }
        if keep_rows:
            rows += [{"task": name, "prompt": it["prompt"], "answer": it["answer"], "tags": it["tags"],
                      "output": o, "correct": h, "logp": lp}
                     for it, o, h, lp in zip(items, outs, hits, logps)]
    return {"tasks": result, "rows": rows}


def print_table(result, title=""):
    if title:
        print(title)
    for name, r in result["tasks"].items():
        tags = "  ".join(f"{t} {100*v['acc']:.0f}% (n={v['n']})" for t, v in r["by_tag"].items()
                         if not t.startswith("len"))
        print(f"  {name:14s} acc {100*r['acc']:5.1f}%  logp {r['logp']:7.2f}  n={r['n']:3d}   {tags}")
        if r["miss_diffs"] and r["miss_diffs"][0][0] != "not a number":
            print(f"  {'':14s} misses by (answer given - right answer): "
                  + ", ".join(f"{k}: {v}" for k, v in r["miss_diffs"]))
