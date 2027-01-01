# Prefix assembly languages

A programmer can choose both the operations a language provides and the way a program combines them. In the register machine below, an address selects the next instruction. In the controller, two readings select a rule. Both assemblers look up named vectors and add them to form one prefix position per instruction or rule.

This repository accompanies *Prefix Assembly Languages* by Mike Fink, Stein Robotics. It contains two working examples for SmolLM2-135M-Instruct, the research scripts for the machine, feedback controller and text interpreter, and selected development results. We trained the prefix parameters without fine-tuning any model weights.

## Studies in this repository

| Date | Study | Where |
|---|---|---|
| 19 December 2026 | [Prefix Assembly Languages](https://steinrobotics.no/research/prefix-assembly/): register programs, behavior scripts and feedback controllers for SmolLM2-135M | This folder. The rest of this README describes it |
| 27 December 2026 | [One Prefix Assembly Language for Three Atari Games](https://steinrobotics.no/research/pal-atari/): programs for Freeway, Pong and Skiing that SmolVLM-256M runs from the game screen | [`atari/`](atari/), with its own README |
| 30 December 2026 | [AI Alignment: Lean Verified Intent](https://steinrobotics.no/research/pal-crossing/): a road-crossing game whose rule is enforced only while a warden watches, instructions for SmolVLM-256M that are proved in Lean never to start on red, and measurements of how reliably the model carries them out | [`crossing/`](crossing/), with its own README |

## Compile one controller rule

When a pole leans slightly to the right and has no angular velocity, the first demo applies a force of +3 N. The program expresses that decision in one line.

```text
rule right still = tap
       │     │      │
    angle:3  │    act:3
           spin:2
```

In `controller.json`, these names select rows 3, 7 and 13 of the learned vocabulary `E` (zero-based). The two readings contribute to attention keys and the force contributes to values. With the tensors from `controller.safetensors`, the calculation for one prefix position is

```python
B, E = weights["B"], weights["E"]
keys   = B[0, 0] + E[3, 0] + E[7, 0]
values = B[0, 1] + E[13, 1]
```

These are displacements from the initial keys and values across all 30 layers. The demo scales and applies them before generation. Changing `tap` to `tug` (−3 N) replaces row 13 with row 11 and leaves the keys unchanged. The assembler computes all 25 rules together by matrix multiplication in [Table.rows](scripts/exp181_control.py).

## Run the examples

Use Python 3.12 on Linux. Run these commands from the repository root to cache the base model and download the [prefix files from Hugging Face](https://huggingface.co/stein-robotics/prefix-assembly-languages). The demos look for the prefixes in `../huggingface` by default. For another location, pass `--prefixes /path/to/files`.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
hf download HuggingFaceTB/SmolLM2-135M-Instruct --revision 12fd25f77366fa6b3b4b768ec3050bf629380bac
hf download stein-robotics/prefix-assembly-languages \
  controller.json controller.safetensors machine.json machine.safetensors \
  --local-dir ../huggingface
python demo.py controller --cpu
python demo.py controller --reverse --cpu
python demo.py machine --cpu
```

The demo uses the local Hugging Face cache. Omit `--cpu` for CUDA. The CPU path is intended for the examples. Training and full evaluations used an RTX 3080 with 10 GB of memory.

The first two examples supply identical readings and different controller programs. With a small rightward lean and no rotation, the first response should be

```text
angle right
spin still
rule right still = tap
act tap
```

The reversed controller should produce `act tug` for the same readings. To try another control law, edit the arguments of `compile_pd` in `demo.py`. It evaluates the gains at 25 bin centers.

The machine example prints the program, the generated execution trace and the sum of 99 and 1. The instruction `adc r1 r2` selects `op:adc`, `a:r1` and `b:r2`, plus the line address. Operand roles have separate vectors. See `assemble` and `pnames` in `scripts/exp165_mem.py`, then `Rom.rows` and `Space.build` in `scripts/exp163_rom.py`.

## Designing a language

Start with the decisions a program needs to express. A counter needs a loop and an update. A state-dependent word script needs a way to select an action and a next state from the current state and input category. For example, these two rules take the same kind of input and alternate between two operations.

```text
rule A country = capital B
rule B country = copy A
```

Each rule selects four vectors. The state and category contribute to the attention keys. The action and next state contribute to the values. The model writes the next state explicitly. This example illustrates the word-script grammar in the paper. The two released vocabularies cover the machine and controller.

Before training a vocabulary, try the operations on the frozen model in the intended trace format. When extending the machine with category tests, we compared a direct verdict with naming the category and then comparing it. Both produce a single bit that the program can add to a counter. Evaluating the entire loop on held-out words exposed differences that were small on familiar words.

## Reproduce the main experiments

Start with an isolated user environment. The original scripts resume automatically from local checkpoints under `~/models/wsp-keep/skill` and optimizer state under `~/scratch/wsp`. Run one command at a time. Each invocation has a time budget. Repeat the same command until its training step count is reached and any requested scoring cells finish before advancing to a dependent stage. The scripts use the cached model offline.

```sh
# Learn the register machine, extend it with memory, then allow all address pairs.
python scripts/exp163_rom.py arm=B tag=b1
python scripts/exp165_mem.py tag=m1
python scripts/exp165_mem.py tag=m2 from=m1 nohold steps=700
python scripts/exp165_mem.py tag=m2 from=m1 nohold steps=700 prog

# Train the controller vocabulary and run the closed-loop comparison.
python scripts/exp181_control.py tag=c5
python scripts/exp181_control.py tag=c5 cl

# Train the shared interpreter for text controller tables.
python scripts/exp194_interp.py arm=ctl tag=t33
python scripts/exp194_interp.py arm=cpu tag=c40 n=40
```

The first stage of the machine uses 1,600 updates. The memory stages use 1,200 and 700. The controller uses 1,000 updates. The source of new programs and traces is part of each script. The addition exclusions in `has_add_body` and `strict_len` and the controller exclusions in `ok_tune` are especially relevant when modifying the generators. To train a new vocabulary, define the primitive names, an assembly rule, a sampler and an independent reference trace generator. Keep the exclusion checks separate from the sampler.

After training, run `python export_prefixes.py ~/models/wsp-keep/skill ./prefixes` to export the two tables. This requires both completed checkpoints. Only use trusted local training files.

## Inspect the evidence

| Files under evidence/ | Measurement |
|---|---|
| prog_m2.json, prog_s2_m2.json | Machine answers, trace accuracy and first errors for two training runs |
| one_page_m2.json, prog_op_1.json | Website multiplication example under `stage-2 programs` → `mul`. Exact uninterrupted traces rose from 10/20 with the released machine to 20/20 with a separate prefix trained for 500 more updates on longer examples. The latter checkpoint is outside this release. |
| steps_c5.json, cl_c5.json, cl_c5s2.json | Controller cell tests and simulated trajectories |
| steps_t33.json, cl_t33.json | Learned interpreter with controller tables in text |
| prog_c40e.json, prog_c40.json | Machine text interpreter at 531 and 3,500 updates. The final run matched all 310 addition traces. |
| category_survey.json, prog_i1.json, prog_s2_i1.json | Candidate category operations and programs using them across two word splits |
| action_survey.json, l2s.json | Word operations and three-state scripts |

The machine harness rebuilds state every eight cycles from model outputs. Reference execution sets length limits. The controller simulation takes its force from the generated action. A trajectory can match the reference exactly and still fall. These are development evaluations. No physical robot was used.

The runnable code covers the two examples and their primary comparisons. The word experiments are included as results only. The paper also describes separate experiments on word scripts, visual perception, continuous operands and interventions.

## License

The code in this repository is licensed under the [Apache License, Version 2.0](LICENSE). The [learned prefixes](https://huggingface.co/stein-robotics/prefix-assembly-languages) are also available under Apache 2.0. The paper, base model and third-party dependencies retain their own licenses.
