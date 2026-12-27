# One Prefix Assembly Language for Three Atari Games

Michael Fink · Stein Robotics · 27 December 2026

This folder holds short programs that play the Atari games Freeway, Pong and Skiing, and the code with which a vision-language model runs them. The programs are written in one prefix assembly language (PAL). The model is [SmolVLM-256M-Instruct](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct), with 256 million parameters. Its weights are unchanged. It receives the whole game screen, carries out the program line by line in text, and names a button.

In Freeway the model with our program makes 27.6 crossings a game. Always moving up makes 21.8, and a published human average is 29.6. In Pong it wins 299 of 588 points (50.9%) in 24 games, 16 of which reached our frame limit. We found no clear advantage over following the ball with its true position, which takes up to 48.2%. Standing still takes 6.3%, and two published human scores correspond to about 64% and 77%. In Skiing we reused the same vectors on one familiar course, where the program was also written and tested. The model finished all 24 runs, and 23 scored above pressing nothing.

You can read the programs and the model's recorded decisions, and recompute every table of results from the recorded games without a GPU. With an NVIDIA GPU you can let the model play. From a clean copy we have tested the opening of each game against the recorded games.

The code accompanies the paper [One Prefix Assembly Language for Three Atari Games](https://steinrobotics.no/research/pal-atari/paper.pdf) (draft PDF) and its [web page](https://steinrobotics.no/research/pal-atari/). The trained vectors are on [Hugging Face](https://huggingface.co/stein-robotics/prefix-assembly-languages/tree/main/atari). The first study in this repository, [Prefix assembly languages](../README.md), covers programs without pictures.

## How a program reaches the model

A PAL is a small programming language whose lines are turned into vectors in front of a model's input. This line adds 3 to the number stored under the name `wu` and stores the result under `q1u`:

```
add q1u wu 3
```

A named number is called a cell. A cell can also hold `none`. We trained vectors for each operation, for each number, and for each name in each role it can have in a line. To load a program, Python looks up the vectors of each line and adds them. The sum becomes one prefix token, which the model consults like a word it has read.

A second kind of line, a look, asks where something is on the screen:

```
look yellow small rows p1t p1u q1t q1u cols 2 0 2 6
```

It asks for a small yellow thing inside a box. The box is given by its top, bottom, left and right, two digits each, in steps: 80 steps make a side of the picture, and one step is 2 of the game's pixels across and 2.6 down. Here the columns run from step 20 to 26. The rows stand in cells, tens (`t`) and units (`u`) apart. The look for Pong's ball has no box. Python places the vectors of a look in ten extra tokens beside the picture's own, in five layers of the model's image encoder. The model answers with the position as digits, or with `none`.

**Who does what.** The program says where to look, what to compute and which button follows. The model carries it out: it answers the looks, does the sums, follows the jumps and writes the number of a button. Python presses that button; one number stands for none.

A decision is one choice of a button. For it the model writes one or more pages, each a stretch of text written from start to finish. Only the cells named in the program's `save` lines pass to the next page.

**What was trained.** The vectors were trained on scenes and programs made by a generator, and on no frame of a game. One set of vectors runs all three programs. The games still influenced the work. We chose the vectors on recorded frames of Freeway and Pong and by Python's estimate of the Freeway score (see Results), and not on frames of Skiing. The programs encode the strategies. We used Claude Code to write them, and SmolVLM executes them during play. They were not learned, and SmolVLM did not generate them. We developed each on its game. When the model failed on material from a game, we changed the generator. Before play Python gives every line and cell a random word as its name. We tried 24 sets of names a game on recorded decisions and kept the best.

## The programs

They are in `writeup/one-machine/programs/`. The games run at 60 frames a second.

| File | Lines | Pages a decision | A decision lasts |
|---|---|---:|---:|
| `freeway-way.pal`, the Freeway program | 263: `hen` finds the chicken, `see` finds the cars, `decide` chooses to go or wait | 3 | 4 frames |
| `freeway-lanecut-lines.pal`, the first version that the model played | 256 | 3 | 4 frames |
| `pong-save-whole.pal`, the Pong program | 56 as written. Python expands compound ones, such as `CLAMP` (hold a value between two bounds), into the 92 that the model runs | 1 | 2 frames |
| `skiing.pal`, the Skiing program | 91 | 1 | 8 frames |

The two Freeway versions differ by eleven lines. Seven new lines set a car's measured movement to zero when it points against the direction of its lane:

```
# the cars above row 40 go left, the ones below it right
L6: add t kt -3
jpos t W1
jnot drift W3
set drift 0
jnot drift W3
W1: jpos drift W3
set drift 0
```

`kt` holds the first digit of the lane's row, in steps, and `drift` the movement, positive to the right. `jpos x L` jumps to the line labelled `L` if `x` is above zero, and `jnot x L` jumps if it is not. `W3` labels the line after these seven. The second `jnot drift W3` always jumps, because `drift` is then zero.

One further line passes `kt` to page `decide`. Three lines widen a margin from 8 of the game's pixels to 9.

## Read one decision

The folder `writeup/atari/artifacts/` shows what the model writes.

| File | What it shows |
|---|---|
| `freeway-turn-labelled.md`, `pong-turn-labelled.md` | One full decision of each game, with our sentence over each part that says what it works out |
| `*-turn.txt`, `*-turn-frame.png` | The same text alone, with the random names, and the frame the model looked at |
| `*-turn-key.md` | Which game and frame it was, where things truly were, and which words Python put in |
| `*-play.gif` | Recordings of play, among them 25 seconds of Freeway and 11 seconds of Pong |
| `pong-lock.gif` | 8 seconds of Pong's paddle stuck at the top wall |
| `pong-rows.txt` | The 92 lines into which Python expands Pong's program |
| `programs.md`, `parts.md` | Counts of lines and looks, and how often sums and saved cells are right, given what the model had read |

Our logs do not keep the model's text, so the model wrote both decisions again from the same frames and saved cells. Both agree with the log in every answer and in the button.

## Results

The tables say who played. "Python" is a conventional program with a simple strategy. "Python, true positions" is a conventional program that carried out our program with positions taken from the game's own colors.

Errors in brackets are standard errors over games. Differences were computed before rounding, so subtracting rounded figures can give another last digit. A starting point fixes the opening frames and the emulator's random repeats of the last button.

The human figures are from [DQN Zoo](https://github.com/google-deepmind/dqn_zoo/blob/master/dqn_zoo/atari_data.py), a collection of game-playing agents. The lower one for Pong is from the 2015 Nature paper on the agent DQN. They were measured under other rules, so they are landmarks only.

**The prompted model** is SmolVLM as downloaded, without vectors or a program. It got the screen and a question that asked for one of three buttons. The four phrasings a game are ours, without examples or tuning on the score. A variant is one phrasing with one form of the picture and one way of reading the answer. Variants with the whole screen as one picture that never moved on 200 recorded frames were not played and count as pressing nothing. Several that vary their button were not played either, and nothing is known of their play.

### Freeway

**Our program makes 27.58 crossings a game, against 21.83 for always moving up.** Rows with an error in brackets are 12 whole games from the same 12 starting points.

| Player | Played by | Crossings a game |
|---|---|---:|
| SmolVLM prompted in plain text, the four variants played | prompted model | 0 in all 38 games |
| Always up | Python | 21.83 (0.44) |
| First version the model played | the model | 26.75 (0.37) |
| **Our program** | **the model** | **27.58 (0.48)** |
| The same first version | Python, true positions | 29.75 (0.18) |
| Published human average | human | 29.6 |

One phrasing numbers the buttons, and 3 is UP. With the whole screen as one picture, the prompted model's free answer to it was "Answer: 3." on all 200 recorded frames. By a rule fixed beforehand the first word has to name the button, so this counts as none. Read as UP, it would make 21.83 crossings.

These 12 games alone do not show that the second version is better: the difference is 0.83 (0.72). We had picked it from 16 programs on 24 other starting points. We then had Python play both versions from 144 starting points, 132 of them new. At each look Python drew an answer the model had given in a similar situation in its games with the first version, errors included. The second version gained 1.48 (0.20) crossings.

**Against prompted Claude models, over the first 900 frames only.** That is about 15 seconds of each game, from the same 12 starting points. Our program averaged 2.58 (0.15) crossings, Claude Opus 5.6 3.08 (0.19), Claude Sonnet 5.6 2.92 (0.23), Claude Sonnet 5.5 2.50 (0.23) and Claude Sonnet 5 1.83 (0.21). Always moving up made 1.83 (0.24). The viewing conditions differed. Our model saw a new frame at every decision and followed a program for this game. Claude got the rules without a strategy, saw three recent frames a turn and could choose up to ten decisions at once. Opus 5.6 and Sonnet 5.6 averaged more than our program, but the estimates are imprecise, and these short runs leave the order over full games open.

### Pong

**Our program takes 50.9% of the points, with no clear advantage over following the ball's row.** The model played 24 games and won 299 points to 289. Python played 48 in each of its rows, and the model used the first 24 of those starting points. The last two columns give the model's share less the share in that row, in percentage points: over all games, then over the 24 shared starting points. A follower moves toward the ball's row unless the ball is within its dead zone, a range of pixels around the paddle's middle.

| Player | Played by | Share of points, % | Model less it | On the same 24 starts |
|---|---|---:|---:|---:|
| SmolVLM prompted in plain text, the four variants played | prompted model | 0.0, all 42 games lost 21 to 0 | +50.9 (2.8) | |
| SmolVLM prompted in plain text, variants that never move | not played | counted as 6.3 (3.5) | +44.5 (4.5) | |
| Always up | Python | 0.0 | +50.9 (2.8) | +50.9 (2.8) |
| Random button | Python | 1.6 (0.4) | +49.3 (2.8) | +48.9 (2.8) |
| Standing still | Python | 6.3 (3.5) | +44.5 (4.5) | +42.3 (5.5) |
| Follows the ball's row, dead zone 3 pixels above and 2 below | Python | 45.4 (2.4) | +5.5 (3.7) | +1.7 (1.7) |
| The same, with reading errors drawn from the model's answers | Python | 45.2 (2.6) | +5.7 (3.8) | +2.9 (1.8) |
| Follows the ball's row, dead zone 8 | Python | 47.9 (1.0) | +3.0 (3.0) | +1.9 (3.2) |
| Follows the ball's row, no dead zone | Python | 48.2 (1.9) | +2.6 (3.4) | −0.3 (1.7) |
| **Our program** | **the model** | **50.9 (2.8)** | | |
| Our program | Python, true positions | 75.7 (1.4) | −24.9 (3.1) | −25.6 (2.7) |
| Published human averages, two sources | human | 64 and 77 | −13 and −26 | not matched |

Three of the four followers are given the true positions. The human shares are our conversion of published scores: 9.3 is taken as 21 points to 11.7, and 14.6 as 21 to 6.4.

We stopped the model's games at decision 21,200, which is frame 42,400, a limit fixed beforehand, and Python's at frame 65,100. The points up to there count. Eight of the model's 24 games finished, and it lost all eight. It was ahead in 14 of the 16 that were stopped.

**88 of the 289 points lost, and none of the points won, fell while the paddle was stuck at the top wall.** In nearly all of these cases most of the paddle is hidden. The model mostly answers `none` when asked for it. For a thing that is not found, the program calls for no button. The paddle then stays where it is, and the next answer is usually `none` again. We call it a stall when the paddle does not move for 100 decisions or more. There were 27. The 25 at the top wall fell in 12 of the 24 games and hold all 88 points. Outside the stalls the model took 59.8% of the points. This describes the rest of play and does not predict what a repaired program would score. We do not know why the half-hidden paddle is not found. The fault is not repaired here, and we have tested no remedy.

### Skiing

We reused the same vectors for Skiing, which has a single course. The program was written and tested on that course, so this is not a test on a game unseen in our work. The result is exploratory, because we changed our stopping rule, as described below.

A skier goes down a slope through gates, each a pair of flags. The score is minus the time in hundredths of a second, less 500 for each gate missed, so higher is better. The model played 24 whole games. Python played 48 in each of its rows, on other starting points.

| Player | Played by | Score |
|---|---|---:|
| SmolVLM prompted in plain text, the five variants played | prompted model | none of 60 games finished; counted as −30,000 |
| SmolVLM prompted in plain text, the two variants that never name a button | not played | counted as pressing nothing, −9,013 |
| Always left, or always right | Python | −30,000, never ends |
| Random button | Python | −17,035 (255) |
| Nothing pressed | Python | −9,013 (0) |
| **Our program** | **the model** | **−6,036 (300)** |
| Our program | Python, true positions | −4,570 (14) |
| Published human average | human | −4,336.9 |

All 24 games finished, and 23 scored above pressing nothing. We stopped the prompted model's games after 800 decisions and counted them by a rule fixed before play. One phrasing with the whole screen as one picture named RIGHT on all 200 recorded frames. It was not played and counts as −30,000. The variants with the picture cut into tiles were not played, and three of them change their button often.

The model is 1,466 (300) below its program with the true positions. The model misses 2.08 gates a game, against 1.0 with the true positions, which is about 540 points of penalty. The skier stands still in 7.7% of the decisions, about 390 points of time a game. That counts every stand, also the 39 that the program's own lines end after nine decisions. One stand lasted 203. These counts do not divide up the whole difference. Every game misses the last gate, with the true positions too, because its flags are red and the program asks for blue ones.

We had planned to stop if the model, asked for a flag on recorded frames, answered `none` or a place far from it in more than 16% of looks. It did so in 20.5% (105 of 512); 60 of the 105 lay between a gate's two flags, a case the rule had not foreseen. We went on, with the program unchanged, after we had seen the estimate in the next table.

### Estimates made before the model played

Python played a program with drawn reading errors. The errors come from the model's own games in Freeway (12, first version) and Pong (12 short ones), and for Skiing from looks asked alone on 560 recorded frames. The estimate we relied on was close in Freeway and Skiing and wrong in Pong.

| Game | Estimate | The model then scored |
|---|---:|---:|
| Freeway, second version, crossings | 27.75 (0.39) | 27.58 (0.48) |
| Skiing, score | −6,300 (137) | −6,036 (300) |
| Pong, the estimate we used, % of points | 73.4 (1.5) | 50.9 (2.8) |
| Pong, our first estimate, which we had set aside | 54.4 (3.5) | 50.9 (2.8) |

For Freeway we had written down 28.2 before play; 27.75 was computed for the 12 starting points. Its errors had been shaped in eight trials on the model's games from the same points. A simpler estimate, made before the first version was played, gave 25.50 (0.40) against 26.75.

For Pong we had asked for an estimate 10 percentage points and three standard errors above the best follower. The first was 6.2 (3.7) above it, and showed the paddle stuck at the top wall. We took this for a fault of the estimate, changed it, and then met the target. The model showed the same fault.

## Recompute the tables

This needs Python 3.12 or later and no packages, GPU, model or emulator. Run the commands from this folder, `atari/`.

```sh
# All three games: the model, the prompted model, the simple strategies, the estimates and the rates
python3 scripts/wrapup_numbers.py

# One block of it alone: freeway, pong, pong_long, bare (the prompted model), skiing or rest
python3 scripts/wrapup_numbers.py bare

# Freeway, played by Python: the two versions in 144 games. Then, on 24 starting points with three games each,
# what each kind of reading error costs, and the 16 programs tried. The numbers are the first starting point and how many
python3 scripts/exp315_gate.py table gate 32100 144 old:
python3 scripts/exp315_gate.py table dev 32000 24 old:

# Freeway: the hits by cars, counted by lane and by cause, first version, then second
python3 scripts/exp315_hits.py
python3 scripts/exp315_hits.py results/exp315/e315play.json results/exp315/replay-new.json

# Pong: the model's 24 games of the table, then each stall
python3 scripts/exp316_report.py e316pong
python3 scripts/exp316_locks.py e316pong

# Pong: 12 earlier games, stopped at frame 4,000
python3 scripts/exp309_report.py results/exp309/e309pongc.json

# Skiing: which look led to a wrong button, then how the model read recorded frames (x fills an unused place)
python3 scripts/exp317_report.py x
python3 scripts/exp317_gate.py x table

# How well the vectors read and write outside play: before, halfway through and after the last training stage
python3 scripts/exp307_table.py step0 step1500 step3000

# Freeway against prompted Claude models over the first 900 frames, from the kept buttons and scores
python3 scripts/freeway_by_hand_table.py
```

These names stand in the output:

| In the output | Meaning |
|---|---|
| `old:` and `way-m9:` | First and second version of the Freeway program, played by Python with drawn reading errors |
| `find`, `keep`, `way`, `m9` and the like | The other Freeway programs tried |
| `follow0`, `follow3`, `follow8` | Follows the ball's row. The number is the dead zone. `follow3-log` has drawn reading errors |
| `exact` | Our program, played by Python with the true positions. In Freeway this is the first version |
| `log`, `fine` | The Pong program with drawn reading errors: the estimate we used, and the first one. `log5` and `harsh5` add one step of error in 5% of the looks at the ball |
| `drawn` | The Skiing program with drawn reading errors |
| `one-B-free` and the like | A variant of the prompted model. Picture: `one`, `two` (with the frame before) or `tiles`. Phrasing: A to D. The button is the answer's first word (`free`) or the most probable of the three (`forced`) |
| stand, lock | A stall |

## Let the model play

You need Linux and an NVIDIA GPU. We used an RTX 3080 with 10 GB of memory and Python 3.12. The Atari emulator is the package `ale-py`. Version 0.12.1 contains the three game files, and the scripts load them from there.

```sh
git clone https://github.com/Stein-Robotics/prefix-assembly-languages
cd prefix-assembly-languages/atari
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
hf download HuggingFaceTB/SmolVLM-256M-Instruct --revision d039ab0d4b9311b617e8ffec1d06c8464364aeb3 --exclude "onnx/*"
hf download stein-robotics/prefix-assembly-languages --include "atari/*" --local-dir prefix
export PAL_PREFIX="$PWD/prefix/atari"
```

`PAL_PREFIX` names the folder that holds `prefix.safetensors` and `prefix.json`. The scripts load the base model at the revision above. Older scripts make a few empty folders and one-line files when they are loaded. These go to `work/` in this folder, or to the folder named by `PAL_WORK`.

A first try of about three minutes plays the first 100 decisions of 24 Pong games and ends with `DONE`:

```sh
python scripts/exp316_play.py trypong play 34000 24 65100 100
```

It prints a line that begins with `PREFIX` and names the vectors and the base model that were loaded, then the scores every 50 or 100 decisions. The run needs about 2 GB of GPU memory.

**What was tested.** We installed the packages of `requirements.txt` into a new environment in a clean copy of this folder, with an empty home folder. There the model played the first 225 decisions of 12 Freeway games, 100 of 24 Pong games and 50 of 24 Skiing games, on the RTX 3080 that played the recorded games. All 6,300 decisions had the same readings and the same button as the recorded games. Not tested: a call that goes on after `RESUME`, a whole game, another GPU, and the download commands above before this release. On another GPU or with other package versions some answers may differ.

```sh
# Freeway: 12 whole games. About 12 calls
python scripts/exp315_play.py myfreeway play 32100 12

# Pong: 24 games side by side, to frame 65,100 or decision 21,200 (frame 42,400), whichever comes first. About 70 calls
python scripts/exp316_play.py mypong play 34000 24 65100 21200

# Skiing: 24 whole games. About 3 calls
python scripts/exp317_play.py myskiing play 45000 24

# The prompted model, three variants, 12 games each. No prefix vectors needed
python scripts/exp316_bare.py mybare play pong 34000 12 65100 one-B-free+one-B-forced+one-C-forced
python scripts/exp316_bare.py mybare play freeway 32100 12 99999 one-B-free+one-B-forced+one-C-forced
```

Each call works for about seven minutes, saves its state and prints `RESUME`. Repeat it until it prints `DONE`. The numbers of calls are those of our runs. The first argument names the run. Results go to `results/exp315/`, `exp316/` and `exp317/`.

Python can also play the programs without the model or a GPU. From the clean copy we ran each of these with fewer games. Freeway's 8 games equalled the recorded ones. Pong's and Skiing's ran to the end and were not compared. Of the prompted model's commands above, Pong ran in a short trial and Freeway was not run.

```sh
python scripts/exp315_gate.py mygate play mygate 32100 144 old:+way-m9:
python scripts/exp316_forecast.py mybase mybase 34000 48 65100 follow0+log
python scripts/exp317_gate.py mygate play mygate 44000 48 nothing+exact+drawn
```

## What the code around the model does

- It runs the emulator and stretches each whole frame to 512 by 512 pixels.
- It turns the program into prefix tokens and starts the pages of a decision in a fixed order.
- It drafts the text to save time. Python carries out the same program in ordinary code and proposes the words it expects, results included. The model gives its own word at every place, and where the two differ the model's word stands. In an earlier check 13 of 20 pages were the same as pages written without a draft, 5 differed where two words were almost equally probable, and 2 broke the format and agreed up to there. We did not repeat it in these games.
- After a look line it inserts the picture, and it gives the description and any box to the image encoder. For a look with a box it also replaces the name of the thing, as the model wrote it, by the description and the numbers. Pong's ball has no box, so its name stays.
- It limits an answer about the picture to digits or `none`.
- It ends a page that breaks the format, reaches 1,500 tokens, or has 40 words that differ from the draft, digits of answers not counted. In Pong and Skiing no button is pressed then. In Freeway the remaining pages still run.
- It carries the saved cells to the next page and drops the rest. It deletes a saved cell after one decision, which is three pages in Freeway and one in Pong and Skiing. In 1,565 of Freeway's 24,335 decisions the second page looked for no car and saved nothing, because the chicken was near the top or was not found. The distances saved at the decision before were then too old and were deleted, so the last page had `none` for every distance. The program's lines then lead to UP, and the model wrote that.
- It presses the button whose number the model wrote, and holds it for the length of a decision.

It does not crop or mark the frame. It does not correct a position, a sum or a button. It works out the true positions for our records only.

**If you edit a description in the Freeway program,** change the table `WORDS` in `scripts/exp310_play.py` too. The image encoder gets the words from there. In Pong and Skiing they are read from the program file.

| To find | Look in `scripts/` |
|---|---|
| Starting the emulator | `exp246_env.py`; for Skiing `exp317_count.py` |
| Play in Freeway | `exp310_play.py`, started by `exp315_play.py` |
| Play in Pong | `exp309_play.py` and `exp289_pong.py`, started by `exp316_play.py` |
| Play in Skiing | `exp317_play.py`, which uses `exp310_play.py` |
| Drafting the text and checking it against the model | `exp309_play.py` and `exp289_page.py` |
| Loading the vectors, and the image encoder with a box | `atari_load.py` and `exp307_machine.py` |
| The prompted model, with all prompts | `exp316_bare.py`; for Skiing `exp317_bare.py` |

## What is in this folder

| Folder | Contents |
|---|---|
| `writeup/one-machine/programs/` | The programs |
| `writeup/atari/artifacts/` | The recordings and the two written decisions |
| `scripts/`, `wsp/`, `writeup/motion/` | The code. The number in a script's name is that of an experiment |
| `languages/` | The arithmetic lines and the 53 numbers they can hold, for the checker `wsp/lint.py`. It takes programs as JSON lists, not the `.pal` files |
| `results/` | The recorded games and scores behind the tables |

This is research code, released as it was run. Play imports several dozen older files, some of them from training. The scripts that run the training as a whole are not included.

## Limits

- The vectors come from one training run. We used one set of names for each game.
- Freeway rests on 12 games of the model, and Pong on 24.
- A new game needs a new program, and we have not shown that these vectors are enough for one.
- Skiing has one course, and Freeway's traffic is the same in every game apart from the starting moment. The errors say nothing about other slopes or traffic. The programs contain facts about each layout.
- The model's answers depend a little on how many pages it writes at once. We had it write 36 decisions of the played games again. In groups of 12 and 24, as in play, 27 agreed with the logs in full and all 36 in the button. With the 14 of Freeway written together, and the 22 of Pong, 19 agreed in full and 34 in the button.
- The model reads the screen less reliably than it computes. In Freeway its look for the chicken missed in about 15.5% of decisions. When no car stood in the box beside the chicken, it answered `none` in only 35.7% of looks. In Pong, with no ball on the screen, it answered `none` in every look. It placed the paddle within 2 pixels in 92.7% of looks when it was whole, and in 70.8% when it was half hidden.

## License

The code, the programs and the recorded results in this folder are licensed under the [Apache License, Version 2.0](../LICENSE). The [trained vectors](https://huggingface.co/stein-robotics/prefix-assembly-languages/tree/main/atari) are also available under Apache 2.0. The paper is licensed under CC BY 4.0. The base model, the emulator and the Atari game files have their own terms. The game files are not in this repository. They come with `ale-py` 0.12.1, whose license field says GPL-2.0-only.
