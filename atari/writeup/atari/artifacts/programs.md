# The two programs

| File | What it is |
|---|---|
| `freeway-way.pal` | Freeway's program exactly as played (a copy of `writeup/one-machine/programs/freeway-way.pal`). Its lines are the model's own rows: nothing is lowered |
| `pong-save-whole.pal` | Pong's program as written, in higher-level lines (a copy of the file of that name in the same folder) |
| `pong-rows.txt` | the 92 rows Python lowers Pong's program to and the model runs, one a line with its number, under the program's own names. Made by the code that makes them for play (`program` in `scripts/exp289_page.py`, called from `scripts/atari_replay.py`) and equal to the rows kept with the played games |

In play the model sees neither the names nor the row numbers of these files: every cell and every row carries a random name (`freeway-turn-key.md` and `pong-turn-key.md` hold the lists for one decision).

## Counts

| | Pages a decision | Rows | Looks | Digits taken from looks | Saved cells | A decision lasts |
|---|---:|---:|---:|---:|---:|---|
| Freeway | 3 | 263 (`hen` 79, `see` 91, `decide` 93) | 3 (1, 2, 0) | 8 (2, 6, 0) | 13 (6, 7, 0) | 4 frames |
| Pong | 1 | 92, from 56 written lines | 2 | 6 | 4 | 2 frames |

Rows are the rows of the program. A page runs only those its jumps lead to. The line `end` is not counted, nor are `page`, `opens`, `every 4` and `REPEAT 2` (the last two are not read by the model: the harness holds the 4 and the 2).

| Rows by kind | add | times | flip | size | quarter | set | jumps (`jpos`, `jnot`) | look | digit / take | save |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Freeway | 94 | 13 | 9 | 6 | 2 | 60 | 55 | 3 | 8 | 13 |
| Pong | 35 | 12 | 14 | 0 | 0 | 10 | 9 | 2 | 6 | 4 |

Both programs are written in the same set of eleven operations and run on the same trained vectors (`exp307/step3000.pt`); Pong uses nine of them (no `size`, no `quarter`). Freeway's file writes `digit ht 1 down 1` for what Pong's file writes `TAKE py1 3`: tens or units, across or down, of the newest answer.

## Pong: which rows come from which lines

| Lines of `pong-save-whole.pal` | Rows | What they do |
|---|---|---|
| `LOOK pad ...`, two `TAKE` | 1 to 3 | find the paddle, keep its row (two digits) |
| `LOOK ball ...`, four `TAKE` | 4 to 8 | find the ball, keep column and row |
| `NEED by1 py1 was1 pwas1 ELSE WAIT` | 9 to 14 | set the button to WAIT; add up the four cells; if one is `none` the sum is `none`, and the page jumps to the save rows |
| `SUB t1 by1 was1` to `CLAMP vel -2 2` | 15 to 26 | the ball's speed in rows a frame, held between -2 and 2 |
| `SUB t1 7 bx1` to `CLAMP lead 0 20` | 27 to 38 | frames until the ball arrives, 0 to 20 |
| `MUL shift lead vel` | 39 | how far it will have moved |
| `SUB t1 by1 1` to the second `SUB shift shift over` | 40 to 51 | bounce off the top wall |
| `SUB t1 7 by1` to the second `ADD shift shift over` | 52 to 64 | bounce off the bottom wall |
| `SUB t1 by1 py1` to `ADD err err shift` | 65 to 72 | how far the ball will be below the paddle |
| `SUB t1 py1 pwas1` to `SUB err err slide` | 73 to 81 | less the paddle's own movement |
| `CUT slot err -10 -3 2 10`, `ACT slot UP UP WAIT DOWN DOWN` | 82 to 88 | the button: slot 1 UP, 2 nothing, 3 DOWN |
| four `SAVE` | 89 to 92 | keep ball and paddle rows for the next decision |

`SUB` becomes two rows (`flip`, `add`), or one where a constant is taken away; `CLAMP` becomes six, `IF` two.
