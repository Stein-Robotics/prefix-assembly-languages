# How well each part works: the book's arithmetic and the save lines

All rows marked **plays** are the checkpoint that plays both games, `exp307/step3000.pt` (released as `prefix.safetensors`). It has one training seed.

Counted while playing by `scripts/atari_parts.py` (CPU, no model), written to `parts-counts.json`. "Right" always means: right given what the model itself had read and written before. A wrong reading of the picture is not counted here as a wrong sum.

## The book: arithmetic

| Figure | Value | A share of what | File, and how to get it again | Checkpoint |
|---|---:|---|---|---|
| Sums written right in Freeway's games | **99.99%** (174 lines wrong of 2,303,072) | all `add`, `times`, `flip`, `size`, `quarter` lines run in 12 whole games, 24,335 decisions | `results/exp315/e315play.json`; `parts-counts.json`, `freeway` | plays |
| Sums written right in Pong's games | **99.89%** (28,454 wrong of 26,529,549) | the same, in 24 long games, 463,766 decisions | `results/exp316/e316pong.json`, `e316pong-log/`; `parts-counts.json`, `pong` | plays |
| by operation, Pong | add 99.92, times 99.91, flip 99.82% | the lines of each kind | the same | plays |
| by operation, Freeway | add 100.00, times 99.96, flip 99.97, size and quarter 100% | the lines of each kind | the same | plays |
| Every fact of the book asked once or more on a bare page | 99.75% (29 wrong of 11,554) | 5,777 facts (53 by 53 `add`, 53 by 53 `times`, 53 each of `flip`, `size`, `quarter`), each asked twice | `results/exp290/facts.json`, `look3000`, `book`, `facts` (`scripts/exp290_facts.py`) | **not the one that plays**: `look3000`, two stages earlier in the same line |
| The same exam on the second seed of the old machine | 99.37% (`add` 98.79, `times` 99.89) | all facts | `results/exp301/s3/state.json`, `scores.book`; judged in `notes/now.md`, row exp301 | **not the one that plays**: another seed, without the field of view |

- **The exam on bare pages was never run on the checkpoint that plays.** Its practice kept asking book questions (`scripts/exp307_joint.py`), but no file holds a score of all facts for it. The first two rows are what is known of it, and they are about the sums that occur in the two programs, not about all facts.
- The first two rows are a floor for the answers themselves. The logs keep the row and the two words of a slip, not the place in the line, so a line counts as wrong when any of its numbers is wrong: the answer, its copy into the cell, or an operand's value.
- A few rows make most of Pong's wrong numbers: the commonest are row 58, `times room room 2` (3,673 times one wrong number for the same right one), row 60, `add over room t` (3,601), and rows where a cell held `none` and a digit was written (`parts-counts.json`, `commonest`; row numbers as in `pong-rows.txt`).
- Freeway's file keeps the first two slips of a page. One page of 73,005 has two, so at most that page could hide more.

## The save lines

| Figure | Value | A share of what | File, and how to get it again | Checkpoint |
|---|---:|---|---|---|
| Pong: all four saved cells right | **99.38%** (460,872 of 463,766) | decisions | `results/exp316/e316pong-log/`, field `as_program`; `python3 scripts/exp316_report.py e316pong` prints `saved right 99.38` | plays |
| Freeway, page `hen`: all six saved cells right | **100%** (24,335 of 24,335) | pages | `results/exp315/e315play.json`, `pages.hen.saved_right`; `parts-counts.json`, `by_page` | plays |
| Freeway, page `see`: all seven saved cells right | **99.20%** (22,587 of 22,770) | pages `see` that reach their save lines (1,565 others ask nothing and save nothing) | the same, `pages.see.saved_right` | plays |
| Save lines on new pages, none seen in practice | 99.5% | 1,005 save lines | `results/exp307/score-step3000-save.json`, `saves.right`; `results/exp307/table.txt`, under `step3000`, `-- save lines` | plays |
| An older value of the cell saved in place of the last one | 0% | the 927 of them whose cell had held another value before | the same, `older_value_written` | plays |

A saved cell counts as wrong when it is not what the program gives from the model's own readings, whether the save line or a line before it was at fault. So the first three rows measure the page up to its end, not the save line alone; the fourth measures the line.

## Beside them: whole pages and buttons

| Figure | Freeway | Pong | File |
|---|---:|---:|---|
| Decisions with every word as the program asks | 98.96% (24,081 of 24,335; three pages each) | 96.14% of 463,766 (one page each) | the same two games files; `parts-counts.json`; `exp316_report.py` |
| The button is the one the program gives from the model's own readings | 99.98% (24,330 of 24,335) | 98.72% | the same |
| The thing asked for, when it stands in the field, is found | chicken 96.1% (of 21,370), car ahead 95.0% (of 22,622), car beside 83.6% (of 6,955) | ball within 2 pixels 95.8%, whole paddle 92.7%, half-hidden paddle 70.8% | Freeway: `looks` in `e315play.json`, verdict `on`; Pong: `exp316_report.py` |

The last row is where the points are lost: the arithmetic and the saving are at 99% and above, the looks are not.

Who produced the figures: the games, the runners of exp315 and exp316; the exams, those of exp290, exp301 and exp307; the counts of the sums, this set (26 December 2026).
