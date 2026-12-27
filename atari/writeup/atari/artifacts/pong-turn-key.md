# Key to pong-turn.txt

One decision of Pong, one page, written by the model `exp307/step3000.pt` under the program `pong-save-whole.pal`, which Python lowers to the 92 rows of `pong-rows.txt`.

| | |
|---|---|
| Game | start 34000, one of the 24 long games of exp316 |
| Decision | number 848 counted from 0, at frame 1,696; one decision every 2 frames. In `pong-play.gif` it falls at 3.5 s |
| Picture | `pong-turn-frame.png`: the frame as the emulator gave it, each pixel 3 by 3; the model got it whole, stretched to 512 by 512. Both looks look at this frame |
| Button | slot 3: DOWN. The program gives the same button from the model's own readings, and also from the true places |
| Names | set 22 of 24 random sets, chosen before play |

**Where the text comes from.** The kept game log holds the answers, the page's length and the button, not the text. The game was replayed exactly to this frame and the model wrote the decision again (`scripts/atari_turn.py`). Both answers, the page's length and the button are those of the game's log, and in both every word was as the program asks. The words themselves cannot be compared, since the game did not keep them.

**Chosen because** the ball is in play, moving down and to the right, close to the bottom wall, so the rows for the bounce have something to do. (Twenty-two decisions around it were written again. In eight of them an answer came out up to one step otherwise than in the game, and in two of these the button changed. The likely cause is rounding, since the pages were computed in a batch of another size; it was not checked. This decision agrees in full.) (Checked afterwards, `scripts/atari_batch.py`: written again with as many pages side by side as in play, 27 of the 36 decisions agree with the game's log in full, where 19 did, and all 36 give the game's button. So how many pages the model works on at once moves some answers by a step; 9 decisions still differ in an answer and the rest of the cause is not known.)

## What it looked at, and where the things truly were

In steps: 80 across and 80 down the whole screen (a step is 2 pixels across, 2.6 down). True places are from the game's colours; the model never gets them.

| Look | Asked | Answer | Read as across, down | True middle |
|---|---|---|---|---|
| `pad` | `green tall`, rows 0 to 79, columns 69 to 73 | `712672` | 71.6, 67.6 | 71.0, 67.0 |
| `ball` | by its name only, no field; the words `white tiny` go to the encoder | `531683` | 53.4, 68.9 | 53.0, 69.0 |

## What the decision comes to

The ball moved one step down since the last decision, so its speed is 1 row of pixels a frame (`vel` = 1). It is 35 pixels short of the paddle, taken as 20 frames, the most the program looks ahead (`lead` = 20), and would move 20 rows down (`shift` = 20). Only 12 rows are left to the bottom wall (`room` = 12), so 8 rows are turned back, twice: `shift` becomes 4. The ball is 2 rows below the paddle now (`err` = 2) and will be 6 below it (`err` = 6). That is more than 2: slot 3, DOWN.


## Which tokens are the model's and which are Python's

The page holds 1,141 tokens. The run that wrote this text kept the origin of every one, so the two can be told apart.

| Tokens | How many | Who |
|---|---:|---|
| The top of the page: the start mark (left out of the text file), the cells carried over with their values, the start word | 15 | Python puts them in. The values are those the model wrote in its save lines before |
| Words of the field: colour and size words, `rows`, `cols` and eight digits, after `look` | 12 | Python puts them in, in place of the name the model wrote (1 time here) |
| The picture: 64 image tokens and the marks around them, for each look | 134 | Python puts them in |
| `Place:` | 4 | Python puts it in |
| The digits of the answers | 12 | **the model**, held by Python to the ten digits or `none` at the first place, and to the ten digits after it. The limit changed nothing here: each digit was also the best word of the whole vocabulary |
| Everything else: line names, operations, operands, values, results, cells, yes and no, line ends, `end` | 964 | **the model** |

**The draft.** To save time Python drafts the page the program calls for, and the model gives its own word at every place. At the first place where the two differ the model's word stands and the draft goes on from it. So a drafted word stays only where the model gives the same word itself. In this decision the model's word was the drafted one at every one of the 964 places of the last row. The draft of an answer is the answer of the decision before; the model wrote another digit at 6 of the 12 places.

## How to read a line

A line of the page holds one row of the program: the row's name, then what the row does. The name of the next row is the model's to find. A jump ends without a line break, so the row it leads to stands after it on the same line of the text; the tables below give every row its own line. Names of lines and cells are random words, drawn before play and the same through the whole game. Digits stand close to the word before them, because the ten digits are tokens without a space: `green511 add51 =6 iron6` is `green 5 1 1 add 5 1 = 6 iron 6`.

| Kind | Form |
|---|---|
| sum | name, cell, its value, second cell or constant, its value, operation, the two values again, `=`, result, cell to store in, result again |
| `flip`, `size`, `quarter` | the same with one operand |
| set | name, a cell and its value (or a constant twice), cell to store in, value |
| look | name, `look`, thing; then the picture and the answer: tens and units and quarters of a step across, then the same down (80 steps cross the picture) |
| `take` | name, `take`, which digit of the answer (1 tens across, 2 units across, 3 tens down, 4 units down), its value, cell, value |
| jump | name, cell, value, `yes`, name of the row to go to if it is above 0, `no`, name of the row to go to if not, `above`, value, `=`, the answer; then comes the name of the next row |
| save | name, `save`, cell, its value, name of the cell on the next page, value |

Numbers from 0 to 9 are written as digits, all others as one letter:

`A` -179, `B` -149, `C` -124, `D` -103, `E` -86, `F` -72, `G` -60, `H` -50, `I` -42, `J` -35, `K` -29, `L` -24, `M` -20, `N` -17, `O` -14, `P` -12, `Q` -10, `R` -9, `S` -8, `T` -7, `U` -6, `V` -5, `W` -4, `X` -3, `Y` -2, `Z` -1, `k` 10, `l` 12, `m` 14, `n` 17, `o` 20, `p` 24, `q` 29, `r` 35, `s` 42, `t` 50, `u` 60, `v` 72, `w` 86, `x` 103, `y` 124, `z` 149, `@` 179. `none` is no value. Results are rounded to the nearest of these 53 numbers.


## The page

92 rows in the program, 88 rows run, 1141 tokens, 4 cells saved.

| Random name | Cell of the program |
|---|---|
| `north` | `ball` (the ball) |
| `red` | `bx1` |
| `blue` | `bx2` |
| `horse` | `by1` |
| `bread` | `by2` |
| `moon` | `err` |
| `queen` | `lead` |
| `rain` | `over` |
| `tree` | `pad` (the paddle) |
| `winter` | `pwas1` |
| `ship` | `pwas2` |
| `milk` | `py1` |
| `hill` | `py2` |
| `summer` | `room` |
| `iron` | `shift` |
| `house` | `slide` |
| `sand` | `slot` (the button: 1 UP, 2 nothing, 3 DOWN) |
| `lake` | `t` |
| `wall` | `t1` |
| `friend` | `there` |
| `door` | `top` |
| `road` | `vel` |
| `fish` | `was1` |
| `city` | `was2` |


| What the model wrote | Its name, row of the program | The program's row | The same line in the program's names, numbers as numbers |
|---|---|---|---|
| `supp look green tall rows0079 cols6973 [picture, Place:] 712672` | `supp`, 1 | `look pad` | look pad [picture] Place: 7 1 2 6 7 2 |
| `will take36 milk6` | `will`, 2 | `take py1 3` | take 3 6 py1 6 |
| `that take47 hill7` | `that`, 3 | `take py2 4` | take 4 7 py2 7 |
| `import look north [picture, Place:] 531683` | `import`, 4 | `look ball` | look ball [picture] Place: 5 3 1 6 8 3 |
| `comp take15 red5` | `comp`, 5 | `take bx1 1` | take 1 5 bx1 5 |
| `just take23 blue3` | `just`, 6 | `take bx2 2` | take 2 3 bx2 3 |
| `part take36 horse6` | `part`, 7 | `take by1 3` | take 3 6 by1 6 |
| `first take48 bread8` | `first`, 8 | `take by2 4` | take 4 8 by2 8 |
| `includ22 sand2` | `includ`, 9 | `set slot 2` | 2 2 slot 2 |
| `they horse6 milk6 add66 = l friend l` | `they`, 10 | `add there by1 py1` | by1 6 py1 6 add 6 6 = 12 there 12 |
| `make friend l fish6 add l6 = n friend n` | `make`, 11 | `add there there was1` | there 12 was1 6 add 12 6 = 17 there 17 |
| `have friend n winter6 add n6 = p friend p` | `have`, 12 | `add there there pwas1` | there 17 pwas1 6 add 17 6 = 24 there 24 |
| `about friend p11 add p1 = p friend p` | `about`, 13 | `add there there 1` | there 24 1 1 add 24 1 = 24 there 24 |
| `these friend p yes techn no people above p = yes` | `these`, 14 | `jnot there 89` | there 24 yes row 15 no row 89 above 24 = yes |
| `techn fish6 flip6 = U lake U` | `techn`, 15 | `flip t was1` | was1 6 flip 6 = -6 t -6 |
| `other horse6 lake U add6 U =0 wall0` | `other`, 16 | `add t1 by1 t` | by1 6 t -6 add 6 -6 = 0 t1 0 |
| `need wall0 k k times0 k =0 road0` | `need`, 17 | `times vel t1 10` | t1 0 10 10 times 0 10 = 0 vel 0 |
| `with city7 flip7 = T lake T` | `with`, 18 | `flip t was2` | was2 7 flip 7 = -7 t -7 |
| `cont bread8 lake T add8 T =1 wall1` | `cont`, 19 | `add t1 by2 t` | by2 8 t -7 add 8 -7 = 1 t1 1 |
| `could road0 wall1 add01 =1 road1` | `could`, 20 | `add vel vel t1` | vel 0 t1 1 add 0 1 = 1 vel 1 |
| `like road1 Y Y add1 Y = Z lake Z` | `like`, 21 | `add t vel -2` | vel 1 -2 -2 add 1 -2 = -1 t -1 |
| `year lake Z yes commun no expl above Z = no` | `year`, 22 | `jnot t 24` | t -1 yes row 23 no row 24 above -1 = no |
| `expl road133 add13 =4 lake4` | `expl`, 24 | `add t vel 3` | vel 1 3 3 add 1 3 = 4 t 4 |
| `rese lake4 yes water no between above4 = yes` | `rese`, 25 | `jpos t 27` | t 4 yes row 27 no row 26 above 4 = yes |
| `water red5 flip5 = V lake V` | `water`, 27 | `flip t bx1` | bx1 5 flip 5 = -5 t -5 |
| `then lake V77 add V7 =2 wall2` | `then`, 28 | `add t1 t 7` | t -5 7 7 add -5 7 = 2 t1 2 |
| `even wall2 k k times2 k = o queen o` | `even`, 29 | `times lead t1 10` | t1 2 10 10 times 2 10 = 20 lead 20 |
| `used blue3 flip3 = X lake X` | `used`, 30 | `flip t bx2` | bx2 3 flip 3 = -3 t -3 |
| `only queen o lake X add o X = n queen n` | `only`, 31 | `add lead lead t` | lead 20 t -3 add 20 -3 = 17 lead 17 |
| `form queen n22 times n2 = r queen r` | `form`, 32 | `times lead lead 2` | lead 17 2 2 times 17 2 = 35 lead 35 |
| `system queen r M M add r M = m lake m` | `system`, 33 | `add t lead -20` | lead 35 -20 -20 add 35 -20 = 14 t 14 |
| `which lake m yes were no more above m = yes` | `which`, 34 | `jnot t 36` | t 14 yes row 35 no row 36 above 14 = yes |
| `were o o queen o` | `were`, 35 | `set lead 20` | 20 20 lead 20 |
| `more queen o11 add o1 = o lake o` | `more`, 36 | `add t lead 1` | lead 20 1 1 add 20 1 = 20 t 20 |
| `would lake o yes pers no years above o = yes` | `would`, 37 | `jpos t 39` | t 20 yes row 39 no row 38 above 20 = yes |
| `pers queen o road1 times o1 = o iron o` | `pers`, 39 | `times shift lead vel` | lead 20 vel 1 times 20 1 = 20 shift 20 |
| `comm horse6 Z Z add6 Z =5 wall5` | `comm`, 40 | `add t1 by1 -1` | by1 6 -1 -1 add 6 -1 = 5 t1 5 |
| `because wall5 k k times5 k = t door t` | `because`, 41 | `times top t1 10` | t1 5 10 10 times 5 10 = 50 top 50 |
| `stud bread8 X X add8 X =5 wall5` | `stud`, 42 | `add t1 by2 -3` | by2 8 -3 -3 add 8 -3 = 5 t1 5 |
| `where door t wall5 add t5 = t door t` | `where`, 43 | `add top top t1` | top 50 t1 5 add 50 5 = 50 top 50 |
| `self door t22 times t2 = x door x` | `self`, 44 | `times top top 2` | top 50 2 2 times 50 2 = 103 top 103 |
| `exam door x iron o add x o = y rain y` | `exam`, 45 | `add over top shift` | top 103 shift 20 add 103 20 = 124 over 124 |
| `high rain y yes trans no most above y = yes` | `high`, 46 | `jnot over 48` | over 124 yes row 47 no row 48 above 124 = yes |
| `trans00 rain0` | `trans`, 47 | `set over 0` | 0 0 over 0 |
| `most rain0 flip0 =0 lake0` | `most`, 48 | `flip t over` | over 0 flip 0 = 0 t 0 |
| `this iron o lake0 add o0 = o iron o` | `this`, 49 | `add shift shift t` | shift 20 t 0 add 20 0 = 20 shift 20 |
| `inst rain0 flip0 =0 lake0` | `inst`, 50 | `flip t over` | over 0 flip 0 = 0 t 0 |
| `diff iron o lake0 add o0 = o iron o` | `diff`, 51 | `add shift shift t` | shift 20 t 0 add 20 0 = 20 shift 20 |
| `time horse6 flip6 = U lake U` | `time`, 52 | `flip t by1` | by1 6 flip 6 = -6 t -6 |
| `through lake U77 add U7 =1 wall1` | `through`, 53 | `add t1 t 7` | t -6 7 7 add -6 7 = 1 t1 1 |
| `when wall1 k k times1 k = k summer k` | `when`, 54 | `times room t1 10` | t1 1 10 10 times 1 10 = 10 room 10 |
| `spec bread8 flip8 = S lake S` | `spec`, 55 | `flip t by2` | by2 8 flip 8 = -8 t -8 |
| `exper lake S44 add S4 = W wall W` | `exper`, 56 | `add t1 t 4` | t -8 4 4 add -8 4 = -4 t1 -4 |
| `while summer k wall W add k W =6 summer6` | `while`, 57 | `add room room t1` | room 10 t1 -4 add 10 -4 = 6 room 6 |
| `each summer622 times62 = l summer l` | `each`, 58 | `times room room 2` | room 6 2 2 times 6 2 = 12 room 12 |
| `there iron o flip o = M lake M` | `there`, 59 | `flip t shift` | shift 20 flip 20 = -20 t -20 |
| `learn summer l lake M add l M = S rain S` | `learn`, 60 | `add over room t` | room 12 t -20 add 12 -20 = -8 over -8 |
| `world rain S yes health no result above S = no` | `world`, 61 | `jnot over 63` | over -8 yes row 62 no row 63 above -8 = no |
| `result iron o rain S add o S = l iron l` | `result`, 63 | `add shift shift over` | shift 20 over -8 add 20 -8 = 12 shift 12 |
| `should iron l rain S add l S =4 iron4` | `should`, 64 | `add shift shift over` | shift 12 over -8 add 12 -8 = 4 shift 4 |
| `inter milk6 flip6 = U lake U` | `inter`, 65 | `flip t py1` | py1 6 flip 6 = -6 t -6 |
| `over horse6 lake U add6 U =0 wall0` | `over`, 66 | `add t1 by1 t` | by1 6 t -6 add 6 -6 = 0 t1 0 |
| `pres wall0 k k times0 k =0 moon0` | `pres`, 67 | `times err t1 10` | t1 0 10 10 times 0 10 = 0 err 0 |
| `develop hill7 flip7 = T lake T` | `develop`, 68 | `flip t py2` | py2 7 flip 7 = -7 t -7 |
| `your bread8 lake T add8 T =1 wall1` | `your`, 69 | `add t1 by2 t` | by2 8 t -7 add 8 -7 = 1 t1 1 |
| `produ moon0 wall1 add01 =1 moon1` | `produ`, 70 | `add err err t1` | err 0 t1 1 add 0 1 = 1 err 1 |
| `such moon122 times12 =2 moon2` | `such`, 71 | `times err err 2` | err 1 2 2 times 1 2 = 2 err 2 |
| `differe moon2 iron4 add24 =6 moon6` | `differe`, 72 | `add err err shift` | err 2 shift 4 add 2 4 = 6 err 6 |
| `their winter6 flip6 = U lake U` | `their`, 73 | `flip t pwas1` | pwas1 6 flip 6 = -6 t -6 |
| `disc milk6 lake U add6 U =0 wall0` | `disc`, 74 | `add t1 py1 t` | py1 6 t -6 add 6 -6 = 0 t1 0 |
| `into wall0 k k times0 k =0 house0` | `into`, 75 | `times slide t1 10` | t1 0 10 10 times 0 10 = 0 slide 0 |
| `work ship7 flip7 = T lake T` | `work`, 76 | `flip t pwas2` | pwas2 7 flip 7 = -7 t -7 |
| `effect hill7 lake T add7 T =0 wall0` | `effect`, 77 | `add t1 py2 t` | py2 7 t -7 add 7 -7 = 0 t1 0 |
| `prov house0 wall0 add00 =0 house0` | `prov`, 78 | `add slide slide t1` | slide 0 t1 0 add 0 0 = 0 slide 0 |
| `what house022 times02 =0 house0` | `what`, 79 | `times slide slide 2` | slide 0 2 2 times 0 2 = 0 slide 0 |
| `from house0 flip0 =0 lake0` | `from`, 80 | `flip t slide` | slide 0 flip 0 = 0 t 0 |
| `data moon6 lake0 add60 =6 moon6` | `data`, 81 | `add err err t` | err 6 t 0 add 6 0 = 6 err 6 |
| `requ11 sand1` | `requ`, 82 | `set slot 1` | 1 1 slot 1 |
| `been moon633 add63 =9 lake9` | `been`, 83 | `add t err 3` | err 6 3 3 add 6 3 = 9 t 9 |
| `than lake9 yes them no people above9 = yes` | `than`, 84 | `jnot t 89` | t 9 yes row 85 no row 89 above 9 = yes |
| `them22 sand2` | `them`, 85 | `set slot 2` | 2 2 slot 2 |
| `well moon6 Y Y add6 Y =4 lake4` | `well`, 86 | `add t err -2` | err 6 -2 -2 add 6 -2 = 4 t 4 |
| `also lake4 yes call no people above4 = yes` | `also`, 87 | `jnot t 89` | t 4 yes row 88 no row 89 above 4 = yes |
| `call33 sand3` | `call`, 88 | `set slot 3` | 3 3 slot 3 |
| `people save horse6 fish6` | `people`, 89 | `save by1 was1` | save by1 6 was1 6 |
| `some save bread8 city8` | `some`, 90 | `save by2 was2` | save by2 8 was2 8 |
| `cons save milk6 winter6` | `cons`, 91 | `save py1 pwas1` | save py1 6 pwas1 6 |
| `help save hill7 ship7` | `help`, 92 | `save py2 pwas2` | save py2 7 pwas2 7 |
| `end` | end of the page | | |
