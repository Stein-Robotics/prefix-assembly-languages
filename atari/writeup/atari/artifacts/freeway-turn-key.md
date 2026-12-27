# Key to freeway-turn.txt

One decision of Freeway, three pages (`hen`, `see`, `decide`), written by the model `exp307/step3000.pt` under the program `freeway-way.pal`.

| | |
|---|---|
| Game | start 32101, one of the 12 whole games of exp315 (28 crossings) |
| Decision | number 466 counted from 0, at frame 1,864; one decision every 4 frames. In `freeway-play.gif` it falls at 17.6 s |
| Picture | `freeway-turn-frame.png`: the frame as the emulator gave it, each pixel 3 by 3; the model got it whole, stretched to 512 by 512. The two looks of page `see` and the one of page `hen` look at the same frame |
| Button | slot 0: nothing. The chicken waits. The program gives the same button from the model's own readings |
| Names | set 10 of 24 random sets, chosen before play |

**Where the text comes from.** The kept game log holds the answers, the page lengths and the button, not the text. The game was replayed exactly to this frame and the model wrote the decision again (`scripts/atari_turn.py`). The three answers, the three page lengths and the button are those of the game's log, and in both every word was as the program asks. The words themselves cannot be compared, since the game did not keep them.

**Chosen because** a car is close in the lane ahead and another comes in the chicken's own lane, all three looks answer, and the program waits. (Fourteen decisions around it were written again. In eight of them an answer came out up to one step otherwise than in the game, and in one a word slipped that had not slipped there; the button was the same in all fourteen. The likely cause is rounding, since the pages were computed in a batch of another size; it was not checked. This decision agrees in full.) (Checked afterwards, `scripts/atari_batch.py`: written again with as many pages side by side as in play, 27 of the 36 decisions agree with the game's log in full, where 19 did, and all 36 give the game's button. So how many pages the model works on at once moves some answers by a step; 9 decisions still differ in an answer and the rest of the cause is not known.)

## What it looked at, and where the things truly were

In steps: 80 across and 80 down the whole screen (a step is 2 pixels across, 2.6 down). True places are from the game's colours; the model never gets them.

| Page, look | Field asked for: rows, columns | Answer | Read as across, down | True middle | What stands there |
|---|---|---|---|---|---|
| `hen`, `hen` | 45 to 52, 20 to 26 | `230483` | 23.1, 48.9 | 23.8, 49.5 | the chicken |
| `see`, `ahead` | 40 to 46, 0 to 79 | `203422` | 20.9, 42.6 | 21.0, 42.7 | orange car in the lane ahead, moving right |
| `see`, `beside` | 47 to 50, 0 to 20 | `101490` | 10.4, 49.1 | 11.0, 48.8 | blue car in the chicken's own lane, coming from the left |

## What the decision comes to

Page `see` turns the two answers into distances from the chicken in pixels: the car ahead is -6 across and -17 down (6 to the left, 17 above), the car beside -24 across. Page `decide` works out how far the car ahead will have moved to the right when the chicken comes to its lane (6 pixels) and finds it then 0 pixels from the chicken's column. That is within the 9 pixels the program calls a hit, so going up is ruled out (`up` = 0). Of the car beside, no movement was seen between the last two answers (`dr2` = 0); 24 pixels away, it does not make standing still dangerous (`stay` = 1). Up is ruled out and standing is allowed: the slot stays 0, nothing is pressed.


## Which tokens are the model's and which are Python's

The pages hold 2,342 tokens. The run that wrote this text kept the origin of every one, so the two can be told apart.

| Tokens | How many | Who |
|---|---:|---|
| The top of each page: the start mark (left out of the text file), the cells carried over with their values, the start word | 63 | Python puts them in. The values are those the model wrote in its save lines before |
| Words of the field: colour and size words, `rows`, `cols` and eight digits, after `look` | 34 | Python puts them in, in place of the name the model wrote (3 times here) |
| The picture: 64 image tokens and the marks around them, for each look | 201 | Python puts them in |
| `Place:` | 6 | Python puts it in |
| The digits of the answers | 18 | **the model**, held by Python to the ten digits or `none` at the first place, and to the ten digits after it. The limit changed nothing here: each digit was also the best word of the whole vocabulary |
| Everything else: line names, operations, operands, values, results, cells, yes and no, line ends, `end` | 2,020 | **the model** |

**The draft.** To save time Python drafts the page the program calls for, and the model gives its own word at every place. At the first place where the two differ the model's word stands and the draft goes on from it. So a drafted word stays only where the model gives the same word itself. In this decision the model's word was the drafted one at every one of the 2,020 places of the last row. The draft of an answer is the answer of the decision before; the model wrote another digit at 8 of the 18 places.

## How to read a line

A line of the page holds one row of the program: the row's name, then what the row does. The name of the next row is the model's to find. A jump ends without a line break, so the row it leads to stands after it on the same line of the text; the tables below give every row its own line. Names of lines and cells are random words, drawn before play and the same through the whole game. Digits stand close to the word before them, because the ten digits are tokens without a space: `green511 add51 =6 iron6` is `green 5 1 1 add 5 1 = 6 iron 6`.

| Kind | Form |
|---|---|
| sum | name, cell, its value, second cell or constant, its value, operation, the two values again, `=`, result, cell to store in, result again |
| `flip`, `size`, `quarter` | the same with one operand |
| set | name, a cell and its value (or a constant twice), cell to store in, value |
| look | name, `look`, thing; then the picture and the answer: tens and units and quarters of a step across, then the same down (80 steps cross the picture) |
| `digit` | name, `take`, which digit of the answer (1 tens across, 2 units across, 3 tens down, 4 units down), its value, cell, value |
| jump | name, cell, value, `yes`, name of the row to go to if it is above 0, `no`, name of the row to go to if not, `above`, value, `=`, the answer; then comes the name of the next row |
| save | name, `save`, cell, its value, name of the cell on the next page, value |

Numbers from 0 to 9 are written as digits, all others as one letter:

`A` -179, `B` -149, `C` -124, `D` -103, `E` -86, `F` -72, `G` -60, `H` -50, `I` -42, `J` -35, `K` -29, `L` -24, `M` -20, `N` -17, `O` -14, `P` -12, `Q` -10, `R` -9, `S` -8, `T` -7, `U` -6, `V` -5, `W` -4, `X` -3, `Y` -2, `Z` -1, `k` 10, `l` 12, `m` 14, `n` 17, `o` 20, `p` 24, `q` 29, `r` 35, `s` 42, `t` 50, `u` 60, `v` 72, `w` 86, `x` 103, `y` 124, `z` 149, `@` 179. `none` is no value. Results are rounded to the nearest of these 53 numbers.


## Page 1, `hen`

79 rows in the program, 47 rows run, 601 tokens, 6 cells saved.

| Random name | Cell of the program |
|---|---|
| `black` | `a` |
| `child` | `bt` |
| `snow` | `bu` |
| `cloud` | `dr1` |
| `white` | `dr2` |
| `morning` | `dx1` |
| `queen` | `dx2` |
| `sand` | `dy1` |
| `ship` | `hen` (the chicken) |
| `tree` | `ht` |
| `lamp` | `hu` |
| `iron` | `j` |
| `hill` | `kt` |
| `friend` | `ku` |
| `milk` | `m` |
| `horse` | `p1t` |
| `green` | `p1u` |
| `fish` | `q1t` |
| `city` | `q1u` |
| `blue` | `was1` |
| `east` | `was2` |
| `fire` | `wt` |
| `summer` | `wu` |


| What the model wrote | Its name, row of the program | The program's row | The same line in the program's names, numbers as numbers |
|---|---|---|---|
| `while fire4 yes should no make above4 = yes` | `while`, 1 | `jnot wt ALL` | wt 4 yes row 2 no row 15 above 4 = yes |
| `should summer9 W W add9 W =5 green5` | `should`, 2 | `add p1u wu -4` | wu 9 -4 -4 add 9 -4 = 5 p1u 5 |
| `also fire4 horse4` | `also`, 3 | `set p1t wt` | wt 4 p1t 4 |
| `their green511 add51 =6 iron6` | `their`, 4 | `add j p1u 1` | p1u 5 1 1 add 5 1 = 6 j 6 |
| `call iron6 yes people no world above6 = yes` | `call`, 5 | `jpos j P1` | j 6 yes row 8 no row 6 above 6 = yes |
| `people summer933 add93 = l city l` | `people`, 8 | `P1: add q1u wu 3` | wu 9 3 3 add 9 3 = 12 q1u 12 |
| `expl fire4 fish4` | `expl`, 9 | `set q1t wt` | wt 4 q1t 4 |
| `comp city l R R add l R =3 iron3` | `comp`, 10 | `add j q1u -9` | q1u 12 -9 -9 add 12 -9 = 3 j 3 |
| `through iron3 yes time no other above3 = yes` | `through`, 11 | `jnot j EYE` | j 3 yes row 12 no row 19 above 3 = yes |
| `time city l Q Q add l Q =2 city2` | `time`, 12 | `add q1u q1u -10` | q1u 12 -10 -10 add 12 -10 = 2 q1u 2 |
| `help fish411 add41 =5 fish5` | `help`, 13 | `add q1t q1t 1` | q1t 4 1 1 add 4 1 = 5 q1t 5 |
| `your fish5 yes other no make above5 = yes` | `your`, 14 | `jpos q1t EYE` | q1t 5 yes row 19 no row 15 above 5 = yes |
| `other look yellow small rows4552 cols2026 [picture, Place:] 230483` | `other`, 19 | `EYE: look yellow small rows p1t p1u q1t q1u cols 2 0 2 6` | look hen [picture] Place: 2 3 0 4 8 3 |
| `these take34 tree4` | `these`, 20 | `digit ht 1 down 1` | take 3 4 ht 4 |
| `exam take48 lamp8` | `exam`, 21 | `digit hu 1 down 2` | take 4 8 hu 8 |
| `each hill4 yes were no form above4 = yes` | `each`, 22 | `jnot kt BOTTOM` | kt 4 yes row 23 no row 52 above 4 = yes |
| `were tree4 yes about no have above4 = yes` | `were`, 23 | `jnot ht KEEP` | ht 4 yes row 24 no row 54 above 4 = yes |
| `about tree4 U U add4 U = Y black Y` | `about`, 24 | `add a ht -6` | ht 4 -6 -6 add 4 -6 = -2 a -2 |
| `pers black Y yes form no rese above Y = no` | `pers`, 25 | `jpos a BOTTOM` | a -2 yes row 52 no row 26 above -2 = no |
| `rese hill4 flip4 = W milk W` | `rese`, 26 | `flip m kt` | kt 4 flip 4 = -4 m -4 |
| `even tree4 milk W add4 W =0 black0` | `even`, 27 | `add a ht m` | ht 4 m -4 add 4 -4 = 0 a 0 |
| `differe black0 k k times0 k =0 black0` | `differe`, 28 | `times a a 10` | a 0 10 10 times 0 10 = 0 a 0 |
| `result friend3 flip3 = X milk X` | `result`, 29 | `flip m ku` | ku 3 flip 3 = -3 m -3 |
| `work lamp8 milk X add8 X =5 milk5` | `work`, 30 | `add m hu m` | hu 8 m -3 add 8 -3 = 5 m 5 |
| `cons black0 milk5 add05 =5 black5` | `cons`, 31 | `add a a m` | a 0 m 5 add 0 5 = 5 a 5 |
| `effect black5 Z Z add5 Z =4 iron4` | `effect`, 32 | `add j a -1` | a 5 -1 -1 add 5 -1 = 4 j 4 |
| `been iron4 yes over no could above4 = yes` | `been`, 33 | `jpos j DOWN` | j 4 yes row 43 no row 34 above 4 = yes |
| `over black5 T T add5 T = Y iron Y` | `over`, 43 | `DOWN: add j a -7` | a 5 -7 -7 add 5 -7 = -2 j -2 |
| `prov iron Y yes inter no have above Y = no` | `prov`, 44 | `jnot j KEEP` | j -2 yes row 45 no row 54 above -2 = no |
| `have hill4 child4` | `have`, 54 | `KEEP: set bt kt` | kt 4 bt 4 |
| `techn friend333 add33 =6 snow6` | `techn`, 55 | `add bu ku 3` | ku 3 3 3 add 3 3 = 6 bu 6 |
| `exper snow6 R R add6 R = X iron X` | `exper`, 56 | `add j bu -9` | bu 6 -9 -9 add 6 -9 = -3 j -3 |
| `where iron X yes disc no comm above X = no` | `where`, 57 | `jnot j FIELD` | j -3 yes row 58 no row 60 above -3 = no |
| `comm child4 flip4 = W milk W` | `comm`, 60 | `FIELD: flip m bt` | bt 4 flip 4 = -4 m -4 |
| `than tree4 milk W add4 W =0 black0` | `than`, 61 | `add a ht m` | ht 4 m -4 add 4 -4 = 0 a 0 |
| `trans black0 k k times0 k =0 black0` | `trans`, 62 | `times a a 10` | a 0 10 10 times 0 10 = 0 a 0 |
| `first snow6 flip6 = U milk U` | `first`, 63 | `flip m bu` | bu 6 flip 6 = -6 m -6 |
| `more lamp8 milk U add8 U =2 milk2` | `more`, 64 | `add m hu m` | hu 8 m -6 add 8 -6 = 2 m 2 |
| `which black0 milk2 add02 =2 black2` | `which`, 65 | `add a a m` | a 0 m 2 add 0 2 = 2 a 2 |
| `they black2 Z Z add2 Z =1 black1` | `they`, 66 | `add a a -1` | a 2 -1 -1 add 2 -1 = 1 a 1 |
| `will black1 yes need no data above1 = yes` | `will`, 67 | `jpos a SAVE` | a 1 yes row 74 no row 68 above 1 = yes |
| `need save tree4 fire4` | `need`, 74 | `SAVE: save ht wt` | save ht 4 wt 4 |
| `pres save lamp8 summer8` | `pres`, 75 | `save hu wu` | save hu 8 wu 8 |
| `like save hill4 hill4` | `like`, 76 | `save kt kt` | save kt 4 kt 4 |
| `when save friend3 friend3` | `when`, 77 | `save ku ku` | save ku 3 ku 3 |
| `such save child4 child4` | `such`, 78 | `save bt bt` | save bt 4 bt 4 |
| `them save snow6 snow6` | `them`, 79 | `save bu bu` | save bu 6 bu 6 |
| `end` | end of the page | | |

## Page 2, `see`

91 rows in the program, 70 rows run, 932 tokens, 7 cells saved.

| Random name | Cell of the program |
|---|---|
| `stone` | `a` |
| `iron` | `ahead` (the car ahead) |
| `book` | `b` |
| `south` | `beside` (the car beside) |
| `child` | `bt` |
| `snow` | `bu` |
| `wall` | `ct` |
| `house` | `cu` |
| `rain` | `cv` |
| `cloud` | `dr1` |
| `white` | `dr2` |
| `glass` | `dt` |
| `black` | `du` |
| `morning` | `dx1` |
| `queen` | `dx2` |
| `sand` | `dy1` |
| `lake` | `j` |
| `hill` | `kt` |
| `friend` | `ku` |
| `king` | `lt` |
| `milk` | `lu` |
| `door` | `m` |
| `road` | `p2t` |
| `tree` | `p2u` |
| `bread` | `q2t` |
| `wind` | `q2u` |
| `horse` | `rt` |
| `red` | `ru` |
| `night` | `tt` |
| `salt` | `tu` |
| `blue` | `was1` |
| `east` | `was2` |
| `fire` | `wt` |
| `summer` | `wu` |


| What the model wrote | Its name, row of the program | The program's row | The same line in the program's names, numbers as numbers |
|---|---|---|---|
| `were fire4 Z Z add4 Z =3 lake3` | `were`, 1 | `add j wt -1` | wt 4 -1 -1 add 4 -1 = 3 j 3 |
| `could lake3 k k times3 k = q lake q` | `could`, 2 | `times j j 10` | j 3 10 10 times 3 10 = 29 j 29 |
| `cont lake q summer8 add q8 = r lake r` | `cont`, 3 | `add j j wu` | j 29 wu 8 add 29 8 = 35 j 35 |
| `those lake r X X add r X = q lake q` | `those`, 4 | `add j j -3` | j 35 -3 -3 add 35 -3 = 29 j 29 |
| `inst lake q yes will no end above q = yes` | `inst`, 5 | `jnot j LOST` | j 29 yes row 6 no end above 29 = yes |
| `will hill4 night4` | `will`, 6 | `set tt kt` | kt 4 tt 4 |
| `more friend3 X X add3 X =0 salt0` | `more`, 7 | `add tu ku -3` | ku 3 -3 -3 add 3 -3 = 0 tu 0 |
| `because salt011 add01 =1 lake1` | `because`, 8 | `add j tu 1` | tu 0 1 1 add 0 1 = 1 j 1 |
| `been lake1 yes even no disc above1 = yes` | `been`, 9 | `jpos j TOP` | j 1 yes row 12 no row 10 above 1 = yes |
| `even look small rows4046 cols0079 [picture, Place:] 203422` | `even`, 12 | `TOP: look small rows tt tu bt bu cols 0 0 7 9` | look ahead [picture] Place: 2 0 3 4 2 2 |
| `comm take12 wall2` | `comm`, 13 | `digit ct 1 right 1` | take 1 2 ct 2 |
| `would take20 house0` | `would`, 14 | `digit cu 1 right 2` | take 2 0 cu 0 |
| `time take34 glass4` | `time`, 15 | `digit dt 1 down 1` | take 3 4 dt 4 |
| `import take42 black2` | `import`, 16 | `digit du 1 down 2` | take 4 2 du 2 |
| `world wall211 add21 =3 lake3` | `world`, 17 | `add j ct 1` | ct 2 1 1 add 2 1 = 3 j 3 |
| `work lake3 yes than no from above3 = yes` | `work`, 18 | `jpos j S1` | j 3 yes row 24 no row 19 above 3 = yes |
| `than wall2 Y Y add2 Y =0 stone0` | `than`, 24 | `S1: add a ct -2` | ct 2 -2 -2 add 2 -2 = 0 a 0 |
| `well stone0 k k times0 k =0 stone0` | `well`, 25 | `times a a 10` | a 0 10 10 times 0 10 = 0 a 0 |
| `inter house0 X X add0 X = X book X` | `inter`, 26 | `add b cu -3` | cu 0 -3 -3 add 0 -3 = -3 b -3 |
| `rese stone0 book X add0 X = X stone X` | `rese`, 27 | `add a a b` | a 0 b -3 add 0 -3 = -3 a -3 |
| `techn stone X22 times X2 = U morning U` | `techn`, 28 | `times dx1 a 2` | a -3 2 2 times -3 2 = -6 dx1 -6 |
| `used fire4 flip4 = W door W` | `used`, 29 | `flip m wt` | wt 4 flip 4 = -4 m -4 |
| `that glass4 door W add4 W =0 stone0` | `that`, 30 | `add a dt m` | dt 4 m -4 add 4 -4 = 0 a 0 |
| `includ stone0 k k times0 k =0 stone0` | `includ`, 31 | `times a a 10` | a 0 10 10 times 0 10 = 0 a 0 |
| `what summer8 flip8 = S door S` | `what`, 32 | `flip m wu` | wu 8 flip 8 = -8 m -8 |
| `this black2 door S add2 S = U book U` | `this`, 33 | `add b du m` | du 2 m -8 add 2 -8 = -6 b -6 |
| `many stone0 book U add0 U = U stone U` | `many`, 34 | `add a a b` | a 0 b -6 add 0 -6 = -6 a -6 |
| `health stone U33 times U3 = N sand N` | `health`, 35 | `times dy1 a 3` | a -6 3 3 times -6 3 = -17 dy1 -17 |
| `need blue8 flip8 = S door S` | `need`, 36 | `flip m was1` | was1 8 flip 8 = -8 m -8 |
| `comp house0 door S add0 S = S cloud S` | `comp`, 37 | `add dr1 cu m` | cu 0 m -8 add 0 -8 = -8 dr1 -8 |
| `with cloud S22 times S2 = N cloud N` | `with`, 38 | `times dr1 dr1 2` | dr1 -8 2 2 times -8 2 = -17 dr1 -17 |
| `between summer8 Z Z add8 Z =7 tree7` | `between`, 39 | `E1: add p2u wu -1` | wu 8 -1 -1 add 8 -1 = 7 p2u 7 |
| `part fire4 road4` | `part`, 40 | `set p2t wt` | wt 4 p2t 4 |
| `produ tree711 add71 =8 lake8` | `produ`, 41 | `add j p2u 1` | p2u 7 1 1 add 7 1 = 8 j 8 |
| `years lake8 yes water no when above8 = yes` | `years`, 42 | `jpos j P3` | j 8 yes row 45 no row 43 above 8 = yes |
| `water summer833 add83 = k wind k` | `water`, 45 | `P3: add q2u wu 3` | wu 8 3 3 add 8 3 = 10 q2u 10 |
| `pers fire4 bread4` | `pers`, 46 | `set q2t wt` | wt 4 q2t 4 |
| `should wind k R R add k R =1 lake1` | `should`, 47 | `add j q2u -9` | q2u 10 -9 -9 add 10 -9 = 1 j 1 |
| `them lake1 yes cons no first above1 = yes` | `them`, 48 | `jnot j Q3` | j 1 yes row 49 no row 51 above 1 = yes |
| `cons wind k Q Q add k Q =0 wind0` | `cons`, 49 | `add q2u q2u -10` | q2u 10 -10 -10 add 10 -10 = 0 q2u 0 |
| `these bread411 add41 =5 bread5` | `these`, 50 | `add q2t q2t 1` | q2t 4 1 1 add 4 1 = 5 q2t 5 |
| `first fire4 X X add4 X =1 lake1` | `first`, 51 | `Q3: add j wt -3` | wt 4 -3 -3 add 4 -3 = 1 j 1 |
| `there lake1 yes people no commun above1 = yes` | `there`, 52 | `jpos j LEFT` | j 1 yes row 58 no row 53 above 1 = yes |
| `people00 king0` | `people`, 58 | `LEFT: set lt 0` | 0 0 lt 0 |
| `self00 milk0` | `self`, 59 | `set lu 0` | 0 0 lu 0 |
| `data22 horse2` | `data`, 60 | `set rt 2` | 2 2 rt 2 |
| `like00 red0` | `like`, 61 | `set ru 0` | 0 0 ru 0 |
| `stud look small rows4750 cols0020 [picture, Place:] 101490` | `stud`, 62 | `ASK: look small rows p2t p2u q2t q2u cols lt lu rt ru` | look beside [picture] Place: 1 0 1 4 9 0 |
| `each take11 wall1` | `each`, 63 | `digit ct 1 right 1` | take 1 1 ct 1 |
| `exper take20 rain0` | `exper`, 64 | `digit cv 1 right 2` | take 2 0 cv 0 |
| `into wall111 add11 =2 lake2` | `into`, 65 | `add j ct 1` | ct 1 1 1 add 1 1 = 2 j 2 |
| `prov lake2 yes other no then above2 = yes` | `prov`, 66 | `jpos j S2` | j 2 yes row 71 no row 67 above 2 = yes |
| `other wall1 Y Y add1 Y = Z stone Z` | `other`, 71 | `S2: add a ct -2` | ct 1 -2 -2 add 1 -2 = -1 a -1 |
| `make stone Z k k times Z k = Q stone Q` | `make`, 72 | `times a a 10` | a -1 10 10 times -1 10 = -10 a -10 |
| `result rain0 X X add0 X = X book X` | `result`, 73 | `add b cv -3` | cv 0 -3 -3 add 0 -3 = -3 b -3 |
| `know stone Q book X add Q X = P stone P` | `know`, 74 | `add a a b` | a -10 b -3 add -10 -3 = -12 a -12 |
| `diff stone P22 times P2 = L queen L` | `diff`, 75 | `times dx2 a 2` | a -12 2 2 times -12 2 = -24 dx2 -24 |
| `spec east0 flip0 =0 door0` | `spec`, 76 | `flip m was2` | was2 0 flip 0 = 0 m 0 |
| `over rain0 door0 add00 =0 white0` | `over`, 77 | `add dr2 cv m` | cv 0 m 0 add 0 0 = 0 dr2 0 |
| `they white022 times02 =0 white0` | `they`, 78 | `times dr2 dr2 2` | dr2 0 2 2 times 0 2 = 0 dr2 0 |
| `expl queen L size L = p door p` | `expl`, 79 | `size m dx2` | dx2 -24 size -24 = 24 m 24 |
| `such door p V V add p V = o door o` | `such`, 80 | `add m m -5` | m 24 -5 -5 add 24 -5 = 20 m 20 |
| `most door o yes trans no where above o = yes` | `most`, 81 | `jpos m E2` | m 20 yes row 85 no row 82 above 20 = yes |
| `trans save morning U morning U` | `trans`, 85 | `E2: save dx1 dx1` | save dx1 -6 dx1 -6 |
| `effect save sand N sand N` | `effect`, 86 | `save dy1 dy1` | save dy1 -17 dy1 -17 |
| `only save cloud N cloud N` | `only`, 87 | `save dr1 dr1` | save dr1 -17 dr1 -17 |
| `requ save house0 blue0` | `requ`, 88 | `save cu was1` | save cu 0 was1 0 |
| `develop save queen L queen L` | `develop`, 89 | `save dx2 dx2` | save dx2 -24 dx2 -24 |
| `year save white0 white0` | `year`, 90 | `save dr2 dr2` | save dr2 0 dr2 0 |
| `exam save rain0 east0` | `exam`, 91 | `save cv was2` | save cv 0 was2 0 |
| `end` | end of the page | | |

## Page 3, `decide`

93 rows in the program, 72 rows run, 809 tokens, 0 cells saved.

| Random name | Cell of the program |
|---|---|
| `child` | `bt` |
| `snow` | `bu` |
| `cloud` | `dr1` |
| `white` | `dr2` |
| `red` | `drift` |
| `morning` | `dx1` |
| `queen` | `dx2` |
| `sand` | `dy1` |
| `bread` | `dy2` |
| `north` | `enter` |
| `hill` | `kt` |
| `friend` | `ku` |
| `horse` | `miss` |
| `house` | `move` |
| `star` | `near` |
| `moon` | `rise` |
| `night` | `slot` (the button: 4 is UP) |
| `rain` | `stay` |
| `king` | `t` |
| `salt` | `up` |
| `blue` | `was1` |
| `east` | `was2` |
| `fire` | `wt` |
| `summer` | `wu` |


| What the model wrote | Its name, row of the program | The program's row | The same line in the program's names, numbers as numbers |
|---|---|---|---|
| `part00 bread0` | `part`, 1 | `set dy2 0` | 0 0 dy2 0 |
| `water11 salt1` | `water`, 2 | `L2: set up 1` | 1 1 up 1 |
| `every11 rain1` | `every`, 3 | `set stay 1` | 1 1 stay 1 |
| `also cloud N red N` | `also`, 4 | `set drift dr1` | dr1 -17 drift -17 |
| `know red N Q Q add N Q = K king K` | `know`, 5 | `add t drift -10` | drift -17 -10 -10 add -17 -10 = -29 t -29 |
| `should king K yes trans no commun above K = no` | `should`, 6 | `jnot t L3` | t -29 yes row 7 no row 8 above -29 = no |
| `commun red N l l add N l = V king V` | `commun`, 8 | `L3: add t drift 12` | drift -17 12 12 add -17 12 = -5 t -5 |
| `only king V yes people no system above V = no` | `only`, 9 | `jpos t L4` | t -5 yes row 11 no row 10 above -5 = no |
| `system red N o o add N o =3 red3` | `system`, 10 | `add drift drift 20` | drift -17 20 20 add -17 20 = 3 drift 3 |
| `people red3 W W add3 W = Z king Z` | `people`, 11 | `L4: add t drift -4` | drift 3 -4 -4 add 3 -4 = -1 t -1 |
| `when king Z yes other no will above Z = no` | `when`, 12 | `jnot t L5` | t -1 yes row 13 no row 14 above -1 = no |
| `will red355 add35 =8 king8` | `will`, 14 | `L5: add t drift 5` | drift 3 5 5 add 3 5 = 8 t 8 |
| `make king8 yes data no while above8 = yes` | `make`, 15 | `jpos t L6` | t 8 yes row 17 no row 16 above 8 = yes |
| `data hill4 X X add4 X =1 king1` | `data`, 17 | `L6: add t kt -3` | kt 4 -3 -3 add 4 -3 = 1 t 1 |
| `exper king1 yes just no what above1 = yes` | `exper`, 18 | `jpos t W1` | t 1 yes row 22 no row 19 above 1 = yes |
| `just red3 yes techn no rese above3 = yes` | `just`, 22 | `W1: jpos drift W3` | drift 3 yes row 24 no row 23 above 3 = yes |
| `techn sand N flip N = n moon n` | `techn`, 24 | `W3: flip rise dy1` | dy1 -17 flip -17 = 17 rise 17 |
| `because moon n R R add n R =8 north8` | `because`, 25 | `add enter rise -9` | rise 17 -9 -9 add 17 -9 = 8 enter 8 |
| `pres north8 S S add8 S =0 king0` | `pres`, 26 | `add t enter -8` | enter 8 -8 -8 add 8 -8 = 0 t 0 |
| `comm king0 yes first no like above0 = no` | `comm`, 27 | `jnot t L7` | t 0 yes row 28 no row 29 above 0 = no |
| `like north811 add81 =9 king9` | `like`, 29 | `L7: add t enter 1` | enter 8 1 1 add 8 1 = 9 t 9 |
| `inst king9 yes their no then above9 = yes` | `inst`, 30 | `jpos t L8` | t 9 yes row 32 no row 31 above 9 = yes |
| `their red3 north8 times38 = p house p` | `their`, 32 | `L8: times move drift enter` | drift 3 enter 8 times 3 8 = 24 move 24 |
| `exam house p quarter p =6 house6` | `exam`, 33 | `quarter move move` | move 24 quarter 24 = 6 move 6 |
| `comp morning U house6 add U6 =0 horse0` | `comp`, 34 | `add miss dx1 move` | dx1 -6 move 6 add -6 6 = 0 miss 0 |
| `includ horse0 size0 =0 horse0` | `includ`, 35 | `size miss miss` | miss 0 size 0 = 0 miss 0 |
| `import horse0 R R add0 R = R king R` | `import`, 36 | `add t miss -9` | miss 0 -9 -9 add 0 -9 = -9 t -9 |
| `than king R yes need no such above R = no` | `than`, 37 | `jpos t L9` | t -9 yes row 39 no row 38 above -9 = no |
| `such00 salt0` | `such`, 38 | `set up 0` | 0 0 up 0 |
| `need moon n S S add n S =9 king9` | `need`, 39 | `L9: add t rise -8` | rise 17 -8 -8 add 17 -8 = 9 t 9 |
| `more king9 yes self no over above9 = yes` | `more`, 40 | `jnot t L10` | t 9 yes row 41 no row 42 above 9 = yes |
| `self88 moon8` | `self`, 41 | `set rise 8` | 8 8 rise 8 |
| `over moon811 add81 =9 king9` | `over`, 42 | `L10: add t rise 1` | rise 8 1 1 add 8 1 = 9 t 9 |
| `even king9 yes produ no pers above9 = yes` | `even`, 43 | `jpos t L11` | t 9 yes row 45 no row 44 above 9 = yes |
| `produ red3 moon8 times38 = p house p` | `produ`, 45 | `L11: times move drift rise` | drift 3 rise 8 times 3 8 = 24 move 24 |
| `differe house p quarter p =6 house6` | `differe`, 46 | `quarter move move` | move 24 quarter 24 = 6 move 6 |
| `cons morning U house6 add U6 =0 horse0` | `cons`, 47 | `add miss dx1 move` | dx1 -6 move 6 add -6 6 = 0 miss 0 |
| `have horse0 size0 =0 horse0` | `have`, 48 | `size miss miss` | miss 0 size 0 = 0 miss 0 |
| `many horse0 R R add0 R = R king R` | `many`, 49 | `add t miss -9` | miss 0 -9 -9 add 0 -9 = -9 t -9 |
| `expl king R yes would no between above R = no` | `expl`, 50 | `jpos t L12` | t -9 yes row 52 no row 51 above -9 = no |
| `between00 salt0` | `between`, 51 | `set up 0` | 0 0 up 0 |
| `would morning U red3 add U3 = X star X` | `would`, 52 | `L12: add near dx1 drift` | dx1 -6 drift 3 add -6 3 = -3 near -3 |
| `been star X size X =3 star3` | `been`, 53 | `size near near` | near -3 size -3 = 3 near 3 |
| `form sand N99 add N9 = S king S` | `form`, 54 | `add t dy1 9` | dy1 -17 9 9 add -17 9 = -8 t -8 |
| `they king S yes that no supp above S = no` | `they`, 55 | `jpos t L13` | t -8 yes row 57 no row 56 above -8 = no |
| `supp x x star x` | `supp`, 56 | `set near 103` | 103 103 near 103 |
| `that star x R R add x R = w king w` | `that`, 57 | `L13: add t near -9` | near 103 -9 -9 add 103 -9 = 86 t 86 |
| `those king w yes well no develop above w = yes` | `those`, 58 | `jpos t L14` | t 86 yes row 60 no row 59 above 86 = yes |
| `well white0 red0` | `well`, 60 | `L14: set drift dr2` | dr2 0 drift 0 |
| `through red0 Q Q add0 Q = Q king Q` | `through`, 61 | `add t drift -10` | drift 0 -10 -10 add 0 -10 = -10 t -10 |
| `most king Q yes with no which above Q = no` | `most`, 62 | `jnot t L15` | t -10 yes row 63 no row 64 above -10 = no |
| `which red0 l l add0 l = l king l` | `which`, 64 | `L15: add t drift 12` | drift 0 12 12 add 0 12 = 12 t 12 |
| `call king l yes work no were above l = yes` | `call`, 65 | `jpos t L16` | t 12 yes row 67 no row 66 above 12 = yes |
| `work red0 W W add0 W = W king W` | `work`, 67 | `L16: add t drift -4` | drift 0 -4 -4 add 0 -4 = -4 t -4 |
| `learn king W yes health no your above W = no` | `learn`, 68 | `jnot t L17` | t -4 yes row 69 no row 70 above -4 = no |
| `your red055 add05 =5 king5` | `your`, 70 | `L17: add t drift 5` | drift 0 5 5 add 0 5 = 5 t 5 |
| `prov king5 yes into no cont above5 = yes` | `prov`, 71 | `jpos t L18` | t 5 yes row 73 no row 72 above 5 = yes |
| `into queen L red0 add L0 = L star L` | `into`, 73 | `L18: add near dx2 drift` | dx2 -24 drift 0 add -24 0 = -24 near -24 |
| `them star L size L = p star p` | `them`, 74 | `size near near` | near -24 size -24 = 24 near 24 |
| `used queen L horse L` | `used`, 75 | `set miss dx2` | dx2 -24 miss -24 |
| `these horse L size L = p horse p` | `these`, 76 | `size miss miss` | miss -24 size -24 = 24 miss 24 |
| `requ bread0 S S add0 S = S king S` | `requ`, 77 | `add t dy2 -8` | dy2 0 -8 -8 add 0 -8 = -8 t -8 |
| `stud king S yes result no could above S = no` | `stud`, 78 | `jnot t L19` | t -8 yes row 79 no row 80 above -8 = no |
| `could bread0 S S add0 S = S king S` | `could`, 80 | `L19: add t dy2 -8` | dy2 0 -8 -8 add 0 -8 = -8 t -8 |
| `some king S yes spec no year above S = no` | `some`, 81 | `jnot t L20` | t -8 yes row 82 no row 83 above -8 = no |
| `year star p S S add p S = n king n` | `year`, 83 | `L20: add t near -8` | near 24 -8 -8 add 24 -8 = 17 t 17 |
| `this king n yes effect no time above n = yes` | `this`, 84 | `jpos t L21` | t 17 yes row 86 no row 85 above 17 = yes |
| `effect horse p S S add p S = n king n` | `effect`, 86 | `L21: add t miss -8` | miss 24 -8 -8 add 24 -8 = 17 t 17 |
| `high king n yes disc no world above n = yes` | `high`, 87 | `jpos t L22` | t 17 yes row 89 no row 88 above 17 = yes |
| `disc00 night0` | `disc`, 89 | `L22: set slot 0` | 0 0 slot 0 |
| `help salt0 yes from no inter above0 = no` | `help`, 90 | `jnot up L23` | up 0 yes row 91 no row 92 above 0 = no |
| `inter rain1 yes end no diff above1 = yes` | `inter`, 92 | `L23: jpos stay L24` | stay 1 yes end no row 93 above 1 = yes |
| `end` | end of the page | | |
