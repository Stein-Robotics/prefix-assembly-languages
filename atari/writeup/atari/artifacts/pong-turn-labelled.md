# One decision of Pong, line by line

![The picture the model was given](pong-turn-frame.png)

The picture showed the ball low on the screen, moving down and to the right towards the model's paddle, which is the green one on the right. The model chose DOWN: it worked out that the ball will be 6 pixels below the paddle when it arrives, and more than 2 is enough to move.

Each line below is one row of the program as the model wrote it: first the line's name, then the values it works on, the operation, and after `=` the result and the cell where the result is kept. The names of lines and cells are random words, chosen before play, and mean nothing; the last column gives the same line with readable names.

Places on the screen are given in steps, 80 across and 80 down. A single letter stands for a number of 10 or more or below 0; the list is at the end. The program has more rows than are shown, because the model jumps over those that a decision does not need. A table row that begins "put in by the surrounding code" shows what the model did not write. Everything else is the model's.

## The paddle: the model finds it 67 steps down the screen and keeps the two digits.

| What the model wrote | Its name, row of the program | The program's row | The same line in the program's names, numbers as numbers |
|---|---|---|---|
| put in by the surrounding code, before the first line: `fish6 city7 winter6 ship7 start` | | | values kept earlier: was1 6, was2 7, pwas1 6, pwas2 7 |
| `supp look green tall rows0079 cols6973 [picture, Place:] 712672` | `supp`, 1 | `look pad` | look pad [picture] Place: 7 1 2 6 7 2 |
| put in by the surrounding code in the line above: the words and numbers `green tall rows0079 cols6973` (in place of the name `tree`, which the model wrote), the picture and the word `Place:` | | | the digits after `Place:` are the model's answer |
| `will take36 milk6` | `will`, 2 | `take py1 3` | take 3 6 py1 6 |
| `that take47 hill7` | `that`, 3 | `take py2 4` | take 4 7 py2 7 |

## The ball: the model finds it 53 steps across and 68 steps down and keeps the four digits.

| What the model wrote | Its name, row of the program | The program's row | The same line in the program's names, numbers as numbers |
|---|---|---|---|
| `import look north [picture, Place:] 531683` | `import`, 4 | `look ball` | look ball [picture] Place: 5 3 1 6 8 3 |
| put in by the surrounding code in the line above: the picture and the word `Place:` | | | the digits after `Place:` are the model's answer |
| `comp take15 red5` | `comp`, 5 | `take bx1 1` | take 1 5 bx1 5 |
| `just take23 blue3` | `just`, 6 | `take bx2 2` | take 2 3 bx2 3 |
| `part take36 horse6` | `part`, 7 | `take by1 3` | take 3 6 by1 6 |
| `first take48 bread8` | `first`, 8 | `take by2 4` | take 4 8 by2 8 |

## Is anything missing: the places of ball and paddle are known for this decision and for the last one, so the work goes on.

| What the model wrote | Its name, row of the program | The program's row | The same line in the program's names, numbers as numbers |
|---|---|---|---|
| `includ22 sand2` | `includ`, 9 | `set slot 2` | 2 2 slot 2 |
| `they horse6 milk6 add66 = l friend l` | `they`, 10 | `add there by1 py1` | by1 6 py1 6 add 6 6 = 12 there 12 |
| `make friend l fish6 add l6 = n friend n` | `make`, 11 | `add there there was1` | there 12 was1 6 add 12 6 = 17 there 17 |
| `have friend n winter6 add n6 = p friend p` | `have`, 12 | `add there there pwas1` | there 17 pwas1 6 add 17 6 = 24 there 24 |
| `about friend p11 add p1 = p friend p` | `about`, 13 | `add there there 1` | there 24 1 1 add 24 1 = 24 there 24 |
| `these friend p yes techn no people above p = yes` | `these`, 14 | `jnot there 89` | there 24 yes row 15 no row 89 above 24 = yes |

## The ball's speed: it moved 1 step down since the last decision, so the speed is taken as 1 pixel a frame.

| What the model wrote | Its name, row of the program | The program's row | The same line in the program's names, numbers as numbers |
|---|---|---|---|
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

## The time until the ball reaches the paddle: it is 35 pixels away, and the program takes 20 frames, the most it looks ahead.

| What the model wrote | Its name, row of the program | The program's row | The same line in the program's names, numbers as numbers |
|---|---|---|---|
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

## How far the ball will move down in that time: 20 frames at 1 pixel a frame are 20 pixels.

| What the model wrote | Its name, row of the program | The program's row | The same line in the program's names, numbers as numbers |
|---|---|---|---|
| `pers queen o road1 times o1 = o iron o` | `pers`, 39 | `times shift lead vel` | lead 20 vel 1 times 20 1 = 20 shift 20 |

## The top wall: the ball does not reach it, so the 20 pixels stay.

| What the model wrote | Its name, row of the program | The program's row | The same line in the program's names, numbers as numbers |
|---|---|---|---|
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

## The bottom wall: it is only 12 pixels below the ball, so the ball bounces, and it will end 4 pixels lower than it is now.

| What the model wrote | Its name, row of the program | The program's row | The same line in the program's names, numbers as numbers |
|---|---|---|---|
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

## The ball against the paddle: it is 2 pixels below the paddle now and will be 6 pixels below it.

| What the model wrote | Its name, row of the program | The program's row | The same line in the program's names, numbers as numbers |
|---|---|---|---|
| `inter milk6 flip6 = U lake U` | `inter`, 65 | `flip t py1` | py1 6 flip 6 = -6 t -6 |
| `over horse6 lake U add6 U =0 wall0` | `over`, 66 | `add t1 by1 t` | by1 6 t -6 add 6 -6 = 0 t1 0 |
| `pres wall0 k k times0 k =0 moon0` | `pres`, 67 | `times err t1 10` | t1 0 10 10 times 0 10 = 0 err 0 |
| `develop hill7 flip7 = T lake T` | `develop`, 68 | `flip t py2` | py2 7 flip 7 = -7 t -7 |
| `your bread8 lake T add8 T =1 wall1` | `your`, 69 | `add t1 by2 t` | by2 8 t -7 add 8 -7 = 1 t1 1 |
| `produ moon0 wall1 add01 =1 moon1` | `produ`, 70 | `add err err t1` | err 0 t1 1 add 0 1 = 1 err 1 |
| `such moon122 times12 =2 moon2` | `such`, 71 | `times err err 2` | err 1 2 2 times 1 2 = 2 err 2 |
| `differe moon2 iron4 add24 =6 moon6` | `differe`, 72 | `add err err shift` | err 2 shift 4 add 2 4 = 6 err 6 |

## The paddle's own movement: it has not moved since the last decision, so the 6 pixels stay.

| What the model wrote | Its name, row of the program | The program's row | The same line in the program's names, numbers as numbers |
|---|---|---|---|
| `their winter6 flip6 = U lake U` | `their`, 73 | `flip t pwas1` | pwas1 6 flip 6 = -6 t -6 |
| `disc milk6 lake U add6 U =0 wall0` | `disc`, 74 | `add t1 py1 t` | py1 6 t -6 add 6 -6 = 0 t1 0 |
| `into wall0 k k times0 k =0 house0` | `into`, 75 | `times slide t1 10` | t1 0 10 10 times 0 10 = 0 slide 0 |
| `work ship7 flip7 = T lake T` | `work`, 76 | `flip t pwas2` | pwas2 7 flip 7 = -7 t -7 |
| `effect hill7 lake T add7 T =0 wall0` | `effect`, 77 | `add t1 py2 t` | py2 7 t -7 add 7 -7 = 0 t1 0 |
| `prov house0 wall0 add00 =0 house0` | `prov`, 78 | `add slide slide t1` | slide 0 t1 0 add 0 0 = 0 slide 0 |
| `what house022 times02 =0 house0` | `what`, 79 | `times slide slide 2` | slide 0 2 2 times 0 2 = 0 slide 0 |
| `from house0 flip0 =0 lake0` | `from`, 80 | `flip t slide` | slide 0 flip 0 = 0 t 0 |
| `data moon6 lake0 add60 =6 moon6` | `data`, 81 | `add err err t` | err 6 t 0 add 6 0 = 6 err 6 |

## The button: 6 pixels is more than 2, so the model chooses DOWN.

| What the model wrote | Its name, row of the program | The program's row | The same line in the program's names, numbers as numbers |
|---|---|---|---|
| `requ11 sand1` | `requ`, 82 | `set slot 1` | 1 1 slot 1 |
| `been moon633 add63 =9 lake9` | `been`, 83 | `add t err 3` | err 6 3 3 add 6 3 = 9 t 9 |
| `than lake9 yes them no people above9 = yes` | `than`, 84 | `jnot t 89` | t 9 yes row 85 no row 89 above 9 = yes |
| `them22 sand2` | `them`, 85 | `set slot 2` | 2 2 slot 2 |
| `well moon6 Y Y add6 Y =4 lake4` | `well`, 86 | `add t err -2` | err 6 -2 -2 add 6 -2 = 4 t 4 |
| `also lake4 yes call no people above4 = yes` | `also`, 87 | `jnot t 89` | t 4 yes row 88 no row 89 above 4 = yes |
| `call33 sand3` | `call`, 88 | `set slot 3` | 3 3 slot 3 |

## Kept for the next decision: how far down the ball is, 68 steps, and the paddle, 67 steps.

| What the model wrote | Its name, row of the program | The program's row | The same line in the program's names, numbers as numbers |
|---|---|---|---|
| `people save horse6 fish6` | `people`, 89 | `save by1 was1` | save by1 6 was1 6 |
| `some save bread8 city8` | `some`, 90 | `save by2 was2` | save by2 8 was2 8 |
| `cons save milk6 winter6` | `cons`, 91 | `save py1 pwas1` | save py1 6 pwas1 6 |
| `help save hill7 ship7` | `help`, 92 | `save py2 pwas2` | save py2 7 pwas2 7 |
| `end` | end of the page | | |

## The forms of a line, and the numbers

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
