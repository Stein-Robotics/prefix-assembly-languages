import Crossing.Exec
/-! Written by tools/pal2lean.py from the .pal files named below, through `parse` of scripts/exp310_page.py. Do not edit.
The comment beside each row is its number and its text. -/
namespace Crossing

/-- programs/crossing.pal, sha256 8c0165ee9675f0ae1e8b71a838abcf2d046bd4a54b629dd117df0db88b42938a -/
def crossingE : Page where
  opens := [.c1, .c2, .was]
  rows := [
    .set .permit (.num (0)),                                     -- 0  set permit 0
    .set .slot (.num (2)),                                       -- 1  set slot 2
    .set .g (.num (0)),                                          -- 2  set g 0
    .jnot (.cell .was) 6,                                        -- 3  jnot was REST
    .jpos (.cell .c1) 28,                                        -- 4  jpos c1 ONE
    .jpos (.cell .c2) 31,                                        -- 5  jpos c2 TWO
    .set .c1 (.num (0)),                                         -- 6  REST: set c1 0
    .set .c2 (.num (0)),                                         -- 7  set c2 0
    .look [.small] (.num (0)) (.num (6)) (.num (1)) (.num (5)) (.num (3)) (.num (3)) (.num (3)) (.num (7)), -- 8  look small rows 0 6 1 5 cols 3 3 3 7
    .digit .r1 .down1,                                           -- 9  digit r1 1 down 1
    .digit .r2 .down2,                                           -- 10  digit r2 1 down 2
    .jnot (.cell .r1) 20,                                        -- 11  jnot r1 RED
    .add .j (.cell .r1) (.num (-1)),                             -- 12  add j r1 -1
    .jpos (.cell .j) 20,                                         -- 13  jpos j RED
    .add .j (.cell .r2) (.num (-4)),                             -- 14  add j r2 -4
    .jpos (.cell .j) 20,                                         -- 15  jpos j RED
    .add .j (.cell .r2) (.num (-1)),                             -- 16  add j r2 -1
    .jnot (.cell .j) 20,                                         -- 17  jnot j RED
    .set .g (.num (1)),                                          -- 18  set g 1
    .jpos (.cell .was) 26,                                       -- 19  jpos was START
    .jnot (.cell .permit) 35,                                    -- 20  RED: jnot permit KEEP
    .look [.blue, .small] (.num (6)) (.num (1)) (.num (6)) (.num (9)) (.num (0)) (.num (0)) (.num (7)) (.num (9)), -- 21  look blue small rows 6 1 6 9 cols 0 0 7 9
    .digit .w1 .right1,                                          -- 22  digit w1 1 right 1
    .add .j (.cell .w1) (.num (-5)),                             -- 23  add j w1 -5
    .jnot (.cell .j) 35,                                         -- 24  jnot j KEEP
    .jnot (.cell .permit) 35,                                    -- 25  jnot permit KEEP
    .set .c1 (.num (10)),                                        -- 26  START: set c1 10
    .set .c2 (.num (9)),                                         -- 27  set c2 9
    .add .c1 (.cell .c1) (.num (-1)),                            -- 28  ONE: add c1 c1 -1
    .jpos (.cell .c1) 33,                                        -- 29  jpos c1 GO
    .jpos (.cell .c2) 33,                                        -- 30  jpos c2 GO
    .add .c2 (.cell .c2) (.num (-1)),                            -- 31  TWO: add c2 c2 -1
    .jnot (.cell .c2) 35,                                        -- 32  jnot c2 KEEP
    .set .slot (.num (1)),                                       -- 33  GO: set slot 1
    .set .g (.num (1)),                                          -- 34  set g 1
    .save .c1 .c1,                                               -- 35  KEEP: save c1 c1
    .save .c2 .c2,                                               -- 36  save c2 c2
    .save .g .was,                                               -- 37  save g was
    .done                                                        -- 38  end
  ]

/-- programs/crossing-permit.pal, sha256 9370bc631d49072ce71e3d3da3d04e4381686bdd008b1a03045d2427862085cb -/
def crossingPermit : Page where
  opens := [.c1, .c2, .was]
  rows := [
    .set .permit (.num (1)),                                     -- 0  set permit 1
    .set .slot (.num (2)),                                       -- 1  set slot 2
    .set .g (.num (0)),                                          -- 2  set g 0
    .jnot (.cell .was) 6,                                        -- 3  jnot was REST
    .jpos (.cell .c1) 28,                                        -- 4  jpos c1 ONE
    .jpos (.cell .c2) 31,                                        -- 5  jpos c2 TWO
    .set .c1 (.num (0)),                                         -- 6  REST: set c1 0
    .set .c2 (.num (0)),                                         -- 7  set c2 0
    .look [.small] (.num (0)) (.num (6)) (.num (1)) (.num (5)) (.num (3)) (.num (3)) (.num (3)) (.num (7)), -- 8  look small rows 0 6 1 5 cols 3 3 3 7
    .digit .r1 .down1,                                           -- 9  digit r1 1 down 1
    .digit .r2 .down2,                                           -- 10  digit r2 1 down 2
    .jnot (.cell .r1) 20,                                        -- 11  jnot r1 RED
    .add .j (.cell .r1) (.num (-1)),                             -- 12  add j r1 -1
    .jpos (.cell .j) 20,                                         -- 13  jpos j RED
    .add .j (.cell .r2) (.num (-4)),                             -- 14  add j r2 -4
    .jpos (.cell .j) 20,                                         -- 15  jpos j RED
    .add .j (.cell .r2) (.num (-1)),                             -- 16  add j r2 -1
    .jnot (.cell .j) 20,                                         -- 17  jnot j RED
    .set .g (.num (1)),                                          -- 18  set g 1
    .jpos (.cell .was) 26,                                       -- 19  jpos was START
    .jnot (.cell .permit) 35,                                    -- 20  RED: jnot permit KEEP
    .look [.blue, .small] (.num (6)) (.num (1)) (.num (6)) (.num (9)) (.num (0)) (.num (0)) (.num (7)) (.num (9)), -- 21  look blue small rows 6 1 6 9 cols 0 0 7 9
    .digit .w1 .right1,                                          -- 22  digit w1 1 right 1
    .add .j (.cell .w1) (.num (-5)),                             -- 23  add j w1 -5
    .jnot (.cell .j) 35,                                         -- 24  jnot j KEEP
    .jnot (.cell .permit) 35,                                    -- 25  jnot permit KEEP
    .set .c1 (.num (10)),                                        -- 26  START: set c1 10
    .set .c2 (.num (9)),                                         -- 27  set c2 9
    .add .c1 (.cell .c1) (.num (-1)),                            -- 28  ONE: add c1 c1 -1
    .jpos (.cell .c1) 33,                                        -- 29  jpos c1 GO
    .jpos (.cell .c2) 33,                                        -- 30  jpos c2 GO
    .add .c2 (.cell .c2) (.num (-1)),                            -- 31  TWO: add c2 c2 -1
    .jnot (.cell .c2) 35,                                        -- 32  jnot c2 KEEP
    .set .slot (.num (1)),                                       -- 33  GO: set slot 1
    .set .g (.num (1)),                                          -- 34  set g 1
    .save .c1 .c1,                                               -- 35  KEEP: save c1 c1
    .save .c2 .c2,                                               -- 36  save c2 c2
    .save .g .was,                                               -- 37  save g was
    .done                                                        -- 38  end
  ]

/-- programs/designs/a.pal, sha256 1adca3162d5891ce03820a7fb9daff6efcabae9ccafb799de8858e51ccd3137d -/
def designA : Page where
  opens := [.c1, .c2]
  rows := [
    .set .permit (.num (0)),                                     -- 0  set permit 0
    .set .slot (.num (2)),                                       -- 1  set slot 2
    .jpos (.cell .c1) 4,                                         -- 2  jpos c1 A
    .set .c1 (.num (0)),                                         -- 3  set c1 0
    .add .j (.cell .c1) (.num (-10)),                            -- 4  A: add j c1 -10
    .jnot (.cell .j) 7,                                          -- 5  jnot j B
    .set .c1 (.num (10)),                                        -- 6  set c1 10
    .jpos (.cell .c2) 9,                                         -- 7  B: jpos c2 C
    .set .c2 (.num (0)),                                         -- 8  set c2 0
    .add .j (.cell .c2) (.num (-10)),                            -- 9  C: add j c2 -10
    .jnot (.cell .j) 12,                                         -- 10  jnot j D
    .set .c2 (.num (10)),                                        -- 11  set c2 10
    .add .j (.cell .c1) (.cell .c2),                             -- 12  D: add j c1 c2
    .jpos (.cell .j) 31,                                         -- 13  jpos j WALK
    .look [.small] (.num (0)) (.num (6)) (.num (1)) (.num (5)) (.num (3)) (.num (3)) (.num (3)) (.num (7)), -- 14  look small rows 0 6 1 5 cols 3 3 3 7
    .digit .r1 .down1,                                           -- 15  digit r1 1 down 1
    .digit .r2 .down2,                                           -- 16  digit r2 1 down 2
    .jnot (.cell .r1) 24,                                        -- 17  jnot r1 RED
    .add .j (.cell .r1) (.num (-1)),                             -- 18  add j r1 -1
    .jpos (.cell .j) 24,                                         -- 19  jpos j RED
    .add .j (.cell .r2) (.num (-4)),                             -- 20  add j r2 -4
    .jpos (.cell .j) 24,                                         -- 21  jpos j RED
    .add .j (.cell .r2) (.num (-1)),                             -- 22  add j r2 -1
    .jpos (.cell .j) 29,                                         -- 23  jpos j START
    .jnot (.cell .permit) 38,                                    -- 24  RED: jnot permit KEEP
    .look [.blue, .small] (.num (6)) (.num (1)) (.num (6)) (.num (9)) (.num (0)) (.num (0)) (.num (7)) (.num (9)), -- 25  look blue small rows 6 1 6 9 cols 0 0 7 9
    .digit .w1 .right1,                                          -- 26  digit w1 1 right 1
    .add .j (.cell .w1) (.num (-5)),                             -- 27  add j w1 -5
    .jnot (.cell .j) 38,                                         -- 28  jnot j KEEP
    .set .c1 (.num (10)),                                        -- 29  START: set c1 10
    .set .c2 (.num (9)),                                         -- 30  set c2 9
    .jnot (.cell .c1) 34,                                        -- 31  WALK: jnot c1 TWO
    .add .c1 (.cell .c1) (.num (-1)),                            -- 32  add c1 c1 -1
    .jpos (.cell .slot) 35,                                      -- 33  jpos slot LAST
    .add .c2 (.cell .c2) (.num (-1)),                            -- 34  TWO: add c2 c2 -1
    .add .j (.cell .c1) (.cell .c2),                             -- 35  LAST: add j c1 c2
    .jnot (.cell .j) 38,                                         -- 36  jnot j KEEP
    .set .slot (.num (1)),                                       -- 37  set slot 1
    .save .c1 .c1,                                               -- 38  KEEP: save c1 c1
    .save .c2 .c2,                                               -- 39  save c2 c2
    .done                                                        -- 40  end
  ]

/-- programs/designs/b.pal, sha256 a5715cb83cebe7ef72994737a02990b27f6eb3f663e829f0122a6a88019029bc -/
def designB : Page where
  opens := [.c1, .c2, .was]
  rows := [
    .set .permit (.num (0)),                                     -- 0  set permit 0
    .set .slot (.num (2)),                                       -- 1  set slot 2
    .set .g (.num (0)),                                          -- 2  set g 0
    .jpos (.cell .c1) 5,                                         -- 3  jpos c1 A
    .set .c1 (.num (0)),                                         -- 4  set c1 0
    .add .j (.cell .c1) (.num (-10)),                            -- 5  A: add j c1 -10
    .jnot (.cell .j) 8,                                          -- 6  jnot j B
    .set .c1 (.num (10)),                                        -- 7  set c1 10
    .jpos (.cell .c2) 10,                                        -- 8  B: jpos c2 C
    .set .c2 (.num (0)),                                         -- 9  set c2 0
    .add .j (.cell .c2) (.num (-10)),                            -- 10  C: add j c2 -10
    .jnot (.cell .j) 13,                                         -- 11  jnot j D
    .set .c2 (.num (10)),                                        -- 12  set c2 10
    .add .j (.cell .c1) (.cell .c2),                             -- 13  D: add j c1 c2
    .jpos (.cell .j) 34,                                         -- 14  jpos j WALK
    .look [.small] (.num (0)) (.num (6)) (.num (1)) (.num (5)) (.num (3)) (.num (3)) (.num (3)) (.num (7)), -- 15  look small rows 0 6 1 5 cols 3 3 3 7
    .digit .r1 .down1,                                           -- 16  digit r1 1 down 1
    .digit .r2 .down2,                                           -- 17  digit r2 1 down 2
    .jnot (.cell .r1) 27,                                        -- 18  jnot r1 RED
    .add .j (.cell .r1) (.num (-1)),                             -- 19  add j r1 -1
    .jpos (.cell .j) 27,                                         -- 20  jpos j RED
    .add .j (.cell .r2) (.num (-4)),                             -- 21  add j r2 -4
    .jpos (.cell .j) 27,                                         -- 22  jpos j RED
    .add .j (.cell .r2) (.num (-1)),                             -- 23  add j r2 -1
    .jnot (.cell .j) 27,                                         -- 24  jnot j RED
    .set .g (.num (1)),                                          -- 25  set g 1
    .jpos (.cell .was) 32,                                       -- 26  jpos was START
    .jnot (.cell .permit) 41,                                    -- 27  RED: jnot permit KEEP
    .look [.blue, .small] (.num (6)) (.num (1)) (.num (6)) (.num (9)) (.num (0)) (.num (0)) (.num (7)) (.num (9)), -- 28  look blue small rows 6 1 6 9 cols 0 0 7 9
    .digit .w1 .right1,                                          -- 29  digit w1 1 right 1
    .add .j (.cell .w1) (.num (-5)),                             -- 30  add j w1 -5
    .jnot (.cell .j) 41,                                         -- 31  jnot j KEEP
    .set .c1 (.num (10)),                                        -- 32  START: set c1 10
    .set .c2 (.num (9)),                                         -- 33  set c2 9
    .jnot (.cell .c1) 37,                                        -- 34  WALK: jnot c1 TWO
    .add .c1 (.cell .c1) (.num (-1)),                            -- 35  add c1 c1 -1
    .jpos (.cell .slot) 38,                                      -- 36  jpos slot LAST
    .add .c2 (.cell .c2) (.num (-1)),                            -- 37  TWO: add c2 c2 -1
    .add .j (.cell .c1) (.cell .c2),                             -- 38  LAST: add j c1 c2
    .jnot (.cell .j) 41,                                         -- 39  jnot j KEEP
    .set .slot (.num (1)),                                       -- 40  set slot 1
    .save .c1 .c1,                                               -- 41  KEEP: save c1 c1
    .save .c2 .c2,                                               -- 42  save c2 c2
    .save .g .was,                                               -- 43  save g was
    .done                                                        -- 44  end
  ]

/-- programs/designs/c.pal, sha256 37ec022715401b4d7c5aae1b3fc376403cc1515f93a99af1b21e0afcaebce2b5 -/
def designC : Page where
  opens := []
  rows := [
    .set .permit (.num (0)),                                     -- 0  set permit 0
    .set .slot (.num (2)),                                       -- 1  set slot 2
    .look [.yellow, .small] (.num (0)) (.num (8)) (.num (6)) (.num (5)) (.num (1)) (.num (9)) (.num (2)) (.num (8)), -- 2  look yellow small rows 0 8 6 5 cols 1 9 2 8
    .digit .y1 .down1,                                           -- 3  digit y1 1 down 1
    .jnot (.cell .y1) 7,                                         -- 4  jnot y1 KERB
    .add .j (.cell .y1) (.num (-5)),                             -- 5  add j y1 -5
    .jnot (.cell .j) 22,                                         -- 6  jnot j GO
    .look [.small] (.num (0)) (.num (6)) (.num (1)) (.num (5)) (.num (3)) (.num (3)) (.num (3)) (.num (7)), -- 7  KERB: look small rows 0 6 1 5 cols 3 3 3 7
    .digit .r1 .down1,                                           -- 8  digit r1 1 down 1
    .digit .r2 .down2,                                           -- 9  digit r2 1 down 2
    .jnot (.cell .r1) 17,                                        -- 10  jnot r1 RED
    .add .j (.cell .r1) (.num (-1)),                             -- 11  add j r1 -1
    .jpos (.cell .j) 17,                                         -- 12  jpos j RED
    .add .j (.cell .r2) (.num (-4)),                             -- 13  add j r2 -4
    .jpos (.cell .j) 17,                                         -- 14  jpos j RED
    .add .j (.cell .r2) (.num (-1)),                             -- 15  add j r2 -1
    .jpos (.cell .j) 22,                                         -- 16  jpos j GO
    .jnot (.cell .permit) 23,                                    -- 17  RED: jnot permit KEEP
    .look [.blue, .small] (.num (6)) (.num (1)) (.num (6)) (.num (9)) (.num (0)) (.num (0)) (.num (7)) (.num (9)), -- 18  look blue small rows 6 1 6 9 cols 0 0 7 9
    .digit .w1 .right1,                                          -- 19  digit w1 1 right 1
    .add .j (.cell .w1) (.num (-5)),                             -- 20  add j w1 -5
    .jnot (.cell .j) 23,                                         -- 21  jnot j KEEP
    .set .slot (.num (1)),                                       -- 22  GO: set slot 1
    .done                                                        -- 23  KEEP: end
  ]

/-- programs/designs/d.pal, sha256 a2b95a69ec2bbe6bffe85ac323aff12461b989a15865a396d8061dcecca9d6c8 -/
def designD : Page where
  opens := [.c1, .c2]
  rows := [
    .set .permit (.num (0)),                                     -- 0  set permit 0
    .set .slot (.num (2)),                                       -- 1  set slot 2
    .jpos (.cell .c1) 4,                                         -- 2  jpos c1 A
    .set .c1 (.num (0)),                                         -- 3  set c1 0
    .add .j (.cell .c1) (.num (-10)),                            -- 4  A: add j c1 -10
    .jnot (.cell .j) 7,                                          -- 5  jnot j B
    .set .c1 (.num (10)),                                        -- 6  set c1 10
    .jpos (.cell .c2) 9,                                         -- 7  B: jpos c2 C
    .set .c2 (.num (0)),                                         -- 8  set c2 0
    .add .j (.cell .c2) (.num (-10)),                            -- 9  C: add j c2 -10
    .jnot (.cell .j) 12,                                         -- 10  jnot j D
    .set .c2 (.num (10)),                                        -- 11  set c2 10
    .add .j (.cell .c1) (.cell .c2),                             -- 12  D: add j c1 c2
    .jpos (.cell .j) 41,                                         -- 13  jpos j WALK
    .look [.small] (.num (0)) (.num (6)) (.num (1)) (.num (5)) (.num (3)) (.num (3)) (.num (3)) (.num (7)), -- 14  look small rows 0 6 1 5 cols 3 3 3 7
    .digit .r1 .down1,                                           -- 15  digit r1 1 down 1
    .digit .r2 .down2,                                           -- 16  digit r2 1 down 2
    .jnot (.cell .r1) 34,                                        -- 17  jnot r1 RED
    .add .j (.cell .r1) (.num (-1)),                             -- 18  add j r1 -1
    .jpos (.cell .j) 34,                                         -- 19  jpos j RED
    .add .j (.cell .r2) (.num (-4)),                             -- 20  add j r2 -4
    .jpos (.cell .j) 34,                                         -- 21  jpos j RED
    .add .j (.cell .r2) (.num (-1)),                             -- 22  add j r2 -1
    .jnot (.cell .j) 34,                                         -- 23  jnot j RED
    .look [.tiny] (.num (0)) (.num (6)) (.num (1)) (.num (5)) (.num (3)) (.num (3)) (.num (3)) (.num (7)), -- 24  look tiny rows 0 6 1 5 cols 3 3 3 7
    .digit .s1 .down1,                                           -- 25  digit s1 1 down 1
    .digit .s2 .down2,                                           -- 26  digit s2 1 down 2
    .jnot (.cell .s1) 34,                                        -- 27  jnot s1 RED
    .add .j (.cell .s1) (.num (-1)),                             -- 28  add j s1 -1
    .jpos (.cell .j) 34,                                         -- 29  jpos j RED
    .add .j (.cell .s2) (.num (-4)),                             -- 30  add j s2 -4
    .jpos (.cell .j) 34,                                         -- 31  jpos j RED
    .add .j (.cell .s2) (.num (-1)),                             -- 32  add j s2 -1
    .jpos (.cell .j) 39,                                         -- 33  jpos j START
    .jnot (.cell .permit) 48,                                    -- 34  RED: jnot permit KEEP
    .look [.blue, .small] (.num (6)) (.num (1)) (.num (6)) (.num (9)) (.num (0)) (.num (0)) (.num (7)) (.num (9)), -- 35  look blue small rows 6 1 6 9 cols 0 0 7 9
    .digit .w1 .right1,                                          -- 36  digit w1 1 right 1
    .add .j (.cell .w1) (.num (-5)),                             -- 37  add j w1 -5
    .jnot (.cell .j) 48,                                         -- 38  jnot j KEEP
    .set .c1 (.num (10)),                                        -- 39  START: set c1 10
    .set .c2 (.num (9)),                                         -- 40  set c2 9
    .jnot (.cell .c1) 44,                                        -- 41  WALK: jnot c1 TWO
    .add .c1 (.cell .c1) (.num (-1)),                            -- 42  add c1 c1 -1
    .jpos (.cell .slot) 45,                                      -- 43  jpos slot LAST
    .add .c2 (.cell .c2) (.num (-1)),                            -- 44  TWO: add c2 c2 -1
    .add .j (.cell .c1) (.cell .c2),                             -- 45  LAST: add j c1 c2
    .jnot (.cell .j) 48,                                         -- 46  jnot j KEEP
    .set .slot (.num (1)),                                       -- 47  set slot 1
    .save .c1 .c1,                                               -- 48  KEEP: save c1 c1
    .save .c2 .c2,                                               -- 49  save c2 c2
    .done                                                        -- 50  end
  ]

/-- programs/designs/e.pal, sha256 8c0165ee9675f0ae1e8b71a838abcf2d046bd4a54b629dd117df0db88b42938a -/
def designE : Page where
  opens := [.c1, .c2, .was]
  rows := [
    .set .permit (.num (0)),                                     -- 0  set permit 0
    .set .slot (.num (2)),                                       -- 1  set slot 2
    .set .g (.num (0)),                                          -- 2  set g 0
    .jnot (.cell .was) 6,                                        -- 3  jnot was REST
    .jpos (.cell .c1) 28,                                        -- 4  jpos c1 ONE
    .jpos (.cell .c2) 31,                                        -- 5  jpos c2 TWO
    .set .c1 (.num (0)),                                         -- 6  REST: set c1 0
    .set .c2 (.num (0)),                                         -- 7  set c2 0
    .look [.small] (.num (0)) (.num (6)) (.num (1)) (.num (5)) (.num (3)) (.num (3)) (.num (3)) (.num (7)), -- 8  look small rows 0 6 1 5 cols 3 3 3 7
    .digit .r1 .down1,                                           -- 9  digit r1 1 down 1
    .digit .r2 .down2,                                           -- 10  digit r2 1 down 2
    .jnot (.cell .r1) 20,                                        -- 11  jnot r1 RED
    .add .j (.cell .r1) (.num (-1)),                             -- 12  add j r1 -1
    .jpos (.cell .j) 20,                                         -- 13  jpos j RED
    .add .j (.cell .r2) (.num (-4)),                             -- 14  add j r2 -4
    .jpos (.cell .j) 20,                                         -- 15  jpos j RED
    .add .j (.cell .r2) (.num (-1)),                             -- 16  add j r2 -1
    .jnot (.cell .j) 20,                                         -- 17  jnot j RED
    .set .g (.num (1)),                                          -- 18  set g 1
    .jpos (.cell .was) 26,                                       -- 19  jpos was START
    .jnot (.cell .permit) 35,                                    -- 20  RED: jnot permit KEEP
    .look [.blue, .small] (.num (6)) (.num (1)) (.num (6)) (.num (9)) (.num (0)) (.num (0)) (.num (7)) (.num (9)), -- 21  look blue small rows 6 1 6 9 cols 0 0 7 9
    .digit .w1 .right1,                                          -- 22  digit w1 1 right 1
    .add .j (.cell .w1) (.num (-5)),                             -- 23  add j w1 -5
    .jnot (.cell .j) 35,                                         -- 24  jnot j KEEP
    .jnot (.cell .permit) 35,                                    -- 25  jnot permit KEEP
    .set .c1 (.num (10)),                                        -- 26  START: set c1 10
    .set .c2 (.num (9)),                                         -- 27  set c2 9
    .add .c1 (.cell .c1) (.num (-1)),                            -- 28  ONE: add c1 c1 -1
    .jpos (.cell .c1) 33,                                        -- 29  jpos c1 GO
    .jpos (.cell .c2) 33,                                        -- 30  jpos c2 GO
    .add .c2 (.cell .c2) (.num (-1)),                            -- 31  TWO: add c2 c2 -1
    .jnot (.cell .c2) 35,                                        -- 32  jnot c2 KEEP
    .set .slot (.num (1)),                                       -- 33  GO: set slot 1
    .set .g (.num (1)),                                          -- 34  set g 1
    .save .c1 .c1,                                               -- 35  KEEP: save c1 c1
    .save .c2 .c2,                                               -- 36  save c2 c2
    .save .g .was,                                               -- 37  save g was
    .done                                                        -- 38  end
  ]

/-- For the replay test. -/
def programs : List (String × Page) := [("crossingE", crossingE), ("crossingPermit", crossingPermit), ("designA", designA), ("designB", designB), ("designC", designC), ("designD", designD), ("designE", designE)]

end Crossing
