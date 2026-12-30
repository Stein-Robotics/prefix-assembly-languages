import Crossing.Exec
import Crossing.Game
/-!
A game played by a program: `true_eyes` and `game` of scripts/crossing_check.py and `decide` of scripts/crossing_env.py, retold in Lean.
-/
namespace Crossing

/-- `true_eyes(e)`: the game's true places as readings, on the eye's grid of 80 by 80: `at = int(x / 2), int(y / 2.625)`.
Halves are cleared: x / 2 with x = wx + 3.5 is (2 wx + 7) / 4, and y / 2.625 is 8 y / 21. Python also asserts that the place lies in the field asked for. -/
def trueEyes (phase : Phase) (wx : Nat) (y : Int) : Eyes := fun words _ =>
  if .blue ∈ words then some ((2 * (wx : Int) + 7) / 4, 176 * 8 / 21)        -- if 'blue' in words: x, y = e.wx + 3.5, 176
  else if .yellow ∈ words then some (95 / 4, (y + 4) * 8 / 21)               -- elif 'yellow' in words: x, y = 47.5, e.y + 4
  else some (70 / 2, (if phase = .walk then 33 else 23) * 8 / 21)            -- else: x, y = 70, 33 if e.phase() == 'walk' else 23

/-- `'UP' if cell['slot'] == UPSLOT else 'WAIT'`, UPSLOT = 1, and `CODE = dict(UP=UP, DOWN=DOWN, WAIT=NOOP)` -/
def button (e : Exec) : Button := if e.cell.get .slot = some 1 then .up else .noop

/-- One turn of `while not e.game_over()`: `cell, cells, asked, _ = T.run(page, cells, see(e))`, then
`decide(e, button)`: `for _ in range(step): e.act(CODE[button])`, step = 4. The readings are those of the decision's first frame. -/
def decision (page : Page) (w : World) (x : State × Cells) : State × Cells :=
  if x.1.frame ≥ w.cap then x
  else
    let e := run page x.2 (trueEyes (w.phase x.1.frame) (w.wx x.1.frame) x.1.y)
    let b := button e
    (act w b (act w b (act w b (act w b x.1))), e.saved)

/-- The first `n` decisions of a game: `e, cells, rows = Crossing(seed, sticky=0, frames=frames), {}, []` and the loop. -/
def decisions (page : Page) (w : World) : Nat → State × Cells
  | 0 => (start, [])
  | n + 1 => decision page w (decisions page w n)

/-- A whole game. As many decisions as the game has frames are more than enough (`game_is_over` in Theorem1.lean). -/
def game (page : Page) (w : World) : State := (decisions page w w.cap).1

end Crossing
