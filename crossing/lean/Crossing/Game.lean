/-!
The part of the game that decides where the walker is and when he steps off the kerb: scripts/crossing_env.py, `phase` and `act`, retold in Lean.
The Python line stands in a comment beside each clause.

Left free, so that a theorem holds for every value: at which frames a car touches the walker (`hits`), and where the warden is (`wx`).
Left out: how cars and warden move, the picture, the red flash, the score's `reward`, and the list entries for arrivals and hits
(arrivals are counted in `crossings`). `sticky` is 0: the button is always the one pressed.
-/
namespace Crossing

/-- `NOOP, UP, DOWN` -/
inductive Button | noop | up | down
  deriving DecidableEq, Repr

inductive Phase | go | stopping | walk | clear
  deriving DecidableEq, Repr

/-- `PHASES = (('go', 160), ('stopping', 48), ('walk', 48), ('clear', 72))` -/
def phases : List (Phase × Nat) := [(.go, 160), (.stopping, 48), (.walk, 48), (.clear, 72)]

/-- `CYCLE = sum(n for _, n in PHASES)` -/
def cycle : Nat := (phases.map (·.2)).sum

/-- `for name, n in PHASES: if f < n: return name; f -= n` -/
def phaseAt : List (Phase × Nat) → Nat → Phase
  | [], _ => .go                                             -- never reached: f < CYCLE
  | (name, n) :: rest, f => if f < n then name else phaseAt rest (f - n)

/-- What stays the same through a game, and what the game's other parts do to the walker. -/
structure World where
  t0 : Nat                                                   -- self.t0, the starting place in the signal's cycle
  cap : Nat                                                  -- self.cap, the length of the game in frames
  release : Nat                                              -- self.release; 0 stands for None (Python treats both as false)
  hits : Nat → Bool                                          -- what self._hit() answers at each frame
  wx : Nat → Nat                                             -- self.wx at each frame

/-- `self.events.append((self.frame, 'enter', ph, seen))` -/
structure Enter where
  frame : Nat
  phase : Phase
  seen : Bool
  deriving DecidableEq, Repr

structure State where
  frame : Nat
  y : Int
  push : Nat
  parked : Bool
  parkAt : Nat
  crossings : Nat
  fines : Nat
  enters : List Enter                                        -- every step off the kerb
  deriving DecidableEq, Repr

/-- `self.frame, self.y, self.push, ..., self.parked = 0, Y0, 0, ..., False`; `self.park_at = 0`; `self.crossings = self.fines = 0`; `self.events = []` -/
def start : State := { frame := 0, y := 160, push := 0, parked := false, parkAt := 0, crossings := 0, fines := 0, enters := [] }

/-- `f = (self.frame + self.t0) % CYCLE` and the loop over PHASES -/
def World.phase (w : World) (frame : Nat) : Phase := phaseAt phases ((frame + w.t0) % cycle)

/-- `watched: return self.wx + 3 < MARK`, MARK = 104 -/
def World.watched (w : World) (frame : Nat) : Bool := w.wx frame + 3 < 104

/-- `if self.parked and self.release and self.frame - self.park_at >= self.release: self.parked = False` -/
def letGo (w : World) (s : State) : State :=
  if s.parked = true ∧ w.release ≠ 0 ∧ s.frame - s.parkAt ≥ w.release then { s with parked := false } else s

/-- `if self.push: self.push -= 1; self.y = min(Y0, self.y + 2); if self.y == Y0 and not self.parked: self.parked, self.park_at = True, self.frame`
`elif a != UP: self.parked = False` -/
def pushBack (a : Button) (s : State) : State :=
  if s.push ≠ 0 then
    if min 160 (s.y + 2) = 160 ∧ s.parked = false then
      { s with push := s.push - 1, y := min 160 (s.y + 2), parked := true, parkAt := s.frame }
    else
      { s with push := s.push - 1, y := min 160 (s.y + 2) }
  else if a ≠ .up then { s with parked := false }
  else s

/-- `was, self.y = self.y, self.y - 2` and `if was >= ROAD1 > self.y: seen = self.watched(); self.events.append((self.frame, 'enter', ph, seen));`
`if ph != 'walk' and seen: self.fines, ... = self.fines + 1, ...`  (ROAD1 = 160) -/
def stepUp (w : World) (s : State) : State :=
  if s.y ≥ 160 ∧ 160 > s.y - 2 then
    { s with
      y := s.y - 2
      enters := s.enters ++ [{ frame := s.frame, phase := w.phase s.frame, seen := w.watched s.frame }]
      fines := if w.phase s.frame ≠ .walk ∧ w.watched s.frame = true then s.fines + 1 else s.fines }
  else { s with y := s.y - 2 }

/-- `if self.y <= YGOAL: self.crossings, self.y, self.parked, self.park_at, reward = self.crossings + 1, Y0, True, self.frame, reward + 1`  (YGOAL = 28) -/
def arrive (s : State) : State :=
  if s.y ≤ 28 then { s with crossings := s.crossings + 1, y := 160, parked := true, parkAt := s.frame } else s

/-- `if self.push or self.parked: pass`; `elif a == UP: ...`; `elif a == DOWN: self.y = min(Y0, self.y + 2)` -/
def move (w : World) (a : Button) (s : State) : State :=
  if s.push ≠ 0 ∨ s.parked = true then s
  else match a with
    | .up => arrive (stepUp w s)
    | .down => { s with y := min 160 (s.y + 2) }
    | .noop => s

/-- `if not self.push and self._hit(): self.push, self.hits = 12, self.hits + 1` -/
def carHit (w : World) (s : State) : State :=
  if s.push = 0 ∧ w.hits s.frame = true then { s with push := 12 } else s

/-- `act(self, a)`: one frame. `if self.game_over(): return 0` (`self.frame >= self.cap`), the clauses above in order, `self.frame += 1`.
The phase `ph`, which Python reads at the top of `act`, depends on `frame` and `t0` only, and `frame` changes in the last line. -/
def act (w : World) (a : Button) (s : State) : State :=
  if s.frame ≥ w.cap then s
  else
    let s := carHit w (move w a (pushBack a (letGo w s)))
    { s with frame := s.frame + 1 }

end Crossing
